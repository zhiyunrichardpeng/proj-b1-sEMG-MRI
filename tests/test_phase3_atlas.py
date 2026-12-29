"""Unit & anti-hallucination tests for Phase 3 multi-tissue atlas, SOTA metrics, and conformal tet meshing."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from unittest.mock import patch

import numpy as np
import SimpleITK as sitk
import trimesh
from scipy import ndimage

from src import phase3_multitissue_segment as phase3
from src.phase3_mesh_and_qa import build_conformal_tet_mesh_from_atlas, reconstruct_tissue_surface_mm
from src.phase3_multitissue_segment import (
    compute_bilateral_asymmetry_pct,
    dilate_mm,
    enforce_mandible_below_oral_roof,
    erode_mm,
)
from src.phase3_sota_seg_benchmark import compute_segmentation_metrics_mm
from src.spatial_registration import voxelize_trimesh_to_mri_grid

ROOT = Path(__file__).resolve().parents[1]
SPACING = (0.75, 0.75, 1.0)


def test_physical_morphology_respects_spacing_and_empty_masks() -> None:
    seed = np.zeros((9, 9, 9), dtype=bool)
    assert not dilate_mm(seed, 2.0, SPACING).any()
    seed[4, 4, 4] = True
    disk = dilate_mm(seed, 0.75, SPACING)
    assert disk.sum() == 5
    assert disk[4, 3, 4] and disk[4, 4, 5] and not disk[5, 4, 4]
    assert dilate_mm(seed, 1.0, SPACING).sum() == 7
    block = np.zeros_like(seed)
    block[1:8, 1:8, 1:8] = True
    expected = np.zeros_like(seed)
    expected[1:8, 2:7, 2:7] = True
    np.testing.assert_array_equal(erode_mm(block, 0.75, SPACING), expected)
    np.testing.assert_array_equal(erode_mm(block, 0.0, SPACING), block)


def test_mandible_preserves_chin_and_rami_but_cannot_bridge_oral_roof() -> None:
    tongue = np.zeros((25, 28, 80), dtype=bool)
    tongue[4:15, 10:20, 30:41] = True  # cx=35, z_mid=8.5, anterior edge y=10
    jaw = np.zeros_like(tongue)
    jaw[3:13, 2:7, 29:42] = True  # anterior symphysis
    jaw[3:21, 15:22, [10, 60]] = True  # rami 18.75 mm from the midline
    jaw[8, 20, 35] = True
    expected = jaw.copy()
    jaw[9:20, 10:23, 11:60] = True  # includes both 18 mm boundaries
    np.testing.assert_array_equal(enforce_mandible_below_oral_roof(jaw, tongue, SPACING), expected)
    assert jaw[19, 15, 35]  # pure helper


def test_vtk_stencil_respects_rotated_lps_affine_and_zyx_order() -> None:
    direction = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    origin = (11.0, -23.0, 7.5)
    box = trimesh.creation.box(extents=(5, 3, 3))
    vertices = ((box.vertices + [8, 5, 3]) * SPACING) @ direction.T + origin
    mask = voxelize_trimesh_to_mri_grid(vertices, box.faces, (7, 10, 14), SPACING, origin, direction.ravel())
    expected = np.zeros((7, 10, 14), dtype=bool)
    expected[2:5, 4:7, 6:11] = True
    np.testing.assert_array_equal(mask, expected)


def test_phase3_has_zero_maya_v15_dependency() -> None:
    for module in ("phase3_multitissue_segment", "grace_segment"):
        path = ROOT / "src" / f"{module}.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for forbidden in ("v15", "load_c7_v15", "export_inferred_mandible", "C7_RenderBench", "spatial_registration"):
            assert forbidden.lower() not in ast.dump(tree).lower()


def test_grace_composite_preserves_t1_voids_and_handles_missing_overlap() -> None:
    from src.grace_segment import build_t1_flair_composite

    t1 = np.zeros((4, 5, 6), dtype=np.float32)
    t1[1:3, :, 1:] = 20
    flair = np.full_like(t1, 10)
    comp = build_t1_flair_composite(t1, flair)
    assert comp.dtype == np.float32 and comp.min() == 0 and comp.max() == 1
    assert not comp[1:3, :, 0].any()
    assert comp[[0, 3]].all()
    flair[1:3] = 0
    np.testing.assert_array_equal(build_t1_flair_composite(t1, flair), comp)


def test_grace_cache_hit_needs_no_checkpoint(tmp_path: Path) -> None:
    from src.grace_segment import run_grace_inference

    pred = np.arange(60, dtype=np.uint8).reshape(3, 4, 5) % 12
    ref = sitk.GetImageFromArray(pred)
    ref.SetSpacing(SPACING)
    ref.SetOrigin((-21.0, 22.0, -23.0))
    path = tmp_path / "cached.nii.gz"
    sitk.WriteImage(ref, str(path))
    actual = run_grace_inference(np.zeros_like(pred), SPACING, tmp_path / "missing.pth", path, ref)
    np.testing.assert_array_equal(actual, pred)
    assert actual.dtype == np.uint8


def test_grace_round_trip_anisotropic_ras_and_reference_affine(tmp_path: Path) -> None:
    from src.grace_segment import run_grace_inference

    comp = np.zeros((3, 5, 7), dtype=np.float32)
    comp[0, -1, 0] = 1
    spacing = (2.0, 1.0, 1.5)
    ref = sitk.GetImageFromArray(comp)
    ref.SetSpacing(spacing)
    ref.SetOrigin((11.0, -23.0, 7.5))
    ref.SetDirection((0, -1, 0, 1, 0, 0, 0, 0, 1))
    path = tmp_path / "cache.nii.gz"
    sitk.WriteImage(sitk.GetImageFromArray(comp), str(path))  # stale grid, same shape

    def predict(ras: np.ndarray, _: Path) -> np.ndarray:
        assert ras.shape == (14, 5, 4)
        assert ras[-1, 0, 0] == 1 and ras[0, -1, 0] == 0
        return (ras > 0.5).astype(np.uint8) * 8

    with patch("src.grace_segment._predict_ras_1mm", side_effect=predict) as predictor:
        actual = run_grace_inference(comp, spacing, tmp_path / "unused.pth", path, ref)
    predictor.assert_called_once()
    np.testing.assert_array_equal(actual, comp * 8)
    assert sitk.ReadImage(str(path)).IsSameImageGeometryAs(ref)


def _synthetic_head() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    shape = (110, 112, 128)
    pred = np.full(shape, 9, dtype=np.uint8)
    tongue = np.zeros(shape, dtype=bool)
    tongue[6:35, 20:75, 47:82] = True
    masks = {"skin_and_subcutis": np.ones(shape, dtype=bool), "tongue": tongue}
    masks["skin_and_subcutis"][:, :, :4] = False
    pred[3:45, 92:100, 54:75] = 8  # cervical spine
    pred[3:26, 14:20, 21:108] = 7  # chin
    pred[8, 14:20, 35:90] = 9  # one-slice crack
    pred[19:31, 75:80, 60:68] = 7  # oral roof violation
    pred[30:42, 14:20, 44:85] = 8  # maxilla
    pred[60:108, 9:15, 2:118] = 8  # frontal wall overshoots skin
    pred[95, 9:15, 63] = 9
    pred[50:95, 94:99, 8:121] = 8  # posterior skull
    z, y, x = np.ogrid[:110, :112, :128]
    for side, sign in (("l", 1), ("r", -1)):
        cx = 64 + sign * 32
        eye = (x - cx)**2 + (y - 25)**2 + (z - 76)**2 <= 9**2
        masks[f"eyeball_{side}"] = eye
        pred[eye] = 3
        lateral = (x - 64) * sign
        pred[(lateral >= 39) & (lateral <= 43) & (y >= 14) & (y < 80) & (z >= 8) & (z < 25)] = 8
        pred[(lateral >= 39) & (lateral <= 43) & (y >= 48) & (y < 80) & (z >= 18) & (z < 53)] = 8
        pred[(lateral > 43) & (lateral < 55) & (y >= 48) & (y < 80) & (z > 15) & (z < 53)] = 11
        pred[(lateral >= 46) & (lateral <= 50) & (y >= 14) & (y <= 94) & (z >= 60)] = 8
        pred[(lateral > 50) & (lateral < 60) & (y > 35) & (y < 80) & (z >= 60)] = 11
    pred[18:36, 4:13, 34:95] = 11
    pred[5, 95, 30] = 3  # spurious eye island near the neck
    return pred, masks


def test_split_grace_craniofacial_bones_excludes_spine_and_separates_jaw() -> None:
    from src.grace_segment import split_grace_craniofacial_bones

    pred, masks = _synthetic_head()
    skin, tongue = masks["skin_and_subcutis"], masks["tongue"]
    spacing = (1.0, 1.0, 1.0)
    skull, jaw = split_grace_craniofacial_bones((pred == 7) | (pred == 8), skin, pred == 3, tongue, spacing)
    assert skull.dtype == jaw.dtype == bool
    assert not (skull & jaw).any()
    assert not ((skull | jaw) & (~skin | tongue)).any()
    assert not (skull | jaw)[:45, 92:100].any()
    assert skull[53, 95, 64] and skull[35, 16, 64] and skull[95, 12, 63]
    assert not skull[95, 48, 64]  # hollow vault
    assert jaw[8, 16, 64] and jaw[48, 54, 23] and jaw[48, 54, 105]
    assert ndimage.label(jaw)[1] == 1
    np.testing.assert_array_equal(jaw, enforce_mandible_below_oral_roof(jaw, tongue, spacing))


def test_mri_only_medsam_prompts_and_contrasts() -> None:
    t1 = np.ones((2, 3, 4), dtype=np.uint8)
    flair = t1 * 2
    masks = {"skin_and_subcutis": t1.copy()}
    with (
        patch.object(phase3, "load_medsam2_predictor", return_value=(None, "cpu")),
        patch.object(phase3, "prepare_medsam2_frames", side_effect=["T1", "FLAIR"]),
        patch.object(phase3, "segment_volume_medsam2", return_value=t1.copy()) as segment,
    ):
        phase3._segment_anchors(t1, flair, masks, {})
    calls = segment.call_args_list
    assert [c.args[1].z_bounds for c in calls] == [(101, 123), (101, 123), (26, 64)]
    assert [c.args[1].fusion_mode for c in calls] == ["min", "min", "mean"]
    assert all(c.args[0] is t1 and c.kwargs["precomputed_frames"] == "T1" for c in calls[:2])
    assert calls[2].args[0] is flair and calls[2].kwargs["precomputed_frames"] == "FLAIR"
    for call, center in zip(calls[:2], ([116.5, 81.5], [203.0, 79.5]), strict=True):
        spec = call.args[1]
        assert sorted(spec.boxes) == [104, 109, 113, 117, 121]
        for z in (109, 113, 117):
            points, labels = spec.points[z]
            assert points[0] == center and labels == [1, 0, 0, 0, 0]


def test_synthetic_reconstruction_respects_bone_and_muscle_boundaries() -> None:
    pred, masks = _synthetic_head()
    spacing = (1.0, 1.0, 1.0)
    depth = phase3._inside_mm(masks["skin_and_subcutis"], spacing)
    phase3._reconstruct(masks, {}, pred, depth, spacing)
    assert masks.keys() == phase3.TISSUE_LABEL_IDS.keys()
    assert not [name for name, mask in masks.items() if not mask.any()]
    for side, cx in (("l", 96), ("r", 32)):
        ring = masks[f"orbicularis_oculi_{side}"]
        assert not ring[76, :, cx].any()
        assert not ring[76, 2, cx + 10] and ring[76, 2, cx + 11]
        assert not ring[82, 2, cx] and ring[83, 2, cx]
        assert not (ring & dilate_mm(masks[f"eyeball_{side}"], 1.0, spacing)).any()
        assert not ring[:, :, 58:71].any()
        assert ndimage.label(ring)[1] == 1
        for key, bone in (("temporalis", "skull"), ("masseter", "mandible")):
            muscle = masks[f"{key}_{side}"]
            assert np.all(pred[muscle] == 11)
            assert np.all(phase3._outside_mm(masks[bone], spacing)[muscle] <= 14)
            assert not (muscle[:, :, :64] if side == "l" else muscle[:, :, 64:]).any()
    assert not masks["frontalis"][:90].any()
    assert not masks["orbicularis_oris"][:, 14:].any()


def test_independent_atlas_summary_and_exclusive_masks(tmp_path: Path) -> None:
    pred, masks = _synthetic_head()
    reg = tmp_path / "outputs" / "phase2" / "registered"
    reg.mkdir(parents=True)
    out = tmp_path / "outputs" / "phase3"
    out.mkdir()
    ref = sitk.GetImageFromArray(pred)
    ref.SetOrigin((-10.0, 2.0, 4.0))
    for name in ("t1", "flair"):
        sitk.WriteImage(ref, str(reg / f"SUB-001_unified_{name}.nii.gz"))
    sitk.WriteImage(ref, str(out / "SUB-001_grace_11tissue.nii.gz"))
    anchors = [masks[k] for k in ("eyeball_r", "eyeball_l", "tongue")]
    with (
        patch.object(phase3, "ROOT", tmp_path),
        patch.object(phase3, "load_medsam2_predictor", return_value=(None, "cpu")),
        patch.object(phase3, "prepare_medsam2_frames"),
        patch.object(phase3, "segment_volume_medsam2", side_effect=anchors),
    ):
        summary = phase3.run_phase3_segmentation()
    assert summary == json.loads((out / "t12_t15_multitissue_metrics.json").read_text(encoding="utf-8"))
    assert summary["segmentation_mode"] == "independent_grace_medsam2_mri"
    assert summary["bone_outside_skin_voxels"] == summary["bone_outside_skin_observed_voxels"] == 0
    assert summary["mandible_above_tongue_midline_voxels"] == 0
    assert summary["inter_pupillary_distance_mm"] == 64.0
    assert summary["bilateral_symmetry"]["eyeballs"]["asymmetry_pct"] < 10
    assert not any("inferred" in key or "prior" in key for key in summary)
    atlas_img = sitk.ReadImage(summary["atlas_nifti"])
    assert atlas_img.IsSameImageGeometryAs(ref)
    atlas = sitk.GetArrayFromImage(atlas_img)
    assert set(np.unique(atlas)) - {0} == set(range(1, 15))
    for name, label in phase3.TISSUE_LABEL_IDS.items():
        image = sitk.ReadImage(str(out / "tissue_masks" / f"SUB-001_{name}.nii.gz"))
        assert image.IsSameImageGeometryAs(ref)
        expected = atlas > 0 if label == 1 else atlas == label
        np.testing.assert_array_equal(sitk.GetArrayFromImage(image), expected)


def test_segmentation_metrics_identity_and_shift() -> None:
    m = np.zeros((16, 24, 24), dtype=np.uint8)
    m[4:12, 6:18, 6:18] = 1
    same = compute_segmentation_metrics_mm(m, m, (1.0, 1.0, 1.0))
    assert same["dice"] == 1.0
    assert same["iou"] == 1.0
    assert same["hd95_mm"] == 0.0
    assert same["assd_mm"] == 0.0

    shifted = np.roll(m, shift=2, axis=2)
    diff = compute_segmentation_metrics_mm(shifted, m, (1.0, 1.0, 1.0))
    assert 0.5 < diff["dice"] < 1.0
    assert diff["hd95_mm"] == 2.0


def test_surface_and_conformal_tet_mesh_invariants() -> None:
    atlas = np.zeros((12, 12, 12), dtype=np.uint8)
    atlas[2:10, 2:10, 2:10] = 1
    atlas[4:8, 4:8, 4:8] = 2

    mesh, st = reconstruct_tissue_surface_mm((atlas > 0).astype(np.uint8), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), (1, 0, 0, 0, 1, 0, 0, 0, 1), smooth_iters=2)
    assert st["is_watertight"] is True
    assert st["degenerate_faces"] == 0
    assert len(mesh.faces) > 20

    pts, tets, labels, tst = build_conformal_tet_mesh_from_atlas(
        atlas, (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), (1, 0, 0, 0, 1, 0, 0, 0, 1), stride_xyz=(1, 1, 1)
    )
    assert len(pts) > 0
    assert len(tets) == 5 * int((atlas > 0).sum())
    assert tst["n_inverted_tets"] == 0
    assert tst["positive_jacobian_pct"] == 100.0
    assert tst["n_tissue_domains"] == 2
    assert set(np.unique(labels).tolist()) == {1, 2}


def test_bilateral_asymmetry_formula() -> None:
    assert compute_bilateral_asymmetry_pct(7.0, 7.0) == 0.0
    assert abs(compute_bilateral_asymmetry_pct(7.35, 6.65) - 10.0) < 1e-6


def test_phase2_and_phase3_reports_self_contained_if_present() -> None:
    for rname in ("phase2_report.html", "phase3_report.html"):
        report = ROOT / "phase_report" / rname
        if not report.is_file():
            continue
        text = report.read_text(encoding="utf-8")
        assert "Non-Re-Identification" in text
        imgs = re.findall(r'<img\s+[^>]*src="([^"]+)"', text)
        assert imgs, f"{rname} missing embedded figures"
        for rel_src in imgs:
            asset = report.parent / rel_src
            assert asset.is_file() and asset.stat().st_size > 1000, f"Missing/empty asset {rel_src} in {rname}"
