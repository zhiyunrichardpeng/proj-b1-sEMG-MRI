"""Phase 3 (T12–T15). Independent GRACE and MedSAM2 segmentation on the unified SUB-001 MRI grid."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

from src.grace_segment import (
    _oral_roof,
    build_t1_flair_composite,
    close_mm,
    globe_pair,
    run_grace_inference,
    split_grace_craniofacial_bones,
)
from src.grace_segment import enforce_mandible_below_oral_roof as enforce_mandible_below_oral_roof
from src.medsam2_segment import (
    MedSAM2PromptSpec,
    compute_mask_geometry_stats,
    load_medsam2_predictor,
    postprocess_binary_mask_3d,
    prepare_medsam2_frames,
    segment_volume_medsam2,
)
from src.medsam_segment import normalize_to_uint8

ROOT = Path(__file__).resolve().parents[1]
XYZ = tuple[float, float, float]
Masks = dict[str, np.ndarray]


# Canonical multi-label integer IDs (priority order: fine internal organs override background envelope)
TISSUE_LABEL_IDS: dict[str, int] = {
    "skin_and_subcutis": 1,
    "skull": 2,
    "mandible": 3,
    "eyeball_l": 4,
    "eyeball_r": 5,
    "orbicularis_oris": 6,
    "orbicularis_oculi_l": 7,
    "orbicularis_oculi_r": 8,
    "frontalis": 9,
    "tongue": 10,
    "masseter_l": 11,
    "masseter_r": 12,
    "temporalis_l": 13,
    "temporalis_r": 14,
}


def compute_bilateral_asymmetry_pct(vol_l: float, vol_r: float) -> float:
    """Compute symmetric percentage difference `|L - R| / mean(L, R) * 100`."""
    mean_v = 0.5 * (vol_l + vol_r)
    if mean_v <= 1e-9:
        return 0.0
    return float(abs(vol_l - vol_r) / mean_v * 100.0)


def _inside_mm(mask: np.ndarray, spacing_xyz: XYZ) -> np.ndarray:
    """Distance to air including the exterior of a cropped field of view."""
    depth = ndimage.distance_transform_edt(np.pad(mask, 1), sampling=spacing_xyz[::-1])
    return np.asarray(depth)[1:-1, 1:-1, 1:-1].astype(np.float32)


def _outside_mm(mask: np.ndarray, spacing_xyz: XYZ) -> np.ndarray:
    if not mask.any():
        return np.full(mask.shape, np.inf, dtype=np.float32)
    return np.asarray(ndimage.distance_transform_edt(~mask.astype(bool), sampling=spacing_xyz[::-1]), dtype=np.float32)


def dilate_mm(mask: np.ndarray, radius_mm: float, spacing_xyz: XYZ) -> np.ndarray:
    """Euclidean dilation with a physical ball, restricted to the reachable field of view."""
    if radius_mm < 0:
        raise ValueError("A dilation radius cannot be negative")
    result = mask.astype(bool)
    if radius_mm and result.any():
        box = ndimage.find_objects(result, max_label=1)[0]
        pad = np.ceil(radius_mm / np.array(spacing_xyz[::-1])).astype(int)
        roi = tuple(slice(max(0, s.start - p), s.stop + p) for s, p in zip(box, pad, strict=True))
        result[roi] = _outside_mm(result[roi], spacing_xyz) <= radius_mm
    return result


def erode_mm(mask: np.ndarray, radius_mm: float, spacing_xyz: XYZ) -> np.ndarray:
    if radius_mm < 0:
        raise ValueError("An erosion radius cannot be negative")
    return _inside_mm(mask, spacing_xyz) > radius_mm if radius_mm else mask.astype(bool)


def extract_head_skin_envelope(t1_vol: np.ndarray, flair_vol: np.ndarray, spacing_xyz: XYZ = (0.75, 0.75, 1.0)) -> np.ndarray:
    """Close the union of MRI foregrounds and fill the outer head envelope."""
    raw = (normalize_to_uint8(t1_vol) > 18) | (normalize_to_uint8(flair_vol) > 18)
    closed = close_mm(raw, 1.5, spacing_xyz)
    skin = postprocess_binary_mask_3d(closed, keep_largest_cc=True, fill_holes=True)
    for y in range(skin.shape[1]):
        skin[:, y] = ndimage.binary_fill_holes(skin[:, y])
    return postprocess_binary_mask_3d(skin, keep_largest_cc=True, fill_holes=True)


def _segment_anchors(t1_u8: np.ndarray, fl_u8: np.ndarray, masks: Masks, timings: dict[str, float]) -> None:
    """MRI-only Stage 1. Retain the validated T1 globe prompts and bidirectional min fusion."""
    _, device = load_medsam2_predictor()
    frames_t1 = prepare_medsam2_frames(t1_u8, device=device)
    for side, cx, cy in [
        ("eyeball_r", 116.5, 81.5),
        ("eyeball_l", 203.0, 79.5),
    ]:
        ts = time.perf_counter()
        points = [[cx, cy], [cx, cy + 20], [cx - 20, cy], [cx + 20, cy], [cx, cy - 20]]
        spec_eye = MedSAM2PromptSpec(
            boxes={z: [cx - r, cy - r, cx + r, cy + r] for z, r in ((104, 12), (109, 16), (113, 16), (117, 16), (121, 12))},
            points={z: (points, [1, 0, 0, 0, 0]) for z in (109, 113, 117)},
            z_bounds=(101, 123),
            fusion_mode="min",
            postprocess=True,
        )
        eye_m = segment_volume_medsam2(t1_u8, spec_eye, precomputed_frames=frames_t1)
        masks[side] = eye_m.astype(bool)
        timings[side] = round(time.perf_counter() - ts, 3)

    del frames_t1
    ts = time.perf_counter()
    frames_fl = prepare_medsam2_frames(fl_u8, device=device)
    tongue_spec = MedSAM2PromptSpec(
        boxes={
            32: [122.0, 74.0, 198.0, 150.0],
            42: [120.0, 68.0, 200.0, 156.0],
            52: [122.0, 72.0, 198.0, 152.0],
        },
        points={
            42: ([[160.0, 112.0], [160.0, 56.0], [105.0, 112.0], [215.0, 112.0], [160.0, 174.0]], [1, 0, 0, 0, 0]),
        },
        z_bounds=(26, 64),
        fusion_mode="mean",
        postprocess=True,
    )
    tongue_mask = segment_volume_medsam2(fl_u8, tongue_spec, precomputed_frames=frames_fl)
    masks["tongue"] = tongue_mask.astype(bool)
    timings["tongue"] = round(time.perf_counter() - ts, 3)

    if not all(m.any() for m in masks.values()):
        raise ValueError("Missing MedSAM2 eye or tongue anchor")


def _smooth_component(region: np.ndarray, spacing: XYZ, sigma_mm: float = 1.0) -> np.ndarray:
    """Smooth within hard boundaries and retain one connected belly or sheet."""
    box = ndimage.find_objects(region, max_label=1)[0]
    result = np.zeros_like(region)
    if box is not None:
        roi = region[box]
        blurred = ndimage.gaussian_filter(roi.astype(np.float32), sigma_mm / np.array(spacing[::-1]), mode="constant")
        result[box] = postprocess_binary_mask_3d(roi & (blurred >= 0.35), fill_holes=False)
    return result


def _lateral_edge(bone: np.ndarray, sign: int) -> np.ndarray:
    """Outermost x index on each z,y ray. Missing rays cannot seed muscle."""
    edge = bone.shape[2] - 1 - bone[:, :, ::-1].argmax(axis=2) if sign > 0 else bone.argmax(axis=2)
    return np.where(bone.any(axis=2), edge, np.nan)[:, :, None]


def _chewing_muscles(
    masks: Masks, timings: dict[str, float], muscle: np.ndarray, eyes: np.ndarray, mid_x: float,
    skull_dist: np.ndarray, jaw_dist: np.ndarray, spacing: XYZ,
) -> None:
    """Restrict GRACE muscle to the outside of measured ramus and temporal wall rays."""
    sx, sy, sz = spacing
    jaw = masks["mandible"]
    zz, yy, xx = np.ogrid[tuple(slice(n) for n in jaw.shape)]
    ez, ey, ex = np.nonzero(eyes)
    arch = ez.min() - 14.0 / sz
    for side, sign in (("l", 1), ("r", -1)):
        ts = time.perf_counter()
        lateral_mm = sign * (xx - mid_x) * sx
        edge = _lateral_edge(jaw, sign)
        width = sign * (edge - mid_x) * sx
        lateral_jaw = width >= 0.65 * np.nanmax(width)
        # Estimate anterior/posterior extent from the ascending part, excluding the dental arch.
        upper = lateral_jaw & (zz >= (arch + np.nonzero(jaw)[0].min()) / 2) & (zz < arch)
        ry = np.nonzero(upper)[1]
        if not ry.size:
            raise ValueError(f"Missing lateral ramus for masseter_{side}")
        front, back = ry.min(), ry.max()
        angle = np.nonzero(lateral_jaw & (yy >= (front + back) / 2))[0].min()
        region = (zz >= angle) & (zz < arch) & (yy >= front) & (yy <= back)
        masseter = muscle & region & lateral_jaw & (sign * (xx - edge) > 0) & (jaw_dist <= 14.0)
        masks[f"masseter_{side}"] = _smooth_component(masseter, spacing, 1.2)
        timings[f"masseter_{side}"] = round(time.perf_counter() - ts, 3)

        ts = time.perf_counter()
        orbital_wall_mm = np.max(sign * (ex - mid_x)) * sx
        temporal = (zz >= arch) & (zz <= ez.max() + 45.0 / sz)
        fan = temporal & (yy >= ey.max()) & (yy <= back + 15.0 / sy)
        outer_wall = sign * (xx - _lateral_edge(masks["skull"], sign)) > 0
        temporalis = muscle & fan & (lateral_mm > orbital_wall_mm) & outer_wall & (skull_dist <= 14.0)
        masks[f"temporalis_{side}"] = _smooth_component(temporalis, spacing, 1.2)
        timings[f"temporalis_{side}"] = round(time.perf_counter() - ts, 3)


def _lips(
    pred: np.ndarray, masks: Masks, soft: np.ndarray, depth: np.ndarray, mid_x: float, spacing: XYZ,
) -> np.ndarray:
    """Bound the lip band by the anterior dental arch and tongue, from chin fold to nasal base."""
    sx, sy, sz = spacing
    zz, yy, xx = np.ogrid[tuple(slice(n) for n in pred.shape)]
    tz, ty, _ = np.nonzero(masks["tongue"])
    height = (zz >= tz.min() + 4.0 / sz) & (zz <= tz.max())
    bone = masks["mandible"] | masks["skull"]
    dental = bone & height
    # Use the nearest anterior tooth-bearing surface in a local vertical neighbourhood.
    front = np.where(dental.any(axis=1), dental.argmax(axis=1), ty.min())
    front = ndimage.minimum_filter1d(front, 2 * int(4.0 / sz) + 1, axis=0)
    anterior = (yy < np.minimum(front, ty.min())[:, None, :])
    band = height & (np.abs(xx - mid_x) * sx <= 34.0) & anterior
    lip = (pred == 11) | ((pred >= 9) & (depth <= 9.0))
    return _smooth_component(band & soft & lip & (depth >= 1.0) & (depth <= 16.0), spacing, 1.3)


def _oculi(
    eye: np.ndarray, sheet: np.ndarray, skull: np.ndarray, mid_x: float, spacing: XYZ,
) -> np.ndarray:
    """Wrap a superficial elliptical sheet around the globe, leaving the palpebral opening clear."""
    sx, _, sz = spacing
    zz, yy, xx = np.ogrid[tuple(slice(n) for n in eye.shape)]
    cz, cy, cx = (float(v.mean()) for v in np.nonzero(eye))
    radius_mm = (3 * eye.sum() * np.prod(spacing) / (4 * np.pi)) ** (1 / 3)
    dx, dz = (xx - cx) * sx, (zz - cz) * sz
    outer = (dx / (radius_mm + 12.0))**2 + (dz / (radius_mm + 7.0))**2 <= 1
    opening = (dx / 10.5)**2 + (dz / 6.5)**2 < 1
    band = outer & ~opening & (yy < cy) & (np.abs(xx - mid_x) * sx >= 7.0)
    # Permit only the first rim voxel, with intact bone immediately behind it after painting.
    rim = (yy == skull.argmax(axis=1)[:, None, :]) & np.roll(skull, -1, axis=1)
    allowed = sheet & (~skull | rim) & ~dilate_mm(eye, 1.0, spacing)
    return _smooth_component(allowed & band, spacing, 0.7)


def _reconstruct(masks: Masks, timings: dict[str, float], pred: np.ndarray, depth: np.ndarray, spacing: XYZ) -> np.ndarray:
    ts = time.perf_counter()
    skin = masks["skin_and_subcutis"].astype(bool, copy=False)
    tongue = masks["tongue"]
    globes = masks["eyeball_l"] | masks["eyeball_r"]
    eyes = globe_pair(pred == 3)
    bone = (pred == 7) | (pred == 8)
    skull, jaw = split_grace_craniofacial_bones(bone, skin, eyes, tongue, spacing)
    skull &= ~globes
    masks.update(skull=skull, mandible=jaw)
    timings["skull"] = timings["mandible"] = round(time.perf_counter() - ts, 3)

    mid_x = float(np.mean([np.nonzero(masks[f"eyeball_{s}"])[2].mean() for s in ("l", "r")]))
    soft = skin & ~skull & ~jaw & ~tongue & ~globes
    skull_dist = _outside_mm(skull, spacing)
    jaw_dist = _outside_mm(jaw, spacing)
    _chewing_muscles(masks, timings, soft & (pred == 11), eyes, mid_x, skull_dist, jaw_dist, spacing)
    ts = time.perf_counter()
    masks["orbicularis_oris"] = _lips(pred, masks, soft, depth, mid_x, spacing)
    timings["orbicularis_oris"] = round(time.perf_counter() - ts, 3)

    sheet = (depth >= 0.8) & (depth <= 5.5) & skin
    for side in ("l", "r"):
        ts = time.perf_counter()
        key = f"orbicularis_oculi_{side}"
        masks[key] = _oculi(masks[f"eyeball_{side}"], sheet, skull, mid_x, spacing)
        timings[key] = round(time.perf_counter() - ts, 3)

    ts = time.perf_counter()
    zz, yy, xx = np.ogrid[tuple(slice(n) for n in pred.shape)]
    ez, _, ex = np.nonzero(eyes)
    above_mm = (zz - float(ez.max())) * spacing[2]
    brow = (above_mm >= 5.0) & (above_mm <= 50.0) & (xx >= ex.min()) & (xx <= ex.max())
    anterior = yy < skull.argmax(axis=1)[:, None, :]
    forehead = sheet & soft & brow & anterior & (skull_dist <= 14.0)
    masks["frontalis"] = _smooth_component(forehead, spacing)
    timings["frontalis"] = round(time.perf_counter() - ts, 3)
    return np.minimum(skull_dist, jaw_dist)


def run_phase3_segmentation(participant_id: str = "SUB-001") -> dict[str, Any]:
    """Run full Phase 3 multi-tissue segmentation on unified `SUB-001` MRI (`T12`–`T15`)."""
    import SimpleITK as sitk

    t0_all = time.perf_counter()
    reg_dir = ROOT / "outputs" / "phase2" / "registered"
    out_dir = ROOT / "outputs" / "phase3"
    indiv_dir = out_dir / "tissue_masks"
    indiv_dir.mkdir(parents=True, exist_ok=True)

    t1_img = sitk.ReadImage(str(reg_dir / f"{participant_id}_unified_t1.nii.gz"))
    fl_img = sitk.ReadImage(str(reg_dir / f"{participant_id}_unified_flair.nii.gz"))

    if not t1_img.IsSameImageGeometryAs(fl_img):
        raise ValueError("T1 and FLAIR must share one unified MRI grid")
    t1_vol = sitk.GetArrayFromImage(t1_img)
    fl_vol = sitk.GetArrayFromImage(fl_img)
    sp_raw = t1_img.GetSpacing()
    spacing = (float(sp_raw[0]), float(sp_raw[1]), float(sp_raw[2]))  # (0.75, 0.75, 1.00) mm

    ts = time.perf_counter()
    pred = run_grace_inference(
        build_t1_flair_composite(t1_vol, fl_vol), spacing, ROOT / "checkpoints" / "GRACE_MONAI150.pth",
        cache_path=out_dir / f"{participant_id}_grace_11tissue.nii.gz", ref_img=t1_img,
    )
    grace_runtime = round(time.perf_counter() - ts, 3)
    ts = time.perf_counter()
    skin_b = extract_head_skin_envelope(t1_vol, fl_vol, spacing).astype(bool) | (pred > 0)
    skin_b = close_mm(skin_b, 1.5, spacing)
    masks = {"skin_and_subcutis": skin_b}
    timings = {"skin_and_subcutis": round(time.perf_counter() - ts, 3)}
    _segment_anchors(normalize_to_uint8(t1_vol, 1.0, 99.0), normalize_to_uint8(fl_vol, 1.0, 99.0), masks, timings)
    depth = _inside_mm(skin_b, spacing)
    dist_to_skull_mm = _reconstruct(masks, timings, pred, depth, spacing)
    atlas = np.zeros(pred.shape, dtype=np.uint8)
    paint_order = (
        "skin_and_subcutis", "skull", "mandible", "tongue", "masseter_l", "masseter_r", "temporalis_l", "temporalis_r",
        "frontalis", "orbicularis_oris", "orbicularis_oculi_l", "orbicularis_oculi_r", "eyeball_l", "eyeball_r",
    )
    for name in paint_order:
        atlas[masks[name] > 0] = TISSUE_LABEL_IDS[name]

    violations = int(np.count_nonzero((atlas == TISSUE_LABEL_IDS["mandible"]) & _oral_roof(masks["tongue"], spacing)))
    if violations:
        raise ValueError(f"Mandible violates oral roof exclusion at {violations} voxels")

    missing = [key for key, lid in TISSUE_LABEL_IDS.items() if not (atlas == lid).any()]
    if missing:
        raise ValueError(f"Empty MRI tissue masks after painting: {missing}")

    # Save multi-label atlas & per-tissue NIfTIs preserving exact unified affine
    atlas_img = sitk.GetImageFromArray(atlas)
    atlas_img.CopyInformation(t1_img)
    atlas_path = out_dir / f"{participant_id}_multitissue_atlas.nii.gz"
    sitk.WriteImage(atlas_img, str(atlas_path))

    tissue_stats: dict[str, dict[str, Any]] = {}
    for name in paint_order:
        lid = TISSUE_LABEL_IDS[name]
        # Exclusive mask for non-skin tissues; full envelope for skin_and_subcutis
        m_eval = (skin_b if name == "skin_and_subcutis" else atlas == lid).astype(np.uint8)
        m_img = sitk.GetImageFromArray(m_eval)
        m_img.CopyInformation(t1_img)
        sitk.WriteImage(m_img, str(indiv_dir / f"{participant_id}_{name}.nii.gz"))

        st = compute_mask_geometry_stats(m_eval, spacing)
        if m_eval.sum() > 0:
            cz, cy, cx = (float(c.mean()) for c in np.where(m_eval > 0))
            phys_c = t1_img.TransformContinuousIndexToPhysicalPoint((cx, cy, cz))
            st["centroid_lps_mm"] = [round(float(v), 2) for v in phys_c]
        else:
            st["centroid_lps_mm"] = []
        st["label_id"] = lid
        st["runtime_s"] = timings.get(name, 0.0)
        tissue_stats[name] = st

    skin_surface = skin_b & (depth <= 1.0)
    zz, yy, xx = np.ogrid[:skin_b.shape[0], :skin_b.shape[1], :skin_b.shape[2]]

    def _region_depth(z_rng: tuple[int, int], x_rng: tuple[int, int], y_max: int) -> float:
        roi = (
            skin_surface
            & (zz >= z_rng[0])
            & (zz <= z_rng[1])
            & (xx >= x_rng[0])
            & (xx <= x_rng[1])
            & (yy <= y_max)
        )
        vals = dist_to_skull_mm[roi]
        return round(float(np.median(vals)), 2) if vals.size > 0 else 0.0

    soft_tissue_depths_mm = {
        "glabella_forehead_mm": _region_depth((130, 148), (148, 172), 90),
        "malar_cheek_mm": _region_depth((82, 102), (100, 130), 115),
        "pogonion_chin_mm": _region_depth((22, 38), (148, 172), 95),
    }

    # Bilateral symmetry checks (Eyeballs, OOC, Masseter, Temporalis)
    bilateral_symmetry = {}
    for pair_name, l_key, r_key in [
        ("eyeballs", "eyeball_l", "eyeball_r"),
        ("orbicularis_oculi", "orbicularis_oculi_l", "orbicularis_oculi_r"),
        ("masseter", "masseter_l", "masseter_r"),
        ("temporalis", "temporalis_l", "temporalis_r"),
    ]:
        vl = tissue_stats[l_key]["volume_cm3"]
        vr = tissue_stats[r_key]["volume_cm3"]
        bilateral_symmetry[pair_name] = {
            "left_cm3": vl,
            "right_cm3": vr,
            "asymmetry_pct": round(compute_bilateral_asymmetry_pct(vl, vr), 2),
        }

    outside = (masks["skull"] | masks["mandible"]) & ~skin_b
    outside_count = int(outside.sum())

    # Inter-pupillary distance (Euclidean distance between eyeball centroids in mm)
    c_l = np.array(tissue_stats["eyeball_l"]["centroid_lps_mm"])
    c_r = np.array(tissue_stats["eyeball_r"]["centroid_lps_mm"])
    ipd_mm = round(float(np.linalg.norm(c_l - c_r)), 2) if (c_l.size == 3 and c_r.size == 3) else 0.0

    summary = {
        "participant_id": participant_id,
        "atlas_nifti": str(atlas_path),
        "n_tissues": len(paint_order),
        "total_runtime_s": round(time.perf_counter() - t0_all, 2),
        "bone_outside_skin_voxels": outside_count,
        "bone_outside_skin_observed_voxels": outside_count,
        "inter_pupillary_distance_mm": ipd_mm,
        "soft_tissue_depths_mm": soft_tissue_depths_mm,
        "bilateral_symmetry": bilateral_symmetry,
        "tissues": tissue_stats,
        "segmentation_mode": "independent_grace_medsam2_mri",
        "grace_model_citation": "GRACE UNETR, lab-smile/GRACE v1.0.1, 11-class T1 MRI",
        "grace_runtime_s": grace_runtime,
        "mandible_above_tongue_midline_voxels": violations,
        "resolution_limitation_note": (
            "Bones, eyeballs, tongue, skin, temporalis, masseter and orbicularis oris are segmented directly "
            "from participant MRI using GRACE, MedSAM2 and anatomical constraints, with no external mesh input. "
            "FLAIR supplements missing T1 coverage. Bone boundaries and individual muscle subdivisions remain "
            "sensitive to partial volume and contrast. Thin frontalis and orbicularis oculi sheets are "
            "MRI-landmark-guided anatomical estimates on the participant's own frontal bone and globe geometry."
        ),
    }
    out_json = out_dir / "t12_t15_multitissue_metrics.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 3 multi-tissue craniofacial segmentation (T12-T15)")
    parser.add_argument("--participant-id", default="SUB-001")
    args = parser.parse_args()
    summary = run_phase3_segmentation(participant_id=args.participant_id)
    print(
        f"[OK] Segmented {summary['n_tissues']} MRI tissues in {summary['total_runtime_s']}s | "
        f"IPD={summary['inter_pupillary_distance_mm']} mm | bone_outside_skin={summary['bone_outside_skin_voxels']}"
    )
    print("Bilateral symmetry:", json.dumps(summary["bilateral_symmetry"], indent=2))
    print("Soft tissue depths:", json.dumps(summary["soft_tissue_depths_mm"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
