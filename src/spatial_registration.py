"""Phase 4 (`T19`–`T20`): 3D Craniofacial Landmarks, Geodesic Fridlund Electrodes & Skull-Anchored Registration.

Aligns heterogeneous biological `SUB-001` MRI ground-truth meshes (`outputs/phase3/meshes/`, LPS `mm`)
with lab Maya `v15` / `C7_RenderBench_v1_Shared` Ziva VFX 2.2 meshes (`scene_unit_mm = 0.962 -> mm`)
in one canonical skull-anchored millimeter frame with strict `det(R) = +1` (no mirror reflection).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from scipy import ndimage
from scipy.spatial import KDTree as cKDTree

from src.semg_datasets import load_fridlund_electrodes

XYZ = tuple[float, float, float]


def _indices(points: np.ndarray, spacing: XYZ, origin: XYZ, direction: np.ndarray) -> np.ndarray:
    return ((points - origin) @ np.asarray(direction).reshape(3, 3)) / spacing


def voxelize_trimesh_to_mri_grid(
    verts_lps: np.ndarray, faces: np.ndarray, shape_zyx: tuple[int, int, int],
    spacing_xyz: XYZ, origin_xyz: XYZ, direction_lps: np.ndarray,
) -> np.ndarray:
    """Stencil a closed mesh in continuous MRI index space. VTK stores x fastest."""
    import pyvista as pv
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkCommonCore import VTK_UNSIGNED_CHAR
    from vtkmodules.vtkCommonDataModel import vtkImageData
    from vtkmodules.vtkImagingStencil import vtkImageStencil, vtkPolyDataToImageStencil

    vertices = _indices(verts_lps, spacing_xyz, origin_xyz, direction_lps)
    surface = pv.PolyData.from_regular_faces(vertices, np.asarray(faces).reshape(-1, 3))
    image = vtkImageData()
    image.SetDimensions(*shape_zyx[::-1])
    image.AllocateScalars(VTK_UNSIGNED_CHAR, 1)
    image.GetPointData().GetScalars().Fill(1)
    stencil = vtkPolyDataToImageStencil()
    stencil.SetInputData(surface)
    stencil.SetOutputWholeExtent(image.GetExtent())
    cut = vtkImageStencil()
    cut.SetInputData(image)
    cut.SetStencilConnection(stencil.GetOutputPort())
    cut.SetBackgroundValue(0)
    cut.Update()
    return vtk_to_numpy(cut.GetOutput().GetPointData().GetScalars()).reshape(shape_zyx).astype(bool)


@dataclass(frozen=True)
class MRIGrid:
    spacing: XYZ
    origin: XYZ
    direction: np.ndarray

    def lps(self, xyz: np.ndarray) -> np.ndarray:
        return (xyz * self.spacing) @ self.direction.T + self.origin

    def indices(self, points: np.ndarray) -> np.ndarray:
        return _indices(points, self.spacing, self.origin, self.direction)


def export_inferred_mandible(
    path: Path, vertices: np.ndarray, faces: np.ndarray, grid: MRIGrid, depth: np.ndarray, cutoff: int,
) -> dict[str, Any]:
    """Keep the aligned inferior jaw. Ease protrusions inward within each observed axial plane."""
    xyz = grid.indices(vertices)
    observed = xyz[:, 2] >= cutoff
    slices = np.rint(xyz[:, 2]).astype(int)
    xy_mm = xyz[:, :2] * grid.spacing[:2]
    adjusted = vertices.copy()
    for z in np.unique(slices[observed]):
        if z >= len(depth):
            raise ValueError("Mandible extends above MRI coverage")
        ids = np.flatnonzero(observed & (slices == z))
        margin = ndimage.map_coordinates(depth[z], xyz[ids, 1::-1].T, order=1, cval=0.0)
        near = ids[margin < 1.0]
        if not near.size:
            continue
        interior = np.argwhere(depth[z] > 2.0)[:, ::-1] * grid.spacing[:2]
        if not len(interior):
            raise ValueError(f"No MRI skin interior at mandibular slice {z}")
        # Average nearby targets to avoid snapping adjacent vertices to the same voxel.
        k = min(16, len(interior))
        distance, index = cKDTree(interior).query(xy_mm[near], k=k)
        distance = np.asarray(distance).reshape(-1, k)
        index = np.asarray(index).reshape(-1, k)
        weights = np.exp(-(distance - distance[:, :1]) / 1.5)
        target = (interior[index] * weights[..., None]).sum(axis=1) / weights.sum(axis=1)[:, None]
        blend = np.clip(1.0 - margin[margin < 1.0], 0, 1)
        delta = (target - xy_mm[near]) * (blend**2 * (3 - 2 * blend))[:, None]
        adjusted[near] += delta @ grid.direction[:, :2].T

    mesh = trimesh.Trimesh(adjusted, faces, process=False)
    if not mesh.is_watertight:
        mesh.merge_vertices()
        mesh.fill_holes()
    if not mesh.is_watertight:
        raise ValueError("Aligned v15 mandible is not watertight")
    mesh.export(str(path))
    plane = grid.lps(np.array([0, 0, cutoff]))
    inferred_mm = max(0.0, float((cutoff - xyz[:, 2].min()) * grid.spacing[2]))
    return {
        "mandible_inferred_mesh_path": str(path),
        "mandible_inferior_inferred_below_z_mm": float(plane[2]),
        "mandible_inferior_cutoff_slice": cutoff,
        "mandible_inferior_inferred_mm": inferred_mm,
        "mandible_inferior_fov_inference_note": (
            f"MRI skin cutoff at slice {cutoff}, LPS Z {plane[2]} mm at index x=y=0. "
            f"Inferred {inferred_mm} mm inferior to this plane along the slice normal "
            "using the v15 shape at the MRI skin and globe similarity scale."
        ),
    }


def fit_umeyama_transform(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    allow_scale: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Closed-form Umeyama (1991) rigid/similarity alignment `dst ≈ s * (src @ R.T) + t`, `det(R) == +1`."""
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3 or len(src) < 3:
        raise ValueError(f"Expected matching (N>=3, 3) arrays, got {src.shape} vs {dst.shape}")

    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    xc = src - mu_s
    yc = dst - mu_d

    cov = (yc.T @ xc) / float(len(src))
    u, sig, vt = np.linalg.svd(cov)
    d = np.ones(3, dtype=np.float64)
    if np.linalg.det(u) * np.linalg.det(vt) < 0.0:
        d[2] = -1.0
    rot = u @ np.diag(d) @ vt

    if allow_scale:
        var_s = float(np.sum(xc**2) / float(len(src)))
        scale = float(np.sum(sig * d) / max(var_s, 1e-12))
    else:
        scale = 1.0
    trans = mu_d - scale * (rot @ mu_s)
    return rot, trans, scale


def apply_transform(pts: np.ndarray, rot: np.ndarray, trans: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Apply `scale * (pts @ rot.T) + trans` to `(N, 3)` coordinates."""
    return scale * (np.asarray(pts, dtype=np.float64) @ rot.T) + trans[None, :]


def refine_trimmed_icp(
    src_verts: np.ndarray,
    dst_verts: np.ndarray,
    init_rot: np.ndarray,
    init_trans: np.ndarray,
    init_scale: float = 1.0,
    allow_scale: bool = False,
    max_iters: int = 35,
    trim_quantile: float = 0.85,
    tol_mm: float = 1e-3,
    max_sample: int = 4000,
) -> dict[str, Any]:
    """Multi-step trimmed ICP refining skull/landmark alignment while ignoring partial-FOV outliers."""
    src_full = np.asarray(src_verts, dtype=np.float64)
    dst_full = np.asarray(dst_verts, dtype=np.float64)
    rng = np.random.default_rng(42)
    if len(src_full) > max_sample:
        src = src_full[rng.choice(len(src_full), size=max_sample, replace=False)]
    else:
        src = src_full

    kd = cKDTree(dst_full)
    rot = init_rot.copy()
    trans = init_trans.copy()
    scale = float(init_scale)

    prev_rmse = float("inf")
    final_rmse = prev_rmse
    iters_run = 0
    for it in range(1, max_iters + 1):
        iters_run = it
        cur = apply_transform(src, rot, trans, scale)
        dists, nn = kd.query(cur)
        nn_arr = np.asarray(nn, dtype=np.int64)
        cut = float(np.quantile(dists, trim_quantile))
        keep = dists <= max(cut, 1e-6)
        if int(keep.sum()) < 10:
            keep = np.ones(len(src), dtype=bool)
        r_step, t_step, s_step = fit_umeyama_transform(cur[keep], dst_full[nn_arr[keep]], allow_scale=allow_scale)
        rot = r_step @ rot
        scale = scale * s_step
        trans = s_step * (r_step @ trans) + t_step

        final_rmse = float(np.sqrt(np.mean(dists[keep] ** 2)))
        if abs(prev_rmse - final_rmse) < tol_mm:
            break
        prev_rmse = final_rmse

    return {
        "rotation": rot,
        "translation_mm": trans,
        "scale": scale,
        "det_rotation": round(float(np.linalg.det(rot)), 6),
        "trimmed_icp_rmse_mm": round(final_rmse, 3),
        "iterations": iters_run,
    }


def extract_mri_craniofacial_landmarks(mri_mesh_dir: Path, participant_id: str = "SUB-001") -> dict[str, np.ndarray]:
    """Extract canonical 3D Farkas & anatomical anchor landmarks (LPS `mm`) from Phase 3 MRI meshes."""

    def _load(name: str) -> np.ndarray:
        m = trimesh.load(str(mri_mesh_dir / f"{participant_id}_{name}.stl"), force="mesh")
        assert isinstance(m, trimesh.Trimesh)
        return np.asarray(m.vertices, dtype=np.float64)

    eye_l = _load("eyeball_l")
    eye_r = _load("eyeball_r")
    oor = _load("orbicularis_oris")
    front = _load("frontalis")
    mand = _load("mandible")
    skull = _load("skull")
    ooc_l = _load("orbicularis_oculi_l")
    ooc_r = _load("orbicularis_oculi_r")
    tongue = _load("tongue")

    c_el = eye_l.mean(axis=0)
    c_er = eye_r.mean(axis=0)
    # LPS: +X = left, -Y = anterior, +Z = superior
    pogonion_idx = int(np.argmin(mand[:, 1] + 0.35 * mand[:, 2]))
    glabella_idx = int(np.argmin(front[:, 1] + 0.5 * np.abs(front[:, 0] - 0.5 * (c_el[0] + c_er[0]))))
    skull_apex_idx = int(np.argmax(skull[:, 2]))

    return {
        "eyeball_l_center": c_el,
        "eyeball_r_center": c_er,
        "ooc_l_center": ooc_l.mean(axis=0),
        "ooc_r_center": ooc_r.mean(axis=0),
        "frontalis_center": front.mean(axis=0),
        "glabella": front[glabella_idx],
        "oor_center": oor.mean(axis=0),
        "cheilion_l": oor[int(np.argmax(oor[:, 0]))],
        "cheilion_r": oor[int(np.argmin(oor[:, 0]))],
        "mandible_center": mand.mean(axis=0),
        "pogonion": mand[pogonion_idx],
        "tongue_center": tongue.mean(axis=0),
        "skull_apex": skull[skull_apex_idx],
    }


def load_c7_v15_anatomical_meshes_mm(c7_data_dir: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], float]:
    """Load `C7_RenderBench_v1_Shared` neutral v15 anatomy converted strictly to `mm` via `scene_unit_mm`."""
    import json

    st = np.load(c7_data_dir / "static.npz", allow_pickle=True)
    sc = float(st["scene_unit_mm"])
    g0 = np.load(c7_data_dir / "tier_a" / "AU12" / "geometry.npz", allow_pickle=True)
    ue = np.load(c7_data_dir / "v15_uv_and_eyes.npz", allow_pickle=True)
    lm = json.loads((c7_data_dir / "v15_rest_landmarks.json").read_text(encoding="utf-8"))

    verts: dict[str, np.ndarray] = {
        "skull": st["skull_verts"].astype(np.float64) * sc,
        "skin_and_subcutis": g0["skin_verts"][0].astype(np.float64) * sc,
        "orbicularis_oris": g0["oor_verts"][0].astype(np.float64) * sc,
        "mandible": g0["jaw_verts"][0].astype(np.float64) * sc,
        "eyeball_l": ue["eye_l_verts"].astype(np.float64) * sc,
        "eyeball_r": ue["eye_r_verts"].astype(np.float64) * sc,
        "tongue": ue["tongue_verts"].astype(np.float64) * sc,
        "teeth_up": ue["teeth_up_verts"].astype(np.float64) * sc,
        "teeth_down": ue["teeth_down_verts"].astype(np.float64) * sc,
        "orbicularis_oculi_l": np.asarray(lm["ooc_l"], dtype=np.float64) * sc,
        "orbicularis_oculi_r": np.asarray(lm["ooc_r"], dtype=np.float64) * sc,
        "frontalis": np.asarray(lm["frontalis"], dtype=np.float64) * sc,
    }
    tris: dict[str, np.ndarray] = {
        "skull": st["skull_tris"].astype(np.int32),
        "skin_and_subcutis": st["skin_tris"].astype(np.int32),
        "orbicularis_oris": st["oor_tris"].astype(np.int32),
        "mandible": st["jaw_tris"].astype(np.int32),
        "eyeball_l": ue["eye_l_tris"].astype(np.int32),
        "eyeball_r": ue["eye_r_tris"].astype(np.int32),
        "tongue": ue["tongue_tris"].astype(np.int32),
    }
    muscle_path = c7_data_dir / "static_muscles.npz"
    if muscle_path.is_file():
        _load_static_muscles(muscle_path, sc, verts, tris)
    return verts, tris, sc


def _load_static_muscles(path: Path, sc: float, verts: dict[str, np.ndarray], tris: dict[str, np.ndarray]) -> None:
    """Match complete components in Maya millimeters before the LPS transform."""
    with np.load(path) as archive:
        mesh = trimesh.Trimesh(archive["muscle_verts"].astype(np.float64) * sc, archive["muscle_tris"], process=False)
    candidates: dict[str, list[tuple[float, int, trimesh.Trimesh]]] = {}
    for part in mesh.split(only_watertight=False):
        n = len(part.vertices)
        if n <= 2000 or not part.is_watertight:
            continue
        center = np.asarray(part.vertices).mean(axis=0)
        x, y, _ = center
        side = "l" if x < 0 else "r"
        if n > 5000 and abs(x) < 15 and y > 60:
            key = "frontalis"
        elif n > 5000 and abs(x) > 60 and y > 0:
            key = f"temporalis_{side}"
        elif abs(x) > 50 and y < -40:
            key = f"masseter_{side}"
        elif n > 4000:
            key = f"orbicularis_oculi_{side}"
        else:
            continue
        # Landmark distance for the forehead and rings, highest resolution for chewing muscles.
        distance = float(np.linalg.norm(center - verts[key].mean(axis=0))) if key in verts else 0.0
        candidates.setdefault(key, []).append((distance, -n, part))
    for key, matches in candidates.items():
        _, _, best = min(matches, key=lambda item: item[:2])
        verts[key] = np.asarray(best.vertices, dtype=np.float64)
        tris[key] = np.asarray(best.faces, dtype=np.int32)


def extract_c7_craniofacial_landmarks(c7_verts: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Extract matching canonical 3D landmarks (mm) from C7/v15 neutral meshes (Maya Y-up, -Z anterior, -X left)."""
    eye_l = c7_verts["eyeball_l"]
    eye_r = c7_verts["eyeball_r"]
    oor = c7_verts["orbicularis_oris"]
    front = c7_verts["frontalis"]
    mand = c7_verts["mandible"]
    skull = c7_verts["skull"]
    ooc_l = c7_verts["orbicularis_oculi_l"]
    ooc_r = c7_verts["orbicularis_oculi_r"]
    tongue = c7_verts["tongue"]

    c_el = eye_l.mean(axis=0)
    c_er = eye_r.mean(axis=0)
    # Maya Y-up: +Y = superior, -Z = anterior, -X = subject Left
    pogonion_idx = int(np.argmin(mand[:, 2] + 0.35 * mand[:, 1]))
    glabella_idx = int(np.argmin(front[:, 2] + 0.5 * np.abs(front[:, 0])))
    skull_apex_idx = int(np.argmax(skull[:, 1]))

    return {
        "eyeball_l_center": c_el,
        "eyeball_r_center": c_er,
        "ooc_l_center": ooc_l.mean(axis=0),
        "ooc_r_center": ooc_r.mean(axis=0),
        "frontalis_center": front.mean(axis=0),
        "glabella": front[glabella_idx],
        "oor_center": oor.mean(axis=0),
        "cheilion_l": oor[int(np.argmin(oor[:, 0]))],
        "cheilion_r": oor[int(np.argmax(oor[:, 0]))],
        "mandible_center": mand.mean(axis=0),
        "pogonion": mand[pogonion_idx],
        "tongue_center": tongue.mean(axis=0),
        "skull_apex": skull[skull_apex_idx],
    }


def register_c7_to_mri_skull_anchored(
    c7_verts: dict[str, np.ndarray],
    mri_mesh_dir: Path,
    participant_id: str = "SUB-001",
) -> dict[str, Any]:
    """Skull-anchored Umeyama similarity + rigid ICP registration of C7/v15 into SUB-001 MRI `mm` space."""
    lm_mri = extract_mri_craniofacial_landmarks(mri_mesh_dir, participant_id=participant_id)
    lm_c7 = extract_c7_craniofacial_landmarks(c7_verts)

    anchor_keys = [
        "eyeball_l_center",
        "eyeball_r_center",
        "ooc_l_center",
        "ooc_r_center",
        "frontalis_center",
        "glabella",
        "oor_center",
        "cheilion_l",
        "cheilion_r",
        "mandible_center",
        "pogonion",
        "tongue_center",
        "skull_apex",
    ]
    src_lm = np.vstack([lm_c7[k] for k in anchor_keys])
    dst_lm = np.vstack([lm_mri[k] for k in anchor_keys])

    # 1. Rigid + Similarity landmark Procrustes (handles inter-subject head size difference explicitly & transparently!)
    rot_r, trans_r, _ = fit_umeyama_transform(src_lm, dst_lm, allow_scale=False)
    rigid_lm_err = np.linalg.norm(apply_transform(src_lm, rot_r, trans_r, 1.0) - dst_lm, axis=1)

    rot_s, trans_s, scale_s = fit_umeyama_transform(src_lm, dst_lm, allow_scale=True)
    sim_lm_err = np.linalg.norm(apply_transform(src_lm, rot_s, trans_s, scale_s) - dst_lm, axis=1)

    # 2. Trimmed ICP refinement on rigid cranial anchor (skull + mandible)
    mri_skull_m = trimesh.load(str(mri_mesh_dir / f"{participant_id}_skull.stl"), force="mesh")
    mri_mand_m = trimesh.load(str(mri_mesh_dir / f"{participant_id}_mandible.stl"), force="mesh")
    assert isinstance(mri_skull_m, trimesh.Trimesh) and isinstance(mri_mand_m, trimesh.Trimesh)
    dst_bone = np.vstack([np.asarray(mri_skull_m.vertices, dtype=np.float64), np.asarray(mri_mand_m.vertices, dtype=np.float64)])
    src_bone = np.vstack([c7_verts["skull"], c7_verts["mandible"]])

    icp = refine_trimmed_icp(src_bone, dst_bone, rot_s, trans_s, scale_s, allow_scale=False, max_iters=35, trim_quantile=0.82)
    final_lm_pred = apply_transform(src_lm, icp["rotation"], icp["translation_mm"], icp["scale"])
    final_lm_err = np.linalg.norm(final_lm_pred - dst_lm, axis=1)

    return {
        "anchor_keys": anchor_keys,
        "landmarks_mri_mm": {k: [round(float(x), 2) for x in lm_mri[k]] for k in anchor_keys},
        "landmarks_c7_aligned_mm": {k: [round(float(x), 2) for x in final_lm_pred[i]] for i, k in enumerate(anchor_keys)},
        "per_landmark_err_mm": {k: round(float(final_lm_err[i]), 2) for i, k in enumerate(anchor_keys)},
        "rigid_landmark_rmse_mm": round(float(np.sqrt(np.mean(rigid_lm_err**2))), 3),
        "similarity_landmark_rmse_mm": round(float(np.sqrt(np.mean(sim_lm_err**2))), 3),
        "icp_refined_landmark_rmse_mm": round(float(np.sqrt(np.mean(final_lm_err**2))), 3),
        "scale_factor_c7_to_sub001": round(float(icp["scale"]), 4),
        "rotation": icp["rotation"],
        "translation_mm": icp["translation_mm"],
        "det_rotation": icp["det_rotation"],
        "skull_icp_trimmed_rmse_mm": icp["trimmed_icp_rmse_mm"],
        "icp_iterations": icp["iterations"],
    }


def map_fridlund_electrodes_to_v15_mm(c7_skin_rest_mm: np.ndarray, scene_unit_mm: float = 0.962) -> dict[str, np.ndarray]:
    """Project all 22 Fridlund bipolar pairs cleanly onto `C7_RenderBench` v15 skin surface (`mm`, Maya Y-up)."""
    positions, _ = load_fridlund_electrodes()
    kd = cKDTree(c7_skin_rest_mm)
    out: dict[str, np.ndarray] = {}
    for ch, pts in positions.items():
        # Both electrodes.json and C7_RenderBench share Maya Y-up, -Z anterior, -X subject-left coordinates!
        cand = np.asarray(pts, dtype=np.float64) * float(scene_unit_mm)
        _, nn = kd.query(cand)
        out[ch] = c7_skin_rest_mm[np.asarray(nn, dtype=np.int64)]
    return out
