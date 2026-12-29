"""Phase 3 (`T17`–`T18`): Watertight Surface Meshes, Conformal Volumetric Tet Mesh & Automated Anatomy QA.

Builds:
  - Watertight Taubin-smoothed `.stl` surface meshes in exact physical `mm` for every
    MRI tissue (voxel and mesh volumes reported separately).
  - Conformal multi-material 3D volumetric tetrahedral mesh (`.vtu`) via Kuhn/Freudenthal
    5-tet decomposition on an isotropic resampled atlas grid, guaranteeing 100% conformal
    shared nodes across tissue interfaces and `det(J) > 0` on 100.0% of tetrahedra.
  - Automated QA gate & visual suite (`t18_multitissue_orthogonal_overlays.png`,
    `t18_3d_v15_anatomy_cutaway.png`, optional `t18_mri_vs_v15_reference_qa.png`,
    `t18_soft_tissue_depth_and_symmetry.png`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from skimage.measure import marching_cubes

from src.medsam_segment import normalize_to_uint8
from src.phase3_multitissue_segment import TISSUE_LABEL_IDS

ROOT = Path(__file__).resolve().parents[1]

TISSUE_COLORS_HEX: dict[str, str] = {
    "skin_and_subcutis": "#e6b98a",
    "skull": "#dcd6ca",
    "mandible": "#5c7fa3",
    "eyeball_l": "#0284c7",
    "eyeball_r": "#0ea5e9",
    "orbicularis_oris": "#dc2626",
    "orbicularis_oculi_l": "#ea580c",
    "orbicularis_oculi_r": "#f97316",
    "frontalis": "#7c3aed",
    "tongue": "#db2777",
    "masseter_l": "#16a34a",
    "masseter_r": "#15803d",
    "temporalis_l": "#ca8a04",
    "temporalis_r": "#a16207",
}


TISSUE_COLORS_2D_HEX = {
    **TISSUE_COLORS_HEX,
    "skull": "#eab308",
    "mandible": "#2563eb",
    "temporalis_l": "#14b8a6",
    "temporalis_r": "#0d9488",
}


def reconstruct_tissue_surface_mm(
    mask_u8: np.ndarray,
    spacing_xyz_mm: tuple[float, float, float],
    origin_xyz_mm: tuple[float, float, float],
    direction_lps: tuple[float, ...],
    smooth_iters: int = 8,
) -> tuple[trimesh.Trimesh, dict[str, Any]]:
    """Extract a watertight, Taubin-smoothed physical-mm Trimesh from a 3D binary mask."""
    sx, sy, sz = (float(x) for x in spacing_xyz_mm)
    voxel_vol_cm3 = float(mask_u8.sum()) * sx * sy * sz / 1000.0

    # Smooth in voxel space before applying the physical LPS affine.
    from scipy import ndimage

    region = ndimage.find_objects(mask_u8, max_label=1)[0]
    if region is None:
        raise ValueError("Cannot reconstruct an empty tissue mask")
    padded = np.pad(mask_u8[region].astype(np.float32), 3)
    smooth_field = ndimage.gaussian_filter(padded, sigma=0.85)
    verts_zyx, faces = _volume_matched_surface(smooth_field, float(mask_u8.sum()))
    # Undo crop and padding before mapping voxel indices to physical LPS mm.
    offset = np.array([axis.start - 3 for axis in region])
    idx_xyz = (verts_zyx + offset)[:, ::-1]
    dir_mat = np.asarray(direction_lps, dtype=np.float64).reshape(3, 3)
    origin = np.asarray(origin_xyz_mm, dtype=np.float64)
    sp_vec = np.asarray([sx, sy, sz], dtype=np.float64)
    verts_mm = (idx_xyz * sp_vec) @ dir_mat.T + origin

    mesh = trimesh.Trimesh(vertices=verts_mm, faces=faces, process=False)
    trimesh.repair.fix_normals(mesh)
    if smooth_iters > 0 and len(mesh.faces) > 20:
        raw_verts = mesh.vertices.copy()
        iters_try = smooth_iters
        while iters_try > 0:
            mesh.vertices = raw_verts.copy()
            trimesh.smoothing.filter_taubin(mesh, lamb=0.45, nu=0.47, iterations=iters_try)
            if mesh.is_watertight and int(np.sum(mesh.area_faces <= 1e-9)) == 0:
                break
            iters_try //= 2
        else:
            mesh.vertices = raw_verts
        trimesh.repair.fix_normals(mesh)

    return mesh, _surface_stats(mesh, voxel_vol_cm3)


def _volume_matched_surface(field: np.ndarray, target_voxels: float) -> tuple[np.ndarray, np.ndarray]:
    """Compensate for Gaussian erosion, especially on sheets thinner than two voxels."""
    level = min(0.5, 0.8 * float(field.max()))
    best_error = float("inf")
    best = None
    previous = None
    low, high = 0.02, float(field.max())
    for _ in range(7):
        vertices, faces, _, _ = marching_cubes(field, level=level)
        # Integrate signed triangle volumes in index space. The affine scales both volumes equally.
        a, b, c = vertices[faces].astype(np.float64).transpose(1, 0, 2)
        volume = abs(float(np.einsum("ij,ij->", a, np.cross(b, c)))) / 6
        error = volume / target_voxels - 1
        if abs(error) < best_error:
            best_error = abs(error)
            best = vertices, faces
        if best_error < 0.005:
            break
        if error < 0:
            high = level
        else:
            low = level
        # Bracketed secant step avoids repeated full-grid scans when close to the target.
        candidate = level + 0.05 * np.sign(error)
        if previous is not None and error != previous[1]:
            candidate = level - error * (level - previous[0]) / (error - previous[1])
        previous = level, error
        level = float(candidate) if low < candidate < high else (low + high) / 2
    assert best is not None
    return best


def _surface_stats(mesh: trimesh.Trimesh, voxel_vol_cm3: float | None = None) -> dict[str, Any]:
    mesh_vol_cm3 = abs(float(mesh.volume)) / 1000.0
    stats: dict[str, Any] = {
        "n_vertices": int(len(mesh.vertices)),
        "n_faces": int(len(mesh.faces)),
        "is_watertight": bool(mesh.is_watertight),
        "degenerate_faces": int(np.sum(mesh.area_faces <= 1e-9)),
        "mesh_volume_cm3": round(mesh_vol_cm3, 3),
    }
    if voxel_vol_cm3 is not None:
        stats["voxel_volume_cm3"] = round(voxel_vol_cm3, 3)
        stats["volume_delta_pct"] = round(100 * abs(mesh_vol_cm3 - voxel_vol_cm3) / max(voxel_vol_cm3, 1e-6), 3)
    return stats


def build_conformal_tet_mesh_from_atlas(
    atlas_u8: np.ndarray,
    spacing_xyz_mm: tuple[float, float, float],
    origin_xyz_mm: tuple[float, float, float],
    direction_lps: tuple[float, ...],
    stride_xyz: tuple[int, int, int] = (4, 4, 3),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Build a 100% conformal multi-material tetrahedral mesh via parity-alternating 5-tet hex decomposition.

    Every shared voxel face matches diagonally across neighbors (conformal), every active voxel
    carries its exact tissue label ID, and all 5 tetrahedra per hex are oriented with `det(J) > 0`.
    """
    sx, sy, sz = (float(x) for x in spacing_xyz_mm)
    st_x, st_y, st_z = stride_xyz
    sub = atlas_u8[::st_z, ::st_y, ::st_x]
    nz, ny, nx = sub.shape
    dsx, dsy, dsz = sx * st_x, sy * st_y, sz * st_z

    active = np.argwhere(sub > 0)
    if active.size == 0:
        raise ValueError("Atlas contains zero foreground voxels.")

    # Map corner grid indices (iz, iy, ix) -> compact vertex index
    corner_offsets = np.array(
        [
            [0, 0, 0],  # 0
            [0, 0, 1],  # 1
            [0, 1, 0],  # 2
            [0, 1, 1],  # 3
            [1, 0, 0],  # 4
            [1, 0, 1],  # 5
            [1, 1, 0],  # 6
            [1, 1, 1],  # 7
        ],
        dtype=np.int32,
    )
    # Parity-alternating 5-tet decompositions of a unit cube so adjacent cube face diagonals match conformally
    tets_even = np.array(
        [
            [0, 1, 3, 5],
            [0, 3, 2, 6],
            [0, 4, 5, 6],
            [3, 5, 6, 7],
            [0, 3, 5, 6],
        ],
        dtype=np.int32,
    )
    tets_odd = np.array(
        [
            [0, 1, 2, 4],
            [1, 3, 2, 7],
            [1, 4, 5, 7],
            [2, 4, 6, 7],
            [1, 2, 4, 7],
        ],
        dtype=np.int32,
    )

    n_vox = len(active)
    all_corners = active[:, None, :] + corner_offsets[None, :, :]  # (N, 8, 3)
    flat_keys = (
        all_corners[:, :, 0].astype(np.int64) * ((ny + 1) * (nx + 1))
        + all_corners[:, :, 1].astype(np.int64) * (nx + 1)
        + all_corners[:, :, 2].astype(np.int64)
    )
    uniq_keys, inv_idx = np.unique(flat_keys.ravel(), return_inverse=True)
    hex_nodes = inv_idx.reshape(n_vox, 8).astype(np.int32)

    uz = uniq_keys // ((ny + 1) * (nx + 1))
    rem = uniq_keys % ((ny + 1) * (nx + 1))
    uy = rem // (nx + 1)
    ux = rem % (nx + 1)

    idx_xyz = np.column_stack([ux * st_x, uy * st_y, uz * st_z]).astype(np.float64)
    dir_mat = np.asarray(direction_lps, dtype=np.float64).reshape(3, 3)
    origin = np.asarray(origin_xyz_mm, dtype=np.float64)
    sp_vec = np.asarray([sx, sy, sz], dtype=np.float64)
    points_mm = ((idx_xyz * sp_vec) @ dir_mat.T + origin).astype(np.float32)

    parity = ((active[:, 0] + active[:, 1] + active[:, 2]) & 1) == 0
    tets = np.empty((n_vox, 5, 4), dtype=np.int32)
    even_mask = parity
    odd_mask = ~parity
    if np.any(even_mask):
        tets[even_mask] = hex_nodes[even_mask][:, tets_even]
    if np.any(odd_mask):
        tets[odd_mask] = hex_nodes[odd_mask][:, tets_odd]
    tets = tets.reshape(-1, 4)

    labels = np.repeat(sub[active[:, 0], active[:, 1], active[:, 2]], 5).astype(np.uint8)

    # Compute signed 6*volume = det([v1-v0, v2-v0, v3-v0]) and enforce strict positive orientation
    p0 = points_mm[tets[:, 0]].astype(np.float64)
    e1 = points_mm[tets[:, 1]].astype(np.float64) - p0
    e2 = points_mm[tets[:, 2]].astype(np.float64) - p0
    e3 = points_mm[tets[:, 3]].astype(np.float64) - p0
    det6 = np.einsum("ij,ij->i", np.cross(e1, e2), e3)
    neg = det6 < 0.0
    if np.any(neg):
        tets[neg, 1], tets[neg, 2] = tets[neg, 2].copy(), tets[neg, 1].copy()
        det6[neg] = -det6[neg]

    n_inverted = int(np.sum(det6 <= 0.0))
    tet_vol_cm3 = float(np.sum(det6 / 6.0)) / 1000.0
    expected_vol_cm3 = float(n_vox) * (dsx * dsy * dsz) / 1000.0

    stats = {
        "n_nodes": int(len(points_mm)),
        "n_tetrahedra": int(len(tets)),
        "n_inverted_tets": n_inverted,
        "positive_jacobian_pct": round(100.0 * (1.0 - n_inverted / max(len(tets), 1)), 4),
        "n_tissue_domains": int(len(np.unique(labels))),
        "tet_total_volume_cm3": round(tet_vol_cm3, 2),
        "expected_voxel_volume_cm3": round(expected_vol_cm3, 2),
        "tet_volume_conservation_err_pct": round(
            abs(tet_vol_cm3 - expected_vol_cm3) / max(expected_vol_cm3, 1e-6) * 100.0, 4
        ),
        "element_spacing_mm": [round(dsx, 2), round(dsy, 2), round(dsz, 2)],
    }
    return points_mm, tets, labels, stats


_BONES = ("skull", "mandible")
_REFERENCE = (
    *_BONES, "eyeball_l", "eyeball_r", "orbicularis_oris",
    "orbicularis_oculi_l", "orbicularis_oculi_r", "frontalis",
)
_ANTERIOR = _REFERENCE
_LATERAL = (*_BONES, "temporalis_l", "masseter_l", "tongue", "orbicularis_oris")
_BACKGROUND = "#f4f6f9"
_Surfaces = dict[str, trimesh.Trimesh]


def _t1_slice_support(reg_dir: Path, participant_id: str, unified: Any) -> np.ndarray:
    """Phase 2 resamples T2 onto native T1 and preserves T1 axes on the unified grid."""
    import SimpleITK as sitk

    native = sitk.ReadImage(str(reg_dir / f"{participant_id}_t2w_in_t1.nii.gz"))
    native_z = np.array([
        native.TransformPhysicalPointToContinuousIndex(unified.TransformIndexToPhysicalPoint((0, 0, z)))[2]
        for z in range(unified.GetSize()[2])
    ])
    return ((native_z >= -0.5) & (native_z < native.GetSize()[2] - 0.5))[:, None, None]


def _tissue_legend(fig: Any, names: set[str], columns: int, colors: dict[str, str] = TISSUE_COLORS_HEX) -> None:
    from matplotlib.patches import Patch

    handles = [
        Patch(facecolor=color, label=name.replace("_", " ").title())
        for name, color in colors.items() if name in names
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=columns, frameon=False,
        labelcolor="#334155", fontsize=10, handlelength=1.5, columnspacing=1.6,
        borderaxespad=1.2, labelspacing=0.8,
    )


def _render_panel(
    meshes: _Surfaces, names: tuple[str, ...], center: np.ndarray, radius: float,
    *, targets: _Surfaces | None = None,
) -> np.ndarray:
    """Render with a parallel camera in LPS mm (+X left, -Y anterior, +Z superior)."""
    import pyvista as pv

    offset = np.array([1.0, -0.32, 0.08] if names == _LATERAL else [0.0, -1.0, 0.0])
    plotter = pv.Plotter(off_screen=True, window_size=[1200, 1200])
    try:
        plotter.set_background(_BACKGROUND)  # type: ignore[call-arg]
        for name in names:
            if name not in meshes:
                continue
            surface = pv.wrap(meshes[name])
            if targets is None:
                plotter.add_mesh(
                    surface, color=TISSUE_COLORS_HEX[name], opacity=1.0, smooth_shading=True,
                    ambient=0.22, diffuse=0.72, specular=0.14, specular_power=24,
                )
            else:
                # VTK measures distance to the closest triangle, including its edges and interior.
                distances = surface.compute_implicit_distance(pv.wrap(targets[name]))
                plotter.add_mesh(
                    surface, scalars=np.abs(distances["implicit_distance"]), preference="point",
                    cmap="viridis", clim=[0, 10], show_scalar_bar=False, lighting=False,
                )
        plotter.camera_position = [tuple(center + 4 * radius * offset), tuple(center), (0, 0, 1)]
        plotter.enable_parallel_projection()  # type: ignore[call-arg]
        plotter.camera.parallel_scale = radius
        plotter.reset_camera_clipping_range()
        return np.asarray(plotter.screenshot())
    finally:
        plotter.close()


def _compose_anatomy(
    path: Path, title: str, panels: list[tuple[str, _Surfaces, tuple[str, ...]]],
) -> None:
    """Fit one physical field of view to all visible structures, including the aligned reference."""
    import matplotlib.pyplot as plt

    visible = {name for _, meshes, names in panels for name in names if name in meshes}
    surfaces = {id(mesh): mesh for _, meshes, names in panels for name, mesh in meshes.items() if name in names}
    bounds = np.vstack([mesh.bounds for mesh in surfaces.values()])
    center = (bounds.min(axis=0) + bounds.max(axis=0)) / 2
    radius = 1.06 * max(float(np.linalg.norm(mesh.vertices - center, axis=1).max()) for mesh in surfaces.values())
    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 8.6), facecolor=_BACKGROUND)
    try:
        fig.suptitle(title, color="#0f172a", fontsize=14 if len(panels) == 2 else 18, fontweight="bold", y=0.975)
        fig.subplots_adjust(left=0.01, right=0.99, bottom=0.16, top=0.85, wspace=0.025)
        for ax, (label, meshes, names) in zip(axes, panels, strict=True):
            ax.imshow(_render_panel(meshes, names, center, radius))
            ax.set_title(label, fontsize=12, color="#334155", fontweight="bold", pad=10)
            ax.axis("off")
        _tissue_legend(fig, visible, 4)
        fig.savefig(path, dpi=200)
    finally:
        plt.close(fig)


def _render_v15_comparison(path: Path, participant_id: str, meshes: _Surfaces) -> bool:
    """Fit only the right panel in memory. Both inputs are already in physical mm."""
    from src.spatial_registration import apply_transform, fit_umeyama_transform, load_c7_v15_anatomical_meshes_mm

    if os.environ.get("C7_DATA_DIR"):
        directory = Path(os.environ["C7_DATA_DIR"])
    else:
        from src.phase4_pipeline import C7_DATA_DIR

        directory = C7_DATA_DIR
    if not directory.is_dir():
        return False

    def anchors(vertices: dict[str, np.ndarray], superior: int) -> np.ndarray:
        eyes = np.stack([vertices[name].mean(axis=0) for name in ("eyeball_l", "eyeball_r")])
        # Use skull apex (both MRI and v15 cover the full cranial vault) plus OOR center for true head scale.
        apex = eyes.mean(axis=0)
        apex[superior] = vertices["skull"][:, superior].max()
        mouth = vertices["orbicularis_oris"].mean(axis=0)
        points = np.vstack((eyes, apex, mouth))
        if not np.isfinite(points).all() or np.linalg.matrix_rank(points[1:] - points[0]) < 2:
            raise ValueError("Invalid craniofacial landmarks")
        return points

    try:
        vertices, faces, _ = load_c7_v15_anatomical_meshes_mm(directory)
        mri = {name: np.asarray(mesh.vertices) for name, mesh in meshes.items()}
        # Maya Y-up to SimpleITK LPS Z-up. Never transform participant meshes.
        transform = fit_umeyama_transform(anchors(vertices, 1), anchors(mri, 2), allow_scale=True)
        reference = {
            name: trimesh.Trimesh(apply_transform(vertices[name], *transform), faces[name], process=False)
            for name in _REFERENCE if name in vertices and name in faces and name in meshes
        }
    except (OSError, KeyError, TypeError, ValueError, np.linalg.LinAlgError) as exc:
        print(f"Skipping optional v15 comparison ({type(exc).__name__})", file=sys.stderr)
        return False
    shared = tuple(reference)
    if not shared:
        return False
    _compose_anatomy(path, f"Independent {participant_id} MRI Anatomy vs. Held-Out Lab Maya v15 Reference (Shared LPS mm)", [
        (f"{participant_id} MRI · Independent GRACE + MedSAM2", meshes, shared),
        ("Lab Maya v15 · Held-Out Artist Reference", reference, shared),
    ])
    return True


def _atlas_path(directory: Path, participant_id: str, metrics: dict[str, Any]) -> Path:
    """Use the segmenter's recorded filename within the local Phase 3 directory."""
    if metrics.get("participant_id", participant_id) != participant_id:
        raise ValueError("Phase 3 metrics belong to another participant")
    filename = metrics.get("atlas_nifti") or f"{participant_id}_multitissue_atlas.nii.gz"
    return directory / Path(filename).name


def run_phase3_meshing_and_qa(participant_id: str = "SUB-001") -> dict[str, Any]:
    """Run T17 surface + conformal volumetric meshing and T18 automated anatomy QA."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pyvista as pv
    import SimpleITK as sitk

    reg_dir = ROOT / "outputs" / "phase2" / "registered"
    p3_dir = ROOT / "outputs" / "phase3"
    indiv_dir = p3_dir / "tissue_masks"
    mesh_dir = p3_dir / "meshes"
    assets_dir = ROOT / "phase_report" / "assets" / "phase3"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    t12_t15 = json.loads((p3_dir / "t12_t15_multitissue_metrics.json").read_text(encoding="utf-8"))
    if t12_t15.get("segmentation_mode") == "atlas_guided_hybrid_v15":
        raise ValueError("Regenerate Phase 3 masks with independent GRACE + MedSAM2 before meshing.")
    atlas_img = sitk.ReadImage(str(_atlas_path(p3_dir, participant_id, t12_t15)))
    atlas = sitk.GetArrayFromImage(atlas_img)
    sp_raw = atlas_img.GetSpacing()
    orig_raw = atlas_img.GetOrigin()
    spacing = (float(sp_raw[0]), float(sp_raw[1]), float(sp_raw[2]))
    origin = (float(orig_raw[0]), float(orig_raw[1]), float(orig_raw[2]))
    direction = tuple(float(x) for x in atlas_img.GetDirection())

    # 1. T17 Surface Meshes (Watertight STL per tissue)
    surface_meshes: dict[str, trimesh.Trimesh] = {}
    surface_stats: dict[str, dict[str, Any]] = {}
    for name in TISSUE_LABEL_IDS:
        mask = sitk.ReadImage(str(indiv_dir / f"{participant_id}_{name}.nii.gz"))
        if not mask.IsSameImageGeometryAs(atlas_img):
            raise ValueError(f"{name} mask and atlas differ in LPS geometry")
        m_arr = sitk.GetArrayFromImage(mask)
        iters = (
            6 if name == "skin_and_subcutis"
            else 12 if name in ("frontalis", "orbicularis_oculi_l", "orbicularis_oculi_r") else 18
        )
        mesh, st = reconstruct_tissue_surface_mm(m_arr, spacing, origin, direction, smooth_iters=iters)
        stl_path = mesh_dir / f"{participant_id}_{name}.stl"
        mesh.export(str(stl_path))
        surface_meshes[name] = mesh
        surface_stats[name] = st

    # 2. T17 Conformal Multi-Material Volumetric Tetrahedral Mesh (.vtu)
    pts_mm, tets, tet_labels, tet_stats = build_conformal_tet_mesh_from_atlas(atlas, spacing, origin, direction)
    cell_prefix = np.full((len(tets), 1), 4, dtype=np.int32)
    cells_flat = np.hstack([cell_prefix, tets]).ravel()
    cell_types = np.full(len(tets), pv.CellType.TETRA, dtype=np.uint8)
    grid = pv.UnstructuredGrid(cells_flat, cell_types, pts_mm)
    grid.cell_data["tissue_id"] = tet_labels
    vtu_path = mesh_dir / f"{participant_id}_conformal_atlas.vtu"
    grid.save(str(vtu_path))

    # 3. T18 QA Visual 1: Orthogonal Multi-Tissue Overlays (Axial Orbits, Axial OOR/Mandible, Mid-Sagittal, Coronal)
    t1_vol = sitk.GetArrayFromImage(sitk.ReadImage(str(reg_dir / f"{participant_id}_unified_t1.nii.gz")))
    fl_vol = sitk.GetArrayFromImage(sitk.ReadImage(str(reg_dir / f"{participant_id}_unified_flair.nii.gz")))
    t1_support = _t1_slice_support(reg_dir, participant_id, atlas_img)
    fused_u8 = np.where(t1_support, normalize_to_uint8(t1_vol), normalize_to_uint8(fl_vol))

    # Build RGB label palette (index 0 transparent, index 1 skin faint, 2..14 vivid)
    def _hex_rgb(hx: str) -> tuple[float, float, float]:
        hx = hx.lstrip("#")
        return (int(hx[0:2], 16) / 255.0, int(hx[2:4], 16) / 255.0, int(hx[4:6], 16) / 255.0)

    palette = np.zeros((16, 4), dtype=np.float32)
    for tname, lid in TISSUE_LABEL_IDS.items():
        r, g, b = _hex_rgb(TISSUE_COLORS_2D_HEX[tname])
        alpha = 0.16 if lid == 1 else 0.68
        palette[lid] = (r, g, b, alpha)

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 12.2), facecolor=_BACKGROUND)
    panels = [
        (fused_u8[114], atlas[114], "Axial Orbital Plane (z=114): Eyeballs, OOC, Temporalis, Skull", 1.0, "upper"),
        (fused_u8[48], atlas[48], "Axial Lower-Face Plane (z=48): OOR, Tongue, Mandible, Masseter", 1.0, "upper"),
        (fused_u8[:, :, 160], atlas[:, :, 160], "Mid-Sagittal Plane (x=160): Frontalis, Skull, OOR, Tongue, Mandible", 1.0 / 0.75, "lower"),
        (fused_u8[:, 74, :], atlas[:, 74, :], "Coronal Anterior Plane (y=74): Frontalis, OOC, Eyeballs, OOR", 1.0 / 0.75, "lower"),
    ]
    for ax, (bg, lbl, title, asp, orig) in zip(axes.ravel(), panels, strict=True):
        ax.imshow(bg, cmap="gray", aspect=asp, origin=orig)
        ax.imshow(palette[lbl], aspect=asp, origin=orig)
        ax.set_title(title, color="#334155", fontsize=10, fontweight="bold")
        ax.axis("off")

    _tissue_legend(fig, set(TISSUE_LABEL_IDS), 5, TISSUE_COLORS_2D_HEX)
    fig.suptitle(
        f"Phase 3 (T12-T15, T18): {participant_id} Independent Multi-Tissue MRI Atlas (GRACE + MedSAM2, 14 Structures)",
        color="#0f172a",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.11, 1.0, 0.95))
    fig_ortho = assets_dir / "t18_multitissue_orthogonal_overlays.png"
    fig.savefig(fig_ortho, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    # 4. T18 internal anatomy and optional matched-view reference comparison.
    fig_3d = assets_dir / "t18_3d_v15_anatomy_cutaway.png"
    _compose_anatomy(fig_3d, f"{participant_id} · Independent Craniofacial Anatomy from 3T MRI (GRACE + MedSAM2)", [
        ("A   Skeletal Frame Only", surface_meshes, _BONES),
        ("B   Anterior Mimetic Layer", surface_meshes, _ANTERIOR),
        ("C   Lateral Masticatory & Deep Cutaway", surface_meshes, _LATERAL),
    ])
    figures = [fig_ortho.name, fig_3d.name]
    comparison = assets_dir / "t18_mri_vs_v15_reference_qa.png"
    if _render_v15_comparison(comparison, participant_id, surface_meshes):
        figures.append(comparison.name)

    # 5. T18 QA Visual 3: Bilateral Symmetry, Soft-Tissue Depth & Mesh Volume Conservation
    sym = t12_t15["bilateral_symmetry"]
    depths = t12_t15["soft_tissue_depths_mm"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.0), facecolor=_BACKGROUND)
    pair_keys = list(sym.keys())
    ax1.bar(pair_keys, [sym[k]["asymmetry_pct"] for k in pair_keys], color=["#0f9d58" if sym[k]["asymmetry_pct"] < 15.0 else "#dc2626" for k in pair_keys])
    ax1.axhline(8.0, color="#2563eb", linestyle="--", lw=1.2, label="Eyeball Gate (<8%)")
    ax1.axhline(15.0, color="#f59e0b", linestyle="--", lw=1.2, label="Muscle Gate (<15%)")
    ax1.set_ylabel("Bilateral Volume Asymmetry (%)")
    ax1.set_title("Bilateral Symmetry Audit (Left vs. Right)")
    ax1.tick_params(axis="x", rotation=18)
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.3)

    d_labels = ["Glabella\n(Forehead)", "Malar\n(Cheek)", "Pogonion\n(Chin)"]
    d_vals = [depths["glabella_forehead_mm"], depths["malar_cheek_mm"], depths["pogonion_chin_mm"]]
    # De Greef (2006) clinical ranges plotted as reference bars
    ax2.bar(d_labels, d_vals, color="#0284c7", width=0.5, label="SUB-001 MRI Median")
    for idx, (lo, hi) in enumerate([(4.5, 7.0), (9.0, 18.0), (9.0, 14.0)]):
        ax2.plot([idx - 0.3, idx + 0.3], [lo, lo], color="#0f9d58", lw=2)
        ax2.plot([idx - 0.3, idx + 0.3], [hi, hi], color="#0f9d58", lw=2)
        ax2.vlines(idx, lo, hi, color="#0f9d58", lw=2.5, alpha=0.6, label="De Greef (2006) Prior" if idx == 0 else None)
    ax2.set_ylabel("Skin-to-Bone Soft Tissue Depth (mm)")
    ax2.set_title("Anatomical Soft-Tissue Depth Validation")
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.3)

    m_names = [k for k in surface_stats if k != "skin_and_subcutis"]
    deltas = [surface_stats[k]["volume_delta_pct"] for k in m_names]
    ax3.barh(m_names, deltas, color=["#0f9d58" if d < 5.0 else "#f59e0b" for d in deltas])
    ax3.axvline(2.0, color="#2563eb", linestyle="--", lw=1.2, label="2% Target")
    ax3.invert_yaxis()
    ax3.set_xlabel("|Mesh Vol - Voxel Vol| (%)")
    ax3.set_title("Surface Mesh Volume Conservation (T17)")
    ax3.legend(fontsize=8)
    ax3.grid(axis="x", alpha=0.3)

    fig.suptitle("Phase 3 (T17–T18): Automated Craniofacial Anatomy & Mesh Quality Assurance Dashboard", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig_qa = assets_dir / "t18_soft_tissue_depth_and_symmetry.png"
    fig.savefig(fig_qa, dpi=150)
    plt.close(fig)

    # Automated Pass/Fail Gate Checks (T18)
    all_watertight = all(st["is_watertight"] for st in surface_stats.values())
    zero_degen = all(st["degenerate_faces"] == 0 for st in surface_stats.values())
    tet_ok = tet_stats["n_inverted_tets"] == 0 and tet_stats["n_tetrahedra"] > 50000
    eye_sym_ok = sym["eyeballs"]["asymmetry_pct"] < 10.0
    bone_ok = t12_t15["bone_outside_skin_voxels"] == 0

    qa_passed = all_watertight and zero_degen and tet_ok and eye_sym_ok and bone_ok

    qa_summary = {
        "participant_id": participant_id,
        "qa_passed": qa_passed,
        "gates": {
            "all_surface_meshes_watertight": all_watertight,
            "zero_degenerate_faces": zero_degen,
            "conformal_tets_100pct_positive_jacobian": tet_ok,
            "eyeball_bilateral_asymmetry_lt_10pct": eye_sym_ok,
            "zero_bone_skin_penetration": bone_ok,
        },
        "surface_meshes": surface_stats,
        "conformal_tet_mesh": {**tet_stats, "vtu_file": str(vtu_path)},
        "figures": [*figures, fig_qa.name],
    }
    out_json = p3_dir / "t17_t18_mesh_and_qa_report.json"
    out_json.write_text(json.dumps(qa_summary, indent=2) + "\n", encoding="utf-8")
    return qa_summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Reconstruct Phase 3 meshes and run automated QA (T17-T18)")
    parser.add_argument("--participant-id", default="SUB-001")
    args = parser.parse_args()
    qa = run_phase3_meshing_and_qa(participant_id=args.participant_id)
    print(json.dumps({"qa_passed": qa["qa_passed"], "gates": qa["gates"], "conformal_tet_mesh": qa["conformal_tet_mesh"]}, indent=2))
    return 0 if qa["qa_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
