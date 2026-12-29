"""Phase 4 (`T21`–`T23`): Automated Three-Pillar Biomechanical Validation Error Metrics (`mm – s – N – kPa/MPa`).

Implements:
  - Pillar I (T21): Structural Integrity & Volumetric Fidelity (Dice, IoU, HD95, ASSD, signed error,
                    skin-to-bone soft-tissue depth, volumetric Jacobian distortion `|det(F) - 1|`).
  - Pillar II (T22): Landmark Kinematics & Soft-Tissue Motion (3D RMSE, ML/AP/SI decomposition,
                     Procrustes shape residual, 3D EPE, directional cosine similarity, Pearson r, DTW).
  - Pillar III (T23): Energy Dynamics & Physiological Plausibility (compressible Neo-Hookean strain
                      energy density & total mechanical energy `mJ`, element inversion count, bone clearance).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial import KDTree as cKDTree

from src.spatial_registration import apply_transform, fit_umeyama_transform


def compute_voxel_overlap_metrics(mask_a: np.ndarray, mask_b: np.ndarray) -> dict[str, float]:
    """Compute exact 3D Dice and IoU on binary masks."""
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    inter = int(np.sum(a & b))
    union = int(np.sum(a | b))
    denom = int(a.sum()) + int(b.sum())
    dice = float(2.0 * inter / denom) if denom > 0 else 1.0
    iou = float(inter / union) if union > 0 else 1.0
    return {"dice": round(dice, 4), "iou": round(iou, 4)}


def compute_surface_distance_metrics_mm(
    verts_a: np.ndarray,
    verts_b: np.ndarray,
    normals_a: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute symmetric HD95, ASSD, RMSD, and optional signed surface error (`mm`)."""
    a = np.asarray(verts_a, dtype=np.float64)
    b = np.asarray(verts_b, dtype=np.float64)
    if a.size == 0 or b.size == 0:
        raise ValueError("Surface vertex arrays must be non-empty.")

    kd_b = cKDTree(b)
    kd_a = cKDTree(a)
    d_ab, nn_b = kd_b.query(a)
    d_ba, _ = kd_a.query(b)
    all_d = np.concatenate([d_ab, d_ba])

    if normals_a is not None and len(normals_a) == len(a):
        n_a = np.asarray(normals_a, dtype=np.float64)
        diff = b[nn_b] - a
        signs = np.where(np.einsum("ij,ij->i", diff, n_a) >= 0.0, 1.0, -1.0)
        signed_a: np.ndarray = signs * d_ab
    else:
        # Fallback radial outward sign relative to centroid of A
        c = a.mean(axis=0, keepdims=True)
        out_dir = a - c
        diff = a - b[nn_b]
        signs = np.where(np.einsum("ij,ij->i", diff, out_dir) >= 0.0, 1.0, -1.0)
        signed_a = signs * d_ab

    return {
        "hd95_mm": round(float(np.percentile(all_d, 95)), 3),
        "assd_mm": round(float(all_d.mean()), 3),
        "rmsd_mm": round(float(np.sqrt(np.mean(all_d**2))), 3),
        "max_mm": round(float(all_d.max()), 3),
        "mean_signed_mm": round(float(np.mean(signed_a)), 3),
        "signed_errors_a_mm": signed_a,
    }


def compute_soft_tissue_depth_mm(skin_verts: np.ndarray, bone_verts: np.ndarray) -> dict[str, float]:
    """Compute skin-to-bone soft-tissue thickness summary (`mm`)."""
    kd_bone = cKDTree(np.asarray(bone_verts, dtype=np.float64))
    d, _ = kd_bone.query(np.asarray(skin_verts, dtype=np.float64))
    return {
        "median_mm": round(float(np.median(d)), 2),
        "p10_mm": round(float(np.percentile(d, 10)), 2),
        "p90_mm": round(float(np.percentile(d, 90)), 2),
        "min_mm": round(float(d.min()), 2),
    }


def compute_deformation_gradients_tet(
    rest_nodes_mm: np.ndarray,
    deformed_nodes_mm: np.ndarray,
    tets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact 3×3 deformation gradients `F = D_s @ inv(D_m)`, `det(F)`, and rest volumes (`mm^3`)."""
    x0 = np.asarray(rest_nodes_mm, dtype=np.float64)
    x1 = np.asarray(deformed_nodes_mm, dtype=np.float64)
    el = np.asarray(tets, dtype=np.int64)

    dm = np.stack(
        [
            x0[el[:, 1]] - x0[el[:, 0]],
            x0[el[:, 2]] - x0[el[:, 0]],
            x0[el[:, 3]] - x0[el[:, 0]],
        ],
        axis=2,
    )  # (M, 3, 3)
    ds = np.stack(
        [
            x1[el[:, 1]] - x1[el[:, 0]],
            x1[el[:, 2]] - x1[el[:, 0]],
            x1[el[:, 3]] - x1[el[:, 0]],
        ],
        axis=2,
    )
    det_dm = np.linalg.det(dm)
    vol_mm3 = np.abs(det_dm) / 6.0
    valid = np.abs(det_dm) > 1e-12
    f_mats = np.broadcast_to(np.eye(3, dtype=np.float64), dm.shape).copy()
    if np.any(valid):
        f_mats[valid] = ds[valid] @ np.linalg.inv(dm[valid])
    j_vals = np.linalg.det(f_mats)
    return f_mats, j_vals, vol_mm3


def compute_neohookean_strain_energy_mj(
    f_mats: np.ndarray,
    volumes_mm3: np.ndarray,
    youngs_kpa: float = 25.0,
    poisson_nu: float = 0.45,
) -> dict[str, Any]:
    """Compute compressible Neo-Hookean strain energy (`mJ`) and volumetric Jacobian stats.

    Units check (`ADR-0001`):
      E in kPa = 1e-3 N/mm^2; volume in mm^3 -> E * V in 1e-3 N*mm = 1e-6 J = 1e-3 mJ.
      So `psi_kpa * vol_mm3 * 1e-3` gives energy strictly in millijoules (`mJ`).
    """
    e_kpa = float(youngs_kpa)
    nu = float(np.clip(poisson_nu, 0.01, 0.495))
    mu_kpa = e_kpa / (2.0 * (1.0 + nu))
    lam_kpa = (e_kpa * nu) / ((1.0 + nu) * (1.0 - 2.0 * nu))

    j = np.linalg.det(f_mats)
    n_inverted = int(np.sum(j <= 0.0))
    j_safe = np.maximum(j, 1e-6)
    i1 = np.einsum("nij,nij->n", f_mats, f_mats)  # tr(F^T F)
    ln_j = np.log(j_safe)
    psi_kpa = 0.5 * mu_kpa * (i1 - 3.0) - mu_kpa * ln_j + 0.5 * lam_kpa * (ln_j**2)
    # Clamp numerical epsilon around 0 at identity F=I
    psi_kpa = np.where(np.abs(psi_kpa) < 1e-12, 0.0, psi_kpa)
    psi_kpa = np.maximum(psi_kpa, 0.0)

    total_energy_mj = float(np.sum(psi_kpa * volumes_mm3) * 1e-3)
    return {
        "total_strain_energy_mj": round(total_energy_mj, 4),
        "mean_energy_density_kpa": round(float(np.average(psi_kpa, weights=np.maximum(volumes_mm3, 1e-12))), 4)
        if volumes_mm3.size > 0
        else 0.0,
        "p95_energy_density_kpa": round(float(np.percentile(psi_kpa, 95)), 4) if psi_kpa.size > 0 else 0.0,
        "n_inverted_elements": n_inverted,
        "mean_abs_j_minus_1": round(float(np.mean(np.abs(j - 1.0))), 5),
        "p95_abs_j_minus_1": round(float(np.percentile(np.abs(j - 1.0), 95)), 5),
        "min_j": round(float(j.min()), 4) if j.size > 0 else 1.0,
    }


def compute_dtw_distance(seq_a: np.ndarray, seq_b: np.ndarray) -> float:
    """Compute exact Dynamic Time Warping distance between two 1D/ND trajectories `(T, D)`."""
    a = np.asarray(seq_a, dtype=np.float64)
    b = np.asarray(seq_b, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    if b.ndim == 1:
        b = b[:, None]
    na, nb = len(a), len(b)
    dp = np.full((na + 1, nb + 1), np.inf, dtype=np.float64)
    dp[0, 0] = 0.0
    for i in range(1, na + 1):
        for j in range(1, nb + 1):
            cost = float(np.linalg.norm(a[i - 1] - b[j - 1]))
            dp[i, j] = cost + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return float(dp[na, nb] / max(na + nb, 1))


def compute_kinematic_trajectory_metrics_mm(
    sim_traj_mm: np.ndarray,
    ref_traj_mm: np.ndarray,
) -> dict[str, float]:
    """Compute 3D landmark kinematic error metrics (`mm`) between simulated & reference trajectories `(T, K, 3)`."""
    sim = np.asarray(sim_traj_mm, dtype=np.float64)
    ref = np.asarray(ref_traj_mm, dtype=np.float64)
    if sim.shape != ref.shape or sim.ndim != 3 or sim.shape[2] != 3:
        raise ValueError(f"Expected matching (T, K, 3) trajectories, got {sim.shape} vs {ref.shape}")

    diff = sim - ref
    rmse_3d = float(np.sqrt(np.mean(np.sum(diff**2, axis=2))))
    rmse_x = float(np.sqrt(np.mean(diff[:, :, 0] ** 2)))
    rmse_y = float(np.sqrt(np.mean(diff[:, :, 1] ** 2)))
    rmse_z = float(np.sqrt(np.mean(diff[:, :, 2] ** 2)))

    # Displacement endpoint error (EPE) & directional cosine similarity relative to frame 0
    u_sim = sim[-1] - sim[0]
    u_ref = ref[-1] - ref[0]
    epe_mm = float(np.mean(np.linalg.norm(u_sim - u_ref, axis=1)))
    n_sim = np.linalg.norm(u_sim, axis=1)
    n_ref = np.linalg.norm(u_ref, axis=1)
    active = (n_sim > 1e-6) & (n_ref > 1e-6)
    if np.any(active):
        cos_sim = float(np.mean(np.einsum("ij,ij->i", u_sim[active], u_ref[active]) / (n_sim[active] * n_ref[active])))
    else:
        cos_sim = 1.0

    # Procrustes shape residual at apex frame
    rot, trans, scale = fit_umeyama_transform(sim[-1], ref[-1], allow_scale=True)
    proc_aligned = apply_transform(sim[-1], rot, trans, scale)
    procrustes_rmse = float(np.sqrt(np.mean(np.sum((proc_aligned - ref[-1]) ** 2, axis=1))))

    # Mean temporal excursion magnitude curves for Pearson r & DTW
    c_sim = np.mean(np.linalg.norm(sim - sim[0:1], axis=2), axis=1)
    c_ref = np.mean(np.linalg.norm(ref - ref[0:1], axis=2), axis=1)
    if np.std(c_sim) > 1e-9 and np.std(c_ref) > 1e-9:
        pearson_r = float(np.corrcoef(c_sim, c_ref)[0, 1])
    else:
        pearson_r = 1.0 if np.allclose(c_sim, c_ref) else 0.0
    dtw_mm = compute_dtw_distance(c_sim, c_ref)

    return {
        "rmse_3d_mm": round(rmse_3d, 3),
        "rmse_ml_x_mm": round(rmse_x, 3),
        "rmse_ap_y_mm": round(rmse_y, 3),
        "rmse_si_z_mm": round(rmse_z, 3),
        "procrustes_apex_rmse_mm": round(procrustes_rmse, 3),
        "epe_mm": round(epe_mm, 3),
        "directional_cosine_sim": round(cos_sim, 4),
        "temporal_pearson_r": round(pearson_r, 4),
        "temporal_dtw_mm": round(dtw_mm, 3),
    }


def compute_surface_energy_proxy_mj(
    rest_verts_mm: np.ndarray,
    deformed_verts_mm: np.ndarray,
    tris: np.ndarray,
    thickness_mm: float = 6.0,
    youngs_kpa: float = 25.0,
    poisson_nu: float = 0.45,
) -> dict[str, float]:
    """Compute membrane/shell Green-Lagrange Neo-Hookean strain-energy proxy (`mJ`) for a deforming triangle mesh."""
    x0 = np.asarray(rest_verts_mm, dtype=np.float64)
    x1 = np.asarray(deformed_verts_mm, dtype=np.float64)
    f = np.asarray(tris, dtype=np.int64)

    e1_0 = x0[f[:, 1]] - x0[f[:, 0]]
    e2_0 = x0[f[:, 2]] - x0[f[:, 0]]
    e1_1 = x1[f[:, 1]] - x1[f[:, 0]]
    e2_1 = x1[f[:, 2]] - x1[f[:, 0]]

    cross0 = np.cross(e1_0, e2_0)
    area0 = 0.5 * np.linalg.norm(cross0, axis=1)
    cross1 = np.cross(e1_1, e2_1)
    area1 = 0.5 * np.linalg.norm(cross1, axis=1)

    valid = area0 > 1e-8
    if not np.any(valid):
        return {"total_strain_energy_mj": 0.0, "mean_area_ratio": 1.0, "max_edge_stretch_pct": 0.0}

    l1_0 = np.maximum(np.linalg.norm(e1_0[valid], axis=1), 1e-8)
    l2_0 = np.maximum(np.linalg.norm(e2_0[valid], axis=1), 1e-8)
    l3_0 = np.maximum(np.linalg.norm(x0[f[valid, 2]] - x0[f[valid, 1]], axis=1), 1e-8)

    l1_1 = np.linalg.norm(e1_1[valid], axis=1)
    l2_1 = np.linalg.norm(e2_1[valid], axis=1)
    l3_1 = np.linalg.norm(x1[f[valid, 2]] - x1[f[valid, 1]], axis=1)

    # In-plane principal stretch proxy + incompressible thickness stretch lambda_3 = 1 / area_ratio
    area_ratio = np.clip(area1[valid] / area0[valid], 0.1, 10.0)
    s_edge = np.stack([l1_1 / l1_0, l2_1 / l2_0, l3_1 / l3_0], axis=1)
    lam_inplane_sq = np.mean(s_edge**2, axis=1)
    lam_thick_sq = 1.0 / (area_ratio**2)
    i1 = 2.0 * lam_inplane_sq + lam_thick_sq
    mu_kpa = youngs_kpa / (2.0 * (1.0 + poisson_nu))
    psi_kpa = np.maximum(0.5 * mu_kpa * (i1 - 3.0), 0.0)
    vol_mm3 = area0[valid] * thickness_mm
    total_mj = float(np.sum(psi_kpa * vol_mm3) * 1e-3)

    return {
        "total_strain_energy_mj": round(total_mj, 4),
        "mean_area_ratio": round(float(np.mean(area_ratio)), 4),
        "max_edge_stretch_pct": round(float((np.percentile(np.abs(s_edge - 1.0), 99)) * 100.0), 2),
    }
