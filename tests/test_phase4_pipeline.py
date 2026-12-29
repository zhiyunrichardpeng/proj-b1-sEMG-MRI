"""Unit tests for Phase 4 (`T19`–`T24`) spatial registration and three-pillar error metrics."""

from __future__ import annotations

import numpy as np

from src.error_metrics import (
    compute_deformation_gradients_tet,
    compute_kinematic_trajectory_metrics_mm,
    compute_neohookean_strain_energy_mj,
    compute_surface_distance_metrics_mm,
    compute_surface_energy_proxy_mj,
    compute_voxel_overlap_metrics,
)
from src.spatial_registration import apply_transform, fit_umeyama_transform, refine_trimmed_icp


def test_umeyama_and_icp_recover_known_rigid_similarity_transform() -> None:
    rng = np.random.default_rng(123)
    src = rng.uniform(-60.0, 60.0, size=(200, 3))
    theta = np.deg2rad(18.5)
    rot_gt = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    trans_gt = np.array([12.4, -7.8, 5.2])
    scale_gt = 1.08
    dst = apply_transform(src, rot_gt, trans_gt, scale_gt)

    r_est, t_est, s_est = fit_umeyama_transform(src, dst, allow_scale=True)
    assert abs(np.linalg.det(r_est) - 1.0) < 1e-6
    assert abs(s_est - scale_gt) < 1e-6
    assert np.linalg.norm(t_est - trans_gt) < 0.05
    rot_err_deg = np.rad2deg(np.arccos(np.clip((np.trace(r_est @ rot_gt.T) - 1.0) / 2.0, -1.0, 1.0)))
    assert rot_err_deg < 0.1

    # Perturbed init refined by trimmed ICP back to exact alignment
    icp = refine_trimmed_icp(src, dst, np.eye(3), trans_gt + np.array([1.5, -1.0, 0.5]), scale_gt, allow_scale=False, max_iters=40)
    assert icp["det_rotation"] == 1.0
    assert icp["trimmed_icp_rmse_mm"] < 0.5


def test_structural_and_kinematic_metrics_identity_and_known_shift() -> None:
    rng = np.random.default_rng(42)
    pts = rng.uniform(-40.0, 40.0, size=(300, 3))

    # Identity -> exactly 0.0 surface error
    d_id = compute_surface_distance_metrics_mm(pts, pts)
    assert d_id["hd95_mm"] == 0.0 and d_id["assd_mm"] == 0.0

    # Exact +5 mm shift along Z on a flat plane -> HD95 == ASSD == 5.0 mm
    gx, gy = np.meshgrid(np.linspace(-20, 20, 15), np.linspace(-20, 20, 15))
    plane = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    plane_s = plane + np.array([0.0, 0.0, 5.0])
    d_sh = compute_surface_distance_metrics_mm(plane, plane_s)
    assert abs(d_sh["assd_mm"] - 5.0) < 1e-3 and abs(d_sh["hd95_mm"] - 5.0) < 1e-3

    # Voxel Dice/IoU identity
    m = np.zeros((10, 10, 10), dtype=np.uint8)
    m[2:7, 2:7, 2:7] = 1
    ov = compute_voxel_overlap_metrics(m, m)
    assert ov["dice"] == 1.0 and ov["iou"] == 1.0

    # Kinematics on synthetic trajectory
    t = np.linspace(0.0, 1.0, 15)[:, None, None]
    ref = pts[:40][None] + t * np.array([[[0.0, -4.0, 2.0]]])
    sim_id = compute_kinematic_trajectory_metrics_mm(ref, ref)
    assert sim_id["rmse_3d_mm"] == 0.0 and sim_id["directional_cosine_sim"] == 1.0 and sim_id["temporal_pearson_r"] == 1.0
    sim_err = compute_kinematic_trajectory_metrics_mm(ref + np.array([[[2.0, 0.0, 0.0]]]), ref)
    assert abs(sim_err["rmse_3d_mm"] - 2.0) < 1e-3


def test_neohookean_energy_zero_at_rest_positive_under_strain_and_catches_inversion() -> None:
    rest = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]])
    tets = np.array([[0, 1, 2, 3]])

    # Rest state -> F == I, energy == 0.0, 0 inverted
    f0, _, vol = compute_deformation_gradients_tet(rest, rest, tets)
    e0 = compute_neohookean_strain_energy_mj(f0, vol, youngs_kpa=25.0, poisson_nu=0.45)
    assert e0["total_strain_energy_mj"] == 0.0
    assert e0["n_inverted_elements"] == 0

    # Stretched state -> strictly positive energy
    stretched = rest * np.array([1.2, 0.92, 0.92])
    f1, _, _ = compute_deformation_gradients_tet(rest, stretched, tets)
    e1 = compute_neohookean_strain_energy_mj(f1, vol, youngs_kpa=25.0, poisson_nu=0.45)
    assert e1["total_strain_energy_mj"] > 0.0
    assert e1["n_inverted_elements"] == 0

    # Inverted tet (flipped z) -> caught!
    inverted = rest.copy()
    inverted[3, 2] = -5.0
    f_inv, _, _ = compute_deformation_gradients_tet(rest, inverted, tets)
    e_inv = compute_neohookean_strain_energy_mj(f_inv, vol)
    assert e_inv["n_inverted_elements"] == 1

    # Surface membrane energy proxy: 0 at rest, >0 under stretch
    tri = np.array([[0, 1, 2]])
    se0 = compute_surface_energy_proxy_mj(rest[:3], rest[:3], tri)
    se1 = compute_surface_energy_proxy_mj(rest[:3], rest[:3] * 1.15, tri)
    assert se0["total_strain_energy_mj"] == 0.0 and se1["total_strain_energy_mj"] > 0.0
