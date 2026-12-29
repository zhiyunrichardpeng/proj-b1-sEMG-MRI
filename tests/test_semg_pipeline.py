"""Unit tests for production sEMG signal processing, Hill activation, and geodesic virtual electrodes (`T5`)."""

from __future__ import annotations

import numpy as np

from src.semg_datasets import load_fridlund_electrodes
from src.semg_metrics import (
    compute_emg_envelope,
    detect_emg_onset,
    evaluate_real_semg_alignment,
    evaluate_virtual_electrode_deformation,
    excitation_to_hill_activation,
    geodesic_shift_electrode_pair,
    kendall_w,
)


def test_emg_envelope_and_synthetic_onset_recovery() -> None:
    fs = 2000.0
    t = np.arange(int(4.0 * fs)) / fs
    rng = np.random.default_rng(7)
    raw = rng.normal(0.0, 1.0, size=t.size)
    # Inject a 120 Hz EMG burst starting at t = 2.0 s
    burst = (t >= 2.0) & (t <= 3.0)
    raw[burst] += 15.0 * np.sin(2.0 * np.pi * 120.0 * t[burst]) * rng.uniform(0.5, 1.5, size=int(burst.sum()))

    env = compute_emg_envelope(raw, fs, notch_hz=50.0)
    oi = detect_emg_onset(env, fs, baseline_slice=(200, 3000), k_sd=3.0, min_duration_s=0.05, search_from=3000, min_rise_frac=0.10)
    assert oi is not None
    assert abs(oi / fs - 2.0) < 0.08

    # Hill activation must remain bounded and lag excitation smoothly
    u = np.clip(env / max(float(env.max()), 1e-9), 0.0, 1.0)
    a = excitation_to_hill_activation(u, fs)
    assert a.shape == u.shape
    assert float(a.min()) >= 0.0 and float(a.max()) <= 1.01


def test_kendall_w_and_real_semg_alignment_metrics() -> None:
    # Identical rankings -> W == 1.0
    r = np.array([[1, 2, 3], [1, 2, 3], [1, 2, 3]], dtype=float)
    assert abs(kendall_w(r) - 1.0) < 1e-9

    res = evaluate_real_semg_alignment(
        human_activation={"OOR": 0.40, "OOC_l": 0.30, "Zygomaticus_l": 0.90, "Frontalis": 0.02},
        sim_metric={"OOR": 0.50, "OOC_l": 0.25, "Zygomaticus_l": 0.0, "Frontalis": 0.0},
    )
    assert res["status"] == "evaluated"
    assert res["missing_agonists"] == ["Zygomaticus_l"]
    assert abs(res["agonist_recall"] - 2.0 / 3.0) < 1e-3


def test_geodesic_shift_stays_on_curved_surface_and_classifies_modes() -> None:
    # Build a synthetic curved hemisphere (like lateral face/cheek, radius 80 mm)
    u = np.linspace(-0.7, 0.7, 45)
    v = np.linspace(-0.7, 0.7, 45)
    uu, vv = np.meshgrid(u, v)
    r_sph = 80.0
    x = r_sph * np.sin(uu) * np.cos(vv)
    y = -r_sph * np.cos(uu) * np.cos(vv)
    z = r_sph * np.sin(vv)
    surf = np.column_stack([x.ravel(), y.ravel(), z.ravel()])

    pair = np.array([[45.0, -np.sqrt(r_sph**2 - 45.0**2), 0.0], [55.0, -np.sqrt(r_sph**2 - 55.0**2), 0.0]])
    shifted = geodesic_shift_electrode_pair(pair, surf, shift_dist=5.0, angle_rad=0.0)
    # Shifted points MUST stay strictly on the sphere (radius ~ 80 mm)
    radii = np.linalg.norm(shifted, axis=1)
    assert np.allclose(radii, r_sph, atol=0.5)

    # 10% contraction along X -> concentric_shortening; 10% stretch -> eccentric_stretch
    deformed_contract = surf.copy()
    deformed_contract[:, 0] *= 0.90
    ev_c = evaluate_virtual_electrode_deformation(surf, deformed_contract, pair, radius=10.0, layer_depth=5.0)
    assert ev_c["contraction_mode"] == "concentric_shortening"
    assert ev_c["eps_regional_fiber_pct"] > 5.0

    deformed_stretch = surf.copy()
    deformed_stretch[:, 0] *= 1.12
    ev_s = evaluate_virtual_electrode_deformation(surf, deformed_stretch, pair, radius=10.0, layer_depth=5.0)
    assert ev_s["contraction_mode"] == "eccentric_stretch"
    assert ev_s["eps_regional_fiber_pct"] < -5.0


def test_fridlund_electrodes_config_loads_22_channels() -> None:
    pos, meta = load_fridlund_electrodes()
    assert len(pos) == 22
    assert meta["units_per_cm"] > 0
    for ch in ("Orbicularis Oris_l", "Orbicularis Oris_r", "Orbicularis Oculi_l", "Orbicularis Oculi_r"):
        assert ch in pos and pos[ch].shape == (2, 3)
