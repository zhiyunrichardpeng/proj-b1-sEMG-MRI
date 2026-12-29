"""Production sEMG Signal Processing & Geodesic Virtual-Electrode Alignment Metrics (`T5`, `T19`, `T23`).

Upgrades Oleh & Nikolay's `b1-emg-analysis` with:
  - Standardized 20–450 Hz Butterworth bandpass + mains notch + 6 Hz linear envelope
  - 1st-order Hill excitation–contraction activation dynamics (`tau_act=15 ms`, `tau_deact=50 ms`)
  - Hodges & Bui (1996) sustained-onset detector + Kendall's W / tau & leave-one-out human noise ceiling
  - **Surface-Geodesic 3D Electrode Perturbation** (fixing Nikolay's flat `dz=0` shift bug!)
  - **Regional Muscle-Belly Fiber Strain & Concentric / Isometric / Eccentric Classification**
    (solving single-spot chord instability and separating eccentric stretch from true sign conflicts).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import signal, stats
from scipy.spatial import KDTree as cKDTree


def compute_emg_envelope(
    raw_1d: np.ndarray,
    fs_hz: float,
    band_hz: tuple[float, float] = (20.0, 450.0),
    notch_hz: float | None = 50.0,
    lowpass_hz: float = 6.0,
) -> np.ndarray:
    """Compute zero-phase Butterworth linear envelope of a raw 1D sEMG trace."""
    x = np.asarray(raw_1d, dtype=np.float64)
    x = x - float(np.mean(x))
    nyq = 0.5 * fs_hz
    hi = min(band_hz[1], 0.95 * nyq)
    lo = max(1.0, min(band_hz[0], hi * 0.5))
    ba_bp: Any = signal.butter(4, [lo / nyq, hi / nyq], btype="bandpass")
    x = signal.filtfilt(ba_bp[0], ba_bp[1], x)
    if notch_hz is not None and notch_hz > 0.0:
        f0 = float(notch_hz)
        while f0 < hi:
            bn, an = signal.iirnotch(f0, Q=30.0, fs=fs_hz)
            x = signal.filtfilt(bn, an, x)
            f0 += float(notch_hz)
    x = np.abs(x)
    lp = min(lowpass_hz, 0.45 * nyq)
    ba_lp: Any = signal.butter(4, lp / nyq, btype="lowpass")
    return np.clip(signal.filtfilt(ba_lp[0], ba_lp[1], x), 0.0, None)


def excitation_to_hill_activation(
    u: np.ndarray,
    fs_hz: float,
    tau_act_s: float = 0.015,
    tau_deact_s: float = 0.050,
) -> np.ndarray:
    """Convert normalized neural excitation `u(t) in [0, 1]` to Hill muscle activation `a(t)` (Zajac 1989)."""
    u_arr = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.5)
    dt = 1.0 / max(fs_hz, 1.0)
    a = np.zeros_like(u_arr)
    if u_arr.size == 0:
        return a
    a[0] = u_arr[0]
    for i in range(1, len(u_arr)):
        ui = u_arr[i]
        prev = a[i - 1]
        tau = tau_act_s if ui >= prev else tau_deact_s
        da = (ui - prev) / max(tau, dt)
        a[i] = float(np.clip(prev + da * dt, 0.0, 1.5))
    return a


def detect_emg_onset(
    env: np.ndarray,
    fs_hz: float,
    baseline_slice: tuple[int, int],
    k_sd: float = 3.0,
    min_duration_s: float = 0.05,
    search_from: int | None = None,
    min_rise_frac: float = 0.10,
) -> int | None:
    """Hodges & Bui (1996) sustained onset index with minimum-rise drift guard."""
    arr = np.asarray(env, dtype=np.float64)
    base = arr[baseline_slice[0] : baseline_slice[1]]
    if base.size == 0:
        return None
    start = baseline_slice[1] if search_from is None else int(search_from)
    if start >= arr.size:
        return None
    mu = float(base.mean())
    sd = float(base.std())
    peak = float(arr[start:].max())
    thr = max(mu + k_sd * sd, mu + min_rise_frac * (peak - mu))
    above = (arr[start:] > thr).astype(np.int32)
    n_run = max(1, int(round(min_duration_s * fs_hz)))
    if above.size < n_run:
        return None
    consec = np.convolve(above, np.ones(n_run, dtype=np.int32), mode="valid")
    hits = np.flatnonzero(consec == n_run)
    return None if hits.size == 0 else start + int(hits[0])


def activation_ratio(env: np.ndarray, baseline_slice: tuple[int, int]) -> float:
    """Peak-to-baseline-mean ratio."""
    arr = np.asarray(env, dtype=np.float64)
    base = float(arr[baseline_slice[0] : baseline_slice[1]].mean())
    return float(arr[baseline_slice[1] :].max() / max(base, 1e-12))


def kendall_w(rankings: np.ndarray) -> float:
    """Kendall's coefficient of concordance `W in [0, 1]` across `(m raters, n items)`."""
    r = np.asarray(rankings, dtype=np.float64)
    if r.ndim != 2 or r.shape[1] < 2 or r.shape[0] < 1:
        return float("nan")
    m, n = r.shape
    s = float(((r.sum(axis=0) - m * (n + 1) / 2.0) ** 2).sum())
    return float(12.0 * s / (m**2 * (n**3 - n)))


def normalize_rise_curve(curve: np.ndarray) -> np.ndarray:
    """Normalize a 1D curve on a 0→1 progress grid from initial value to peak (`[0, 1]`)."""
    c = np.asarray(curve, dtype=np.float64)
    span = float(np.nanmax(c) - c[0])
    if not np.isfinite(span) or span <= 1e-9:
        return np.full_like(c, np.nan)
    return (c - c[0]) / span


def human_leave_one_out_ceiling(per_participant_rises: np.ndarray) -> tuple[float, float]:
    """Compute leave-one-out human inter-subject curve RMSE (median, 90th percentile)."""
    r = np.asarray(per_participant_rises, dtype=np.float64)
    errs: list[float] = []
    for i in range(len(r)):
        others = np.nanmedian(np.delete(r, i, axis=0), axis=0)
        errs.append(float(np.sqrt(np.nanmean((r[i] - others) ** 2))))
    return float(np.nanmedian(errs)), float(np.nanpercentile(errs, 90))


def _estimate_surface_normal(vertices: np.ndarray, tree: cKDTree, idx: int, k: int = 18) -> np.ndarray:
    """Estimate local outward unit normal via PCA on k-nearest surface vertices."""
    _, nn = tree.query(vertices[idx], k=min(k, len(vertices)))
    pts = vertices[np.asarray(nn, dtype=np.int64)]
    centered = pts - pts.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    normal = vt[-1]
    norm_val = float(np.linalg.norm(normal))
    return normal / max(norm_val, 1e-12)


def geodesic_shift_electrode_pair(
    pair_xyz: np.ndarray,
    surface_verts: np.ndarray,
    shift_dist: float,
    angle_rad: float,
    tree: cKDTree | None = None,
) -> np.ndarray:
    """Shift a bipolar electrode pair by `shift_dist` along the local tangent plane, then project back onto 3D surface.

    Fixes the flat XY shift bug (`dz = 0`) in `eugene-lab-fall26/b1-emg-analysis/src/recruitment_matrix.py:101`.
    """
    surf = np.asarray(surface_verts, dtype=np.float64)
    kd = tree if tree is not None else cKDTree(surf)
    out = np.empty_like(pair_xyz, dtype=np.float64)

    for i in range(pair_xyz.shape[0]):
        _, idx = kd.query(pair_xyz[i])
        p_surf = surf[int(idx)]
        n = _estimate_surface_normal(surf, kd, int(idx))
        # Build deterministic local orthonormal tangent basis (t1, t2) on the curved facial surface
        ref = np.array([0.0, 1.0, 0.0]) if abs(float(n[1])) < 0.9 else np.array([1.0, 0.0, 0.0])
        t1 = np.cross(ref, n)
        t1 /= max(float(np.linalg.norm(t1)), 1e-12)
        t2 = np.cross(n, t1)
        t2 /= max(float(np.linalg.norm(t2)), 1e-12)

        step = shift_dist * (np.cos(angle_rad) * t1 + np.sin(angle_rad) * t2)
        _, idx_new = kd.query(p_surf + step)
        out[i] = surf[int(idx_new)]
    return out


def compute_virtual_electrode_patch(
    rest_verts: np.ndarray,
    electrode_xyz: np.ndarray,
    radius: float,
    layer_depth: float,
    min_verts: int = 16,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Select first-layer surface patch vertices under an electrode with Gaussian spatial weights."""
    rel = rest_verts - electrode_xyz[None, :]
    dist = np.linalg.norm(rel, axis=1)
    nearest_i = int(np.argmin(dist))
    dmin = float(dist[nearest_i])
    inward = rel[nearest_i] / max(dmin, 1e-9) if dmin > 1e-9 else np.array([0.0, 0.0, 1.0])
    depth = rel @ inward
    side = np.linalg.norm(rel - np.outer(depth, inward), axis=1)
    under = side <= radius
    if int(under.sum()) >= min_verts:
        top = float(depth[under].min())
        idx = np.flatnonzero(under & (depth <= top + layer_depth))
    else:
        idx = np.argsort(dist)[: min(min_verts, len(rest_verts))]
    if idx.size < min_verts:
        idx = np.argsort(dist)[: min(min_verts, len(rest_verts))]
    sigma = max(radius * 0.5, 1e-6)
    w = np.exp(-0.5 * (side[idx] / sigma) ** 2)
    w_sum = float(w.sum())
    w = w / w_sum if w_sum > 1e-12 else np.full(idx.size, 1.0 / max(idx.size, 1))
    return idx, w, dmin


def evaluate_virtual_electrode_deformation(
    rest_verts: np.ndarray,
    deformed_verts: np.ndarray,
    pair_xyz: np.ndarray,
    radius: float,
    layer_depth: float,
    shorten_thr: float = 0.02,
    move_thr: float = 0.1,
) -> dict[str, Any]:
    """Compute chord shortening, regional fiber-direction strain, translation, and contraction mode.

    Separates Concentric (`eps > +2%`), Isometric (`|eps| <= 2%`), and Eccentric Stretch (`eps < -2%`).
    """
    v0_list: list[np.ndarray] = []
    v1_list: list[np.ndarray] = []
    patch_sizes: list[int] = []
    nearest_dists: list[float] = []

    for i in range(2):
        idx, w, dmin = compute_virtual_electrode_patch(rest_verts, pair_xyz[i], radius, layer_depth)
        v0_list.append(w @ rest_verts[idx])
        v1_list.append(w @ deformed_verts[idx])
        patch_sizes.append(int(idx.size))
        nearest_dists.append(dmin)

    d0 = float(np.linalg.norm(v0_list[0] - v0_list[1]))
    d1 = float(np.linalg.norm(v1_list[0] - v1_list[1]))
    eps_chord = float(1.0 - d1 / max(d0, 1e-9))

    # Regional area-averaged fiber strain across the full catchment around the pair midpoint
    mid0 = 0.5 * (v0_list[0] + v0_list[1])
    mid1 = 0.5 * (v1_list[0] + v1_list[1])
    translation = float(np.linalg.norm(mid1 - mid0))

    fiber_axis = (v0_list[1] - v0_list[0]) / max(d0, 1e-9)
    reg_idx, reg_w, _ = compute_virtual_electrode_patch(rest_verts, mid0, radius * 1.8, layer_depth * 1.5, min_verts=32)
    proj0 = (rest_verts[reg_idx] - mid0[None, :]) @ fiber_axis
    proj1 = (deformed_verts[reg_idx] - mid1[None, :]) @ fiber_axis
    denom = float(np.sum(reg_w * (proj0**2)))
    if denom > 1e-9:
        # Weighted least-squares longitudinal stretch ratio lambda_f along the bipolar fiber axis
        lam_f = float(np.sum(reg_w * proj0 * proj1) / denom)
        eps_regional = float(1.0 - lam_f)
    else:
        eps_regional = eps_chord

    if translation < move_thr:
        mode = "still"
    elif eps_regional > shorten_thr:
        mode = "concentric_shortening"
    elif eps_regional < -shorten_thr:
        mode = "eccentric_stretch"
    else:
        mode = "isometric_motion"

    return {
        "eps_chord_pct": round(100.0 * eps_chord, 3),
        "eps_regional_fiber_pct": round(100.0 * eps_regional, 3),
        "translation": round(translation, 3),
        "patch_sizes": patch_sizes,
        "nearest_dists": [round(x, 3) for x in nearest_dists],
        "contraction_mode": mode,
    }


def evaluate_real_semg_alignment(
    human_activation: dict[str, float],
    sim_metric: dict[str, float],
    active_threshold: float = 0.10,
) -> dict[str, Any]:
    """Evaluate recruitment Spearman rho, agonist recall, and missing-agonist count across shared muscles."""
    shared = sorted(set(human_activation.keys()) & set(sim_metric.keys()))
    if len(shared) < 2:
        return {"status": "insufficient_shared_channels", "shared_channels": shared}
    h = np.asarray([human_activation[k] for k in shared], dtype=np.float64)
    m = np.asarray([sim_metric[k] for k in shared], dtype=np.float64)
    h_active = h >= active_threshold
    m_active = np.abs(m) > 1e-6

    sp_res = stats.spearmanr(h, m)
    rho = float(sp_res.statistic) if np.isfinite(float(sp_res.statistic)) else 0.0  # type: ignore[union-attr]
    pval = float(sp_res.pvalue) if np.isfinite(float(sp_res.pvalue)) else 1.0  # type: ignore[union-attr]
    n_h_act = int(h_active.sum())
    n_hit = int(np.sum(h_active & m_active))
    missing = [shared[i] for i in range(len(shared)) if h_active[i] and not m_active[i]]

    return {
        "status": "evaluated",
        "n_shared_channels": len(shared),
        "spearman_rho": round(rho, 4),
        "spearman_p": round(pval, 4),
        "human_active_count": n_h_act,
        "agonist_recall": round(float(n_hit / max(n_h_act, 1)), 4),
        "missing_agonists": missing,
    }
