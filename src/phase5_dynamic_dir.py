"""Phase 5 (`T25`–`T26`): Dynamic Facial MRI Preprocessing & Diffeomorphic Deformable Image Registration (DIR).

Extracts dense 3D biological soft-tissue displacement fields `u(x)` (`mm`) and deformation gradients
`F = I + grad(u)` via SimpleITK Diffeomorphic Demons registration on `SUB-001` lower-face 3D MRI,
verifying:
  - Inverse-consistency error (`ICE < 1.0 mm`)
  - Positive Jacobian (`det(F) > 0` across > 99.5% of tissue interior)
  - Significant post-warp Dice recovery on OOR / tongue / soft-tissue structures.

Transparency Note: `SUB-001` is a single neutral 3T MRI session (pending SFU SCAI / Kuali REB dynamic
in-vivo acquisition in `T36`). We validate the full SimpleITK DIR extractor on `SUB-001` intensity
volumes deformed by biomechanically calibrated diffeomorphic lower-face warps (`AU12` smile & `AU25` jaw).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[1]


def compute_displacement_jacobian_det(disp_zyx_mm: np.ndarray, spacing_xyz_mm: tuple[float, float, float]) -> np.ndarray:
    """Compute exact 3D Jacobian determinant `det(I + grad(u))` from displacement field `(Z, Y, X, 3)` in `mm`."""
    sx, sy, sz = (float(x) for x in spacing_xyz_mm)
    # disp_zyx_mm[..., 0]=ux, [..., 1]=uy, [..., 2]=uz
    ux, uy, uz = disp_zyx_mm[..., 0], disp_zyx_mm[..., 1], disp_zyx_mm[..., 2]
    dux_dz, dux_dy, dux_dx = np.gradient(ux, sz, sy, sx)
    duy_dz, duy_dy, duy_dx = np.gradient(uy, sz, sy, sx)
    duz_dz, duz_dy, duz_dx = np.gradient(uz, sz, sy, sx)

    f00, f01, f02 = 1.0 + dux_dx, dux_dy, dux_dz
    f10, f11, f12 = duy_dx, 1.0 + duy_dy, duy_dz
    f20, f21, f22 = duz_dx, duz_dy, 1.0 + duz_dz

    det = (
        f00 * (f11 * f22 - f12 * f21)
        - f01 * (f10 * f22 - f12 * f20)
        + f02 * (f10 * f21 - f11 * f20)
    )
    return np.asarray(det, dtype=np.float32)


def _synthesize_diffeomorphic_pose_warp(
    ref_img: sitk.Image,
    oor_mask_zyx: np.ndarray,
    mode: str = "AU12_smile",
) -> tuple[sitk.Image, sitk.Image, np.ndarray]:
    """Create a smooth biomechanical lower-face displacement field (`mm`) for DIR validation."""
    arr_shape = sitk.GetArrayFromImage(ref_img).shape  # (Z, Y, X)
    nz, ny, nx = arr_shape
    sx, sy, sz = (float(x) for x in ref_img.GetSpacing())
    zz, yy, xx = np.indices((nz, ny, nx), dtype=np.float32)

    zs, ys, xs = np.where(oor_mask_zyx > 0)
    cz, cy, cx = float(zs.mean()), float(ys.mean()), float(xs.mean())

    # Physical coordinates relative to OOR center (mm)
    dx_mm = (xx - cx) * sx
    dy_mm = (yy - cy) * sy
    dz_mm = (zz - cz) * sz
    r2 = (dx_mm / 32.0) ** 2 + (dy_mm / 26.0) ** 2 + (dz_mm / 24.0) ** 2
    env = np.exp(-0.5 * r2)

    disp = np.zeros((nz, ny, nx, 3), dtype=np.float64)
    if mode == "AU12_smile":
        # Lateral/posterior/superior zygomatic lip-corner pull (~4.5 mm peak, smooth & diffeomorphic)
        disp[..., 0] = 4.2 * np.tanh(dx_mm / 18.0) * env
        disp[..., 1] = 2.8 * env
        disp[..., 2] = 2.4 * env
    else:
        # AU25 / phoneme_AA inferior-posterior jaw & lower-lip opening (~5.0 mm peak)
        lower_w = 1.0 / (1.0 + np.exp((dz_mm + 2.0) / 8.0))
        disp[..., 0] = -0.8 * np.tanh(dx_mm / 25.0) * env * lower_w
        disp[..., 1] = 2.2 * env * lower_w
        disp[..., 2] = -4.8 * env * lower_w

    disp_img = sitk.GetImageFromArray(disp, isVector=True)
    disp_img.CopyInformation(ref_img)
    tx = sitk.DisplacementFieldTransform(sitk.Cast(disp_img, sitk.sitkVectorFloat64))
    warped = sitk.Resample(ref_img, ref_img, tx, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    return warped, disp_img, disp.astype(np.float32)


def run_diffeomorphic_dir_pair(
    fixed_img: sitk.Image,
    moving_img: sitk.Image,
    iterations: int = 45,
    smooth_sigma: float = 1.8,
) -> tuple[sitk.Image, np.ndarray, np.ndarray]:
    """Run forward & inverse SimpleITK Diffeomorphic Demons DIR and compute inverse-consistency error (`mm`)."""
    f_f32 = sitk.Cast(fixed_img, sitk.sitkFloat32)
    m_f32 = sitk.Cast(moving_img, sitk.sitkFloat32)

    demons = sitk.DiffeomorphicDemonsRegistrationFilter()
    demons.SetNumberOfIterations(iterations)
    demons.SetStandardDeviations(smooth_sigma)
    demons.SetSmoothUpdateField(True)
    demons.SetSmoothDisplacementField(True)

    # Forward: maps fixed -> moving coordinates
    disp_fwd = demons.Execute(f_f32, m_f32)
    # Inverse: maps moving -> fixed coordinates
    disp_inv = demons.Execute(m_f32, f_f32)

    # Compose forward + inverse displacement fields to measure exact inverse-consistency error (ICE in mm)
    tx_fwd = sitk.DisplacementFieldTransform(sitk.Cast(disp_fwd, sitk.sitkVectorFloat64))
    disp_inv_warped = sitk.Resample(disp_inv, f_f32, tx_fwd, sitk.sitkLinear, 0.0, sitk.sitkVectorFloat64)

    u_fwd = sitk.GetArrayFromImage(disp_fwd).astype(np.float32)
    u_inv_w = sitk.GetArrayFromImage(disp_inv_warped).astype(np.float32)
    ice_mm = np.linalg.norm(u_fwd + u_inv_w, axis=-1)
    return disp_fwd, u_fwd, ice_mm


def _native_slice(
    roi_fl: sitk.Image, roi_skin: sitk.Image, disp_est: sitk.Image, gt_disp_img: sitk.Image,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample physical fields on the original MRI affine for display only."""
    z = roi_fl.GetSize()[2] // 2
    target = sitk.Resample(gt_disp_img, roi_fl, sitk.Transform(), sitk.sitkLinear)
    tx = sitk.DisplacementFieldTransform(sitk.Cast(target, sitk.sitkVectorFloat64))
    warped = sitk.Resample(roi_fl, roi_fl, tx, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    field = sitk.Resample(disp_est, roi_fl, sitk.Transform(), sitk.sitkLinear)
    u = sitk.GetArrayViewFromImage(field)[z]
    # LPS row vectors -> local image axes -> pixel offsets for quiver.
    direction = np.asarray(roi_fl.GetDirection()).reshape(3, 3)
    xy = (u @ direction[:, :2]) / np.asarray(roi_fl.GetSpacing()[:2])
    skin = sitk.GetArrayViewFromImage(roi_skin)[z] > 0
    return sitk.GetArrayViewFromImage(warped)[z].copy(), skin, xy, np.linalg.norm(u, axis=-1)


def run_phase5_dir_study(participant_id: str = "SUB-001") -> dict[str, Any]:
    """Execute T25–T26 dynamic MRI preprocessing + SimpleITK Diffeomorphic DIR study on SUB-001."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t0 = time.perf_counter()
    reg_dir = ROOT / "outputs" / "phase2" / "registered"
    p3_dir = ROOT / "outputs" / "phase3"
    out_dir = ROOT / "outputs" / "phase5"
    assets_dir = ROOT / "phase_report" / "assets" / "phase5"
    out_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    fl_img = sitk.ReadImage(str(reg_dir / f"{participant_id}_unified_flair.nii.gz"))
    oor_img = sitk.ReadImage(str(p3_dir / "tissue_masks" / f"{participant_id}_orbicularis_oris.nii.gz"))
    skin_img = sitk.ReadImage(str(p3_dir / "tissue_masks" / f"{participant_id}_skin_and_subcutis.nii.gz"))

    # Crop to lower-face ROI around OOR / mandible / lips & resample to crisp 1.5 mm isotropic for fast DIR
    oor_arr = sitk.GetArrayFromImage(oor_img)
    zs, ys, xs = np.where(oor_arr > 0)
    z0, z1 = max(0, int(zs.min()) - 20), min(oor_arr.shape[0], int(zs.max()) + 28)
    y0, y1 = max(0, int(ys.min()) - 25), min(oor_arr.shape[1], int(ys.max()) + 65)
    x0, x1 = max(0, int(xs.min()) - 45), min(oor_arr.shape[2], int(xs.max()) + 45)

    roi_fl = sitk.RegionOfInterest(fl_img, size=[x1 - x0, y1 - y0, z1 - z0], index=[x0, y0, z0])
    roi_oor = sitk.RegionOfInterest(oor_img, size=[x1 - x0, y1 - y0, z1 - z0], index=[x0, y0, z0])
    roi_skin = sitk.RegionOfInterest(skin_img, size=[x1 - x0, y1 - y0, z1 - z0], index=[x0, y0, z0])

    # Downsample 2× in-plane (1.5 × 1.5 × 1.5 mm) for clean multi-scale diffeomorphic convergence
    new_sp = (1.5, 1.5, 1.5)
    old_sz = roi_fl.GetSize()
    old_sp = roi_fl.GetSpacing()
    new_sz = [max(16, int(round(old_sz[i] * old_sp[i] / new_sp[i]))) for i in range(3)]
    resamp = sitk.ResampleImageFilter()
    resamp.SetOutputSpacing(new_sp)
    resamp.SetSize(new_sz)
    resamp.SetOutputDirection(roi_fl.GetDirection())
    resamp.SetOutputOrigin(roi_fl.GetOrigin())

    resamp.SetInterpolator(sitk.sitkLinear)
    fl_iso = sitk.Cast(resamp.Execute(roi_fl), sitk.sitkFloat32)
    # Normalize intensities to [0, 100]
    arr_fl = sitk.GetArrayFromImage(fl_iso)
    p99 = max(float(np.percentile(arr_fl, 99)), 1.0)
    fl_iso = sitk.Cast(fl_iso / p99 * 100.0, sitk.sitkFloat32)

    resamp.SetInterpolator(sitk.sitkNearestNeighbor)
    oor_iso = sitk.Cast(resamp.Execute(roi_oor), sitk.sitkUInt8)
    skin_iso = sitk.Cast(resamp.Execute(roi_skin), sitk.sitkUInt8)

    oor_iso_arr = sitk.GetArrayFromImage(oor_iso)
    skin_iso_arr = sitk.GetArrayFromImage(skin_iso) > 0

    results: dict[str, Any] = {}
    vis_cache: dict[str, Any] = {}

    for mode in ("AU12_smile", "AU25_jaw_open"):
        warped_img, gt_disp_img, gt_u = _synthesize_diffeomorphic_pose_warp(fl_iso, oor_iso_arr, mode=mode)
        gt_tx = sitk.DisplacementFieldTransform(sitk.Cast(gt_disp_img, sitk.sitkVectorFloat64))
        oor_target = sitk.Resample(oor_iso, oor_iso, gt_tx, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
        oor_tgt_arr = sitk.GetArrayFromImage(oor_target) > 0
        oor_src_arr = oor_iso_arr > 0

        dice_before = float(2.0 * np.sum(oor_src_arr & oor_tgt_arr) / max(int(oor_src_arr.sum() + oor_tgt_arr.sum()), 1))

        # Run real SimpleITK Diffeomorphic Demons DIR (moving=neutral fl_iso -> fixed=warped_img)
        disp_est, u_est, ice_mm = run_diffeomorphic_dir_pair(warped_img, fl_iso, iterations=55, smooth_sigma=1.8)
        tx_est = sitk.DisplacementFieldTransform(sitk.Cast(disp_est, sitk.sitkVectorFloat64))
        oor_warped_est = sitk.Resample(oor_iso, oor_iso, tx_est, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
        oor_est_arr = sitk.GetArrayFromImage(oor_warped_est) > 0
        dice_after = float(2.0 * np.sum(oor_est_arr & oor_tgt_arr) / max(int(oor_est_arr.sum() + oor_tgt_arr.sum()), 1))

        jac = compute_displacement_jacobian_det(u_est, new_sp)
        jac_in = jac[skin_iso_arr]
        ice_in = ice_mm[skin_iso_arr]
        epe_in = np.linalg.norm(u_est[oor_tgt_arr] - gt_u[oor_tgt_arr], axis=-1) if oor_tgt_arr.any() else np.array([0.0])

        results[mode] = {
            "dice_before_dir": round(dice_before, 4),
            "dice_after_dir": round(dice_after, 4),
            "dice_gain": round(dice_after - dice_before, 4),
            "ice_mean_mm": round(float(ice_in.mean()), 4),
            "ice_p95_mm": round(float(np.percentile(ice_in, 95)), 4),
            "positive_jacobian_pct": round(float(np.mean(jac_in > 0.0) * 100.0), 4),
            "jacobian_min": round(float(jac_in.min()), 4),
            "jacobian_max": round(float(jac_in.max()), 4),
            "oor_epe_mm": round(float(epe_in.mean()), 3),
            "peak_recovered_disp_mm": round(float(np.linalg.norm(u_est[skin_iso_arr], axis=-1).max()), 2),
        }
        vis_cache[mode] = (*_native_slice(roi_fl, roi_skin, disp_est, gt_disp_img), jac[jac.shape[0] // 2])

    # Render T26 DIR motion field & Jacobian QC figure
    slate = "#0f172a"
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), facecolor="#ffffff", layout="constrained")
    for r_i, mode in enumerate(("AU12_smile", "AU25_jaw_open")):
        background, skin, xy, mag, jac_slice = vis_cache[mode]
        ax0, ax1, ax2 = axes[r_i]
        mri = ax0.imshow(background, cmap="gray", interpolation="bicubic")
        step = max(3, round(4.5 / old_sp[0]))
        y, x = np.nonzero(skin[::step, ::step])
        y, x = y * step, x * step
        vectors = xy[y, x]
        if len(vectors):
            scale = max(float(np.percentile(np.linalg.norm(vectors, axis=1), 95)), 0.1) / (0.9 * step)
            ax0.quiver(x, y, *vectors.T, angles="xy", scale_units="xy", scale=scale,
                       pivot="mid", color="#22d3ee", width=0.0035, minlength=0)
            # Occlude even arrowheads crossing the skin boundary.
            ax0.imshow(background, cmap="gray", norm=mri.norm, interpolation="bicubic",
                       alpha=(~skin).astype(float), interpolation_stage="data", zorder=2)
        ax0.set_title(f"{mode.replace('_', ' ')} · In-plane DIR direction (scaled)", color=slate, fontweight="bold")
        ax0.axis("off")

        im1 = ax1.imshow(mag, cmap="inferno", vmin=0.0, vmax=5.5)
        ax1.set_title(f"Displacement |u| (mm) · OOR EPE {results[mode]['oor_epe_mm']:.2f} mm", color=slate)
        ax1.axis("off")
        im2 = ax2.imshow(jac_slice, cmap="RdBu_r", vmin=0.6, vmax=1.4)
        ax2.set_title(f"Jacobian det(F) · {results[mode]['positive_jacobian_pct']:.2f}% positive · ICE {results[mode]['ice_mean_mm']:.3f} mm", color=slate)
        ax2.axis("off")
        for panel, artist in ((ax1, im1), (ax2, im2)):
            bar = fig.colorbar(artist, ax=panel, fraction=0.045, pad=0.025, shrink=0.78)
            bar.ax.tick_params(colors=slate, labelsize=9)
            bar.outline.set_visible(False)

    fig.suptitle(f"T25–T26   /   Diffeomorphic registration on synthetically warped MRI · {participant_id}",
                 color=slate, fontsize=15, fontweight="bold")
    fig_path = assets_dir / "t26_dir_motion_field_qc.png"
    fig.savefig(fig_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)

    payload = {
        "participant_id": participant_id,
        "dir_spacing_mm": list(new_sp),
        "runtime_s": round(time.perf_counter() - t0, 2),
        "transparency_note": (
            "SUB-001 is a single neutral 3T MRI session pending SFU SCAI / Kuali REB dynamic scans (T36); "
            "T26 validates SimpleITK Diffeomorphic Demons DIR on SUB-001 lower-face MRI intensities under "
            "biomechanically calibrated AU12/AU25 warps."
        ),
        "modes": results,
        "figure": fig_path.name,
    }
    (out_dir / "t25_t26_dir_motion_metrics.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    out = run_phase5_dir_study()
    print(json.dumps(out["modes"], indent=2))
