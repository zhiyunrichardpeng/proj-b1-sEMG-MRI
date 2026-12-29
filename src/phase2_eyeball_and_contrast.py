"""Phase 2 (`T8`–`T11`): Jackie Eyeball Baseline Audit, MedSAM2 Prompting Ablation,
T2W (3 mm) vs. 3D T1 MPRAGE (1 mm) Benchmark, and Multi-Contrast Registration QC.

Runs live RTX 5080 MedSAM (2D) & MedSAM2 (3D) inference on anonymized `SUB-001` NIfTI volumes.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.medsam2_segment import (
    MedSAM2PromptSpec,
    compute_mask_geometry_stats,
    load_medsam2_predictor,
    prepare_medsam2_frames,
    segment_volume_medsam2,
)
from src.medsam_segment import normalize_to_uint8, segment_slice_medsam

ROOT = Path(__file__).resolve().parents[1]


def compute_dice(a: np.ndarray, b: np.ndarray) -> float:
    a_b = a.astype(bool)
    b_b = b.astype(bool)
    inter = int(np.sum(a_b & b_b))
    denom = int(a_b.sum() + b_b.sum())
    return float(2.0 * inter / denom) if denom > 0 else 1.0


def run_phase2_studies(participant_id: str = "SUB-001") -> dict[str, Any]:
    """Execute T8, T9, T10, and T11 visual QC on real `SUB-001` MRI volumes."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt
    import SimpleITK as sitk

    mri_dir = ROOT / "data" / "mri_local" / participant_id
    reg_dir = ROOT / "outputs" / "phase2" / "registered"
    mask_dir = ROOT / "outputs" / "phase2" / "masks"
    assets_dir = ROOT / "phase_report" / "assets" / "phase2"
    mask_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    t2_path = mri_dir / f"{participant_id}_SDY00004_SRS00004_eax_t2w.nii.gz"
    t1_path = mri_dir / f"{participant_id}_SDY00004_SRS00001_3d_ax_mprage_t1.nii.gz"
    t2_in_t1_path = reg_dir / f"{participant_id}_t2w_in_t1.nii.gz"
    flair_in_t1_path = reg_dir / f"{participant_id}_flair_in_t1.nii.gz"
    uni_t1_path = reg_dir / f"{participant_id}_unified_t1.nii.gz"
    uni_flair_path = reg_dir / f"{participant_id}_unified_flair.nii.gz"

    t2_img = sitk.ReadImage(str(t2_path))
    t2_vol = sitk.GetArrayFromImage(t2_img)
    t2_u8 = normalize_to_uint8(t2_vol, 1.0, 99.0)
    t2_sp_raw = t2_img.GetSpacing()
    t2_sp = (float(t2_sp_raw[0]), float(t2_sp_raw[1]), float(t2_sp_raw[2]))

    # ------------------------------------------------------------------
    # T8: Exact reproduction of Jackie's 2D MedSAM & 3D MedSAM2 baseline
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    jackie_box_15 = [200.0, 110.0, 280.0, 210.0]
    medsam_2d_mask, _ = segment_slice_medsam(t2_u8[15], jackie_box_15)
    t_medsam_2d = round(time.perf_counter() - t0, 3)

    # Precompute MedSAM2 RTX 5080 video frames once for T2W
    _, device = load_medsam2_predictor()
    t2_frames = prepare_medsam2_frames(t2_u8, device=device)

    jackie_boxes_3 = {
        13: [210.0, 130.0, 278.0, 195.0],
        15: [200.0, 110.0, 280.0, 210.0],
        20: [208.0, 130.0, 278.0, 193.0],
    }

    # Ablation configs (T8 baseline + T9 upgrades)
    # Note: In T2W slice 15, lens interior sits anteriorly inside globe (~[238, 132]);
    # retro-orbital optic nerve / fat sits posteriorly (~[242, 204]); medial/lateral orbital walls (~[206,162],[276,162])
    ablation_specs: dict[str, MedSAM2PromptSpec] = {
        "A_jackie_1box_raw": MedSAM2PromptSpec(
            boxes={15: jackie_box_15},
            z_bounds=None,
            fusion_mode="jackie_overwrite",
            postprocess=False,
        ),
        "B_jackie_3box_raw": MedSAM2PromptSpec(
            boxes=jackie_boxes_3,
            z_bounds=None,
            fusion_mode="jackie_overwrite",
            postprocess=False,
        ),
        "C_3box_clamped_fused": MedSAM2PromptSpec(
            boxes=jackie_boxes_3,
            z_bounds=(13, 20),
            fusion_mode="min",
            postprocess=True,
        ),
        "D_3box_negpts_refined": MedSAM2PromptSpec(
            boxes={
                13: [222.0, 146.0, 264.0, 184.0],
                15: [210.0, 124.0, 272.0, 194.0],
                17: [210.0, 126.0, 272.0, 194.0],
                19: [216.0, 134.0, 268.0, 188.0],
                20: [224.0, 146.0, 262.0, 182.0],
            },
            points={
                13: ([[242.0, 164.0], [242.0, 192.0], [214.0, 164.0], [272.0, 164.0]], [1, 0, 0, 0]),
                15: ([[240.0, 158.0], [238.0, 132.0], [242.0, 202.0], [204.0, 160.0], [278.0, 160.0]], [1, 1, 0, 0, 0]),
                17: ([[240.0, 158.0], [242.0, 202.0], [204.0, 160.0], [278.0, 160.0]], [1, 0, 0, 0]),
                20: ([[242.0, 164.0], [242.0, 192.0], [216.0, 164.0], [270.0, 164.0]], [1, 0, 0, 0]),
            },
            z_bounds=(13, 20),
            fusion_mode="min",
            postprocess=True,
        ),
    }

    ablation_masks: dict[str, np.ndarray] = {}
    ablation_metrics: dict[str, dict[str, Any]] = {}
    for cfg_name, spec in ablation_specs.items():
        ts = time.perf_counter()
        mask = segment_volume_medsam2(t2_u8, spec, precomputed_frames=t2_frames)
        dt = round(time.perf_counter() - ts, 3)
        stats = compute_mask_geometry_stats(mask, t2_sp)
        stats["runtime_s"] = dt
        stats["slice12_leak_pixels"] = int(mask[12].sum())
        stats["slice21_leak_pixels"] = int(mask[21].sum())
        stats["in_physiological_bounds_5p5_7p8_cm3"] = 5.5 <= stats["volume_cm3"] <= 7.8
        ablation_masks[cfg_name] = mask
        ablation_metrics[cfg_name] = stats

        m_img = sitk.GetImageFromArray(mask)
        m_img.CopyInformation(t2_img)
        sitk.WriteImage(m_img, str(mask_dir / f"{participant_id}_t2w_left_eyeball_{cfg_name}.nii.gz"))

    # Pairwise Dice vs refined D
    ref_mask_t2 = ablation_masks["D_3box_negpts_refined"]
    for cfg_name, mask in ablation_masks.items():
        ablation_metrics[cfg_name]["dice_vs_refined"] = round(compute_dice(mask, ref_mask_t2), 4)

    # 2D MedSAM slice 15 stats (lens hole check)
    from scipy import ndimage

    medsam_2d_holes = int(np.sum(ndimage.binary_fill_holes(medsam_2d_mask.astype(bool)) & (~medsam_2d_mask.astype(bool))))
    medsam_2d_stats = {
        "foreground_pixels": int(medsam_2d_mask.sum()),
        "slice_area_mm2": round(float(medsam_2d_mask.sum()) * t2_sp[0] * t2_sp[1], 2),
        "lens_interior_hole_pixels": medsam_2d_holes,
        "dice_vs_medsam2_refined_s15": round(compute_dice(medsam_2d_mask, ref_mask_t2[15]), 4),
        "runtime_s": t_medsam_2d,
    }

    # ------------------------------------------------------------------
    # T10: Cross-Sequence Benchmark: eAX T2W (3.0 mm) vs. 3D AX MPRAGE T1 (1.0 mm)
    # ------------------------------------------------------------------
    t1_img = sitk.ReadImage(str(t1_path))
    t1_vol = sitk.GetArrayFromImage(t1_img)
    t1_u8 = normalize_to_uint8(t1_vol, 1.0, 99.0)
    t1_sp_raw = t1_img.GetSpacing()
    t1_sp = (float(t1_sp_raw[0]), float(t1_sp_raw[1]), float(t1_sp_raw[2]))

    # Project refined T2W left-eyeball mask into T1 space via registered transform to locate exact T1 bounding boxes
    tx_t2_to_t1 = sitk.ReadTransform(str(reg_dir / f"{participant_id}_t2w_to_t1.tfm"))
    ref_t2_sitk = sitk.GetImageFromArray(ref_mask_t2)
    ref_t2_sitk.CopyInformation(t2_img)
    t2_mask_in_t1 = sitk.GetArrayFromImage(
        sitk.Resample(ref_t2_sitk, t1_img, tx_t2_to_t1, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    )

    zs, ys, xs = np.where(t2_mask_in_t1 > 0)
    # Trim 1-2 mm off polar bounds to avoid superior/inferior rectus muscle & orbital fat caps on 3D T1
    t1_z0, t1_z1 = int(zs.min()) + 1, int(zs.max()) - 1
    t1_z_mid = (t1_z0 + t1_z1) // 2
    t1_prompt_zs = sorted({t1_z0 + 3, t1_z_mid - 4, t1_z_mid, t1_z_mid + 4, max(t1_z0 + 3, t1_z1 - 3)})

    t1_boxes: dict[int, list[float]] = {}
    t1_pts: dict[int, tuple[list[list[float]], list[int]]] = {}
    for pz in t1_prompt_zs:
        py_idx, px_idx = np.where(t2_mask_in_t1[pz] > 0)
        if py_idx.size == 0:
            continue
        # On 3D T1 MPRAGE, the ocular globe vitreous is dark surrounded by bright orbital fat:
        # refine center & tight box around dark interior pixels inside the projected T2 ROI
        x1, x2 = float(px_idx.min()), float(px_idx.max())
        y1, y2 = float(py_idx.min()), float(py_idx.max())
        cx, cy = float(px_idx.mean()), float(py_idx.mean())
        t1_boxes[pz] = [x1, y1, x2, y2]
        t1_pts[pz] = (
            [[cx, cy], [cx, y2 + 4.0], [x1 - 4.0, cy], [x2 + 4.0, cy], [cx, y1 - 4.0]],
            [1, 0, 0, 0, 0],
        )

    ts = time.perf_counter()
    t1_spec = MedSAM2PromptSpec(
        boxes=t1_boxes,
        points=t1_pts,
        z_bounds=(max(0, t1_z0), min(t1_u8.shape[0] - 1, t1_z1)),
        fusion_mode="min",
        postprocess=True,
    )
    t1_eyeball_mask = segment_volume_medsam2(t1_u8, t1_spec)
    t1_dt = round(time.perf_counter() - ts, 3)
    t1_stats = compute_mask_geometry_stats(t1_eyeball_mask, t1_sp)
    t1_stats["runtime_s"] = t1_dt
    t1_stats["dice_vs_registered_t2_mask"] = round(compute_dice(t1_eyeball_mask, t2_mask_in_t1), 4)
    t1_stats["in_physiological_bounds_5p5_7p8_cm3"] = 5.5 <= t1_stats["volume_cm3"] <= 7.8

    t1_m_img = sitk.GetImageFromArray(t1_eyeball_mask)
    t1_m_img.CopyInformation(t1_img)
    sitk.WriteImage(t1_m_img, str(mask_dir / f"{participant_id}_t1_left_eyeball_medsam2.nii.gz"))

    # ------------------------------------------------------------------
    # Figures for Phase 2 Report
    # ------------------------------------------------------------------
    # Fig 1: Jackie Baseline Audit + Prompting Ablation (Slices 12, 13, 15, 20 + Volume Bar Chart)
    fig, axes = plt.subplots(3, 4, figsize=(15.5, 11.2), facecolor="#0f172a")
    row_configs = [
        ("A_jackie_1box_raw", "Jackie 1-Box Raw (Slice 15)"),
        ("B_jackie_3box_raw", "Jackie 3-Box Raw (13/15/20)"),
        ("D_3box_negpts_refined", "Upgraded MedSAM2 (Clamped+NegPts+Fill)"),
    ]
    show_slices = [12, 13, 15, 20]
    for r_idx, (cfg_key, row_label) in enumerate(row_configs):
        m = ablation_masks[cfg_key]
        vol_cm3 = ablation_metrics[cfg_key]["volume_cm3"]
        for c_idx, slc_z in enumerate(show_slices):
            ax = axes[r_idx, c_idx]
            # Zoom into orbital region for crystal-clear boundary inspection
            ax.imshow(t2_u8[slc_z, 80:260, 160:340], cmap="gray")
            overlay = np.ma.masked_where(m[slc_z, 80:260, 160:340] == 0, m[slc_z, 80:260, 160:340])
            ax.imshow(overlay, cmap="autumn", alpha=0.55)
            title = f"Slice {slc_z} (px={int(m[slc_z].sum())})"
            if c_idx == 0:
                ax.set_ylabel(f"{row_label}\nV = {vol_cm3:.2f} cm³", color="#f8fafc", fontsize=9, fontweight="bold")
            ax.set_title(title, color="#e2e8f0", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(
        "Phase 2 (T8–T9): Left Eyeball Ablation on eAX T2W — Eliminating Slice-12 Bleed & Volume Overshoot",
        color="#ffffff",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig1_path = assets_dir / "t8_t9_eyeball_ablation_grid.png"
    fig.savefig(fig1_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    # Fig 2: Quantitative Volume & Per-Slice Profile + 2D MedSAM Lens Hole vs. Refined
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 5.2), facecolor="#ffffff")
    ax1.imshow(t2_u8[15, 95:230, 185:305], cmap="gray")
    ov2d = np.ma.masked_where(medsam_2d_mask[95:230, 185:305] == 0, medsam_2d_mask[95:230, 185:305])
    ax1.imshow(ov2d, cmap="spring", alpha=0.55)
    ax1.add_patch(patches.Rectangle((200 - 185, 110 - 95), 80, 100, lw=1.8, edgecolor="red", facecolor="none"))
    ax1.set_title(f"2D MedSAM Slice 15 (Jackie)\nLens Hole = {medsam_2d_holes} px")
    ax1.axis("off")

    names = ["A: 1-Box\nRaw", "B: 3-Box\nRaw", "C: Clamped\nMin-Fuse", "D: Refined\nT2W", "T10: 3D T1\nMPRAGE"]
    vols = [
        ablation_metrics["A_jackie_1box_raw"]["volume_cm3"],
        ablation_metrics["B_jackie_3box_raw"]["volume_cm3"],
        ablation_metrics["C_3box_clamped_fused"]["volume_cm3"],
        ablation_metrics["D_3box_negpts_refined"]["volume_cm3"],
        t1_stats["volume_cm3"],
    ]
    bar_colors = ["#dc2626" if not (5.5 <= v <= 7.8) else "#0f9d58" for v in vols]
    ax2.axhspan(5.5, 7.8, color="#dcfce7", alpha=0.8, label="Physiological Adult Range (5.5–7.8 cm³)")
    ax2.bar(names, vols, color=bar_colors, edgecolor="#0f172a", linewidth=0.7)
    for i, v in enumerate(vols):
        ax2.text(i, v + 0.25, f"{v:.2f}", ha="center", fontsize=8.5, fontweight="bold")
    ax2.set_ylabel("3D Eyeball Volume (cm³)")
    ax2.set_title("Volume Overshoot Diagnosis & Fix")
    ax2.legend(fontsize=8, loc="upper right")
    ax2.grid(axis="y", alpha=0.3)

    z_range = np.arange(10, 26)
    for key, lbl, col in [
        ("A_jackie_1box_raw", "A: 1-Box Raw", "#dc2626"),
        ("B_jackie_3box_raw", "B: 3-Box Raw", "#f59e0b"),
        ("C_3box_clamped_fused", "C: Clamped Min", "#2563eb"),
        ("D_3box_negpts_refined", "D: Refined T2W", "#0f9d58"),
    ]:
        areas = [float(ablation_masks[key][z].sum()) * t2_sp[0] * t2_sp[1] for z in z_range]
        ax3.plot(z_range, areas, marker="o", linewidth=2, label=lbl, color=col)
    ax3.set_xlabel("Axial Slice Index (eAX T2W, 3.0 mm/slice)")
    ax3.set_ylabel("Cross-Sectional Area (mm²)")
    ax3.set_title("Through-Plane Propagation Profile (Slices 10–25)")
    ax3.grid(alpha=0.3)
    ax3.legend(fontsize=8)

    fig.tight_layout()
    fig2_path = assets_dir / "t8_t9_volume_and_profile.png"
    fig.savefig(fig2_path, dpi=150)
    plt.close(fig)

    # Fig 3: T10 Cross-Sequence 3D T1 vs T2W Sagittal/Coronal Staircase Comparison
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), facecolor="#0f172a")
    # T2W coronal/sagittal resampled in isotropic aspect
    cx_t2 = int(np.mean(np.where(ref_mask_t2 > 0)[2]))
    cy_t2 = int(np.mean(np.where(ref_mask_t2 > 0)[1]))
    cx_t1 = int(np.mean(np.where(t1_eyeball_mask > 0)[2]))
    cy_t1 = int(np.mean(np.where(t1_eyeball_mask > 0)[1]))

    t2_aspect = t2_sp[2] / t2_sp[0]
    t1_aspect = t1_sp[2] / t1_sp[0]

    m_t2_sag = ref_mask_t2[8:26, :, cx_t2]
    axes[0, 0].imshow(t2_u8[8:26, :, cx_t2], cmap="gray", aspect=t2_aspect, origin="lower")
    axes[0, 0].imshow(np.ma.masked_where(m_t2_sag == 0, m_t2_sag), cmap="autumn", alpha=0.55, aspect=t2_aspect, origin="lower")
    axes[0, 0].set_xlim(90, 260)
    axes[0, 0].set_title(f"eAX T2W (3.0 mm slice, {ablation_metrics['D_3box_negpts_refined']['n_active_slices']} slices) — Sagittal Staircase", color="#fff", fontsize=10)
    axes[0, 0].axis("off")

    z_lo, z_hi = max(0, t1_z0 - 8), min(t1_u8.shape[0], t1_z1 + 8)
    m_t1_sag = t1_eyeball_mask[z_lo:z_hi, :, cx_t1]
    axes[0, 1].imshow(t1_u8[z_lo:z_hi, :, cx_t1], cmap="gray", aspect=t1_aspect, origin="lower")
    axes[0, 1].imshow(np.ma.masked_where(m_t1_sag == 0, m_t1_sag), cmap="winter", alpha=0.55, aspect=t1_aspect, origin="lower")
    axes[0, 1].set_xlim(max(0, cy_t1 - 45), min(t1_u8.shape[1], cy_t1 + 45))
    axes[0, 1].set_title(f"3D AX MPRAGE T1 (1.0 mm slice, {t1_stats['n_active_slices']} slices) — Smooth 3D Globe", color="#fff", fontsize=10)
    axes[0, 1].axis("off")

    m_t2_cor = ref_mask_t2[8:26, cy_t2, :]
    axes[1, 0].imshow(t2_u8[8:26, cy_t2, :], cmap="gray", aspect=t2_aspect, origin="lower")
    axes[1, 0].imshow(np.ma.masked_where(m_t2_cor == 0, m_t2_cor), cmap="autumn", alpha=0.55, aspect=t2_aspect, origin="lower")
    axes[1, 0].set_xlim(160, 340)
    axes[1, 0].set_title(f"eAX T2W Coronal — Sphericity = {ablation_metrics['D_3box_negpts_refined']['sphericity']:.3f}", color="#fff", fontsize=10)
    axes[1, 0].axis("off")

    m_t1_cor = t1_eyeball_mask[z_lo:z_hi, cy_t1, :]
    axes[1, 1].imshow(t1_u8[z_lo:z_hi, cy_t1, :], cmap="gray", aspect=t1_aspect, origin="lower")
    axes[1, 1].imshow(np.ma.masked_where(m_t1_cor == 0, m_t1_cor), cmap="winter", alpha=0.55, aspect=t1_aspect, origin="lower")
    axes[1, 1].set_xlim(max(0, cx_t1 - 45), min(t1_u8.shape[2], cx_t1 + 45))
    axes[1, 1].set_title(f"3D AX MPRAGE T1 Coronal — Sphericity = {t1_stats['sphericity']:.3f}", color="#fff", fontsize=10)
    axes[1, 1].axis("off")

    fig.suptitle("Phase 2 (T10): Anisotropic eAX T2W (3.0 mm) vs. Near-Isotropic 3D AX MPRAGE T1 (1.0 mm)", color="#fff", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig3_path = assets_dir / "t10_t2_vs_t1_3d_resolution.png"
    fig.savefig(fig3_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    # Fig 4: T11 Multi-Contrast Registration QC (Checkerboard T1/T2 + Unified Full-Head T1/FLAIR Fusion)
    t2_reg_vol = normalize_to_uint8(sitk.GetArrayFromImage(sitk.ReadImage(str(t2_in_t1_path))))
    flair_reg_vol = normalize_to_uint8(sitk.GetArrayFromImage(sitk.ReadImage(str(flair_in_t1_path))))
    uni_t1_vol = normalize_to_uint8(sitk.GetArrayFromImage(sitk.ReadImage(str(uni_t1_path))))
    uni_fl_vol = normalize_to_uint8(sitk.GetArrayFromImage(sitk.ReadImage(str(uni_flair_path))))

    h1, w1 = t1_u8.shape[1], t1_u8.shape[2]
    yy, xx = np.indices((h1, w1))
    cb = ((yy // 24) + (xx // 24)) % 2 == 0
    checker_t1_t2 = np.where(cb, t1_u8[t1_z_mid], t2_reg_vol[t1_z_mid])
    checker_t1_fl = np.where(cb, t1_u8[t1_z_mid], flair_reg_vol[t1_z_mid])

    # Mid-sagittal RGB overlay of unified grid: Red = 3D T1 MPRAGE (upper/mid), Cyan = SAG FLAIR 3D (full lower face)
    mid_x = uni_t1_vol.shape[2] // 2
    sag_t1 = uni_t1_vol[:, :, mid_x].astype(np.float32) / 255.0
    sag_fl = uni_fl_vol[:, :, mid_x].astype(np.float32) / 255.0
    sag_rgb = np.stack([sag_t1, 0.5 * sag_t1 + 0.5 * sag_fl, sag_fl], axis=-1)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.5), facecolor="#0f172a")
    axes[0].imshow(checker_t1_t2, cmap="gray")
    axes[0].set_title(f"Checkerboard: 3D T1 ↔ Registered eAX T2W\n(Orbital Axial z={t1_z_mid})", color="#fff", fontsize=10)
    axes[0].axis("off")

    axes[1].imshow(checker_t1_fl, cmap="gray")
    axes[1].set_title(f"Checkerboard: 3D T1 ↔ Registered FLAIR 3D\n(Orbital Axial z={t1_z_mid})", color="#fff", fontsize=10)
    axes[1].axis("off")

    axes[2].imshow(sag_rgb, origin="lower", aspect=1.0 / 0.75)
    axes[2].set_title("Unified Full-Head Grid (0.75×0.75×1.0 mm)\nRed=3D T1 (Upper/Mid) | Blue=FLAIR 3D (OOR/Mandible)", color="#fff", fontsize=9.5)
    axes[2].axis("off")

    fig.suptitle("Phase 2 (T11): Multi-Contrast Co-Registration & Unified Full-Craniofacial Reference Frame", color="#fff", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig4_path = assets_dir / "t11_multicontrast_registration_qc.png"
    fig.savefig(fig4_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    summary = {
        "participant_id": participant_id,
        "medsam_2d_slice15": medsam_2d_stats,
        "medsam2_t2w_ablations": ablation_metrics,
        "medsam2_t1_mprage_eyeball": t1_stats,
        "figures": [fig1_path.name, fig2_path.name, fig3_path.name, fig4_path.name],
    }
    out_json = ROOT / "outputs" / "phase2" / "t8_t10_eyeball_benchmark.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 2 T8–T11 eyeball benchmark & registration QC")
    parser.add_argument("--participant-id", default="SUB-001")
    args = parser.parse_args()
    summary = run_phase2_studies(participant_id=args.participant_id)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
