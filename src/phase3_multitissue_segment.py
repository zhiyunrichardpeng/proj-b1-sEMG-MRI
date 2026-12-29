"""Phase 3 (`T12`–`T15`): Multi-Tissue 3D Craniofacial Segmentation on Unified `SUB-001` MRI.

Segments all priority Maya `v15` craniofacial structures in one unified millimeter frame
(`246 × 320 × 320`, `0.75 × 0.75 × 1.00 mm`, T1 + T2W + SAG FLAIR 3D):
  Tier 1: eyeball_l, eyeball_r, skin_and_subcutis, skull, mandible,
          orbicularis_oris (OOR), orbicularis_oculi_l/r (OOC), frontalis, tongue
  Tier 2: masseter_l, masseter_r, temporalis_l, temporalis_r
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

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


def extract_head_skin_envelope(t1_vol: np.ndarray, flair_vol: np.ndarray) -> np.ndarray:
    """Extract watertight outer head/face soft-tissue envelope from fused T1 + FLAIR 3D (`T13`)."""
    t1_u8 = normalize_to_uint8(t1_vol, 1.0, 99.0)
    fl_u8 = normalize_to_uint8(flair_vol, 1.0, 99.0)
    fused = np.maximum(t1_u8, fl_u8)

    # Adaptive background air threshold (air is near 0; tissue starts above ~18)
    raw = fused > 18
    # Close small air-sinus & orbital gaps, keep largest 3D connected component, fill internal cavities
    closed = ndimage.binary_closing(raw, iterations=2)
    mask = postprocess_binary_mask_3d(closed.astype(np.uint8), keep_largest_cc=True, fill_holes=True)
    # Fill 2D holes on sagittal and coronal planes too for complete nasal/oral enclosure
    b = mask.astype(bool)
    for y in range(b.shape[1]):
        if b[:, y, :].any():
            b[:, y, :] = ndimage.binary_fill_holes(b[:, y, :])
    for z in range(b.shape[0]):
        if b[z].any():
            b[z] = ndimage.binary_fill_holes(b[z])
    return postprocess_binary_mask_3d(b.astype(np.uint8), keep_largest_cc=True, fill_holes=True)


def extract_skull_and_cranium(
    t1_u8: np.ndarray,
    skin_mask: np.ndarray,
    frames_t1: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Segment intracranial brain cavity via MedSAM2 and derive cortical skull/cranium shell (`T14`)."""
    # MedSAM2 intracranial cavity across slices z=104..206 (bright brain tissue on 3D T1 MPRAGE)
    brain_spec = MedSAM2PromptSpec(
        boxes={
            115: [80.0, 75.0, 240.0, 265.0],
            136: [68.0, 56.0, 252.0, 272.0],
            155: [72.0, 56.0, 248.0, 272.0],
            180: [82.0, 68.0, 238.0, 258.0],
        },
        points={
            136: ([[160.0, 160.0], [160.0, 42.0], [160.0, 286.0]], [1, 0, 0]),
            155: ([[160.0, 160.0], [160.0, 44.0]], [1, 0]),
        },
        z_bounds=(98, 212),
        fusion_mode="mean",
        postprocess=True,
    )
    brain_mask = segment_volume_medsam2(t1_u8, brain_spec, precomputed_frames=frames_t1)

    # Cortical skull calvaria & skull base sits immediately outside the brain (3–7 mm thick)
    # and strictly internal to outer skin (`eroded_skin`), with dark cortical bone on T1
    brain_b = brain_mask.astype(bool)
    skin_b = skin_mask.astype(bool)
    eroded_skin = np.asarray(ndimage.binary_erosion(skin_b, iterations=3), dtype=bool)

    outer_cranial = np.asarray(ndimage.binary_dilation(brain_b, iterations=7), dtype=bool)
    inner_cranial = np.asarray(ndimage.binary_erosion(brain_b, iterations=1), dtype=bool)
    calvaria_band = outer_cranial & (~inner_cranial) & eroded_skin

    # Prefer low-to-moderate T1 bone/diploë band inside calvaria shell + orbital/maxilla anchor
    skull_b = calvaria_band & (t1_u8 < 145)
    skull_b = np.asarray(ndimage.binary_closing(skull_b, iterations=1), dtype=bool)
    skull_b = skull_b & eroded_skin
    skull_mask = postprocess_binary_mask_3d(skull_b.astype(np.uint8), keep_largest_cc=True, fill_holes=False)
    return skull_mask, brain_mask


def run_phase3_segmentation(participant_id: str = "SUB-001") -> dict[str, Any]:
    """Run full Phase 3 multi-tissue segmentation on unified `SUB-001` MRI (`T12`–`T15`)."""
    import SimpleITK as sitk

    reg_dir = ROOT / "outputs" / "phase2" / "registered"
    out_dir = ROOT / "outputs" / "phase3"
    indiv_dir = out_dir / "tissue_masks"
    indiv_dir.mkdir(parents=True, exist_ok=True)

    t1_img = sitk.ReadImage(str(reg_dir / f"{participant_id}_unified_t1.nii.gz"))
    fl_img = sitk.ReadImage(str(reg_dir / f"{participant_id}_unified_flair.nii.gz"))

    t1_vol = sitk.GetArrayFromImage(t1_img)
    fl_vol = sitk.GetArrayFromImage(fl_img)
    sp_raw = t1_img.GetSpacing()
    spacing = (float(sp_raw[0]), float(sp_raw[1]), float(sp_raw[2]))  # (0.75, 0.75, 1.00) mm

    t1_u8 = normalize_to_uint8(t1_vol, 1.0, 99.0)
    fl_u8 = normalize_to_uint8(fl_vol, 1.0, 99.0)
    fused_u8 = np.where(t1_vol > 0, t1_u8, fl_u8)

    _, device = load_medsam2_predictor()
    t0_all = time.perf_counter()

    # Precompute MedSAM2 frame tensors on RTX 5080 for unified T1 and FLAIR
    frames_t1 = prepare_medsam2_frames(t1_u8, device=device)
    frames_fl = prepare_medsam2_frames(fl_u8, device=device)

    masks: dict[str, np.ndarray] = {}
    timings: dict[str, float] = {}

    # ------------------------------------------------------------------
    # T13: Outer Skin Envelope & Subcutaneous Soft Tissue
    # ------------------------------------------------------------------
    ts = time.perf_counter()
    skin_mask = extract_head_skin_envelope(t1_vol, fl_vol)
    masks["skin_and_subcutis"] = skin_mask
    timings["skin_and_subcutis"] = round(time.perf_counter() - ts, 3)

    # ------------------------------------------------------------------
    # T12: Bilateral Eyeballs (LPS: x<161 = Right eye, x>161 = Left eye)
    # Segment directly on high-res 3D AX MPRAGE T1 (1.0 mm slices; dark globe vs bright orbital fat)
    # matching the Phase 2 T10 validated protocol (5.5–7.8 cm^3 physiological globe volume)
    # ------------------------------------------------------------------
    for side, cx, cy in [
        ("eyeball_r", 116.5, 81.5),
        ("eyeball_l", 203.0, 79.5),
    ]:
        ts = time.perf_counter()
        rx, ry = 16.0, 16.0
        spec_eye = MedSAM2PromptSpec(
            boxes={
                104: [cx - 12.0, cy - 12.0, cx + 12.0, cy + 12.0],
                109: [cx - rx, cy - ry, cx + rx, cy + ry],
                113: [cx - rx, cy - ry, cx + rx, cy + ry],
                117: [cx - rx, cy - ry, cx + rx, cy + ry],
                121: [cx - 12.0, cy - 12.0, cx + 12.0, cy + 12.0],
            },
            points={
                109: (
                    [[cx, cy], [cx, cy + ry + 4.0], [cx - rx - 4.0, cy], [cx + rx + 4.0, cy], [cx, cy - ry - 4.0]],
                    [1, 0, 0, 0, 0],
                ),
                113: (
                    [[cx, cy], [cx, cy + ry + 4.0], [cx - rx - 4.0, cy], [cx + rx + 4.0, cy], [cx, cy - ry - 4.0]],
                    [1, 0, 0, 0, 0],
                ),
                117: (
                    [[cx, cy], [cx, cy + ry + 4.0], [cx - rx - 4.0, cy], [cx + rx + 4.0, cy], [cx, cy - ry - 4.0]],
                    [1, 0, 0, 0, 0],
                ),
            },
            z_bounds=(101, 123),
            fusion_mode="min",
            postprocess=True,
        )
        eye_m = segment_volume_medsam2(t1_u8, spec_eye, precomputed_frames=frames_t1)
        masks[side] = eye_m
        timings[side] = round(time.perf_counter() - ts, 3)

    # ------------------------------------------------------------------
    # T14: Rigid Skeletal Anchors — Skull & Mandible
    # ------------------------------------------------------------------
    ts = time.perf_counter()
    skull_mask, brain_mask = extract_skull_and_cranium(t1_u8, skin_mask, frames_t1)
    masks["skull"] = skull_mask
    timings["skull"] = round(time.perf_counter() - ts, 3)

    ts = time.perf_counter()
    # Tongue (T15 Tier-1) on unified FLAIR 3D (z=28..64, central muscular hydrostat)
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
    masks["tongue"] = tongue_mask
    timings["tongue"] = round(time.perf_counter() - ts, 3)

    ts = time.perf_counter()
    # Mandible (T14): U-shaped mandibular body + rami enclosing tongue & inferior teeth on FLAIR/T1 (z=20..82)
    # Dark cortical bone arch bounded internally by tongue/oral cavity and externally by eroded skin
    skin_b = skin_mask.astype(bool)
    eroded_lower_skin = np.asarray(ndimage.binary_erosion(skin_b, iterations=4), dtype=bool)
    zz, yy, xx = np.indices(t1_u8.shape)
    tongue_b = tongue_mask.astype(bool)
    tongue_dil_out = np.asarray(ndimage.binary_dilation(tongue_b, iterations=18), dtype=bool)
    tongue_dil_in = np.asarray(ndimage.binary_dilation(tongue_b, iterations=2), dtype=bool)
    mandible_roi = (
        (zz >= 20)
        & (zz <= 82)
        & (yy >= 54)
        & (yy <= 178)
        & (xx >= 80)
        & (xx <= 240)
        & eroded_lower_skin
        & (~tongue_dil_in)
    )
    # Mandibular body/rami are hypointense cortical bone (dark on FLAIR/T1) immediately around tongue & rami
    mand_band = mandible_roi & (tongue_dil_out | ((zz >= 48) & (np.abs(xx - 160) >= 34) & (yy >= 100) & (yy <= 168)))
    mand_raw = mand_band & (fused_u8 < 68) & (fused_u8 > 3)
    mand_clean = ndimage.binary_closing(mand_raw, iterations=2)
    mand_clean = ndimage.binary_opening(mand_clean, iterations=1)
    masks["mandible"] = postprocess_binary_mask_3d(mand_clean.astype(np.uint8), keep_largest_cc=True, fill_holes=True)
    timings["mandible"] = round(time.perf_counter() - ts, 3)

    # ------------------------------------------------------------------
    # T15: Priority Maya v15 Muscles — OOR, OOC L/R, Frontalis + Masseter & Temporalis
    # ------------------------------------------------------------------
    # 1) OOR (Orbicularis Oris): anterior perioral sphincter on unified FLAIR (z=34..66)
    ts = time.perf_counter()
    oor_spec = MedSAM2PromptSpec(
        boxes={
            40: [122.0, 44.0, 198.0, 78.0],
            50: [120.0, 42.0, 200.0, 78.0],
            60: [122.0, 44.0, 198.0, 78.0],
        },
        points={
            50: ([[160.0, 60.0], [160.0, 100.0], [160.0, 32.0]], [1, 0, 0]),
        },
        z_bounds=(34, 66),
        fusion_mode="mean",
        postprocess=True,
    )
    oor_raw = segment_volume_medsam2(fl_u8, oor_spec, precomputed_frames=frames_fl)
    # Constrain strictly within skin envelope and anterior to tongue/mandible core
    oor_constrained = (oor_raw > 0) & skin_b & (~tongue_b) & (masks["mandible"] == 0)
    masks["orbicularis_oris"] = postprocess_binary_mask_3d(
        oor_constrained.astype(np.uint8), keep_largest_cc=True, fill_holes=True
    )
    timings["orbicularis_oris"] = round(time.perf_counter() - ts, 3)

    # 2) OOC L/R (Orbicularis Oculi): concentric periorbital muscle layer anterior/around globes
    #    Explicitly constrained between globe + orbital rim and outer eyelid skin (3T thin-sheet prior)
    for side, eye_key in [("orbicularis_oculi_l", "eyeball_l"), ("orbicularis_oculi_r", "eyeball_r")]:
        ts = time.perf_counter()
        eye_b = masks[eye_key].astype(bool)
        if eye_b.any():
            ez, ey, ex = np.where(eye_b)
            cy_eye = float(ey.mean())
            ring_out = np.asarray(ndimage.binary_dilation(eye_b, iterations=10), dtype=bool)
            ring_in = np.asarray(ndimage.binary_dilation(eye_b, iterations=2), dtype=bool)
            # Anterior palpebral + orbital sphincter sits in front of equatorial plane within skin envelope
            ooc_b = ring_out & (~ring_in) & skin_b & (yy <= cy_eye + 4) & (skull_mask == 0)
            masks[side] = postprocess_binary_mask_3d(ooc_b.astype(np.uint8), keep_largest_cc=True, fill_holes=False)
        else:
            masks[side] = np.zeros_like(skin_mask)
        timings[side] = round(time.perf_counter() - ts, 3)

    # 3) Frontalis: forehead elevator sheet strictly between anterior frontal bone (skull) & forehead skin
    ts = time.perf_counter()
    skull_b = skull_mask.astype(bool)
    skull_dil = np.asarray(ndimage.binary_dilation(skull_b, iterations=6), dtype=bool)
    front_roi = (
        (zz >= 128)
        & (zz <= 172)
        & (xx >= 102)
        & (xx <= 218)
        & (yy <= 95)
        & skin_b
        & skull_dil
        & (~skull_b)
        & (~brain_mask.astype(bool))
    )
    # Exclude deepest 1-px outer air edge so frontalis stays sub-dermal
    front_subdermal = front_roi & np.asarray(ndimage.binary_erosion(skin_b, iterations=1), dtype=bool)
    masks["frontalis"] = postprocess_binary_mask_3d(
        front_subdermal.astype(np.uint8), keep_largest_cc=True, fill_holes=False
    )
    timings["frontalis"] = round(time.perf_counter() - ts, 3)

    # 4) Bilateral Masseter (Tier-2): MedSAM2 on unified FLAIR (z=42..80), centered on midline x=161
    #    Tight boxes + 4-side negative points prevent bleeding into parotid gland & subcutaneous cheek fat
    for side, cx_m, x_med_neg, x_lat_neg in [
        ("masseter_r", 92.0, 118.0, 68.0),
        ("masseter_l", 230.0, 204.0, 254.0),
    ]:
        ts = time.perf_counter()
        box_xy = [cx_m - 15.0, 106.0, cx_m + 15.0, 156.0]
        pts_m = (
            [[cx_m, 131.0], [x_med_neg, 131.0], [x_lat_neg, 131.0], [cx_m, 96.0], [cx_m, 168.0]],
            [1, 0, 0, 0, 0],
        )
        spec_m = MedSAM2PromptSpec(
            boxes={48: box_xy, 60: box_xy, 72: box_xy},
            points={48: pts_m, 60: pts_m, 72: pts_m},
            z_bounds=(42, 80),
            fusion_mode="min",
            postprocess=True,
        )
        m_mask = segment_volume_medsam2(fl_u8, spec_m, precomputed_frames=frames_fl)
        m_mask = (m_mask > 0) & eroded_lower_skin & (masks["mandible"] == 0)
        masks[side] = postprocess_binary_mask_3d(m_mask.astype(np.uint8), keep_largest_cc=True, fill_holes=True)
        timings[side] = round(time.perf_counter() - ts, 3)

    # 5) Bilateral Temporalis (Tier-2): MedSAM2 on unified 3D T1 MPRAGE (z=88..134)
    #    Prompted directly inside the right (x=58..88) and left (x=232..262) temporal fossae
    eroded_upper_skin = np.asarray(ndimage.binary_erosion(skin_b, iterations=2), dtype=bool)
    for side, cx_t, x_med_neg, x_lat_neg in [
        ("temporalis_r", 73.0, 96.0, 52.0),
        ("temporalis_l", 247.0, 224.0, 268.0),
    ]:
        ts = time.perf_counter()
        box_xy = [cx_t - 15.0, 108.0, cx_t + 15.0, 164.0]
        pts_t = (
            [[cx_t, 136.0], [x_med_neg, 136.0], [x_lat_neg, 136.0], [cx_t, 96.0], [cx_t, 176.0]],
            [1, 0, 0, 0, 0],
        )
        spec_t = MedSAM2PromptSpec(
            boxes={94: box_xy, 108: box_xy, 122: box_xy},
            points={94: pts_t, 108: pts_t, 122: pts_t},
            z_bounds=(88, 134),
            fusion_mode="mean",
            postprocess=True,
        )
        t_mask = segment_volume_medsam2(t1_u8, spec_t, precomputed_frames=frames_t1)
        t_mask = (t_mask > 0) & eroded_upper_skin & (~skull_b) & (~brain_mask.astype(bool))
        masks[side] = postprocess_binary_mask_3d(t_mask.astype(np.uint8), keep_largest_cc=True, fill_holes=True)
        timings[side] = round(time.perf_counter() - ts, 3)

    # ------------------------------------------------------------------
    # Assemble Non-Overlapping Multi-Label 3D Atlas (strictly 1 label per voxel)
    # ------------------------------------------------------------------
    atlas = np.zeros(t1_u8.shape, dtype=np.uint8)
    paint_order = [
        "skin_and_subcutis",
        "skull",
        "mandible",
        "tongue",
        "masseter_l",
        "masseter_r",
        "temporalis_l",
        "temporalis_r",
        "frontalis",
        "orbicularis_oris",
        "orbicularis_oculi_l",
        "orbicularis_oculi_r",
        "eyeball_l",
        "eyeball_r",
    ]
    for name in paint_order:
        atlas[masks[name] > 0] = TISSUE_LABEL_IDS[name]

    # Save multi-label atlas & per-tissue NIfTIs preserving exact unified affine
    atlas_img = sitk.GetImageFromArray(atlas)
    atlas_img.CopyInformation(t1_img)
    atlas_path = out_dir / f"{participant_id}_v15_multitissue_atlas.nii.gz"
    sitk.WriteImage(atlas_img, str(atlas_path))

    tissue_stats: dict[str, dict[str, Any]] = {}
    for name in paint_order:
        lid = TISSUE_LABEL_IDS[name]
        # Exclusive mask for non-skin tissues; full envelope for skin_and_subcutis
        m_eval = masks[name] if name == "skin_and_subcutis" else (atlas == lid).astype(np.uint8)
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

    # Soft-tissue depth checks (skin-to-skull distance along anterior midline & malar regions, mm)
    dist_to_skull_mm = np.asarray(
        ndimage.distance_transform_edt(~(skull_mask.astype(bool) | masks["mandible"].astype(bool)), sampling=(spacing[2], spacing[1], spacing[0])),
        dtype=np.float32,
    )
    skin_surface = skin_b & (~np.asarray(ndimage.binary_erosion(skin_b, iterations=1), dtype=bool))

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

    # Verify strict non-penetration: zero bone voxels outside skin envelope
    bone_outside_skin = int(np.sum((skull_mask.astype(bool) | masks["mandible"].astype(bool)) & (~skin_b)))

    # Inter-pupillary distance (Euclidean distance between eyeball centroids in mm)
    c_l = np.array(tissue_stats["eyeball_l"]["centroid_lps_mm"])
    c_r = np.array(tissue_stats["eyeball_r"]["centroid_lps_mm"])
    ipd_mm = round(float(np.linalg.norm(c_l - c_r)), 2) if (c_l.size == 3 and c_r.size == 3) else 0.0

    summary = {
        "participant_id": participant_id,
        "atlas_nifti": str(atlas_path),
        "n_tissues": len(paint_order),
        "total_runtime_s": round(time.perf_counter() - t0_all, 2),
        "bone_outside_skin_voxels": bone_outside_skin,
        "inter_pupillary_distance_mm": ipd_mm,
        "soft_tissue_depths_mm": soft_tissue_depths_mm,
        "bilateral_symmetry": bilateral_symmetry,
        "tissues": tissue_stats,
        "resolution_limitation_note": (
            "At 3T clinical voxel resolution (0.75x0.75x1.00 mm), volumetric organs "
            "(eyeballs, skull, mandible, tongue, masseter, temporalis, OOR) are directly resolved "
            "via MedSAM2 + multi-contrast MRI, whereas thin facial mimetic sheets (frontalis ~2 mm, "
            "OOC ~2-3 mm) are extracted via anatomically constrained bone-to-skin/periorbital priors."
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
        f"[OK] Segmented {summary['n_tissues']} v15 priority tissues in {summary['total_runtime_s']}s | "
        f"IPD={summary['inter_pupillary_distance_mm']} mm | bone_outside_skin={summary['bone_outside_skin_voxels']}"
    )
    print("Bilateral symmetry:", json.dumps(summary["bilateral_symmetry"], indent=2))
    print("Soft tissue depths:", json.dumps(summary["soft_tissue_depths_mm"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
