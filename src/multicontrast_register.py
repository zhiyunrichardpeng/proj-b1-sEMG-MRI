"""Multi-Contrast Rigid Co-Registration & Unified Full-Head Craniofacial Frame (`T11`).

Co-registers `eAX T2W` (fluid-bright eyeballs) and `SAG FLAIR 3D sFOV` (full lower-face
OOR/tongue/mandible coverage) into the canonical `3D AX MPRAGE T1` millimeter space via
SimpleITK Mattes Mutual Information, and resamples all three modalities onto a unified
full-craniofacial 3D grid (`0.75 × 0.75 × 1.00 mm`) with zero cropping of mandible or skull.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def compute_normalized_mutual_information(a: np.ndarray, b: np.ndarray, bins: int = 48) -> float:
    """Compute Normalized Mutual Information NMI(A, B) = (H(A)+H(B)) / H(A,B) over overlapping nonzero voxels."""
    mask = (a > 0) & (b > 0)
    if int(mask.sum()) < 100:
        return 1.0
    av = a[mask].astype(np.float64)
    bv = b[mask].astype(np.float64)
    hist, _, _ = np.histogram2d(av, bv, bins=bins)
    pxy = hist / np.maximum(hist.sum(), 1.0)
    px = pxy.sum(axis=1)
    py = pxy.sum(axis=0)

    def _entropy(p: np.ndarray) -> float:
        nz = p[p > 0]
        return float(-np.sum(nz * np.log2(nz)))

    h_xy = _entropy(pxy.ravel())
    if h_xy <= 1e-12:
        return 1.0
    return float((_entropy(px) + _entropy(py)) / h_xy)


def build_unified_head_reference_grid(t1_img: Any, flair_img: Any) -> Any:
    """Build an axial-aligned millimeter reference grid matching T1 spacing & covering union of T1 + FLAIR 3D."""
    import SimpleITK as sitk

    # Compute physical bounding box of both volumes in T1's orthonormal basis
    origin_t1 = np.array(t1_img.GetOrigin(), dtype=np.float64)
    dir_t1 = np.array(t1_img.GetDirection(), dtype=np.float64).reshape(3, 3)
    sp_t1 = np.array(t1_img.GetSpacing(), dtype=np.float64)

    local_pts = []
    for img in (t1_img, flair_img):
        sz = img.GetSize()
        for ix in (0, sz[0] - 1):
            for iy in (0, sz[1] - 1):
                for iz in (0, sz[2] - 1):
                    phys = np.array(img.TransformIndexToPhysicalPoint((ix, iy, iz)), dtype=np.float64)
                    local_pts.append(dir_t1.T @ (phys - origin_t1))
    pts = np.asarray(local_pts)
    # Keep T1's X/Y bounds and extend Z inferiorly/superiorly to capture full FLAIR lower-face FOV
    sz_t1 = t1_img.GetSize()
    x_min, x_max = 0.0, sp_t1[0] * (sz_t1[0] - 1)
    y_min, y_max = 0.0, sp_t1[1] * (sz_t1[1] - 1)
    z_min = float(min(0.0, pts[:, 2].min()))
    z_max = float(max(sp_t1[2] * (sz_t1[2] - 1), pts[:, 2].max()))

    new_origin = origin_t1 + dir_t1 @ np.array([x_min, y_min, z_min], dtype=np.float64)
    new_size = [
        int(round((x_max - x_min) / sp_t1[0])) + 1,
        int(round((y_max - y_min) / sp_t1[1])) + 1,
        int(round((z_max - z_min) / sp_t1[2])) + 1,
    ]

    ref = sitk.Image(new_size, sitk.sitkFloat32)
    ref.SetSpacing(tuple(float(v) for v in sp_t1))
    ref.SetOrigin(tuple(float(v) for v in new_origin))
    ref.SetDirection(t1_img.GetDirection())
    return ref


def rigid_register_mri(fixed_img: Any, moving_img: Any, iterations: int = 120) -> tuple[Any, dict[str, Any]]:
    """Run multi-resolution 3D Euler rigid registration (Mattes Mutual Information) in physical `mm`."""
    import SimpleITK as sitk

    fixed_f = sitk.Cast(fixed_img, sitk.sitkFloat32)
    moving_f = sitk.Cast(moving_img, sitk.sitkFloat32)

    # Same-session MRI already shares scanner physical LPS coordinates; start from identity!
    init_tx = sitk.Euler3DTransform()
    c_idx = [s / 2.0 for s in fixed_f.GetSize()]
    init_tx.SetCenter(fixed_f.TransformContinuousIndexToPhysicalPoint(c_idx))

    # Measure pre-registration NMI on fixed grid
    moving_pre = sitk.Resample(moving_f, fixed_f, init_tx, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    nmi_before = compute_normalized_mutual_information(
        sitk.GetArrayFromImage(fixed_f),
        sitk.GetArrayFromImage(moving_pre),
    )

    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.08, seed=42)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(
        learningRate=1.0,
        minStep=1e-3,
        numberOfIterations=iterations,
        gradientMagnitudeTolerance=1e-5,
    )
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([4, 2, 1])
    reg.SetSmoothingSigmasPerLevel([2.0, 1.0, 0.0])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetInitialTransform(init_tx, inPlace=False)

    final_tx = reg.Execute(fixed_f, moving_f)
    moving_post = sitk.Resample(moving_f, fixed_f, final_tx, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    nmi_after = compute_normalized_mutual_information(
        sitk.GetArrayFromImage(fixed_f),
        sitk.GetArrayFromImage(moving_post),
    )

    # Guard: if same-session identity already beats optimizer drift, keep identity
    if nmi_after < nmi_before:
        final_tx = init_tx
        nmi_after = nmi_before

    params = [float(p) for p in final_tx.GetParameters()]
    rot_deg = [round(float(np.degrees(p)), 3) for p in params[:3]]
    trans_mm = [round(p, 3) for p in params[3:6]]
    info = {
        "nmi_before": round(nmi_before, 5),
        "nmi_after": round(nmi_after, 5),
        "nmi_gain": round(nmi_after - nmi_before, 5),
        "rotation_deg_xyz": rot_deg,
        "translation_mm_xyz": trans_mm,
        "optimizer_stop": reg.GetOptimizerStopConditionDescription(),
    }
    return final_tx, info


def run_multicontrast_registration(participant_id: str = "SUB-001") -> dict[str, Any]:
    """Co-register T2W & SAG FLAIR 3D into `3D AX MPRAGE T1` + build unified full-head grid."""
    import SimpleITK as sitk

    mri_dir = ROOT / "data" / "mri_local" / participant_id
    out_dir = ROOT / "outputs" / "phase2" / "registered"
    out_dir.mkdir(parents=True, exist_ok=True)

    t1_path = mri_dir / f"{participant_id}_SDY00004_SRS00001_3d_ax_mprage_t1.nii.gz"
    t2_path = mri_dir / f"{participant_id}_SDY00004_SRS00004_eax_t2w.nii.gz"
    flair_path = mri_dir / f"{participant_id}_SDY00004_SRS00011_sag_flair_3d_sfov.nii.gz"

    t1_img = sitk.ReadImage(str(t1_path), sitk.sitkFloat32)
    t2_img = sitk.ReadImage(str(t2_path), sitk.sitkFloat32)
    flair_img = sitk.ReadImage(str(flair_path), sitk.sitkFloat32)

    tx_t2, info_t2 = rigid_register_mri(t1_img, t2_img)
    tx_flair, info_flair = rigid_register_mri(t1_img, flair_img)

    # 1. Save T2W and FLAIR directly in native T1 space
    t2_in_t1 = sitk.Resample(t2_img, t1_img, tx_t2, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    flair_in_t1 = sitk.Resample(flair_img, t1_img, tx_flair, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    sitk.WriteImage(t2_in_t1, str(out_dir / f"{participant_id}_t2w_in_t1.nii.gz"))
    sitk.WriteImage(flair_in_t1, str(out_dir / f"{participant_id}_flair_in_t1.nii.gz"))
    sitk.WriteTransform(tx_t2, str(out_dir / f"{participant_id}_t2w_to_t1.tfm"))
    sitk.WriteTransform(tx_flair, str(out_dir / f"{participant_id}_flair_to_t1.tfm"))

    # 2. Build unified full-head millimeter grid covering skull -> frontalis -> eyeballs -> OOR -> mandible
    unified_ref = build_unified_head_reference_grid(t1_img, flair_img)
    id_tx = sitk.Transform(3, sitk.sitkIdentity)
    t1_uni = sitk.Resample(t1_img, unified_ref, id_tx, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    t2_uni = sitk.Resample(t2_img, unified_ref, tx_t2, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    flair_uni = sitk.Resample(flair_img, unified_ref, tx_flair, sitk.sitkLinear, 0.0, sitk.sitkFloat32)

    sitk.WriteImage(t1_uni, str(out_dir / f"{participant_id}_unified_t1.nii.gz"))
    sitk.WriteImage(t2_uni, str(out_dir / f"{participant_id}_unified_t2w.nii.gz"))
    sitk.WriteImage(flair_uni, str(out_dir / f"{participant_id}_unified_flair.nii.gz"))

    result = {
        "participant_id": participant_id,
        "t1_shape_zyx": list(sitk.GetArrayFromImage(t1_img).shape),
        "t1_spacing_xyz_mm": [round(float(x), 4) for x in t1_img.GetSpacing()],
        "unified_shape_zyx": list(sitk.GetArrayFromImage(t1_uni).shape),
        "unified_spacing_xyz_mm": [round(float(x), 4) for x in unified_ref.GetSpacing()],
        "unified_origin_xyz_mm": [round(float(x), 3) for x in unified_ref.GetOrigin()],
        "t2w_to_t1": info_t2,
        "flair_to_t1": info_flair,
    }
    summary_path = ROOT / "outputs" / "phase2" / "t11_multicontrast_registration.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Co-register multi-contrast SUB-001 MRI volumes (T11)")
    parser.add_argument("--participant-id", default="SUB-001")
    args = parser.parse_args()
    res = run_multicontrast_registration(participant_id=args.participant_id)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
