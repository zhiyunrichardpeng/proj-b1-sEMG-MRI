"""GRACE UNETR and MRI-landmark partition of craniofacial bone on the unified LPS grid."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

XYZ = tuple[float, float, float]
GRACE_LABELS = {
    0: "bg", 1: "wm", 2: "gm", 3: "eyes", 4: "csf", 5: "air", 6: "blood",
    7: "cancellous_bone", 8: "cortical_bone", 9: "skin", 10: "fat", 11: "muscle",
}


def build_t1_flair_composite(t1_vol: np.ndarray, fl_vol: np.ndarray) -> np.ndarray:
    """Median-match FLAIR to inferior T1 overlap, preserving voids within covered T1 slices."""
    if t1_vol.ndim != 3 or t1_vol.shape != fl_vol.shape:
        raise ValueError("Expected T1 and FLAIR on one Z,Y,X grid")

    def normalize(vol: np.ndarray) -> np.ndarray:
        values = vol.astype(np.float32, copy=False)
        signal = values[values > 0]
        scale = max(float(np.percentile(signal, 99.5)), 1e-6) if signal.size else 1.0
        return np.clip(values / scale, 0.0, 1.0)

    t1, flair = normalize(t1_vol), normalize(fl_vol)
    support = t1.max(axis=(1, 2)) > 0
    if not support.any():
        return flair
    first = int(support.argmax())
    a, b = t1[first:first + 15], flair[first:first + 15]
    overlap = (a > 0.05) & (b > 0.05)
    if overlap.any():
        flair *= np.median(a[overlap]) / np.median(b[overlap])
        np.clip(flair, 0.0, 1.0, out=flair)
    t1[~support] = flair[~support]
    return t1


def _predict_ras_1mm(volume: np.ndarray, ckpt_path: Path) -> np.ndarray:
    import torch
    from monai.inferers.utils import sliding_window_inference
    from monai.networks.nets.unetr import UNETR
    from torch.amp.autocast_mode import autocast

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    window = (64, 64, 64)
    model = UNETR(
        in_channels=1, out_channels=12, img_size=window, feature_size=16, hidden_size=768,
        mlp_dim=3072, num_heads=12, norm_name="instance", res_block=True, dropout_rate=0.0,
    )
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state = {k.replace("module.", "", 1): v for k, v in state.items() if ".cross_attn." not in k}
    model.load_state_dict(state, strict=True)
    del state
    model.to(device).eval()
    inputs = torch.from_numpy(volume[None, None]).to(device)
    with torch.inference_mode(), autocast("cuda", enabled=device.type == "cuda"):
        logits = sliding_window_inference(inputs, window, sw_batch_size=16, predictor=model, overlap=0.7)
        if not isinstance(logits, torch.Tensor):
            raise TypeError("Expected a single GRACE logit tensor")
        return torch.argmax(logits, dim=1)[0].cpu().numpy().astype(np.uint8)


def run_grace_inference(
    comp_zyx_01: np.ndarray, spacing_xyz: XYZ, ckpt_path: Path, cache_path: Path | None = None, ref_img: Any = None,
) -> np.ndarray:
    """Return uint8 Z,Y,X labels. A matching native-grid cache needs neither MONAI nor a checkpoint."""
    import SimpleITK as sitk

    if comp_zyx_01.ndim != 3 or len(spacing_xyz) != 3 or not np.all(np.asarray(spacing_xyz) > 0):
        raise ValueError("Expected a Z,Y,X volume and positive X,Y,Z spacing in mm")
    if ref_img is not None and (
        ref_img.GetSize() != comp_zyx_01.shape[::-1] or not np.allclose(ref_img.GetSpacing(), spacing_xyz)
    ):
        raise ValueError("Reference geometry differs from the composite grid")
    if cache_path is not None and Path(cache_path).is_file():
        cached = sitk.ReadImage(str(cache_path))
        if cached.GetSize() == comp_zyx_01.shape[::-1] and (ref_img is None or cached.IsSameImageGeometryAs(ref_img)):
            return sitk.GetArrayFromImage(cached).astype(np.uint8, copy=False)

    # Flip both in-plane axes for RAS, transpose to XYZ, then undo both operations on the native grid.
    ras = comp_zyx_01[:, ::-1, ::-1].T
    isotropic = ndimage.zoom(ras, spacing_xyz, order=1, output=np.float32)
    prediction = _predict_ras_1mm(np.asarray(isotropic), ckpt_path)
    native = ndimage.zoom(prediction, np.divide(ras.shape, prediction.shape), order=0)
    labels = np.asarray(native).T[:, ::-1, ::-1].astype(np.uint8, copy=True)
    if cache_path is not None:
        out = sitk.GetImageFromArray(labels)
        if ref_img is None:
            out.SetSpacing(spacing_xyz)
        else:
            out.CopyInformation(ref_img)
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(out, str(cache_path))
    return labels


def _oral_roof(tongue_mask: np.ndarray, spacing_xyz: XYZ) -> np.ndarray:
    """Use the anterior tongue plane as the posterior limit of the chin exemption."""
    z, y, x = np.nonzero(tongue_mask)
    if not z.size:
        raise ValueError("Missing tongue anchor for mandibular roof exclusion")
    zz, yy, xx = np.ogrid[tuple(slice(n) for n in tongue_mask.shape)]
    mid_z = z.min() + 0.45 * np.ptp(z)
    return (zz > mid_z) & (yy >= y.min()) & (np.abs(xx - x.mean()) * spacing_xyz[0] <= 18.0)


def enforce_mandible_below_oral_roof(mand_mask: np.ndarray, tongue_mask: np.ndarray, spacing_xyz: XYZ) -> np.ndarray:
    return mand_mask.astype(bool) & ~_oral_roof(tongue_mask, spacing_xyz)


def _ball_mm(radius_mm: float, spacing_xyz: XYZ) -> np.ndarray:
    radii = np.floor(radius_mm / np.asarray(spacing_xyz[::-1])).astype(int)
    dz, dy, dx = np.ogrid[tuple(slice(-r, r + 1) for r in radii)]
    sx, sy, sz = spacing_xyz
    return (dz * sz)**2 + (dy * sy)**2 + (dx * sx)**2 <= radius_mm**2


def close_mm(mask: np.ndarray, radius_mm: float, spacing_xyz: XYZ) -> np.ndarray:
    """Extensive physical closing, including for a mask touching the edge of the acquisition."""
    footprint = _ball_mm(radius_mm, spacing_xyz)
    return mask | ndimage.binary_closing(mask, structure=footprint)


def _main_components(mask: np.ndarray, count: int) -> list[np.ndarray]:
    labels, n = ndimage.label(mask)  # type: ignore[misc]
    if n < count:
        raise ValueError(f"Expected at least {count} connected components")
    sizes = np.bincount(np.asarray(labels, dtype=np.int32).ravel())[1:]
    return [labels == i + 1 for i in np.argsort(sizes)[-count:]]


def globe_pair(eyes_mask: np.ndarray) -> np.ndarray:
    """Discard small isolated predictions before measuring the orbital bounds."""
    first, second = _main_components(eyes_mask, 2)
    return first | second


def split_grace_craniofacial_bones(
    bone_mask: np.ndarray, skin_mask: np.ndarray, eyes_mask: np.ndarray, tongue_mask: np.ndarray, spacing_xyz: XYZ,
) -> tuple[np.ndarray, np.ndarray]:
    """Split native bone by the tongue plane, lateral rami and orbital landmarks. All offsets are in mm."""
    if bone_mask.ndim != 3 or any(m.shape != bone_mask.shape for m in (skin_mask, eyes_mask, tongue_mask)):
        raise ValueError("All masks must share one Z,Y,X grid")
    sx, sy, sz = spacing_xyz
    if min(spacing_xyz) <= 0:
        raise ValueError("Expected positive X,Y,Z spacing in mm")
    eyes = _main_components(eyes_mask, 2)
    centers = sorted(float(np.nonzero(eye)[2].mean()) for eye in eyes)
    mid_x = sum(centers) / 2
    ez, ey, _ = np.nonzero(eyes[0] | eyes[1])
    tongue = tongue_mask.astype(bool, copy=False)
    tz, ty, _ = np.nonzero(tongue)
    if not tz.size:
        raise ValueError("Missing tongue anchor")
    zz, yy, xx = np.ogrid[tuple(slice(n) for n in bone_mask.shape)]
    lateral_mm = np.abs(xx - mid_x) * sx
    # Scale nominal adult orbital offsets for smaller heads. Tongue height sets the bite plane.
    scale = min(1.0, (centers[1] - centers[0]) * sx / 60.0)
    above_bite = zz > tz.min() + 0.78 * np.ptp(tz)
    below_eye_mm = (float(ez.min()) - zz) * sz
    behind_eye_mm = (yy - float(ey.max())) * sy
    below_base = below_eye_mm > 19.0 * scale
    below_joint = below_eye_mm > 14.0 * scale
    # The posterior neck starts just behind the tongue. Preserve the lateral condyles
    # up to the joint, and return posterior bone above the occipital base to the skull.
    behind_tongue_mm = (yy - float(ty.max())) * sy
    posterior = (behind_tongue_mm > 13.5 * scale) | (behind_eye_mm > 55.0 * scale)
    lateral = lateral_mm > 30.0 * scale
    neck = below_base & (posterior | (above_bite & (behind_tongue_mm > 0) & ~lateral))
    ramus = lateral & (behind_eye_mm >= 9.5 * scale) & ~posterior & below_joint & above_bite

    skin = skin_mask.astype(bool, copy=False)
    if min(spacing_xyz) <= 0.5:
        skin = np.asarray(ndimage.binary_erosion(skin, structure=_ball_mm(0.5, spacing_xyz)))
    allowed = skin & ~tongue & ~eyes[0] & ~eyes[1]
    bone = bone_mask.astype(bool, copy=False) & allowed
    # Anterior maxilla can extend laterally across the ramus threshold. Keep only
    # wings that continue posteriorly or out to the lateral mandibular angle.
    wings = bone & ramus
    seeds = wings & ((behind_eye_mm >= 22.5 * scale) | (lateral_mm >= 40.0 * scale))
    ascending = np.asarray(ndimage.binary_propagation(seeds, mask=wings), dtype=bool)
    jaw_region = (below_joint & ~above_bite & ~neck) | ascending
    skull_region = above_bite & ~jaw_region & ~neck
    skull = bone & skull_region
    # Repair small through-wall pores only around the vault and temples, never fill the cranium.
    vault = (zz >= ez.max()) | ((zz >= ez.min()) & (behind_eye_mm >= 0))
    skull |= close_mm(skull, 1.5, spacing_xyz) & vault & allowed & skull_region
    # A disconnected cap on a cut ramus is ambiguous at the joint. Exclude it
    # instead of bridging the joint or extending the jaw above its superior limit.
    parts, _ = ndimage.label(skull)  # type: ignore[misc]
    parts = np.asarray(parts, dtype=np.int32)
    volumes = np.bincount(parts.ravel()) * sx * sy * sz
    if len(volumes) < 2:
        raise ValueError("No cranial bone above the bite plane")
    keep = volumes >= 20.0 * scale**3
    at_joint = np.asarray(ndimage.binary_dilation(ascending), dtype=bool) & ~below_joint
    keep[np.unique(parts[at_joint])] = False
    keep[1 + np.argmax(volumes[1:])] = True
    keep[0] = False
    skull = keep[parts]

    jaw = enforce_mandible_below_oral_roof(bone & jaw_region, tongue, spacing_xyz)
    # Bridge short superior/inferior gaps in the body before selecting the connected arch.
    radius = int(2.0 / sz)
    vertical = np.ones((2 * radius + 1, 1, 1), dtype=bool)
    jaw |= np.asarray(ndimage.binary_closing(jaw, structure=vertical), dtype=bool) & ~above_bite
    jaw = close_mm(jaw, 2.0, spacing_xyz)
    jaw = enforce_mandible_below_oral_roof(jaw & (jaw_region | ramus) & allowed & ~skull, tongue, spacing_xyz)
    return skull, _main_components(jaw, 1)[0]
