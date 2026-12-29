"""Modular 3D MedSAM2 volume segmentation CLI & library (`T7`, `T8`, `T9`).

Upgrades Jackie's `MedSAM2 Test Code.ipynb` with:
  - Cached RTX 5080 CUDA predictor & reusable video-frame tensors
  - Optional positive/negative point prompts alongside multi-slice boxes
  - Slice-range clamping (`z_min..z_max`) to stop out-of-organ propagation bleed
  - Configurable bidirectional logit fusion (`jackie_overwrite`, `mean`, `min`, `max`)
  - 3D morphological post-processing (largest connected component + hole filling)
  - Exact SimpleITK affine/spacing preservation (`CopyInformation`)
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy import ndimage

from src.medsam_segment import clip_box_xyxy, normalize_to_uint8

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MEDSAM2_CKPT = ROOT / "checkpoints" / "MedSAM2_latest.pt"
DEFAULT_MEDSAM2_CFG = "configs/sam2.1_hiera_t512.yaml"

FusionMode = Literal["jackie_overwrite", "mean", "min", "max"]

_PREDICTOR_CACHE: dict[tuple[str, str, str], Any] = {}


@dataclass
class MedSAM2PromptSpec:
    """Declarative multi-slice prompt & post-processing specification."""

    boxes: dict[int, list[float]] = field(default_factory=dict)
    points: dict[int, tuple[list[list[float]], list[int]]] = field(default_factory=dict)
    z_bounds: tuple[int, int] | None = None
    fusion_mode: FusionMode = "mean"
    logit_threshold: float = 0.0
    postprocess: bool = True
    keep_largest_cc: bool = True
    fill_holes: bool = True


def postprocess_binary_mask_3d(
    mask_u8: np.ndarray,
    keep_largest_cc: bool = True,
    fill_holes: bool = True,
) -> np.ndarray:
    """Clean a 3D binary mask: fill interior 2D/3D holes and keep largest connected component."""
    out = mask_u8.astype(bool)
    if not out.any():
        return np.zeros_like(mask_u8, dtype=np.uint8)

    if fill_holes:
        # Fill 2D holes per slice first (eliminates lens-like interior voids), then 3D cavities
        for z in range(out.shape[0]):
            if out[z].any():
                out[z] = ndimage.binary_fill_holes(out[z])
        out = np.asarray(ndimage.binary_fill_holes(out), dtype=bool)

    if keep_largest_cc:
        labeled, n_cc = ndimage.label(out)  # type: ignore[misc]
        if n_cc > 1:
            counts = np.bincount(np.asarray(labeled, dtype=np.int64).ravel())
            counts[0] = 0
            largest = int(np.argmax(counts))
            out = labeled == largest

    return out.astype(np.uint8)


def fuse_bidirectional_logits(
    fwd_logits: np.ndarray,
    fwd_seen: np.ndarray,
    rev_logits: np.ndarray,
    rev_seen: np.ndarray,
    mode: FusionMode,
    threshold: float = 0.0,
) -> np.ndarray:
    """Combine forward and reverse propagation logits cleanly across slices `(Z, H, W)`."""
    z_count, h, w = fwd_logits.shape
    mask = np.zeros((z_count, h, w), dtype=np.uint8)

    if mode == "jackie_overwrite":
        # Exact reproduction of Jackie's notebook Cell 10 (forward pass, then reverse pass overwrites)
        for z in range(z_count):
            if rev_seen[z]:
                mask[z] = (rev_logits[z] > threshold).astype(np.uint8)
            elif fwd_seen[z]:
                mask[z] = (fwd_logits[z] > threshold).astype(np.uint8)
        return mask

    for z in range(z_count):
        if fwd_seen[z] and rev_seen[z]:
            if mode == "mean":
                comb = 0.5 * (fwd_logits[z] + rev_logits[z])
            elif mode == "min":
                comb = np.minimum(fwd_logits[z], rev_logits[z])
            else:
                comb = np.maximum(fwd_logits[z], rev_logits[z])
            mask[z] = (comb > threshold).astype(np.uint8)
        elif fwd_seen[z]:
            mask[z] = (fwd_logits[z] > threshold).astype(np.uint8)
        elif rev_seen[z]:
            mask[z] = (rev_logits[z] > threshold).astype(np.uint8)
    return mask


def load_medsam2_predictor(
    checkpoint_path: Path | None = None,
    model_cfg: str = DEFAULT_MEDSAM2_CFG,
    device_str: str | None = None,
) -> tuple[Any, Any]:
    """Load and cache the Bowang Lab MedSAM2 3D predictor."""
    import torch
    from sam2.build_sam import build_sam2_video_predictor_npz  # type: ignore[import-not-found]

    ckpt = (checkpoint_path or DEFAULT_MEDSAM2_CKPT).resolve()
    if not ckpt.is_file():
        raise FileNotFoundError(f"MedSAM2 checkpoint not found: {ckpt}")
    dev = device_str or ("cuda" if torch.cuda.is_available() else "cpu")
    key = (str(ckpt), model_cfg, dev)
    if key not in _PREDICTOR_CACHE:
        predictor = build_sam2_video_predictor_npz(model_cfg, str(ckpt), device=dev)
        _PREDICTOR_CACHE[key] = predictor
    return _PREDICTOR_CACHE[key], torch.device(dev)


def prepare_medsam2_frames(vol_u8: np.ndarray, device: Any) -> Any:
    """Convert a `(Z, H, W)` uint8 MRI volume into a normalized `(Z, 3, 512, 512)` PyTorch tensor."""
    import torch
    from PIL import Image

    z_count = vol_u8.shape[0]
    resized = np.empty((z_count, 3, 512, 512), dtype=np.float32)
    for z in range(z_count):
        rgb = Image.fromarray(vol_u8[z]).convert("RGB").resize((512, 512), Image.Resampling.BILINEAR)
        resized[z] = np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1) / 255.0

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[None, :, None, None]
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[None, :, None, None]
    return torch.from_numpy((resized - mean) / std).to(device)


def segment_volume_medsam2(
    vol_u8: np.ndarray,
    spec: MedSAM2PromptSpec,
    checkpoint_path: Path | None = None,
    device_str: str | None = None,
    precomputed_frames: Any | None = None,
) -> np.ndarray:
    """Run bidirectional MedSAM2 propagation on a `(Z, H, W)` uint8 volume (optionally cropped to `z_bounds`)."""
    import torch

    if vol_u8.ndim != 3:
        raise ValueError(f"Expected 3D (Z, H, W) volume, got {vol_u8.shape}")
    z_total, h, w = vol_u8.shape

    if not spec.boxes and not spec.points:
        raise ValueError("MedSAM2PromptSpec requires at least one box or point prompt.")

    z0, z1 = spec.z_bounds if spec.z_bounds is not None else (0, z_total - 1)
    z0 = max(0, int(z0))
    z1 = min(z_total - 1, int(z1))
    if z1 < z0:
        raise ValueError(f"Invalid z_bounds ({z0}, {z1}) for volume Z={z_total}")

    predictor, device = load_medsam2_predictor(checkpoint_path=checkpoint_path, device_str=device_str)
    if precomputed_frames is not None:
        sub_frames = precomputed_frames[z0 : z1 + 1]
    else:
        sub_frames = prepare_medsam2_frames(vol_u8[z0 : z1 + 1], device=device)
    sub_z = z1 - z0 + 1

    def _apply_prompts(state: Any) -> None:
        prompt_slices = sorted(set(spec.boxes.keys()) | set(spec.points.keys()))
        for orig_z in prompt_slices:
            if not (z0 <= orig_z <= z1):
                continue
            local_z = orig_z - z0
            box_arr = clip_box_xyxy(spec.boxes[orig_z], width=w, height=h) if orig_z in spec.boxes else None
            pts_arr = None
            lbl_arr = None
            if orig_z in spec.points:
                pts_raw, lbl_raw = spec.points[orig_z]
                pts_arr = np.asarray(pts_raw, dtype=np.float32)
                lbl_arr = np.asarray(lbl_raw, dtype=np.int32)
            predictor.add_new_points_or_box(
                inference_state=state,
                frame_idx=local_z,
                obj_id=1,
                points=pts_arr,
                labels=lbl_arr,
                box=box_arr,
            )

    fwd_logits = np.full((sub_z, h, w), -10.0, dtype=np.float32)
    rev_logits = np.full((sub_z, h, w), -10.0, dtype=np.float32)
    fwd_seen = np.zeros(sub_z, dtype=bool)
    rev_seen = np.zeros(sub_z, dtype=bool)

    prompt_slices_in_bounds = [z - z0 for z in sorted(set(spec.boxes.keys()) | set(spec.points.keys())) if z0 <= z <= z1]
    if not prompt_slices_in_bounds:
        raise ValueError(f"No prompts fall inside z_bounds=({z0}, {z1}).")
    fwd_start = min(prompt_slices_in_bounds)
    rev_start = None if spec.fusion_mode == "jackie_overwrite" else max(prompt_slices_in_bounds)

    with torch.inference_mode():
        state = predictor.init_state(sub_frames, h, w)
        _apply_prompts(state)
        for frame_idx, _, mask_logits in predictor.propagate_in_video(state, start_frame_idx=fwd_start):
            if 0 <= frame_idx < sub_z:
                fwd_logits[frame_idx] = mask_logits[0].detach().cpu().numpy()[0]
                fwd_seen[frame_idx] = True

        predictor.reset_state(state)
        _apply_prompts(state)
        for frame_idx, _, mask_logits in predictor.propagate_in_video(
            state,
            start_frame_idx=rev_start,
            reverse=True,
        ):
            if 0 <= frame_idx < sub_z:
                rev_logits[frame_idx] = mask_logits[0].detach().cpu().numpy()[0]
                rev_seen[frame_idx] = True

    sub_mask = fuse_bidirectional_logits(
        fwd_logits=fwd_logits,
        fwd_seen=fwd_seen,
        rev_logits=rev_logits,
        rev_seen=rev_seen,
        mode=spec.fusion_mode,
        threshold=spec.logit_threshold,
    )

    if spec.postprocess:
        sub_mask = postprocess_binary_mask_3d(
            sub_mask,
            keep_largest_cc=spec.keep_largest_cc,
            fill_holes=spec.fill_holes,
        )

    full_mask = np.zeros((z_total, h, w), dtype=np.uint8)
    full_mask[z0 : z1 + 1] = sub_mask
    return full_mask


def compute_mask_geometry_stats(mask_u8: np.ndarray, spacing_xyz_mm: tuple[float, float, float]) -> dict[str, Any]:
    """Compute exact physical volume (`mm3`, `cm3`), surface area (`mm2`), sphericity, and interior holes."""
    from skimage.measure import marching_cubes, mesh_surface_area

    sx, sy, sz = (float(x) for x in spacing_xyz_mm)
    voxel_vol_mm3 = sx * sy * sz
    n_voxels = int(mask_u8.sum())
    vol_mm3 = n_voxels * voxel_vol_mm3
    vol_cm3 = vol_mm3 / 1000.0

    # Count 2D interior holes across slices
    hole_voxels = 0
    active_slices: list[int] = []
    for z in range(mask_u8.shape[0]):
        slc = mask_u8[z].astype(bool)
        if slc.any():
            active_slices.append(z)
            filled = ndimage.binary_fill_holes(slc)
            hole_voxels += int(np.sum(filled & (~slc)))

    area_mm2 = 0.0
    sphericity = 0.0
    if n_voxels > 10:
        padded = np.pad(mask_u8.astype(np.float32), 1, mode="constant", constant_values=0.0)
        verts, faces, _, _ = marching_cubes(padded, level=0.5, spacing=(sz, sy, sx))
        area_mm2 = float(mesh_surface_area(verts, faces))
        if area_mm2 > 1e-6:
            sphericity = float((np.pi ** (1.0 / 3.0)) * ((6.0 * vol_mm3) ** (2.0 / 3.0)) / area_mm2)

    return {
        "foreground_voxels": n_voxels,
        "volume_mm3": round(vol_mm3, 2),
        "volume_cm3": round(vol_cm3, 3),
        "surface_area_mm2": round(area_mm2, 2),
        "sphericity": round(sphericity, 4),
        "interior_hole_voxels": hole_voxels,
        "active_z_range": [active_slices[0], active_slices[-1]] if active_slices else [],
        "n_active_slices": len(active_slices),
    }


def main() -> int:
    import SimpleITK as sitk

    parser = argparse.ArgumentParser(description="Run 3D MedSAM2 segmentation from a JSON prompt spec (T7)")
    parser.add_argument("--nifti", type=Path, required=True)
    parser.add_argument("--prompt-json", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    args = parser.parse_args()

    raw = json.loads(args.prompt_json.read_text(encoding="utf-8"))
    boxes = {int(k): [float(v) for v in box] for k, box in raw.get("boxes", {}).items()}
    points = {int(k): (v["coords"], v["labels"]) for k, v in raw.get("points", {}).items()}
    zb = tuple(raw["z_bounds"]) if raw.get("z_bounds") is not None else None
    spec = MedSAM2PromptSpec(
        boxes=boxes,
        points=points,
        z_bounds=zb,  # type: ignore[arg-type]
        fusion_mode=raw.get("fusion_mode", "mean"),
        postprocess=bool(raw.get("postprocess", True)),
    )

    img = sitk.ReadImage(str(args.nifti))
    vol_u8 = normalize_to_uint8(sitk.GetArrayFromImage(img))
    mask_u8 = segment_volume_medsam2(vol_u8, spec, checkpoint_path=args.checkpoint)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    mask_img = sitk.GetImageFromArray(mask_u8)
    mask_img.CopyInformation(img)
    sitk.WriteImage(mask_img, str(args.out))

    stats = compute_mask_geometry_stats(mask_u8, img.GetSpacing())
    print(json.dumps({"out": str(args.out), **stats}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
