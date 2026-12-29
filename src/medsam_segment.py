"""Modular 2D MedSAM inference CLI & library refactored from Jackie's baseline (`T7`).

Preserves exact SimpleITK physical metadata (spacing, origin, direction) when
saving NIfTI outputs and avoids all hardcoded personal file paths.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MEDSAM_CKPT = ROOT / "checkpoints" / "medsam_vit_b.pth"

_MODEL_CACHE: dict[tuple[str, str], Any] = {}


def normalize_to_uint8(volume: np.ndarray, p_low: float = 1.0, p_high: float = 99.0) -> np.ndarray:
    """Percentile-normalize an MRI slice or 3D volume to `[0, 255]` uint8."""
    arr = volume.astype(np.float32)
    lo, hi = np.percentile(arr, [p_low, p_high])
    if hi <= lo:
        return np.zeros(arr.shape, dtype=np.uint8)
    scaled = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    return (scaled * 255.0).astype(np.uint8)


def clip_box_xyxy(box: list[float] | np.ndarray, width: int, height: int) -> np.ndarray:
    """Validate and clip an `[x_min, y_min, x_max, y_max]` box to image bounds."""
    b = np.asarray(box, dtype=np.float32).reshape(4).copy()
    b[0] = float(np.clip(b[0], 0, width - 1))
    b[2] = float(np.clip(b[2], 0, width - 1))
    b[1] = float(np.clip(b[1], 0, height - 1))
    b[3] = float(np.clip(b[3], 0, height - 1))
    if b[2] <= b[0] or b[3] <= b[1]:
        raise ValueError(f"Degenerate bounding box after clipping: {b.tolist()} for (H={height}, W={width})")
    return b


def load_medsam_model(checkpoint_path: Path | None = None, device_str: str | None = None) -> tuple[Any, Any]:
    """Load and cache the ViT-B MedSAM model on CUDA (if available) or CPU."""
    import torch
    from segment_anything import sam_model_registry  # type: ignore[import-not-found]

    ckpt = (checkpoint_path or DEFAULT_MEDSAM_CKPT).resolve()
    if not ckpt.is_file():
        raise FileNotFoundError(f"MedSAM checkpoint not found: {ckpt}")
    dev = device_str or ("cuda:0" if torch.cuda.is_available() else "cpu")
    key = (str(ckpt), dev)
    if key not in _MODEL_CACHE:
        model = sam_model_registry["vit_b"](checkpoint=str(ckpt))
        model = model.to(torch.device(dev)).eval()
        _MODEL_CACHE[key] = model
    return _MODEL_CACHE[key], torch.device(dev)


def segment_slice_medsam(
    slice_u8: np.ndarray,
    box_xyxy: list[float] | np.ndarray,
    checkpoint_path: Path | None = None,
    device_str: str | None = None,
    threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Run 2D MedSAM inference on a single uint8 grayscale slice.

    Returns `(binary_mask_u8, prob_map_f32)` of shape `(H, W)`.
    """
    import torch
    import torch.nn.functional as F
    from PIL import Image

    if slice_u8.ndim != 2:
        raise ValueError(f"Expected 2D slice, got shape {slice_u8.shape}")
    h, w = slice_u8.shape
    box = clip_box_xyxy(box_xyxy, width=w, height=h)

    model, device = load_medsam_model(checkpoint_path=checkpoint_path, device_str=device_str)

    rgb_1024 = np.asarray(
        Image.fromarray(slice_u8).convert("RGB").resize((1024, 1024), Image.Resampling.BICUBIC),
        dtype=np.float32,
    )
    mn, mx = float(rgb_1024.min()), float(rgb_1024.max())
    rgb_norm = (rgb_1024 - mn) / (mx - mn + 1e-8)
    img_tensor = torch.from_numpy(rgb_norm).permute(2, 0, 1).unsqueeze(0).to(device)

    scale = np.array([w, h, w, h], dtype=np.float32)
    box_1024 = (box / scale) * 1024.0
    box_tensor = torch.as_tensor(box_1024, dtype=torch.float32, device=device).reshape(1, 1, 4)

    with torch.no_grad():
        image_embedding = model.image_encoder(img_tensor)
        sparse_emb, dense_emb = model.prompt_encoder(points=None, boxes=box_tensor, masks=None)
        low_res_logits, _ = model.mask_decoder(
            image_embeddings=image_embedding,
            image_pe=model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_emb,
            dense_prompt_embeddings=dense_emb,
            multimask_output=False,
        )
        probs = torch.sigmoid(low_res_logits)
        probs = F.interpolate(probs, size=(h, w), mode="bilinear", align_corners=False)
        prob_np = probs.squeeze().detach().cpu().numpy().astype(np.float32)

    mask_u8 = (prob_np > threshold).astype(np.uint8)
    return mask_u8, prob_np


def segment_nifti_slice_to_file(
    nifti_path: Path,
    slice_index: int,
    box_xyxy: list[float],
    out_mask_path: Path,
    checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    """Segment one slice of a 3D NIfTI volume with 2D MedSAM and save an affine-preserving NIfTI mask."""
    import SimpleITK as sitk

    img = sitk.ReadImage(str(nifti_path))
    vol = sitk.GetArrayFromImage(img)
    if not (0 <= slice_index < vol.shape[0]):
        raise IndexError(f"slice_index={slice_index} out of bounds for Z={vol.shape[0]}")

    vol_u8 = normalize_to_uint8(vol)
    mask_2d, _ = segment_slice_medsam(vol_u8[slice_index], box_xyxy, checkpoint_path=checkpoint_path)

    mask_3d = np.zeros_like(vol, dtype=np.uint8)
    mask_3d[slice_index] = mask_2d

    out_mask_path.parent.mkdir(parents=True, exist_ok=True)
    mask_img = sitk.GetImageFromArray(mask_3d)
    mask_img.CopyInformation(img)
    sitk.WriteImage(mask_img, str(out_mask_path))

    sx, sy, sz = img.GetSpacing()
    area_mm2 = float(mask_2d.sum()) * float(sx * sy)
    return {
        "nifti_in": str(nifti_path),
        "nifti_out": str(out_mask_path),
        "slice_index": int(slice_index),
        "box_xyxy": [float(v) for v in box_xyxy],
        "foreground_pixels": int(mask_2d.sum()),
        "slice_area_mm2": round(area_mm2, 2),
        "spacing_xyz_mm": [float(sx), float(sy), float(sz)],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 2D MedSAM on one NIfTI slice (T7)")
    parser.add_argument("--nifti", type=Path, required=True)
    parser.add_argument("--slice", type=int, required=True)
    parser.add_argument("--box", type=float, nargs=4, required=True, metavar=("X1", "Y1", "X2", "Y2"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    args = parser.parse_args()

    res = segment_nifti_slice_to_file(
        nifti_path=args.nifti,
        slice_index=args.slice,
        box_xyxy=list(args.box),
        out_mask_path=args.out,
        checkpoint_path=args.checkpoint,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
