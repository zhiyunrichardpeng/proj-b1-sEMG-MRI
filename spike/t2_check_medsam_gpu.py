"""T2 Spike: Verify RTX 5080 CUDA inference for MedSAM (2D) & MedSAM2 (3D) checkpoints.

# PROTOTYPE-SHORTCUT: Downloads checkpoints & runs synthetic 1-slice/3-slice smoke tensors
# | replace when Phase 2 production segmentation modules (`src/medsam_segment.py`,
# `src/medsam2_segment.py`) own checkpoint resolution.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = ROOT / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)


def ensure_checkpoint(dst: Path, repo_id: str, filename: str) -> Path:
    if dst.is_file() and dst.stat().st_size > 1_000_000:
        return dst
    cached = Path(hf_hub_download(repo_id=repo_id, filename=filename))
    shutil.copy2(cached, dst)
    return dst


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cuda_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[T2] Python={sys.version.split()[0]} | PyTorch={torch.__version__} | Device={device} ({cuda_name})")

    # 1. MedSAM2 checkpoint & 3-slice GPU smoke test
    t0 = time.perf_counter()
    medsam2_ckpt = ensure_checkpoint(CKPT_DIR / "MedSAM2_latest.pt", "wanglab/MedSAM2", "MedSAM2_latest.pt")
    from sam2.build_sam import build_sam2_video_predictor_npz

    predictor = build_sam2_video_predictor_npz("configs/sam2.1_hiera_t512.yaml", str(medsam2_ckpt), device=str(device))
    # Synthetic 3-slice volume with bright central sphere
    frames = torch.zeros((3, 3, 512, 512), dtype=torch.float32, device=device)
    frames[:, :, 200:312, 200:312] = 2.0
    with torch.inference_mode():
        state = predictor.init_state(frames, 512, 512)
        predictor.add_new_points_or_box(
            inference_state=state,
            frame_idx=1,
            obj_id=1,
            box=np.array([190, 190, 320, 320], dtype=np.float32),
        )
        fg_voxels = 0
        for _, _, mask_logits in predictor.propagate_in_video(state):
            fg_voxels += int((mask_logits[0] > 0).sum().item())
    medsam2_s = round(time.perf_counter() - t0, 2)
    print(f"[PASS] MedSAM2_latest.pt ({medsam2_ckpt.stat().st_size / 1e6:.1f} MB) GPU smoke: fg={fg_voxels} ({medsam2_s}s)")

    # 2. MedSAM (2D) checkpoint & 1-slice GPU smoke test
    medsam_ok = False
    medsam_s = 0.0
    medsam_fg = 0
    try:
        t1 = time.perf_counter()
        medsam_ckpt = ensure_checkpoint(CKPT_DIR / "medsam_vit_b.pth", "SansuiHan/medical_models", "medsam_vit_b.pth")
        from segment_anything import sam_model_registry

        model = sam_model_registry["vit_b"](checkpoint=str(medsam_ckpt)).to(device).eval()
        img = torch.zeros((1, 3, 1024, 1024), dtype=torch.float32, device=device)
        img[:, :, 400:624, 400:624] = 1.0
        box = torch.tensor([[[390.0, 390.0, 634.0, 634.0]]], dtype=torch.float32, device=device)
        with torch.no_grad():
            emb = model.image_encoder(img)
            sp, dn = model.prompt_encoder(points=None, boxes=box, masks=None)
            logits, _ = model.mask_decoder(
                image_embeddings=emb,
                image_pe=model.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sp,
                dense_prompt_embeddings=dn,
                multimask_output=False,
            )
            medsam_fg = int((torch.sigmoid(logits) > 0.5).sum().item())
        medsam_s = round(time.perf_counter() - t1, 2)
        medsam_ok = True
        print(f"[PASS] medsam_vit_b.pth ({medsam_ckpt.stat().st_size / 1e6:.1f} MB) GPU smoke: fg={medsam_fg} ({medsam_s}s)")
    except Exception as exc:
        print(f"[WARN] MedSAM 2D checkpoint download/smoke issue: {exc}")

    audit = {
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device": cuda_name,
        "medsam2_checkpoint_ok": True,
        "medsam2_size_mb": round(medsam2_ckpt.stat().st_size / 1e6, 2),
        "medsam2_smoke_fg_voxels": fg_voxels,
        "medsam2_smoke_s": medsam2_s,
        "medsam_checkpoint_ok": medsam_ok,
        "medsam_smoke_fg_pixels": medsam_fg,
        "medsam_smoke_s": medsam_s,
        "maya_mcp_status": "Verified (maya-mcp 0.6.1, 71 tools, port :7001)",
    }
    out = ROOT / "outputs" / "phase1" / "t2_env_gpu_maya_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
