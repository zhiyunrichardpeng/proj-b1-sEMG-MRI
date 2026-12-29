"""Unit & invariant tests for Phase 2 MedSAM/MedSAM2 and multi-contrast registration (T7–T11)."""

from __future__ import annotations

import numpy as np

from src.medsam2_segment import (
    compute_mask_geometry_stats,
    fuse_bidirectional_logits,
    postprocess_binary_mask_3d,
)
from src.medsam_segment import clip_box_xyxy, normalize_to_uint8
from src.multicontrast_register import compute_normalized_mutual_information


def test_normalize_and_box_clipping() -> None:
    arr = np.linspace(0.0, 1000.0, 64 * 64, dtype=np.float32).reshape(64, 64)
    u8 = normalize_to_uint8(arr)
    assert u8.dtype == np.uint8
    assert int(u8.min()) == 0
    assert int(u8.max()) == 255

    box = clip_box_xyxy([-10, 5, 999, 50], width=64, height=64)
    assert box.tolist() == [0.0, 5.0, 63.0, 50.0]


def test_bidirectional_fusion_and_postprocess_eliminates_holes_and_bleed() -> None:
    # Build synthetic sphere with a lens-like interior hole + stray disconnected bleed blob
    z, h, w = 20, 48, 48
    zz, yy, xx = np.ogrid[:z, :h, :w]
    sphere = ((zz - 10) ** 2 + (yy - 24) ** 2 + (xx - 24) ** 2) <= 7**2
    hole = ((zz - 10) ** 2 + (yy - 24) ** 2 + (xx - 24) ** 2) <= 2**2
    stray = ((zz - 2) ** 2 + (yy - 6) ** 2 + (xx - 6) ** 2) <= 2**2

    raw_mask = (sphere & (~hole) | stray).astype(np.uint8)
    raw_stats = compute_mask_geometry_stats(raw_mask, (1.0, 1.0, 1.0))
    assert raw_stats["interior_hole_voxels"] > 0

    clean = postprocess_binary_mask_3d(raw_mask, keep_largest_cc=True, fill_holes=True)
    clean_stats = compute_mask_geometry_stats(clean, (1.0, 1.0, 1.0))
    assert clean_stats["interior_hole_voxels"] == 0
    assert int(clean[2, 6, 6]) == 0  # stray blob removed
    assert clean_stats["sphericity"] > 0.85

    # Verify min fusion blocks one-sided forward bleed while jackie_overwrite preserves it
    fwd = np.full((6, 16, 16), -2.0, dtype=np.float32)
    rev = np.full((6, 16, 16), -2.0, dtype=np.float32)
    fwd[2:5, 4:10, 4:10] = 3.0  # forward leaks onto slice 4
    rev[1:4, 4:10, 4:10] = 3.0  # reverse leaks onto slice 1
    seen = np.ones(6, dtype=bool)
    min_mask = fuse_bidirectional_logits(fwd, seen, rev, seen, mode="min")
    assert int(min_mask[1].sum()) == 0
    assert int(min_mask[4].sum()) == 0
    assert int(min_mask[2].sum()) == 36
    assert int(min_mask[3].sum()) == 36


def test_nmi_peaks_for_aligned_images() -> None:
    rng = np.random.default_rng(0)
    a = np.zeros((32, 32), dtype=np.float32)
    a[6:26, 6:26] = rng.uniform(10.0, 100.0, size=(20, 20))
    b_aligned = 2.0 * a + 5.0
    b_shifted = np.roll(b_aligned, shift=7, axis=1)
    assert compute_normalized_mutual_information(a, b_aligned) > compute_normalized_mutual_information(a, b_shifted)
