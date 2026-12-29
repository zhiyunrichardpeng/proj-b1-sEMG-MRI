"""Unit & anti-hallucination tests for Phase 3 multi-tissue atlas, SOTA metrics, and conformal tet meshing."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from src.phase3_mesh_and_qa import build_conformal_tet_mesh_from_atlas, reconstruct_tissue_surface_mm
from src.phase3_multitissue_segment import compute_bilateral_asymmetry_pct
from src.phase3_sota_seg_benchmark import compute_segmentation_metrics_mm

ROOT = Path(__file__).resolve().parents[1]


def test_segmentation_metrics_identity_and_shift() -> None:
    m = np.zeros((16, 24, 24), dtype=np.uint8)
    m[4:12, 6:18, 6:18] = 1
    same = compute_segmentation_metrics_mm(m, m, (1.0, 1.0, 1.0))
    assert same["dice"] == 1.0
    assert same["iou"] == 1.0
    assert same["hd95_mm"] == 0.0
    assert same["assd_mm"] == 0.0

    shifted = np.roll(m, shift=2, axis=2)
    diff = compute_segmentation_metrics_mm(shifted, m, (1.0, 1.0, 1.0))
    assert 0.5 < diff["dice"] < 1.0
    assert diff["hd95_mm"] == 2.0


def test_surface_and_conformal_tet_mesh_invariants() -> None:
    atlas = np.zeros((12, 12, 12), dtype=np.uint8)
    atlas[2:10, 2:10, 2:10] = 1
    atlas[4:8, 4:8, 4:8] = 2

    mesh, st = reconstruct_tissue_surface_mm((atlas > 0).astype(np.uint8), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), (1, 0, 0, 0, 1, 0, 0, 0, 1), smooth_iters=2)
    assert st["is_watertight"] is True
    assert st["degenerate_faces"] == 0
    assert len(mesh.faces) > 20

    pts, tets, labels, tst = build_conformal_tet_mesh_from_atlas(
        atlas, (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), (1, 0, 0, 0, 1, 0, 0, 0, 1), stride_xyz=(1, 1, 1)
    )
    assert len(pts) > 0
    assert len(tets) == 5 * int((atlas > 0).sum())
    assert tst["n_inverted_tets"] == 0
    assert tst["positive_jacobian_pct"] == 100.0
    assert tst["n_tissue_domains"] == 2
    assert set(np.unique(labels).tolist()) == {1, 2}


def test_bilateral_asymmetry_formula() -> None:
    assert compute_bilateral_asymmetry_pct(7.0, 7.0) == 0.0
    assert abs(compute_bilateral_asymmetry_pct(7.35, 6.65) - 10.0) < 1e-6


def test_phase2_and_phase3_reports_self_contained_if_present() -> None:
    for rname in ("phase2_report.html", "phase3_report.html"):
        report = ROOT / "phase_report" / rname
        if not report.is_file():
            continue
        text = report.read_text(encoding="utf-8")
        assert "Non-Re-Identification" in text
        imgs = re.findall(r'<img\s+[^>]*src="([^"]+)"', text)
        assert imgs, f"{rname} missing embedded figures"
        for rel_src in imgs:
            asset = report.parent / rel_src
            assert asset.is_file() and asset.stat().st_size > 1000, f"Missing/empty asset {rel_src} in {rname}"
