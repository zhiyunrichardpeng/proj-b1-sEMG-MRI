"""Phase 1 verification & self-contained report integrity tests (T3–T6)."""

from __future__ import annotations

import re
from pathlib import Path

from src.dynamic_mri_scout import OPEN_DYNAMIC_MRI_CATALOG, build_t5_manifest

ROOT = Path(__file__).resolve().parents[1]


def test_dynamic_mri_catalog_has_open_access_primary(tmp_path: Path) -> None:
    manifest = build_t5_manifest(out_path=tmp_path / "t5_test.json")
    assert len(OPEN_DYNAMIC_MRI_CATALOG) >= 3
    assert manifest["recommended_phase5_primary"] == "usc_75speaker_rtmri"
    assert manifest["semg_placeholder_verification"]["status"] == "placeholder_pending_teammate"


def test_phase1_report_assets_exist_if_generated() -> None:
    report = ROOT / "phase_report" / "phase1_report.html"
    if not report.is_file():
        return
    text = report.read_text(encoding="utf-8")
    assert "Non-Re-Identification" in text
    assert "SUB-001" in text
    imgs = re.findall(r'<img\s+[^>]*src="([^"]+)"', text)
    assert imgs, "phase1_report.html should embed visual QC figures"
    for rel_src in imgs:
        asset = report.parent / rel_src
        assert asset.is_file() and asset.stat().st_size > 1000, f"Missing/empty report asset: {rel_src}"
