"""Phase 1 verification & self-contained report integrity tests (T3–T6)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from unittest.mock import patch

from src.build_phase1_report import build_phase1_html
from src.dynamic_mri_scout import OPEN_DYNAMIC_MRI_CATALOG, build_t5_manifest

ROOT = Path(__file__).resolve().parents[1]


def test_dynamic_mri_catalog_has_open_access_primary(tmp_path: Path) -> None:
    manifest = build_t5_manifest(out_path=tmp_path / "t5_test.json")
    assert len(OPEN_DYNAMIC_MRI_CATALOG) >= 3
    assert manifest["recommended_phase5_primary"] == "usc_75speaker_rtmri"
    assert manifest["semg_placeholder_verification"]["status"] == "placeholder_pending_teammate"


def test_phase1_cohort_guidance() -> None:
    for cohort in OPEN_DYNAMIC_MRI_CATALOG:
        for key in ("when_used", "how_used", "for_what"):
            assert cohort[key].strip()

    counts = dict.fromkeys(("skull_verts", "skin_tris", "oor_tris", "jaw_tris", "named_anatomical_meshes"), 0)
    summary = {"tiers": {"tier_a": [], "tier_b": []}, "static_counts": counts, "skull_bbox_mm": []}
    with patch("src.build_phase1_report.ROOT") as root:
        path = root.__truediv__.return_value
        path.__truediv__.return_value = path
        path.is_file.return_value = False
        path.read_text.side_effect = [
            json.dumps({"series": [], "n_exported_series": 0, "excluded_studies": []}),
            json.dumps({"c7_summary": summary}),
            json.dumps({"open_dynamic_mri_datasets": OPEN_DYNAMIC_MRI_CATALOG}),
        ]
        build_phase1_html()
        doc = path.write_text.call_args.args[0]
    for heading in ("When Used (Phase / Task)", "How We Use It", "For What (Validation Purpose)"):
        assert f"<th>{heading}</th>" in doc
    assert 'href="dynamic_mri_viewer.html"' in doc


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
