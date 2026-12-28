"""Contract tests for the sEMG placeholder interface (`ADR-0004`)."""

from __future__ import annotations

from src.semg_placeholder import build_placeholder_bundle, evaluate_semg_alignment


def test_semg_placeholder_reports_honest_pending_status() -> None:
    bundle = build_placeholder_bundle(participant_id="SUB-001", expression_id="AU12")
    assert bundle.is_placeholder is True
    assert bundle.participant_id == "SUB-001"
    assert "orbicularis_oris" in bundle.channels
    assert "frontalis" in bundle.channels

    result = evaluate_semg_alignment(bundle, sim_time_s=[0.0, 0.25, 0.5])
    assert result["status"] == "placeholder_pending_teammate"
    assert result["metrics"] is None
    assert result["n_sim_frames"] == 3
