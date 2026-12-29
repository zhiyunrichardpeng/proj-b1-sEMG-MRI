"""Deprecated Backward-Compatible sEMG Shim (`ADR-0004` — Upgraded in `T5`).

Retains `SEMGSessionBundle`, `build_placeholder_bundle`, and `evaluate_semg_alignment`
for ADR-0004 traceability and placeholder-contract tests, while routing non-placeholder
real sEMG bundles directly to `src.semg_metrics.evaluate_real_semg_alignment`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.semg_metrics import evaluate_real_semg_alignment


@dataclass(frozen=True)
class SEMGSessionBundle:
    """Canonical anonymized sEMG recording bundle (`ADR-0004`)."""

    participant_id: str
    expression_id: str
    sampling_rate_hz: float
    time_s: list[float]
    channels: dict[str, list[float]] = field(default_factory=dict)
    onset_times_s: dict[str, float] = field(default_factory=dict)
    is_placeholder: bool = True
    notes: str = "Deprecated shim — real MaM/Mimetic/MEFaM1 cohorts live in src/semg_datasets.py."


def build_placeholder_bundle(
    participant_id: str = "SUB-001",
    expression_id: str = "AU12",
    sampling_rate_hz: float = 2000.0,
) -> SEMGSessionBundle:
    """Create a schema-valid placeholder sEMG bundle explicitly marked `is_placeholder=True`."""
    return SEMGSessionBundle(
        participant_id=participant_id,
        expression_id=expression_id,
        sampling_rate_hz=float(sampling_rate_hz),
        time_s=[],
        channels={
            "frontalis": [],
            "orbicularis_oculi_l": [],
            "orbicularis_oculi_r": [],
            "orbicularis_oris": [],
            "zygomaticus_major_l": [],
            "masseter_deep": [],
        },
        onset_times_s={},
        is_placeholder=True,
    )


def evaluate_semg_alignment(
    bundle: SEMGSessionBundle,
    sim_time_s: list[float],
    sim_activations: dict[str, list[float]] | None = None,
) -> dict[str, Any]:
    """Compare simulated muscle activations against recorded sEMG (placeholder guard + live delegation)."""
    if bundle.is_placeholder or not bundle.time_s:
        return {
            "status": "placeholder_pending_teammate",
            "participant_id": bundle.participant_id,
            "expression_id": bundle.expression_id,
            "n_sim_frames": len(sim_time_s),
            "expected_channels": sorted(bundle.channels.keys()),
            "metrics": None,
            "message": "sEMG evaluation skipped honestly (ADR-0004 placeholder active; use src.semg_datasets for live cohorts).",
        }

    shared = sorted(set(bundle.channels.keys()) & set((sim_activations or {}).keys()))
    h_peak = {ch: float(max(bundle.channels[ch])) if bundle.channels[ch] else 0.0 for ch in shared}
    s_peak = {ch: float(max((sim_activations or {})[ch])) if (sim_activations or {})[ch] else 0.0 for ch in shared}
    metrics = evaluate_real_semg_alignment(h_peak, s_peak) if len(shared) >= 2 else {}
    return {
        "status": "ready_for_alignment",
        "participant_id": bundle.participant_id,
        "expression_id": bundle.expression_id,
        "n_sim_frames": len(sim_time_s),
        "shared_channels": shared,
        "metrics": metrics,
    }
