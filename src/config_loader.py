"""Config loader & validator for Project B1 (`configs/mri_biomechanics_params.yaml`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = ROOT / "configs" / "mri_biomechanics_params.yaml"


def load_mri_biomechanics_params(config_path: Path | None = None) -> dict[str, Any]:
    """Load and minimally validate the cited MRI & craniofacial biomechanics config."""
    path = config_path or DEFAULT_CONFIG_PATH
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(raw).__name__}")

    required_sections = (
        "project",
        "ethics_and_privacy",
        "mri_sequences_sub001",
        "priority_tissues_v15",
        "sota_baselines",
        "semg_placeholder",
    )
    missing = [s for s in required_sections if s not in raw]
    if missing:
        raise KeyError(f"Missing required config sections in {path}: {missing}")

    return raw


def get_priority_tissue_names(cfg: dict[str, Any], tier: int | None = None) -> list[str]:
    """Return priority tissue keys from Maya v15 mapping, optionally filtered by tier."""
    tissues = cfg["priority_tissues_v15"]
    if tier is None:
        return list(tissues.keys())
    return [name for name, spec in tissues.items() if int(spec.get("tier", 99)) == tier]


def is_valid_participant_id(participant_id: str, cfg: dict[str, Any]) -> bool:
    """Enforce SFU REB anonymized participant ID format (`SUB-001`, etc.)."""
    prefix = str(cfg["ethics_and_privacy"].get("id_prefix", "SUB-"))
    if not participant_id.startswith(prefix):
        return False
    suffix = participant_id[len(prefix) :]
    return suffix.isdigit() and len(suffix) >= 3
