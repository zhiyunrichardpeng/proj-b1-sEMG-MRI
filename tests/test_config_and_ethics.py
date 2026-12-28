"""Config schema, SFU REB ethics, Maya v15 tissue priority, and SOTA baseline tests."""

from __future__ import annotations

from pathlib import Path

from src.config_loader import (
    get_priority_tissue_names,
    is_valid_participant_id,
    load_mri_biomechanics_params,
)

ROOT = Path(__file__).resolve().parents[1]


def test_sfu_reb_ethics_and_anonymization_policy() -> None:
    cfg = load_mri_biomechanics_params()
    ethics = cfg["ethics_and_privacy"]

    assert "SFU" in ethics["board"]
    assert ethics["require_phi_stripping"] is True
    assert ethics["require_non_reidentification_notice"] is True
    assert "MUST NOT attempt" in ethics["non_reidentification_notice"]

    for excluded in ("SDY00000", "SDY00001", "SDY00002"):
        assert excluded in ethics["excluded_dicom_studies"]

    assert is_valid_participant_id("SUB-001", cfg)
    assert is_valid_participant_id("SUB-042", cfg)
    assert not is_valid_participant_id("JohnDoe", cfg)
    assert not is_valid_participant_id("patient_04", cfg)

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "Non-Re-Identification" in readme
    assert "SFU" in readme


def test_v15_priority_tissues_and_citations() -> None:
    cfg = load_mri_biomechanics_params()
    tier1 = set(get_priority_tissue_names(cfg, tier=1))
    for required in (
        "orbicularis_oris",
        "orbicularis_oculi_l",
        "orbicularis_oculi_r",
        "frontalis",
        "skull",
        "mandible",
        "eyeball_l",
        "eyeball_r",
        "skin_and_subcutis",
    ):
        assert required in tier1, f"Tier-1 v15 priority tissue missing: {required}"

    for name, spec in cfg["priority_tissues_v15"].items():
        assert spec.get("citation"), f"Tissue {name} missing literature citation"


def test_sota_baselines_cover_all_three_paradigms() -> None:
    cfg = load_mri_biomechanics_params()
    sota = cfg["sota_baselines"]
    for paradigm in ("physics_based", "kinematics_based", "learning_based"):
        assert len(sota[paradigm]) >= 3, f"Expected >= 3 baselines in {paradigm}"
