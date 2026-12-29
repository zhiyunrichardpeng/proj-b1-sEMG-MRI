"""Open-Access Dynamic Facial MRI Scout & Manifest Builder (`T5`).

Documents public dynamic/real-time facial & vocal-tract MRI cohorts for Phase 5
dynamic soft-tissue kinematics validation (complementing our static multi-contrast
SUB-001 3D T1/T2 structural archive) and validates the sEMG placeholder boundary.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.config_loader import load_mri_biomechanics_params
from src.semg_placeholder import build_placeholder_bundle, evaluate_semg_alignment

ROOT = Path(__file__).resolve().parents[1]

OPEN_DYNAMIC_MRI_CATALOG: list[dict[str, Any]] = [
    {
        "id": "usc_75speaker_rtmri",
        "name": "USC 75-Speaker Speech Production Real-Time MRI Dataset",
        "citation": "Lim et al. (2021), Scientific Data 8:187, DOI: 10.1038/s41597-021-00976-x",
        "url": "https://figshare.com/articles/dataset/A_multispeaker_dataset_of_raw_and_reconstructed_speech_production_real-time_MRI_video_and_3D_volumetric_images/13725546",
        "modality": "2D mid-sagittal rtMRI (83.28 fps, 2.4x2.4 mm) + 3D static vocal-tract MRI",
        "anatomy_overlap_v15": ["orbicularis_oris", "tongue", "mandible", "lips", "velum"],
        "c7_sequence_overlap": ["phoneme_AA", "phoneme_EH", "phoneme_N", "AU25", "AU22"],
        "license": "CC BY 4.0 (Open Access)",
        "when_used": "Phase 5 T25–T26 and T29, before T36",
        "how_used": (
            "Segment mid-sagittal frames and track lip (OOR proxy), tongue and mandible motion with DIR. "
            "Normalize time and displacement for comparison with matching C7 Ziva FEM phonemes."
        ),
        "for_what": "Test whether C7 reproduces speech motion timing and range across speakers.",
        "phase5_role": "Primary open-access dynamic soft-tissue & OOR/tongue/jaw kinematics benchmark",
    },
    {
        "id": "usc_timit_rtmri",
        "name": "USC-TIMIT Real-Time MRI & EMA Database",
        "citation": "Narayanan et al. (2014), JASA 136(3):1307-1311",
        "url": "https://sail.usc.edu/span/usc-timit/",
        "modality": "2D sagittal rtMRI (23.18 fps) + separate-session EMA articulatory sensors (4 speakers)",
        "anatomy_overlap_v15": ["orbicularis_oris", "tongue", "mandible"],
        "c7_sequence_overlap": ["phoneme_AA", "phoneme_EH", "phoneme_N"],
        "license": "Academic Research Agreement",
        "when_used": "Phase 5 T26 and T29, before T36",
        "how_used": (
            "Align matching utterances by phoneme and compare DIR lip and tongue trajectories "
            "with time-normalized EMA sensor traces."
        ),
        "for_what": "Flag possible tracking errors using an independent measure of articulator motion.",
        "phase5_role": "Secondary cross-modality kinematic reference",
    },
    {
        "id": "openneuro_craniofacial_3t",
        "name": "High-Resolution Multi-Subject 3T Structural Head T1w/T2w Reference (IXI / OpenNeuro)",
        "citation": "IXI Dataset (Imperial College London / Guy's / Hammersmith Hospitals, CC BY-SA 3.0)",
        "url": "https://brain-development.org/ixi-dataset/",
        "modality": "3D T1w MPRAGE + T2w (~1.0 mm isotropic, mixed 1.5T/3T scanners)",
        "anatomy_overlap_v15": ["skull", "mandible", "eyeball_l", "eyeball_r", "skin_and_subcutis", "frontalis"],
        "c7_sequence_overlap": ["neutral_static_structural"],
        "license": "CC BY-SA 3.0 (Open Access)",
        "when_used": "Phase 3 T16 and Phase 6 T32–T34",
        "how_used": (
            "Run automated segmentation on 5–10 T1w/T2w subjects. Review visible tissue boundaries "
            "and compare volume distributions across subjects."
        ),
        "for_what": "Check whether segmentation generalizes beyond SUB-001 and identify anatomy-specific failures.",
        "phase5_role": "Multi-subject static anatomical generalization & cross-subject structural bounds",
    },
]


def build_t5_manifest(out_path: Path | None = None) -> dict[str, Any]:
    """Generate T5 open dynamic MRI catalog + verified sEMG placeholder readiness report."""
    cfg = load_mri_biomechanics_params()
    pid = str(cfg["ethics_and_privacy"]["default_participant_id"])
    bundle = build_placeholder_bundle(participant_id=pid, expression_id="AU12")
    semg_check = evaluate_semg_alignment(bundle, sim_time_s=[0.0, 0.5, 1.0])

    manifest = {
        "task": "T5",
        "open_dynamic_mri_datasets": OPEN_DYNAMIC_MRI_CATALOG,
        "semg_placeholder_verification": semg_check,
        "recommended_phase5_primary": "usc_75speaker_rtmri",
    }
    target = out_path or (ROOT / "outputs" / "phase1" / "t5_dynamic_mri_and_semg_manifest.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    manifest = build_t5_manifest()
    print(
        f"[OK] T5 manifest written: {len(manifest['open_dynamic_mri_datasets'])} open dynamic/structural MRI cohorts "
        f"| sEMG={manifest['semg_placeholder_verification']['status']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
