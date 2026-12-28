# ADR-0003: SFU Research Ethics Board (REB) Privacy, Anonymization & Non-Re-Identification Policy

- **Status:** Accepted (Mandatory Governance)
- **Date:** 2026-12-28

## Context
The local MRI archive (`MRI Data`) originates from a clinical GE Centricity DICOM hardcopy containing real human head and cervical spine scans plus clinical `Documents` series (`SDY00000`–`SDY00002`). Under **Simon Fraser University Research Ethics Board (SFU REB)** and Canada's **TCPS 2 (Tri-Council Policy Statement: Ethical Conduct for Research Involving Humans)**, human biomedical imaging data requires strict privacy protection, de-identification, access isolation, and safeguards against facial re-identification.

## Decision
1. **Strict Participant Coding Only:** Every human subject is assigned a non-identifying alphanumeric code (`SUB-001`, `SUB-002`, ...). Real names, initials, birthdates, health card numbers, clinical MRNs, study dates, hospital names, and physician names MUST NEVER appear anywhere in filenames, JSON/CSV outputs, logs, code, figures, or reports.
2. **Clinical Documents Exclusion:** Series `SDY00000`, `SDY00001`, and `SDY00002` (`Documents`, Series `999999`) are **strictly excluded** from ingestion, conversion, and inspection.
3. **Automated DICOM PHI Stripping:** Before any MRI series is written into local working storage (`data/mri_local/SUB-001/*.nii.gz`), `src/deidentify.py` strips all DICOM PHI metadata tags (PS3.15 Basic Application Level Confidentiality Profile) and writes clean NIfTI-1 files containing ONLY voxel intensities and spatial geometry (spacing, origin, direction affine).
4. **Private Storage & Zero Raw Data in Git:** `data/`, `outputs/`, `checkpoints/`, `*.dcm`, `*.nii`, `*.nii.gz`, and `DICOMDIR` are strictly gitignored AND mechanically blocked from tracked folders by `scripts/ratchet.py` (`phi_medical_leaks == 0`) and `scripts/prepare_blind_review.py`.
5. **Open-Source Non-Re-Identification Clause & Visual Anonymization:**
   - Any open-source release (repository `README.md`, reports, and derived deliverables) MUST prominently include the **SFU REB Non-Re-Identification Data Use Notice** stating that users **must NOT attempt to reconstruct, match, or recover the identity of any human participant** from derived metrics, anonymized masks, or visual figures.
   - Public-facing figures and demos prioritize internal anatomical structures (eyeballs, skull, mandible, muscles, error heatmaps, cutaway slices) or defaced/anonymized facial envelopes unless explicit SFU REB consent covers identifiable external skin visualization.

## Consequences
- **Benefits:** Full alignment with SFU REB / TCPS 2 ethical standards, preventing accidental PHI leakage into GitHub (`proj-b1-sEMG-MRI`) or external LLM prompts.
- **Verification / Enforcement:** Enforced mechanically by `.gitignore`, `scripts/ratchet.py` (`phi_medical_leaks`), `scripts/prepare_blind_review.py`, and `tests/test_config_and_ethics.py`.
