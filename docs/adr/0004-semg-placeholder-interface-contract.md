# ADR-0004: sEMG Placeholder Interface Contract (Teammate Integration Boundary)

- **Status:** Accepted
- **Date:** 2026-12-28

## Context
Project B1 combines two physiological validation modalities: **MRI** (volumetric anatomy & soft-tissue kinematics) and **sEMG** (muscle activation timing & firing patterns). A teammate owns the sEMG acquisition and processing track and has not yet uploaded their codebase or datasets. The MRI validation pipeline must proceed through Phases 1–7 without blocking, while guaranteeing zero-friction integration once sEMG arrives.

## Decision
1. **Isolated Placeholder Module:** All sEMG types, schemas, and alignment hooks reside in `src/semg_placeholder.py`.
2. **Locked Contract Schema (`SEMGSessionBundle`):**
   - `participant_id`: anonymized SFU REB ID (`SUB-001`, matching MRI).
   - `expression_id`: FACS Action Unit or phoneme tag (e.g., `AU12`, `AU22`, `AU25`, `phoneme_AA`).
   - `sampling_rate_hz`: float (standard facial sEMG `1000.0–2000.0 Hz`).
   - `channels`: mapping from canonical Maya v15 muscle names (`orbicularis_oris`, `orbicularis_oculi_l`, `orbicularis_oculi_r`, `frontalis`, `zygomaticus_major_l`, `masseter_deep`, ...) to normalized RMS envelope arrays (`[0, 1]`, aligned to time vector `time_s`).
   - `onset_times_s`: dict of detected muscle activation onset times (`s`).
   - `is_placeholder`: explicit boolean flag (`True` for mock/placeholder, `False` only for real recorded teammate data).
3. **Honest Reporting (Anti-Hallucination):** When `is_placeholder=True`, `evaluate_semg_alignment()` ALWAYS returns `status="placeholder_pending_teammate"` and `metrics=None` — it NEVER injects fabricated sEMG accuracy numbers into MRI validation tables or reports.

## Consequences
- **Benefits:** MRI roadmap (`T1`–`T40`) runs cleanly end-to-end; teammate drops real CSV/NPZ sEMG loader behind one adapter function without changing Phases 1–7 metric schemas.
- **Verification / Enforcement:** Tested on every T0 run via `tests/test_semg_placeholder.py` and `scripts/verify.py`.
