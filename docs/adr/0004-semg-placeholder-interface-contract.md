# ADR-0004: sEMG Placeholder Interface Contract → Upgraded to Live 3-Cohort sEMG (`T5`)

- **Status:** Upgraded (Backward-Compatible Shim Retained)
- **Date:** 2026-12-28 (Upgraded 2026-12-28 after NFS sEMG cohort & `eugene-lab-fall26` handover)

## Context
Project B1 combines two physiological validation modalities: **MRI** (volumetric anatomy & soft-tissue kinematics) and **sEMG** (muscle activation timing & firing patterns). During initial MRI scaffolding (`Phase 1`–`Phase 3`), the sEMG track was decoupled behind `src/semg_placeholder.py`. Following handover of the NFS biological-ground-truth archive (**MaM_Public** 20p, **Mimetic Interfaces 2015** 15p @ 2048 Hz, **MEFaM1** 25p @ 1000 Hz) and teammate work (`eugene-lab-fall26` branches `main`, `nikolay`, `wip/mam-validation-2026-11`), the placeholder is now replaced by production loaders and biomechanical alignment metrics.

## Decision
1. **Production sEMG Modules:** Live data ingestion lives in `src/semg_datasets.py` (enforcing `MaM_License.pdf`, `consent.csv`, `sync_grade <= 1`, empty-CSV guards, and MEFaM1 NaN guards), and live biomechanical metrics live in `src/semg_metrics.py` (20–450 Hz Butterworth envelope, Hill excitation–contraction activation dynamics, Hodges-Bui onset order, Kendall's $W$, geodesic surface-projected virtual electrodes, and concentric/isometric/eccentric mode classification).
2. **Backward-Compatible Deprecated Shim:** `src/semg_placeholder.py` is retained as a thin shim so ADR-0004 contract tests and placeholder guards remain traceable while real (`is_placeholder=False`) bundles delegate directly to `src.semg_metrics.evaluate_real_semg_alignment()`.
3. **Honest Reporting (Anti-Hallucination):** Placeholder bundles still return `status="placeholder_pending_teammate"` and never inject fabricated metrics; live cohorts explicitly flag the proven MaM `Lateraler Frontalis` / `Levator Labii` channel-swap anomaly and exclude it from recruitment verdicts.

## Consequences
- **Benefits:** Seamless dual-modality MRI + sEMG validation from `T5` through Phase 7 without breaking existing imports or T0 gates.
- **Verification / Enforcement:** Tested on every T0 run via `tests/test_semg_placeholder.py`, `tests/test_semg_pipeline.py`, and `scripts/verify.py`.
