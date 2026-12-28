# Project Rules — Project B1: Biological Validation & Benchmarks (`proj-b1-mri`)

Keep this file lean (~50 lines). Put code-review criteria in `CODING_STANDARDS.md` (load only during review).

## Hard Boundaries
- **Units & Coordinates:** Strictly **`mm – s – N – kPa/MPa`** (`1 MPa = 1 N/mm²`; Maya `cm` assets must explicitly convert `× 10.0 -> mm`; MRI volumes retain exact SimpleITK LPS/RAS affine & voxel spacing). Never mix `m`, `cm`, `mm`, or pixel indices silently.
- **SFU REB Ethics & Privacy (CRITICAL):** Never commit `data/`, `outputs/`, `checkpoints/`, raw DICOMs, or any Protected Health Information (PHI). Use anonymized participant IDs only (`SUB-001`, etc.); exclude clinical `Documents` series (`SDY00000`–`SDY00002`); include the SFU REB Non-Re-Identification Notice in all public releases (`docs/adr/0003-sfu-reb-privacy-and-anonymization.md`).
- **sEMG Boundary:** Keep sEMG strictly behind `src/semg_placeholder.py` (`ADR-0004`) until the teammate uploads sEMG progress. Do not block MRI milestones on missing sEMG files.
- **Smart Zone:** Read `docs/INDEX.md` first and load only the 1–2 docs relevant to the current task. Keep draft specs, tickets, stamps, blind reviews, and retro notes in gitignored `.local/`.
- **Prototypes:** Put disposable experiments in `spike/` and tag every shortcut with `# PROTOTYPE-SHORTCUT: <reason> | replace when <condition>`. Zero `PROTOTYPE-SHORTCUT:` tags are allowed in `src/`.
- **No Unverified Claims:** Single-turn pass != feature delivery != human approval. Always run T0 verification and cite real command output.

## Mandatory T0 Verification (Local, 0 Token)
Run before finishing any code or config edit:
```powershell
.\.venv\Scripts\python.exe scripts/verify.py
```
Runs: hard syntax/undefined checks (`ruff`), shrink-only lint/type/PHI/architecture ratchet (`scripts/ratchet.py`), `pytest`, and real-entry config + sEMG placeholder smoke check, then writes `.local/verify.stamp`.

## Engineering Rhythm (T0–T5)
- **Ship (T0/T1, ~75%):** One focused vertical slice per session; TDD (Red -> Green -> Refactor) + T0 `Stop` hook.
- **Show (T2, ~20%):** Cold review every 5–15 commits; run `scripts/check_escalation.py`.
- **Ask (T3–T5, ~5%):** Escalate to cross-model blind review (`scripts/prepare_blind_review.py`) if:
  1. `spike/` lives >7 days, >30 commits, or >3 modules;
  2. First lock-in of schemas, data formats, or public interfaces;
  3. Same file edited >=4 times in the last 10 commits;
  4. Before serious biological/SOTA statistical claims (evidence-split formula audit).

## Key Pointers
- Docs index: `docs/INDEX.md` · Glossary (`Avoid:`): `docs/glossary.md` · ADRs: `docs/adr/`
- Review-only standards: `CODING_STANDARDS.md` · Templates: `docs/templates/`
- Master roadmap: `project_plan.html` (`T1`–`T40`, Phases 1–7)
- Workflow & Maya skills: `.agents/skills/` (`workflow-grill`, `workflow-spec-tickets`, `workflow-dual-review`, `workflow-retro`, `maya-connect`)
