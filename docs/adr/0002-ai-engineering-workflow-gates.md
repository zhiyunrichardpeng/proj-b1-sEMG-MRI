# ADR-0002: AI Engineering Workflow & T0–T5 Mechanical Gates

- **Status:** Accepted
- **Date:** 2026-12-28

## Context
AI-assisted biomedical validation software risks three failure modes: building on unaligned data assumptions, claiming completion while breaking entrypoints or leaking PHI, and misallocating multi-model review effort.

## Decision
Adopt the `ai-engineering-workflow-guide.md` T0–T5 tiered workflow (mirroring `tooth_aligner`):
1. **T0 (Local Mechanical Gates, 0 tokens):** `ruff` hard syntax checks + `scripts/ratchet.py` (shrink-only lint/type/encoding/size/arch + **SFU REB PHI/medical-binary guard**) + `pytest` + real-entry config & sEMG placeholder smoke check, wired to agent `Stop` hook (`.agents/hooks.json`, `.claude/settings.json`) and Git `pre-commit` stamp verification.
2. **Smart Zone & Separation:** Keep `AGENTS.md` lean (~50 lines); isolate drafts, tickets, stamps, blind reviews, and retros in gitignored `.local/`; load `CODING_STANDARDS.md` only during Code Review.
3. **Escalation (T2–T5):** Cold review every 5–15 commits; escalate to sanitized cross-model blind review (`scripts/prepare_blind_review.py`) on `spike/` promotion, schema/interface lock-in, file thrashing (`>= 4` edits in 10 commits), or before serious biological/SOTA statistical conclusions (`T35`).

## Consequences
- **Benefits:** Mechanical, architectural, and privacy regressions are blocked automatically at zero LLM cost.
- **Verification / Enforcement:** Self-tested via `scripts/ratchet.py --self-test`, `scripts/verify.py`, and `.git/hooks/pre-commit`.
