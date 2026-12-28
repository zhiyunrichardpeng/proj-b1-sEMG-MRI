---
name: workflow-dual-review
description: >-
  Run Step 6 of the project engineering workflow: Standards vs. Spec dual-axis parallel subagent
  code review with >15-file sharding, write-expectations-first protocol, and T3 blind-review escalation.
  Invoke manually when closing out a feature or after 5-15 commits (T2).
---

# Workflow Step 6: Dual-Axis Code Review & T3 Blind Audit

## Prerequisites
- Confirm T0 passes first: `.\.venv\Scripts\python.exe scripts/verify.py`.
- Inspect diff size: `git diff --stat`.

## Dual-Axis Parallel Review (Fresh Contexts)
Launch **two independent read-only subagents** in parallel (`invoke_subagent` with `TypeName: "research"`):

1. **Standards Axis Reviewer**
   - Load `CODING_STANDARDS.md` (skip all T0 tool-checked items).
   - Focus strictly on SFU REB privacy/anonymization (`ADR-0003`), coordinate/unit fidelity (`mm`, LPS/RAS, Maya `cm -> mm`), biological plausibility, anti-hallucination checks, module boundaries, fake tests, and workaround hygiene.
2. **Spec Axis Reviewer**
   - Provide ONLY the Destination Spec / ticket path and changed file paths (no author self-summary).
   - **Write-Expectations-First Rule:** Write 3–6 expected invariants from the spec before reading code or command output.
   - Report missing acceptance criteria, behavioral drift, and out-of-scope edits.

## Sharding Rule (> 15 Files)
- If the diff touches **> 15 files**, shard by directory (`src/`, `tests/`, `scripts/`, `configs/`) across parallel subagents and require a file coverage checklist.

## T3 Cross-Model Blind Review Escalation
- Run `.\.venv\Scripts\python.exe scripts/check_escalation.py`.
- On any T3 trigger (or before locking schemas / publishing scientific benchmark claims), run:
  ```powershell
  .\.venv\Scripts\python.exe scripts/prepare_blind_review.py --goal "..." --files ... --scientific
  ```
- Note: `prepare_blind_review.py` strictly blocks `data/`, `outputs/`, `checkpoints/`, and PHI paths.
- After T2 cold review completes, record the marker: `.\.venv\Scripts\python.exe scripts/check_escalation.py --mark-t2`.
