# Destination Spec: <Feature Name>

> Save working drafts in `.local/specs/`. Describe only the **final state**, contracts, invariants, and acceptance criteria—no verbose historical backstory.

## 1. Final State
- What exists and works once this spec is complete.

## 2. Interface Contracts
- Inputs / outputs (file paths, function signatures, units `mm – s – N – kPa/MPa`, LPS/RAS affine, CLI flags).

## 3. Core Invariants
- Biological, geometric, or ethical invariants that must always hold (e.g., zero PHI, `det(J) > 0`, physiological volume bounds, exact `0.0` identity error).

## 4. Non-Goals (Out of Scope)
- Explicitly what will NOT be changed (e.g., real sEMG signal ingestion remains behind `src/semg_placeholder.py`).

## 5. Acceptance Criteria
- [ ] Criterion 1 (with concrete verification command)
- [ ] Criterion 2
- [ ] `.\.venv\Scripts\python.exe scripts/verify.py` exits 0
