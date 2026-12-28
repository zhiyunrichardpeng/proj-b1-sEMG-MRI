# Code Review Standards (`CODING_STANDARDS.md`)

> **When to load:** Load this file **only** during Code Review (Standards axis or independent reviewer). Do **not** load during routine implementation so coding context stays lean.

---

## 1. Already Checked by T0 Tools (Reviewer: SKIP These)

Do not spend review tokens commenting on items already enforced mechanically by `scripts/verify.py` and `scripts/ratchet.py`:
- Syntax errors, undefined names (`ruff E9, F63, F7, F82`)
- Formatting, import order, unused imports/variables (`ruff`)
- Static type regressions (`pyright` ratchet)
- Missing `encoding="utf-8"` on text file reads/writes (`ratchet.py`)
- Core-to-presentation import violations (`ratchet.py`)
- File line-count regressions above 650 lines (`ratchet.py`)
- `PROTOTYPE-SHORTCUT:` leaks outside `spike/` (`ratchet.py`)
- Tracked PHI keyword/path guard violations (`ratchet.py`)
- Unit test & real-entry smoke pass/fail (`pytest`)

---

## 2. Requires Reviewer Judgment (FOCUS Here)

### A. Medical Imaging, Biomechanics & SFU REB Integrity
1. **SFU REB Privacy & Anonymization (`ADR-0003`):** Verify zero participant names, birthdates, hospital/scanner identifiers, or unmasked clinical `Documents` leak into code, logs, JSON outputs, or HTML reports. Only anonymized IDs (`SUB-001`, etc.) may appear.
2. **Coordinate & Unit Fidelity (`ADR-0001`):** Verify SimpleITK `(x, y, z)` vs. NumPy `(z, y, x)` axis ordering, LPS/RAS affine preservation on every NIfTI write (`CopyInformation`), Maya `cm -> mm` scaling (`× 10.0`), and consistent `mm – s – N – kPa/MPa` metrics.
3. **Biological Plausibility & Anti-Hallucination:** Check physiological volume bounds (e.g., eyeball `6.0–7.8 cm³`), bilateral symmetry, positive tetrahedral Jacobians (`det(J) > 0`), invertible deformation fields, exact `0.0` error on identity comparisons, and genuine solver/model runs (no silent synthetic fallbacks masked as real MRI results).
4. **Literature Traceability:** All tissue parameters, anatomical bounds, and SOTA baseline specifications in `configs/mri_biomechanics_params.yaml` must cite explicit peer-reviewed sources.

### B. Architecture & Maintainability
5. **Module Boundaries:** Core math, registration, metric, and sEMG-contract modules stay pure and testable without hidden side effects on `outputs/` or global Matplotlib/PyVista GUI state.
6. **No Fake Tests:** Tests must assert real mathematical, geometric, or ethical invariants—not tautologies mirroring the implementation.
7. **Workaround Hygiene:** Flag undocumented magic numbers, blind retry loops, or silent exception swallowing (`except Exception: pass`). Temporary shortcuts belong strictly in `spike/` with `PROTOTYPE-SHORTCUT:`.

### C. Spec Fidelity (Spec Axis)
8. **Completeness & Scope:** Every acceptance criterion in the Destination Spec / ticket is satisfied; sEMG remains cleanly decoupled behind `src/semg_placeholder.py`.
9. **Write Expectations Before Reading Code:** Reviewers must list 3–6 expected invariants from the goal/spec *before* reading the diff or author summary, then verify against actual disk files and real command outputs.
