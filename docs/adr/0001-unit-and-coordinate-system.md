# ADR-0001: Unit System (`mm – s – N – kPa/MPa`) & Coordinate Frame Convention

- **Status:** Accepted
- **Date:** 2026-12-28

## Context
Project B1 integrates heterogeneous data from three coordinate and unit conventions:
1. **Clinical MRI DICOM / SimpleITK:** Native spacing in `mm`, physical space in **LPS** (Left-Posterior-Superior), NumPy array indexing `(z, y, x)`.
2. **NIfTI / Neuroimaging Standards:** Physical space in **RAS** (Right-Anterior-Superior), spacing in `mm`.
3. **Autodesk Maya 2023 (`neutral 260825 v15`) & Ziva VFX (`C7_RenderBench_v1_Shared`):** Maya default linear unit is `cm` (`1 cm = 10 mm`), while `C7_RenderBench` stores `scene_unit_mm` alongside vertex arrays (`skin_verts`, `oor_verts`, `jaw_verts`, `skull_verts`).

Silent unit or handedness mismatches cause 10× distance errors or mirrored left/right anatomical comparisons.

## Decision
1. **Canonical Physical Units:** All validation metrics, meshes, landmarks, and config constants strictly use **`mm – s – N – kPa/MPa`** (`1 MPa = 1 N/mm²`; organ volumes reported in `mm³` and `cm³` where `1 cm³ = 1000 mm³`).
2. **Canonical 3D Frame:** All multi-contrast MRI volumes are resampled/co-registered into the subject's `3D AX MPRAGE T1` physical millimeter space preserving exact SimpleITK origin, spacing, and direction cosines (`CopyInformation`). Cross-modal alignment with Maya/Ziva simulation meshes uses a **skull/cranium-anchored anatomical frame in `mm`** with explicit handedness (`det(R) = +1`) verification.
3. **Explicit Maya Scaling:** Every Maya `.mb` export or `C7_RenderBench` load must read `scene_unit_mm` (or `cmds.currentUnit(q=True, linear=True)`) and explicitly convert to `mm` — never assume `1:1` silently.

## Consequences
- **Benefits:** Eliminates 10× `cm`/`mm` bugs and left/right mirror inversions (`OOC_l` vs `OOC_r`, `Eyes_l` vs `Eyes_r`).
- **Verification / Enforcement:** Unit-tested via affine round-trip tests and rigid-transform recovery tests (`tests/test_config_and_ethics.py` and Phase 2–4 registration suites).
