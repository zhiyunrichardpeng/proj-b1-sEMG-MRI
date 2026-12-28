---
name: workflow-grill
description: >-
  Run Step 1 of the project engineering workflow before coding: 5-minute prior-art check,
  5-line baseline, Socratic boundary questioning, and updating docs/glossary.md (`Avoid:`) + docs/adr/.
  Invoke manually when starting a new feature, refactor, or scientific validation task.
---

# Workflow Step 1: Prior Art, Baseline, Grill & Domain Modeling

Use this procedure **before writing production code** on any medium or large task:

1. **5-Minute Prior-Art Check**
   - Check existing modules in `src/`, `MRI-Segmentation/`, `configs/mri_biomechanics_params.yaml`, and established libraries (`SimpleITK`, `pydicom`, `nibabel`, `trimesh`, `pyvista`, `scipy`, `segment_anything`, `sam2`) before building custom logic.
2. **Write 5-Line Baseline**
   - Copy `docs/templates/baseline.md` to `.local/specs/<task>-baseline.md` and fill in Goal, Prior Art, Initial Approach, Key Risks, and Objective Success Evidence.
3. **Socratic Requirement Interrogation (Grill)**
   - Do **not** write code yet. Probe:
     - Scope boundaries, non-goals, and SFU REB privacy / anonymization constraints (`ADR-0003`)
     - Unit & coordinate conventions (`mm – s – N – kPa/MPa`, LPS/RAS affine, Maya `cm -> mm`)
     - Edge cases, input/output contracts, and sEMG placeholder compatibility (`ADR-0004`)
     - High-risk assumptions to verify in `spike/` first
4. **Domain Modeling**
   - Add ambiguous concepts to `docs/glossary.md` with explicit `Avoid:` wording.
   - Record irreversible trade-offs in `docs/adr/NNNN-<slug>.md`.
5. **High-Risk Spike Gate (Step 2)**
   - Validate uncertain GPU/CUDA, DICOM/NIfTI, Maya MCP, or registration assumptions in `spike/` on real data first, marking shortcuts with `# PROTOTYPE-SHORTCUT: <reason> | replace when <condition>`.
