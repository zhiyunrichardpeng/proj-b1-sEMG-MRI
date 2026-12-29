# Documentation Index (Smart Zone)

> **Smart Zone Rule:** Only open the 1–2 documents relevant to your current task. Keep active docs strictly to current facts and decisions; isolate drafts, tickets, and retro logs in gitignored `.local/`.

| Document | Purpose | When to Load |
| :--- | :--- | :--- |
| [a3-stochastic-V1 solver jitter](issues/a3-stochastic-v1-solver-jitter.md) | Path-length audit, excitation timing and CI threshold | Debugging solver jitter or reviewing simulation fixes |
| [README.md](../README.md) | Project overview, SFU REB notice, Maya 2023 MCP & Windows setup, Phase 1–7 commands | Onboarding or running pipelines |
| [project_plan.html](../project_plan.html) | Interactive 40-task dependency DAG (`T1`–`T40`, Phases 1–7) | Planning, tracking, and stakeholder sync |
| [docs/glossary.md](glossary.md) | EN ↔ 中文 MRI, craniofacial anatomy & biomechanical validation glossary (`Avoid:` guardrails) | Naming variables, writing specs, or discussing anatomy/MRI |
| [docs/adr/0001-unit-and-coordinate-system.md](adr/0001-unit-and-coordinate-system.md) | Mandatory `mm – s – N – kPa/MPa`, LPS/RAS affine & Maya `cm -> mm` rules | Any MRI, mesh, Maya, or metric code |
| [docs/adr/0002-ai-engineering-workflow-gates.md](adr/0002-ai-engineering-workflow-gates.md) | `T0–T5` rhythm, mechanical gates, escalation triggers, dual-axis review | Modifying workflow scripts, hooks, or review policy |
| [docs/adr/0003-sfu-reb-privacy-and-anonymization.md](adr/0003-sfu-reb-privacy-and-anonymization.md) | **SFU REB / TCPS 2 Privacy Policy:** participant IDs (`SUB-001`), PHI stripping & Non-Re-Identification Notice | Any DICOM ingest, rendering, open-sourcing, or reporting |
| [docs/adr/0004-semg-placeholder-interface-contract.md](adr/0004-semg-placeholder-interface-contract.md) | Schema-locked sEMG placeholder contract for seamless teammate drop-in | Touching `src/semg_placeholder.py` or multimodal alignment |
| [docs/adr/0005-sota-baselines-and-maya-v15-asset.md](adr/0005-sota-baselines-and-maya-v15-asset.md) | Curated academic SOTA baselines (Physics / Kinematics / Learning) & Maya v15 priority tissues | Phase 3 tissue segmentation & Phase 6 SOTA benchmarks |
| [CODING_STANDARDS.md](../CODING_STANDARDS.md) | Review-only quality checklist (Standards vs. Spec) | **Code Review only** (do not load while coding) |
| [docs/templates/baseline.md](templates/baseline.md) | 5-line pre-work baseline template | Starting any medium/large task |
| [docs/templates/destination-spec.md](templates/destination-spec.md) | Lean final-state specification template | Locking requirements before splitting tickets |
| [docs/templates/ticket.md](templates/ticket.md) | Vertical-slice ticket + TDD checklist template | Splitting work into end-to-end slices |
| [spike/README.md](../spike/README.md) | Disposable prototype rules & `PROTOTYPE-SHORTCUT:` policy | Running high-risk assumption spikes |
| [configs/mri_biomechanics_params.yaml](../configs/mri_biomechanics_params.yaml) | Cited tissue moduli, anatomical volume bounds, v15 tissue map & SOTA registry | Modifying or verifying scientific constants |
