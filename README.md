# Project B1 — Tier-3 Biological Validation & Benchmarks (MRI + sEMG)

**Validating Physically Based Facial Animation via Biological Ground Truth (MRI Road + sEMG Placeholder)**

> **Interactive Master Roadmap & Reports:**
> - **Master 40-Task Dependency Plan (`T1`–`T40`, Phases 1–7):** Open [`project_plan.html`](project_plan.html) in any browser
> - **Engineering Governance:** [`AGENTS.md`](AGENTS.md) · [`CODING_STANDARDS.md`](CODING_STANDARDS.md) · [`docs/INDEX.md`](docs/INDEX.md)
> - **Domain Glossary (EN ↔ 中文):** [`docs/glossary.md`](docs/glossary.md)
> - **Architecture & Ethics Decisions:** [`docs/adr/`](docs/adr/) (`ADR-0001` Units/Coords · `ADR-0002` Workflow Gates · `ADR-0003` SFU REB Privacy · `ADR-0004` sEMG Placeholder · `ADR-0005` SOTA & Maya v15 Tissues)
> - **Phase Reports & Q&A Notes:** [`phase_report/phase1_report.html`](phase_report/phase1_report.html) (`T1`–`T6`) · [`phase_report/semg_audit_report.html`](phase_report/semg_audit_report.html) (`T5` sEMG Audit) · [`phase_report/qa_notes.html`](phase_report/qa_notes.html) (Discord Q&A Recap) · [`phase_report/phase2_report.html`](phase_report/phase2_report.html) (`T7`–`T11`) · [`phase_report/phase3_report.html`](phase_report/phase3_report.html) (`T12`–`T18`) · [`phase_report/phase4_report.html`](phase_report/phase4_report.html) (`T19`–`T24`, MVP v0.1) · [`phase_report/phase5_report.html`](phase_report/phase5_report.html) (`T25`–`T31`) · [`phase_report/README.md`](phase_report/README.md)

---

## SFU REB Ethics, Privacy & Non-Re-Identification Notice (`ADR-0003`)

> [!CAUTION]
> **Mandatory Research Ethics & Data Use Notice (SFU REB / TCPS 2):**
> - All human participant MRI data used in this study is **strictly private**, governed by **Simon Fraser University Research Ethics Board (SFU REB)** standards, stripped of all Protected Health Information (PHI), and referenced solely by anonymized participant numbers (e.g., `SUB-001`).
> - Raw DICOM/NIfTI volumes, clinical `Documents` series (`SDY00000`–`SDY00002`), and proprietary Maya scene binaries are **excluded from version control** and are not distributed in this repository.
> - **Non-Re-Identification Clause:** If any code, derived metrics, anonymized segmentation masks, or visual artifacts from this repository are used or open-sourced, **users MUST NOT attempt to reconstruct, match, link, or otherwise recover the identity of any research participant**.

---

## Project Scope & Current Focus

This project quantitatively evaluates our lab's physically based volumetric facial animation framework (**Ziva VFX 2.2 / Maya 2023 `v15`** in `C7_RenderBench_v1_Shared`) against human biological ground truth and academic SOTA baselines across three quantitative pillars:
1. **Structural Integrity & Volumetric Fidelity** (Dice, IoU, HD95, ASSD, soft-tissue depth, volume preservation `det(F)`)
2. **Landmark Kinematics & Soft-Tissue Motion** (3D RMSE, AP/ML/SI error, Procrustes residual, dense DIR displacement fields)
3. **Energy Dynamics & Biomechanical Consistency** (Neo-Hookean/Ogden strain energy proxy, tissue sliding/penetration, physiological bounds)

- **Active Focus:** **Dual-Modality MRI + sEMG Biological Validation** (combining `3D AX MPRAGE T1` + `eAX T2W` + `SAG FLAIR 3D` 14-tissue atlas with **60-subject sEMG ground truth**: `MaM_Public` 20p + `Mimetic 2015` 15p @ 2048 Hz + `MEFaM1` 25p @ 1000 Hz, upgrading Oleh & Nikolay's `eugene-lab-fall26/b1-emg-analysis`!).
- **sEMG Module (`ADR-0004` Upgraded):** Live loaders & geodesic biomechanical metrics reside in [`src/semg_datasets.py`](src/semg_datasets.py) and [`src/semg_metrics.py`](src/semg_metrics.py); [`src/semg_placeholder.py`](src/semg_placeholder.py) is retained as a backward-compatible shim.

---

## Priority Craniofacial Tissues (Mapped to Maya `v15` Asset)

Priority Phase 3 MRI segmentation targets mirror `neutral 260825 v15 made the teeth MESH.mb` and `C7_RenderBench_v1_Shared`:
- **Tier-1 Priority:** **OOR** (`Orbicularis Oris`), **OOC** (`Orbicularis Oculi` L/R), **Frontalis**, **Skull** (cranium/maxilla anchor), **Mandible** (articulated rigid jaw), **Skin & Subcutaneous Fat**, **Bilateral Eyeballs** (`Eyes_l`/`Eyes_r`), **Upper/Lower Teeth**, **Tongue**.
- **Tier-2 Extended (`static_muscles.npz`):** **Masseter Deep**, **Temporalis L/R**, **Zygomaticus Major & Minor L/R**, **Levator Labii Superioris**, **Depressor Labii Inferioris**, **Mentalis**, **Procerus**, **Depressor Supercilii**, **Nasalis & Nasal Cartilages**.

---

## Curated Academic SOTA Baselines (Phase 6 Head-to-Head)

| Paradigm | Baselines | Primary Comparison Axes |
| :--- | :--- | :--- |
| **Physics-Based** | **Eugene Lab Ziva VFX 2.2 (`v15` SUT)** · **Sifakis et al. (SIGGRAPH 2005)** · **Cong et al. (SIGGRAPH 2015)** · **Ichim et al. *Phace* (SIGGRAPH 2017)** | Volumetric soft-tissue deformation, `det(F)` incompressibility, muscle-driven kinematics & strain energy |
| **Kinematics-Based** | **Linear FACS Blendshapes / LBS (`C7 LBS`)** · **FLAME (Li et al., SA 2017)** · **USC ICT FaceKit (2020)** · **Animatomy (Choi et al., SA 2022)** | Surface landmark RMSE vs. deep soft-tissue error, volume loss & self-intersection |
| **Learning-Based** | **Yang et al. (SIGGRAPH 2022 / SA 2023 / SIGGRAPH 2024)** (*Implicit Neural / Generalized Physical Face*) · **C7 Transformer VAE** · **C7 FEM Residual Surrogate** | Runtime speedup vs. out-of-distribution generalization & internal biomechanical fidelity |

---

## Workstation Setup & Maya 2023 MCP Bridge (Windows)

### 1. Python Environment & T0 Verification Gate
```powershell
git clone https://github.com/zhiyunrichardpeng/proj-b1-sEMG-MRI.git
cd proj-b1-sEMG-MRI

py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt -r requirements-dev.txt

# Run mandatory T0 local mechanical gate (ruff + ratchet + PHI guard + pytest + smoke)
.\.venv\Scripts\python.exe scripts/verify.py

# Reproduce Phase 1 (T2–T6): GPU MedSAM/MedSAM2 check, SFU REB NIfTI export, MRI/C7 audit & HTML report
.\.venv\Scripts\python.exe spike/t2_check_medsam_gpu.py
.\.venv\Scripts\python.exe -m src.deidentify
.\.venv\Scripts\python.exe -m src.inspect_mri_and_c7
.\.venv\Scripts\python.exe -m src.dynamic_mri_scout
.\.venv\Scripts\python.exe -m src.build_phase1_report

# Reproduce Phase 2 (T7–T11): Multi-contrast co-registration, Jackie baseline audit & MedSAM2 optimization
.\.venv\Scripts\python.exe -m src.multicontrast_register
.\.venv\Scripts\python.exe -m src.phase2_eyeball_and_contrast
.\.venv\Scripts\python.exe -m src.build_phase2_report

# Reproduce T5 sEMG Catch-Up Audit (MaM 20p + Mimetic 2015 2048 Hz + MEFaM1 25p + Geodesic Fix)
.\.venv\Scripts\python.exe -m src.semg_audit_reproduce
.\.venv\Scripts\python.exe -m src.build_semg_audit_report

# Reproduce Phase 4 (T19–T24, MVP v0.1): Skull-anchored registration, 3-pillar metrics & live sEMG alignment
.\.venv\Scripts\python.exe -m src.phase4_pipeline
.\.venv\Scripts\python.exe -m src.build_phase4_report

# Reproduce Phase 5 (T25–T31): Diffeomorphic DIR, all 9 Ziva VFX 2.2 sequences, Hill sEMG law & UQ
.\.venv\Scripts\python.exe -m src.phase5_alignment_studies
.\.venv\Scripts\python.exe -m src.build_phase5_report
```

### 2. Antigravity ↔ Autodesk Maya 2023 MCP Connection
Run the one-click quick-connect script (or double-click `scripts/maya/Connect_Maya2023_MCP.bat`):
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File "scripts/maya/connect_maya2023_mcp.ps1" -NoPause
```
This verifies `maya-mcp`, `~/.gemini/config/mcp_config.json`, Maya 2023's patched `commandPort :7001` (`userSetup.py`), and runs read-only verification via [`scripts/maya/verify_maya_connection.py`](scripts/maya/verify_maya_connection.py).

---

## Repository Structure

```text
proj-b1-sEMG-MRI/
├── .agents/                  # Stop hook + workflow & maya-connect skills
├── .claude/                  # verify.json & Stop hook settings
├── .local/                   # Gitignored drafts, tickets, stamps, blind reviews, retros
├── .verify/                  # ratchet_baseline.json (shrink-only lint/type/PHI/arch gate)
├── configs/                  # Cited MRI, biomechanics, SFU REB & SOTA YAML parameters
├── data/                     # Gitignored private/anonymized MRI, C7 sim & Maya exports
├── docs/                     # Smart Zone INDEX, glossary, ADRs, templates, protocol & report
├── outputs/                  # Gitignored 3D masks, meshes, metrics JSON/CSV & raw renders
├── phase_report/             # Shareable anonymized HTML reports + bundled visuals
├── scripts/                  # T0–T3 workflow automation & scripts/maya/ MCP bridge
├── spike/                    # Disposable assumption prototypes (PROTOTYPE-SHORTCUT:)
├── src/                      # Modular Python validation pipeline + semg_placeholder.py
├── tests/                    # Automated pytest & anti-hallucination / ethics verification
└── project_plan.html         # Interactive 40-task dependency DAG (T1–T40, Phases 1–7)
```
