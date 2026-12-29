# ADR-0005: Academic SOTA Baselines & Maya v15 Priority Tissue Mapping

- **Status:** Accepted
- **Date:** 2026-12-28

## Context
Project B1 requires head-to-head SOTA comparisons across physics-based, kinematics-based, and learning-based facial animation paradigms, and Phase 3 MRI segmentation must prioritize the anatomical tissues actually modeled in our lab's Maya 2023 / Ziva VFX 2.2 facial asset (`neutral 260825 v15 made the teeth MESH.mb` & `C7_RenderBench_v1_Shared`).

## Decision

### 1. Academic SOTA Baselines Registry (Phase 6 Head-to-Head)
| Paradigm | Baseline Model / Reference | Core Mechanism | Validation Focus vs. MRI Ground Truth |
| :--- | :--- | :--- | :--- |
| **Physics-Based (SUT)** | **Eugene Lab Ziva VFX 2.2 Facial FEM (`v15` / `C7_RenderBench`)** | Volumetric FEM skin + active contractile muscles (`OOR`, `OOC`, `Frontalis`, etc.) + rigid `Skull`/`Mandible` | Primary system under test (`AU12`, `AU22`, `AU25`, `happy_compound`, `phoneme_AA/EH/N`) |
| **Physics-Based (Classic)** | **Sifakis et al. (SIGGRAPH 2005)** · **Cong et al. (SIGGRAPH 2015)** · **Ichim et al. *Phace* (SIGGRAPH 2017)** | MRI-driven volumetric hyperelastic FEM, anatomical muscle retargeting, nonlinear flesh+bone energy minimization | Literature reference bounds for volumetric FEM accuracy, tissue sliding & volume conservation |
| **Kinematics-Based** | **Linear FACS Blendshapes / LBS** (incl. `C7_RenderBench` LBS baseline) | Linear weighted vertex displacements | Speed vs. volume-loss (`det(F) != 1`), self-intersection, and deep soft-tissue inaccuracy |
| **Kinematics-Based (Statistical)** | **FLAME (Li et al., SIGGRAPH Asia 2017)** & **ICT FaceKit (USC-ICT, 2020)** | Articulated jaw/eyeball + PCA shape/expression surface morphable model | Surface landmark fidelity vs. lack of internal anatomical depth / muscle trajectories |
| **Kinematics-Based (Anatomical Curves)** | **Animatomy (Choi et al., SIGGRAPH Asia 2022)** | Muscle fiber strain-curve kinematic parameterization | Animator-centric curve basis vs. true volumetric continuum mechanics |
| **Learning-Based (Neural Physics)** | **Yang et al. (SIGGRAPH 2022 / SA 2023 / SIGGRAPH 2024)** (*Implicit Neural Soft Bodies* / *Generalized Physical Face Model*) | Neural implicit physics actuation & data-driven physical face space | Learned physical plausibility & speed vs. patient-specific MRI ground truth |
| **Learning-Based (Surrogate)** | **Neural Kinematic / FEM Residual Surrogates** (`C7_RenderBench` Transformer VAE & FEM Residual Surrogate) | Deep learned mapping from controls/rig to deformed vertices | Generalization gap on out-of-distribution expressions & internal strain fidelity |

### 2. MRI Segmentation SOTA Baselines (Phase 3)
- **2D Promptable Foundation:** **MedSAM** (Ma et al., *Nature Communications* 2024) — Jackie's initial 2D baseline.
- **3D Video/Volume Promptable Foundation:** **MedSAM2** (Ma / Wang Lab, 2024–2025) — primary multi-slice 3D workflow.
- **Automated 3D Medical Baseline:** **TotalSegmentator MR / nnU-Net** (Wasserthal et al. / Isensee et al.) or classical multi-contrast intensity/atlas baseline for prompt-free comparison.

### 3. Independent GRACE + MedSAM2 MRI segmentation (zero Maya v15 circularity)

- Phase 3 derives 11 labels from SUB-001 3T T1 and FLAIR using GRACE (`lab-smile/GRACE`, UNETR) and MedSAM2. These cover skin and subcutis, skull, mandible, both eyes, tongue, bilateral temporalis and masseter, and OOR.
- Partial-volume effects at 0.75 × 0.75 × 1.00 mm limit visibility of three thin sheets. Only SUB-001 MRI bone and globe landmarks guide frontalis and bilateral OOC.
- Reconstruct all 14 surfaces from their participant masks in LPS mm. Preserve the acquired jaw extent. Never fill gaps with artist geometry.
- In Phase 3, only the optional right-hand QA panel reads Maya v15. A display-only Umeyama fit uses eye centers and the superior skin bound. Phase 4 independently fits the held-out model to the skull. Phase 5 AU12 and AU25 DIR targets are synthetic warps of neutral MRI.

### 4. Maya v15 comparison inventory

The asset determines which tissue names can be compared. Some entries, including teeth, have no separate Phase 3 label.
- **Tier 1 (Must-Have Core — v15 Landmarks + Dynamic C7 Meshes):**
  1. `orbicularis_oris` (**OOR** — `oor_verts` / `oor_tris`, 10,240 verts)
  2. `orbicularis_oculi_l` / `orbicularis_oculi_r` (**OOC** — `middleres_OrbicularisOculi_l/r_RENDERShape`)
  3. `frontalis` (**Frontalis** — `middleres_Frontalis_RENDERShape`)
  4. `skull` (**Cranium / Maxilla** — `skull_verts`, 28,414 verts — rigid registration anchor)
  5. `mandible` (**Lower Jaw** — `jaw_verts`, 7,426 verts + 4×4 `jaw_matrix` rigid hinge)
  6. `skin_and_subcutis` (**Outer Skin + Cheek/Malar Subcutaneous Fat** — `skin_verts`, 15,905 verts)
  7. `eyeball_l` / `eyeball_r` (**Bilateral Eyeballs** — `middleres_Eyes_l/r_simpleShape`, Jackie's baseline)
  8. `teeth_upper` / `teeth_lower` & `tongue` (`teeth_up/down`, `tongue_verts` in `v15_uv_and_eyes.npz`)
- **Tier 2 (Extended Facial & Masticatory Muscles — in `static_muscles.npz`):**
  - `masseter_deep`, `temporalis_l/r`, `zygomaticus_major_l/r`, `zygomaticus_minor_l/r`, `levator_labii_superioris_l/r`, `depressor_labii_inferioris_l/r`, `mentalis`, `procerus`, `depressor_supercilii_l/r`, `nasalis_transverse`, nasal cartilages (`alar`, `lateral`, `nostril_wing`).

## Consequences
- **Why hold out v15?** Copying artist stencils into the participant masks created an inverse crime. Scoring those masks against their source concealed genuine cross-subject differences. Phase 4 Panel C and Figure 2 now quantify residual differences without reusing the model in segmentation. Biological variation, segmentation uncertainty and registration error all contribute. Bone and air can both appear dark on T1 and FLAIR.
- **Privacy.** Keep participant-bearing visual HTML artifacts (`phase_report/dynamic_mri_viewer.html`) strictly access-controlled and excluded from public releases per TCPS 2 Chapter 5 (`ADR-0003`).
- **Verification / Enforcement:** Encoded in `configs/mri_biomechanics_params.yaml` and checked by `tests/test_config_and_ethics.py`.
