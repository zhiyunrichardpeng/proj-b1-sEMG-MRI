# Domain Glossary — MRI & Craniofacial Biomechanics (`docs/glossary.md`)

Maintain consistent terminology across code, specs, and academic reports. Follow explicit **`Avoid:`** guardrails.

| Term (EN) | 中文 | Definition / Project Usage | `Avoid:` |
| :--- | :--- | :--- | :--- |
| **Participant ID (`SUB-001`)** | 参与者编号 | SFU REB anonymized identifier replacing all DICOM patient names/IDs. | `Avoid:` patient name, real initials, raw clinical MRN, or `patient_04` with identifying dates. |
| **LPS / RAS Coordinate Frame** | LPS / RAS 物理坐标系 | DICOM/SimpleITK native **Left-Posterior-Superior** vs. NIfTI **Right-Anterior-Superior** millimeter space (`mm`). | `Avoid:` mixing voxel `(z, y, x)` NumPy indices with physical `(x, y, z)` coordinates silently. |
| **Anisotropic Voxel Spacing** | 各向异性体素间距 | Non-cubic spacing such as `eAX T2W` (`0.342 × 0.342 × 3.000 mm`, ratio `8.8×`) vs. near-isotropic `3D AX MPRAGE T1`. | `Avoid:` treating slice thickness as equal to in-plane pixel size when computing volume (`cm³`) or HD95 (`mm`). |
| **OOR (`Orbicularis Oris`)** | 口轮匝肌 | Sphincter muscle encircling the mouth; primary priority tissue in Maya v15 (`oor_verts`, 10,240 verts) and C7 trajectories (`AU12`, `AU22`, `AU25`). | `Avoid:` calling OOR "mouth skin" or conflating mucosal lip volume with muscle fiber volume. |
| **OOC (`Orbicularis Oculi`)** | 眼轮匝肌 | Concentric muscle encircling the orbit (`middleres_OrbicularisOculi_l/r`); primary priority tissue in v15. | `Avoid:` confusing OOC with the eyeball/globe (`Eyes_l/r`). |
| **Frontalis** | 额肌 | Forehead elevator muscle (`middleres_Frontalis_RENDERShape`, AU1/AU2); thin sheet over frontal bone. | `Avoid:` expecting thick 3D cross-section on 3 mm slices; must reference high-res 3D T1 + skull contour. |
| **Mandible / Jaw** | 下颌骨 | Articulated rigid lower jaw (`jaw_verts`, `jaw_matrix` 4×4); rigid biomechanical anchor for mastication & speech (`AU25`, `phoneme_AA`). | `Avoid:` deforming bone meshes non-rigidly during alignment. |
| **Cranium / Skull** | 颅骨 | Fixed rigid anatomical reference frame (`skull_verts`); canonical registration anchor for MRI-to-simulation alignment. | `Avoid:` registering dynamic face poses via moving soft-tissue skin surfaces alone. |
| **FACS Action Unit (AU)** | 面部动作单元 | Standardized anatomically based facial action (e.g., `AU12` lip corner puller, `AU22` lip funneler, `AU25` lips part). | `Avoid:` treating FACS weights as physical muscle activation forces (`0–1` EMG/FEM activation ≠ linear blendshape weight). |
| **DIR (Deformable Image Registration)** | 可变形图像配准 | Non-rigid volumetric alignment (BSpline / Demons) estimating dense 3D soft-tissue displacement `u(x)` between neutral & posed MRI. | `Avoid:` claiming optical flow / DIR is error-free without reporting inverse-consistency error & `det(F) > 0`. |
| **Jacobian Determinant (`det(F)`)** | 雅可比行列式 | Local volume ratio `V / V_0` of deformation gradient `F = I + ∇u`; soft biological tissue is near-incompressible (`det(F) ≈ 1`). | `Avoid:` ignoring inverted elements (`det(F) <= 0`) or severe blendshape volume loss. |
| **HD95 / ASSD** | 95% 豪斯多夫距离 / 平均对称表面距离 | Surface segmentation/alignment accuracy in `mm` (robust 95th-percentile Hausdorff & mean bidirectional surface error). | `Avoid:` reporting Dice alone for thin structures (OOC, frontalis, skin) where Dice hides millimeter surface drift. |
| **sEMG Placeholder (`ADR-0004`)** | 表面肌电占位接口 | Schema-locked module `src/semg_placeholder.py` reserving channel/timing/onset contracts until teammate uploads real sEMG. | `Avoid:` fabricating fake sEMG biological claims or blocking MRI milestones waiting for sEMG files. |
