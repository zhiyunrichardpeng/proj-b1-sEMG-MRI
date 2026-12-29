# Project B1 — Technical Q&A & Teammate Audit Recap (`docs/qa_notes.md`)

> **Purpose:** Consolidated Q&A recap of Richard Peng's technical questions from `#proj-b1-biological-ground-truth` (11/15/2026 & 12/03/2026), combined with our full code/data audit of Oleh Kutryk & Nikolay Deinego's `eugene-lab-fall26` (`main`, `nikolay`, `wip/mam-validation-2026-11`) and the three NFS sEMG cohorts (**MaM_Public** 20p, **Mimetic 2015** 15p @ 2048 Hz, **MEFaM1** 25p).
>
> **Interactive HTML Version:** [`phase_report/qa_notes.html`](../phase_report/qa_notes.html)

---

## Part I — Direct Answers to Richard's 12/03/2026 Discord Questions (sEMG Wrap-Up)

### Q1. Where are `Lips L`, `Lips R`, `Eye L`, and `Eye R` placed on the face?
From Oleh & Richard's `electrodes.json` (on `|jack01_MODEL|skin_cloth`, Fridlund & Cacioppo 1986 placement, face looking toward `-Z`, `+Y` up, participant's **left = `-X`**, `units_per_cm = 15.8`):
- **`Lips L` (`Orbicularis Oris_l`):** Bipolar pair on the **left lower lip**, immediately below/medial to the left mouth corner (`cheilion_l`), spaced ~`1.0 cm` horizontally along the lip margin (`[-34.3, -106.2, +0.6]` → `[-22.6, -106.8, -9.3]`).
- **`Lips R` (`Orbicularis Oris_r`):** Mirror pair on the **right lower lip** (`[+26.9, -106.8, -3.5]` → `[+14.5, -107.0, -12.5]`).
- **`Eye L` (`Orbicularis Oculi_l`):** Bipolar pair on the **left inferolateral orbital rim** (just below `exocanthion_l`), angled down-medially (`[-75.9, +16.2, +22.8]` → `[-63.3, +11.3, +14.4]`).
- **`Eye R` (`Orbicularis Oculi_r`):** Mirror pair on the **right inferolateral orbital rim** (`[+72.6, +16.0, +23.1]` → `[+61.4, +8.1, +15.3]`).
- *Visual Reference:* Rendered explicitly with zoomed anatomical callouts in `phase_report/assets/semg_audit/t5_fridlund_virtual_electrodes_3d.png`.

### Q2. "EMG is in µV and the model gives deformation — shouldn't there be a positive correlation / equation relationship with a well-designed unit conversion?"
- **Why raw `µV → mm` fails directly:** Raw sEMG microvolts depend nonlinearly on skin impedance, subcutaneous fat thickness (`8–10 mm` measured on our `SUB-001` MRI!), electrode spacing, and neighboring muscle crosstalk; conversely, local displacement (`mm`) on a coupled soft-tissue mesh can be driven **passively** by neighboring agonists (e.g., Zygomaticus pulling OOR during a smile).
- **Why Richard's intuition IS right (Hill-Type Dimensionless Law):** Once both domains are normalized into biomechanical state variables (Zajac 1989; Sifakis et al. 2005):
  1. Normalize sEMG by reference maximal effort (`MVC` or MaM 95th-percentile `schaede` contraction) to obtain dimensionless neural excitation $u(t) \in [0, 1]$, filtered through 1st-order excitation–contraction dynamics ($\tau_{\text{act}} \approx 15\text{ ms}$, $\tau_{\text{deact}} \approx 50\text{ ms}$) into activation $a(t) \in [0, 1]$.
  2. In Hill-type FEM (Ziva VFX `zFiber`), active fiber stress is $\sigma_{\text{act}}(t) = a(t)\,\sigma_{\max}\,f_L(\lambda_f)\,f_V(\dot{\lambda}_f)$, creating a monotonic physical relationship between normalized sEMG $a(t)$ and **regional active fiber work / Neo-Hookean strain-energy density** $\Psi(t)$!
  3. Nikolay could not fit this law on `a3-stochastic-V1` because that solver hardcodes constant `activation = 0.8` and exports LBS-only meshes. We explicitly test and fit $a_{\text{EMG}}(t) \leftrightarrow \Psi_{\text{FEM}}(t)$ on **true Ziva VFX 2.2 FEM (`C7_RenderBench`)** in **Phase 5 (`T30`)**.

### Q3 & Q4. Single-Transition Timing (`0 → T`) vs. Multi-Pose Sequence Overlap (`10%` vs `14%`) & German Dataset Gaps
- **4a (Single transition):** In `a3-stochastic-V1`, all driven tissues move together from step `0 → T` under constant `activation = 0.8`. On **Mimetic 2015 (2048 Hz)**, human smiles follow a statistically significant temporal cascade: **Zygomaticus → Orbicularis Oculi (+35 ms, Wilcoxon p = 0.012) → Orbicularis Oris (+188 ms, p = 0.001)** (`Kendall's W = 0.75`). On **MaM (20p)**, model lips reach 50% excursion at `20%` smile progress vs. `40–45%` in humans. **Actionable Solver Fix:** Add muscle-specific activation onset delays and time-varying excitation ramps to the solver.
- **4b (Co-expression sequences — `10%` vs `14%` overlap):** **Confirmed gap!** Neither `MaM_Public` (isolated 6 s emotions & single `schaede` tasks), nor `Mimetic 2015` (cued single smiles), nor `MEFaM1` contains continuous multi-expression transition sequences (`angry → happy → surprised`). We formally document this in **Academic Report Limitations (`T37`)** and build a dedicated **2048 Hz sequential-expression sEMG + video task battery** into our **SFU SCAI / Kuali REB In-Vivo Protocol (`T36`)**.

### Q5. On Slide 131: Is a single electrode valid for Frontalis, and how do we solve OOR/OOC instability instead of dropping them?
- **Frontalis:** Yes — it is a flat, parallel-fiber elevator sheet with uniform vertical strain, so 49/49 (`100%`) shifted placements agree (`contracts`).
- **Why OOR & OOC appeared unstable in Nikolay's analysis:**
  1. **Sphincter geometry:** OOR and OOC are circular rings whose fiber direction rotates 360°; a 5 mm shift samples a different sector of the ring under competing Zygomaticus shear.
  2. **Code bug in `recruitment_matrix.py:101`:** Nikolay perturbed electrodes in a **flat XY plane (`dz = 0.0`)** instead of geodesically along the curved 3D face, detaching sensors on the curved lateral eye (`OOC_r` dropped to just 36 vertices!) and lip margin.
- **Engineering Solutions Implemented in Phases 4–5 (`T19`, `T23`, `T31`):**
  1. **True Geodesic Surface-Projected Shifts** on the curved 3D skin/muscle mesh (`>= 100` vertices per patch).
  2. **Regional Area-Averaged Fiber-Tangential Strain & Belly Perimeter Change** across the entire Fridlund pickup catchment (weighted by volume-conduction sensitivity) instead of brittle 2-point Euclidean chord distance.
  3. **Regional Displacement Rise Curve** (already stable inside the human inter-subject noise ceiling on `Eye L/R`!).

### Q6. What does "muscle contracts" vs. "muscle stretches" mean mathematically?
Given two virtual electrode centroids $\mathbf{v}_1(t), \mathbf{v}_2(t)$ ~1 cm apart on the muscle surface:
$$\varepsilon(t) = 1 - \frac{\|\mathbf{v}_1(t) - \mathbf{v}_2(t)\|}{\|\mathbf{v}_1(0) - \mathbf{v}_2(0)\|}$$
- **Contracts / shortens (green, $\varepsilon > +2\%$):** The two patches move closer together than at rest.
- **No change (gray, $|\varepsilon| \le 2\%$):** Distance barely changes (isometric or pure rigid translation).
- **Stretches (red, $\varepsilon < -2\%$):** The two patches move farther apart than at rest (e.g., wide `AU6+12+25` smile pulls lower-lip OOR electrodes `8–13%` apart).
- **Physiological Warning:** Active sEMG (`> 0`) **does NOT imply shortening ($\varepsilon > 0$)**! Real muscles frequently fire **isometrically** ($\varepsilon \approx 0$, lip pressing) or **eccentrically** ($\varepsilon < 0$, stabilizing while stretched by Zygomaticus). Labeling every `(EMG > 0, ε < 0)` cell a "sign conflict" is overly harsh — our pipeline classifies **Concentric (`ε > +2%`)**, **Isometric (`|ε| ≤ 2%`)**, and **Eccentric Stretch (`ε < -2%`)** separately.

---

## Part II — Answers to Earlier 11/15/2026 Questions & Audit Takeaways

### Q7. "What does 'it moves about 2.6–3× more than it needs to on the way' mean?"
From `model_run.py:121`:
$$\text{Wasted Motion Ratio} = \frac{\sum_{t=0}^{T-1} \|\mathbf{X}(t+1) - \mathbf{X}(t)\|_2}{\|\mathbf{X}(T) - \mathbf{X}(0)\|_2}$$
- **"It":** The gradient-descent optimizer's 3D landmark state vector $\mathbf{X}(t)$ across solver steps (`1,772` steps in `hpy`, `323` in `au6`, `530` in `au12`).
- **"What it needs to":** Straight-line Euclidean net displacement $\|\mathbf{X}(T) - \mathbf{X}(0)\|_2$ from neutral to target pose.
- **"On the way":** Cumulative path length traveled across all intermediate iterations. Ratios of **`2.62×`** (`hpy`), **`2.78×`** (`au12`), and **`3.08×`** (`au6`) prove the solver **oscillates / zig-zags nearly 3× farther than the direct path** (causing the path-length clock distortion Nikolay fixed via net-progress monotonic clamping).

### Q8. Target Pose (`AU7 = AU6` copy) & MaM Channel-Swap Anomaly (`Lateraler Frontalis` vs. `Levator Labii`)
- **AU7 vs. AU6:** Confirmed intentional in your 11/15/26 reply (eye/frontalis sculpts identical, lips differ); documented as a known sculpt limitation rather than a solver bug.
- **MaM Channel-Swap Check:** Resolved quantitatively in our `T5` catch-up audit (`src/semg_audit_reproduce.py`) via the full **22 sEMG × 52 MediaPipe blendshape cross-correlation matrix** across all 2,681 `MaM_Public` clips — giving airtight evidence for any inquiry to Jena University Hospital (Büchner / Guntinas-Lichius).

### Q9. Missing Driven Agonists in `a3-stochastic-V1` vs. Maya `v15` / `C7_RenderBench`
- `a3-stochastic-V1` only drives **4 muscles + jaw** (`OOR`, `OOC_l`, `OOC_r`, `Frontalis`, `Jaw`) using pure LBS (`0.000` diff vs. `bind + W @ Δlandmarks`), leaving **Zygomaticus (100% active in smile), Corrugator (98–100%), DAO (88–100%), Mentalis (92–100%), Procerus (85–100%), and Masseter (85%)** undriven.
- By contrast, **`C7_RenderBench_v1_Shared`** (`v15` Ziva VFX 2.2) contains **real FEM trajectories** across 44 anatomical meshes — allowing Phase 4–5 to separate **LBS kinematic limitations** from **true Ziva FEM soft-tissue mechanics**.
