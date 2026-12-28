# Local Datasets Directory (`data/` — Gitignored)

> **SFU REB Ethics & Privacy Notice (`docs/adr/0003-sfu-reb-privacy-and-anonymization.md`):**
> Raw participant MRI DICOMs, NIfTI volumes, and lab Maya binaries are **strictly gitignored** and must NEVER be committed to Git. All exported volumes under `data/mri_local/` must be fully de-identified and referenced strictly by participant code (`SUB-001`, etc.).

## Expected Local Sources (Configured in `configs/mri_biomechanics_params.yaml`)
1. **Structural Multi-Contrast Head & C-Spine MRI (`MRI Data`):**
   - Local OneDrive path (`SDY00003`–`SDY00004`; clinical `Documents` `SDY00000`–`SDY00002` excluded).
   - Exported after PHI-stripping to `data/mri_local/SUB-001/*.nii.gz`.
2. **Lab Physically Based Facial Simulation Outputs (`C7_RenderBench_v1_Shared`):**
   - Ziva VFX 2.2 trajectories (`tier_a/`, `tier_b/`, `static.npz`, `static_muscles.npz`, `v15_rest_landmarks.json`, `v15_uv_and_eyes.npz`).
3. **Lab Maya 2023 Simulation Asset:**
   - `neutral 260825 v15 made the teeth MESH.mb` (read-only inspection via Maya 2023 MCP; exported anatomical reference meshes stored in `data/sim_v15/`).
4. **Open-Access Dynamic Facial MRI (Phase 5):**
   - Public real-time speech/facial MRI sequences stored in `data/dynamic_mri/`.
5. **sEMG Teammate Data (Placeholder — `ADR-0004`):**
   - Reserved slot `data/semg/` (not required for MRI Phases 1–7).
