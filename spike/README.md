# Disposable Prototypes & Assumption Spikes (`spike/`)

Use `spike/` strictly for **Step 2** of the AI engineering workflow: fast, throwaway validation of high-risk assumptions against real data/tools (e.g., RTX 5080 PyTorch CUDA compatibility with MedSAM2, DICOMDIR parsing, Maya 2023 MCP inspection).

## Rules
1. Every temporary simplification MUST carry the exact tag:
   `# PROTOTYPE-SHORTCUT: <reason> | replace when <condition>`
2. Zero `PROTOTYPE-SHORTCUT:` tags are allowed inside `src/` (enforced mechanically by `scripts/ratchet.py`).
3. **T3 Escalation Trigger:** If code in `spike/` lives `> 7 days`, accumulates `> 30 commits`, or splits into `> 3` Python modules, pause and run a T3 cross-model review before promoting to `src/`.
4. Delete or archive obsolete spikes once promoted.
