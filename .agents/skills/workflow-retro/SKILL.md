---
name: workflow-retro
description: >-
  Run Step 7 of the project engineering workflow: session log retrospective, comment audit
  (De-workaround / ADR / Delete), anti-sediment doc cleanup, and promoting recurring failures into
  automated hooks, ratchets, or tests. Invoke manually at the end of a milestone or phase.
---

# Workflow Step 7: Session Retro, Comment Audit & Mechanism Promotion

1. **Run Automated Audits**
   ```powershell
   .\.venv\Scripts\python.exe scripts/comment_audit.py
   .\.venv\Scripts\python.exe scripts/check_escalation.py
   .\.venv\Scripts\python.exe scripts/ratchet.py
   ```
2. **Review Recent Session Logs & Friction**
   - Inspect recent transcripts and `git log -n 20 --stat` to identify recurring stalls, repeated edits, wasteful tool calls, or bloated active docs.
3. **Execute Comment Audit Actions**
   - **De-workaround:** Fix root causes or move intentional temporary shortcuts to `spike/` with `PROTOTYPE-SHORTCUT:`.
   - **ADR:** Promote key medical-imaging/biomechanics/ethics "why" comments into `docs/adr/`.
   - **Delete:** Remove restating comments and stale `# noqa` / `# type: ignore` suppressors.
4. **Twice-Seen Failure Rule -> Mechanical Gate**
   - Convert recurring mistakes into a `scripts/ratchet.py` rule, `ruff` rule, pytest test, or hook—then delete any prose instruction it replaced.
5. **Tighten the Ratchet & Save Retro**
   - Lock improvements via `.\.venv\Scripts\python.exe scripts/ratchet.py --tighten`.
   - Save brief summary to gitignored `.local/retro/YYYY-MM-DD-retro.md`.
