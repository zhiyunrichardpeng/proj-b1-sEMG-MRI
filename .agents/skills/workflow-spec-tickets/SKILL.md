---
name: workflow-spec-tickets
description: >-
  Run Step 4 of the project engineering workflow: write a lean Destination Spec, split into
  end-to-end Vertical-Slice Tickets with dependencies, and execute each slice via TDD and T0 verification.
  Invoke manually after requirements are aligned.
---

# Workflow Step 4: Destination Spec, Vertical-Slice Tickets & TDD

1. **Write Destination Spec**
   - Create `.local/specs/<feature>.md` from `docs/templates/destination-spec.md`.
   - Include ONLY final state, interface contracts, physical/ethical invariants, non-goals, and falsifiable acceptance criteria.
2. **Split into Vertical-Slice Tickets**
   - Split into small **end-to-end working slices** saved in `.local/tickets/<id>-<slug>.md` using `docs/templates/ticket.md`, explicitly listing `Depends On`.
3. **Execute One Slice per Clean Context**
   - Start each ticket in a fresh context (or isolated `git worktree` for parallel slices). Pass only file-path pointers (`.local/specs/...`, `.local/tickets/...`).
4. **Strict TDD (Red -> Green -> Refactor)**
   - **Red:** Write a failing test asserting the required invariant/behavior and observe it fail first.
   - **Green:** Write minimal code to pass.
   - **Refactor:** Clean up while keeping `.\.venv\Scripts\python.exe scripts/verify.py` green.
5. **Check Escalation Triggers**
   - Run `.\.venv\Scripts\python.exe scripts/check_escalation.py` before merging or locking schemas.
