# Vertical-Slice Ticket: <ID> — <Short Title>

> Save working tickets in `.local/tickets/`. Each ticket must deliver one small **end-to-end working slice** in a fresh context (and isolated `git worktree` if parallel).

- **Spec Pointer:** `.local/specs/<spec>.md`
- **Depends On:** `<ticket-id or None>`
- **Model Tier:** `Helium` (routine) | `Neon` (standard/complex) | `Orchestrator`

## Slice Scope (Files to Touch)
- `src/...`
- `tests/...`

## TDD Plan (Red -> Green -> Refactor)
1. **Red:** Write failing test asserting `<exact invariant / behavior>` and confirm it fails before implementation.
2. **Green:** Write minimal implementation to pass the test.
3. **Refactor:** Clean up structure while keeping `scripts/verify.py` green.

## Done Evidence
- [ ] New test failed before fix, passes after fix
- [ ] `.\.venv\Scripts\python.exe scripts/verify.py` passed with real output attached
- [ ] Ready for Standards + Spec dual-axis review
