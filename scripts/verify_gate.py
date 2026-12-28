"""Agent `Stop` Hook adapter (`verify-gate`) for Antigravity & Claude Code.

Automatically runs `scripts/verify.py` when watched code/config files changed
since `.local/verify.stamp`. On failure, bounces real command errors back to the
agent for up to MAX_RETRIES (2) automatic fix attempts.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from verify_stamp import compute_worktree_hash, has_unverified_worktree_changes

ROOT = Path(__file__).resolve().parents[1]

MAX_RETRIES = 2
RETRY_STATE_PATH = ROOT / ".local" / "hook_retries.json"


def _load_retries() -> dict[str, int]:
    if not RETRY_STATE_PATH.is_file():
        return {}
    try:
        return json.loads(RETRY_STATE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _save_retries(state: dict[str, int]) -> None:
    RETRY_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    RETRY_STATE_PATH.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def _venv_python() -> str:
    win = ROOT / ".venv" / "Scripts" / "python.exe"
    if win.is_file():
        return str(win)
    unix = ROOT / ".venv" / "bin" / "python"
    if unix.is_file():
        return str(unix)
    return sys.executable


def _emit(payload: dict[str, Any]) -> int:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()
    return 0


def main() -> int:
    raw = sys.stdin.read().strip()
    event: dict[str, Any] = {}
    if raw:
        try:
            event = json.loads(raw)
        except json.JSONDecodeError:
            event = {}

    is_antigravity = "terminationReason" in event or "conversationId" in event

    term_reason = event.get("terminationReason")
    if term_reason and term_reason != "NO_TOOL_CALL":
        return _emit({})

    if not has_unverified_worktree_changes(ROOT):
        return _emit({})

    session_key = str(event.get("conversationId") or event.get("session_id") or "default")
    retries = _load_retries()
    attempt = retries.get(session_key, 0)

    if attempt >= MAX_RETRIES:
        retries[session_key] = 0
        _save_retries(retries)
        return _emit({})

    proc = subprocess.run(
        [_venv_python(), str(ROOT / "scripts" / "verify.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )

    if proc.returncode == 0:
        if session_key in retries:
            retries[session_key] = 0
            _save_retries(retries)
        return _emit({})

    retries[session_key] = attempt + 1
    _save_retries(retries)

    tail = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[-2500:]
    reason = (
        f"T0 verify-gate failed (auto-retry {attempt + 1}/{MAX_RETRIES}, "
        f"tree={compute_worktree_hash(ROOT)[:10]}). Fix the errors below and re-run verification:\n\n{tail}"
    )

    if is_antigravity:
        return _emit({"decision": "continue", "reason": reason})
    return _emit({"decision": "block", "reason": reason})


if __name__ == "__main__":
    sys.exit(main())
