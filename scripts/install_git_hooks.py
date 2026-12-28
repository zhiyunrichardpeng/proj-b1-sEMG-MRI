"""Install the T0 pre-commit stamp gate into `.git/hooks/pre-commit`."""

from __future__ import annotations

import contextlib
import stat
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOOK_PATH = ROOT / ".git" / "hooks" / "pre-commit"

PRE_COMMIT_SCRIPT = """#!/bin/sh
# T0 Layer 3 pre-commit gate: ensures staged files match the last verified T0 stamp.
set -e

PY="./.venv/Scripts/python.exe"
if [ ! -f "$PY" ]; then
  PY="./.venv/bin/python"
fi
if [ ! -f "$PY" ]; then
  PY="python"
fi

if "$PY" scripts/verify_stamp.py --check-staged; then
  exit 0
fi

echo "[pre-commit] Stamp missing or stale. Running T0 verify.py automatically..."
"$PY" scripts/verify.py
"$PY" scripts/verify_stamp.py --check-staged
"""


def main() -> int:
    if not (ROOT / ".git").is_dir():
        print("[ERROR] Not a git repository.")
        return 1
    HOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    HOOK_PATH.write_text(PRE_COMMIT_SCRIPT, encoding="utf-8", newline="\n")
    with contextlib.suppress(OSError):
        HOOK_PATH.chmod(HOOK_PATH.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    print(f"[OK] Installed pre-commit hook at {HOOK_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
