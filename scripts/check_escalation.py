"""Objective T2 / T3 Escalation Trigger Checker (Section 1 of workflow guide).

Inspects git history and `spike/` to surface objective triggers for:
  - T2 cold review (5-15 commits accumulated since last marker)
  - T3 cross-model blind review:
      1. `spike/` code alive > 7 days, > 30 commits, or > 3 Python modules
      2. File thrashing: any file edited >= 4 times in the last 10 commits
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
T2_MARKER_PATH = ROOT / ".local" / "last_t2_review_head.txt"


def _git(*args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 else ""


def check_spike_triggers() -> list[str]:
    alerts: list[str] = []
    spike_dir = ROOT / "spike"
    if not spike_dir.is_dir():
        return alerts

    py_files = [p for p in spike_dir.rglob("*.py") if "__pycache__" not in p.parts]
    if len(py_files) > 3:
        alerts.append(f"[T3 TRIGGER - Spike modules] spike/ has {len(py_files)} Python modules (> 3).")

    if py_files:
        now = datetime.now(UTC)
        oldest_days = 0.0
        for p in py_files:
            rel = p.relative_to(ROOT).as_posix()
            first_ts = _git("log", "--diff-filter=A", "--follow", "--format=%ct", "--", rel)
            ts = float(first_ts.splitlines()[-1]) if first_ts else p.stat().st_mtime
            age_days = (now.timestamp() - ts) / 86400.0
            oldest_days = max(oldest_days, age_days)
        if oldest_days > 7.0:
            alerts.append(f"[T3 TRIGGER - Spike age] spike/ code is {oldest_days:.1f} days old (> 7 days).")

        spike_commits = _git("rev-list", "--count", "HEAD", "--", "spike/")
        if spike_commits.isdigit() and int(spike_commits) > 30:
            alerts.append(f"[T3 TRIGGER - Spike churn] spike/ has {spike_commits} commits (> 30).")

    return alerts


def check_file_thrashing(window: int = 10, threshold: int = 4) -> list[str]:
    log_out = _git("log", f"-n{window}", "--name-only", "--pretty=format:")
    counts: Counter[str] = Counter()
    for line in log_out.splitlines():
        path = line.strip()
        if path and path.startswith(("src/", "tests/", "scripts/", "configs/")):
            counts[path] += 1

    alerts: list[str] = []
    for path, n in counts.most_common():
        if n >= threshold:
            alerts.append(
                f"[T3 TRIGGER - File thrashing] `{path}` edited {n} times in last {window} commits "
                f"(>= {threshold}; check module boundaries/abstraction)."
            )
    return alerts


def check_t2_cadence() -> str:
    if T2_MARKER_PATH.is_file():
        last_head = T2_MARKER_PATH.read_text(encoding="utf-8").strip()
        count_str = _git("rev-list", "--count", f"{last_head}..HEAD")
        if count_str.isdigit():
            n = int(count_str)
            if n >= 5:
                return f"[T2 SUGGESTED] {n} commits since last T2 review ({last_head}); schedule an independent cold review."
            return f"[T2 OK] {n} commits since last T2 review ({last_head})."
    total = _git("rev-list", "--count", "HEAD")
    return f"[T2 INFO] No T2 marker yet (repo has {total or '?'} commits). Run `--mark-t2` after a cold review."


def main() -> int:
    parser = argparse.ArgumentParser(description="Check objective T2/T3 workflow escalation triggers")
    parser.add_argument("--mark-t2", action="store_true", help="Record current HEAD as reviewed for T2")
    args = parser.parse_args()

    if args.mark_t2:
        head = _git("rev-parse", "--short", "HEAD")
        T2_MARKER_PATH.parent.mkdir(parents=True, exist_ok=True)
        T2_MARKER_PATH.write_text(head + "\n", encoding="utf-8")
        print(f"[OK] Recorded T2 cold review marker at HEAD={head}")
        return 0

    t3_alerts = check_spike_triggers() + check_file_thrashing()
    print(check_t2_cadence())
    if t3_alerts:
        print("\nEscalation alerts detected:")
        for a in t3_alerts:
            print("  " + a)
        print('\nNext step: run `python scripts/prepare_blind_review.py --goal "..." --files ...`')
        return 2

    print("[T3 OK] No automatic T3 escalation triggers active (still escalate manually on schema lock-in or scientific claims).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
