"""Verification stamp utilities for T0 Layer 2 (verify-gate) & Layer 3 (pre-commit).

Computes a deterministic SHA-256 fingerprint of watched code/config files so
`pre-commit` guarantees the staged commit matches the exact state that passed
`scripts/verify.py`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
STAMP_PATH = ROOT / ".local" / "verify.stamp"

WATCHED_PREFIXES = ("src/", "tests/", "scripts/", "configs/", ".verify/", "phase_report/")
WATCHED_EXACT = {"pyproject.toml", "requirements.txt", "requirements-dev.txt"}
WATCHED_EXTS = {".py", ".yaml", ".yml", ".json", ".toml", ".html"}


def is_watched_path(rel_posix: str) -> bool:
    if rel_posix in WATCHED_EXACT:
        return True
    if not any(rel_posix.startswith(p) for p in WATCHED_PREFIXES):
        return False
    if "__pycache__" in rel_posix.split("/"):
        return False
    return Path(rel_posix).suffix.lower() in WATCHED_EXTS


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def get_git_head(root: Path = ROOT) -> str:
    proc = _git(root, "rev-parse", "--short", "HEAD")
    return proc.stdout.strip() if proc.returncode == 0 else "no-git"


def list_watched_files_worktree(root: Path = ROOT) -> list[str]:
    candidates: set[str] = set()
    for exact in WATCHED_EXACT:
        if (root / exact).is_file():
            candidates.add(exact)
    for prefix in WATCHED_PREFIXES:
        folder = root / prefix.rstrip("/")
        if not folder.is_dir():
            continue
        for p in folder.rglob("*"):
            if p.is_file():
                rel = p.relative_to(root).as_posix()
                if is_watched_path(rel):
                    candidates.add(rel)
    return sorted(candidates)


def compute_worktree_hash(root: Path = ROOT) -> str:
    h = hashlib.sha256()
    for rel in list_watched_files_worktree(root):
        path = root / rel
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(path.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def compute_staged_tree_hash(root: Path = ROOT) -> tuple[str, list[str]]:
    staged_proc = _git(root, "diff", "--cached", "--name-only")
    staged_files = [line.strip().replace("\\", "/") for line in staged_proc.stdout.splitlines() if line.strip()]
    watched_staged = [f for f in staged_files if is_watched_path(f)]

    ls_proc = _git(root, "ls-files", "--stage")
    index_blobs: dict[str, str] = {}
    for line in ls_proc.stdout.splitlines():
        if "\t" not in line:
            continue
        meta, path_str = line.split("\t", 1)
        rel = path_str.strip().replace("\\", "/")
        if is_watched_path(rel):
            parts = meta.split()
            if len(parts) >= 2:
                index_blobs[rel] = parts[1]

    h = hashlib.sha256()
    for rel in sorted(index_blobs):
        blob_proc = subprocess.run(
            ["git", "cat-file", "-p", index_blobs[rel]],
            cwd=root,
            capture_output=True,
            check=False,
        )
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(blob_proc.stdout)
        h.update(b"\0")
    return h.hexdigest(), watched_staged


def write_stamp(duration_sec: float, check_level: str = "T0-full", root: Path = ROOT) -> dict[str, Any]:
    stamp_path = root / ".local" / "verify.stamp"
    stamp_path.parent.mkdir(parents=True, exist_ok=True)
    staged_hash, _ = compute_staged_tree_hash(root)
    payload: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_head": get_git_head(root),
        "worktree_hash": compute_worktree_hash(root),
        "index_hash": staged_hash,
        "check_level": check_level,
        "duration_sec": round(duration_sec, 2),
    }
    stamp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def read_stamp(root: Path = ROOT) -> dict[str, Any] | None:
    stamp_path = root / ".local" / "verify.stamp"
    if not stamp_path.is_file():
        return None
    try:
        return json.loads(stamp_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def has_unverified_worktree_changes(root: Path = ROOT) -> bool:
    stamp = read_stamp(root)
    if stamp is None:
        return True
    return stamp.get("worktree_hash") != compute_worktree_hash(root)


def check_staged_matches_stamp(root: Path = ROOT) -> tuple[bool, str]:
    staged_hash, watched_staged = compute_staged_tree_hash(root)
    if not watched_staged:
        return True, "No watched code/config files staged; T0 stamp check skipped."

    stamp = read_stamp(root)
    if stamp is None:
        return False, "Missing .local/verify.stamp. Run `python scripts/verify.py` before committing."

    if stamp.get("index_hash") == staged_hash or stamp.get("worktree_hash") == staged_hash:
        return True, f"Staged files match T0 verify stamp ({stamp.get('timestamp_utc')})."

    if stamp.get("worktree_hash") == compute_worktree_hash(root):
        diff_proc = _git(root, "diff", "--name-only", "--", *watched_staged)
        if not diff_proc.stdout.strip():
            return True, f"Staged watched files match verified worktree ({stamp.get('timestamp_utc')})."

    return (
        False,
        "Staged watched files changed after last `scripts/verify.py` run "
        f"(staged: {', '.join(watched_staged[:6])}). Re-run `scripts/verify.py`.",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Manage T0 verification stamp")
    parser.add_argument("--check-staged", action="store_true", help="Verify staged files match last T0 pass")
    parser.add_argument("--check-worktree", action="store_true", help="Verify worktree matches last T0 pass")
    args = parser.parse_args()

    if args.check_staged:
        ok, msg = check_staged_matches_stamp(ROOT)
        print(("[STAMP PASS] " if ok else "[STAMP FAIL] ") + msg)
        return 0 if ok else 1

    if args.check_worktree:
        dirty = has_unverified_worktree_changes(ROOT)
        print("[STAMP FAIL] Worktree has unverified changes." if dirty else "[STAMP PASS] Worktree verified.")
        return 1 if dirty else 0

    print(json.dumps(read_stamp(ROOT) or {}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
