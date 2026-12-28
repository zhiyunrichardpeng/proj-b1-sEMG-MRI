"""Comment Audit Scanner (Section 7 of workflow guide).

Categorizes suspicious comments into:
  - De-workaround: hacks, brittle retries, workarounds, PROTOTYPE-SHORTCUT tags
  - Suppressors: `# noqa`, `# type: ignore`, `# pyright: ignore` (verify still needed)
  - Potential ADR candidates: dense "why" comments explaining physical/protocol tradeoffs
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DE_WORKAROUND_RE = re.compile(
    r"#.*\b(TODO|FIXME|HACK|XXX|workaround|hack|retry|retries|temp|temporary|PROTOTYPE-SHORTCUT)\b",
    re.IGNORECASE,
)
SUPPRESSOR_RE = re.compile(r"#\s*(noqa|type:\s*ignore|pyright:\s*ignore)", re.IGNORECASE)
WHY_RE = re.compile(r"#.*\b(why:|trade-?off|because|constraint|invariant|MedSAM|SimpleITK|LPS|RAS|REB|PHI)\b", re.IGNORECASE)


def scan_dir(base: Path) -> tuple[list[str], list[str], list[str]]:
    workarounds: list[str] = []
    suppressors: list[str] = []
    adr_candidates: list[str] = []

    if not base.is_dir():
        return workarounds, suppressors, adr_candidates

    for path in sorted(base.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(ROOT).as_posix()
        for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = line.strip()
            if "#" not in stripped:
                continue
            if DE_WORKAROUND_RE.search(stripped):
                workarounds.append(f"  {rel}:{idx}: {stripped}")
            if SUPPRESSOR_RE.search(stripped):
                suppressors.append(f"  {rel}:{idx}: {stripped}")
            elif WHY_RE.search(stripped):
                adr_candidates.append(f"  {rel}:{idx}: {stripped}")

    return workarounds, suppressors, adr_candidates


def main() -> int:
    workarounds, suppressors, adr_candidates = scan_dir(ROOT / "src")
    spike_w, _, _ = scan_dir(ROOT / "spike")

    print("=== Comment Audit Report (`src/` + `spike/`) ===")
    print(f"\n1. De-workaround Candidates ({len(workarounds)} in src/, {len(spike_w)} in spike/):")
    for item in (workarounds + spike_w)[:25]:
        print(item)
    if not (workarounds or spike_w):
        print("  (none)")

    print(f"\n2. Lint/Type Suppressors to Verify or Delete ({len(suppressors)}):")
    for item in suppressors[:25]:
        print(item)
    if not suppressors:
        print("  (none)")

    print(f"\n3. Potential ADR 'Why' Comments ({len(adr_candidates)} — showing first 15):")
    for item in adr_candidates[:15]:
        print(item)
    if not adr_candidates:
        print("  (none)")

    print("\nAction rule: fix root cause (De-workaround), promote key trade-offs to docs/adr/, delete stale suppressors.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
