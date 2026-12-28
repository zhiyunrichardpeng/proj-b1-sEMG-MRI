"""T3 Cross-Model Blind Review Packet Builder (Section 6 of workflow guide).

Enforces the 3 blind-review guardrails + SFU REB privacy barrier:
  1. Raw materials, goal, and factual constraints ONLY (no main-model proposal,
     no leading preferences, ~800-word concise response cap).
  2. Proposing model never acts as final judge.
  3. Sensitive/PHI/excluded medical data CANNOT leak out (strict whitelist + blocklist).
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / ".local" / "blind_review"

ALLOWED_PREFIXES = ("src/", "configs/", "tests/", "docs/", "scripts/")
ALLOWED_EXACT = {"AGENTS.md", "CODING_STANDARDS.md", "pyproject.toml", "README.md"}
ALLOWED_EXTS = {".py", ".yaml", ".yml", ".md", ".toml", ".json"}

BLOCKED_PREFIXES = ("data/", ".local/", "outputs/", "checkpoints/", ".venv/", ".git/", "MRI-Segmentation/")
BLOCKED_PATTERNS = re.compile(
    r"(secret|token|credential|apikey|api_key|\.env|\.pem|\.key|dicom|phi|patient|\.dcm|\.nii|\.mb)",
    re.IGNORECASE,
)
MAX_FILE_BYTES = 120_000


def validate_whitelisted_file(rel_input: str) -> Path:
    path = (ROOT / rel_input).resolve()
    try:
        rel = path.relative_to(ROOT.resolve()).as_posix()
    except ValueError as exc:
        raise ValueError(f"Path escapes repository root: {rel_input}") from exc

    if any(rel.startswith(b) for b in BLOCKED_PREFIXES):
        raise ValueError(f"Blocked path (SFU REB / sensitive untracked data cannot be exported): {rel}")
    if BLOCKED_PATTERNS.search(rel):
        raise ValueError(f"Blocked filename matching sensitive/PHI pattern: {rel}")
    if not (rel in ALLOWED_EXACT or any(rel.startswith(a) for a in ALLOWED_PREFIXES)):
        raise ValueError(f"Path not in blind-review whitelist ({ALLOWED_PREFIXES}): {rel}")
    if path.suffix.lower() not in ALLOWED_EXTS:
        raise ValueError(f"Unsupported or binary file extension for blind review: {rel}")
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {rel}")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError(f"File exceeds {MAX_FILE_BYTES} bytes limit for clean blind review: {rel}")
    return path


def build_packet(goal: str, constraints: list[str], files: list[Path], scientific: bool) -> str:
    mode_block = (
        """## Review Mode: Evidence-Split Scientific Verification
- Do NOT assume any existing code conclusion is correct.
- Independently derive the governing equations, coordinate/unit conversions (`mm - s - N - kPa/MPa`, LPS/RAS, Maya `cm -> mm`), reference anatomical bounds, and edge-case counterexamples directly from the problem statement and constraints below.
- Keep your response concise (**<= 800 words**) and focus on discrepancies, hidden assumptions, and failure modes."""
        if scientific
        else """## Review Mode: Independent Blind Review (T3)
- You are given ONLY raw problem statements, factual constraints, and source files—intentionally without any prior model proposal.
- Identify architectural risks, medical-imaging/unit bugs, SFU REB privacy risks, missing edge cases, and concrete alternatives.
- Keep your response concise (**<= 800 words**). Focus on high-signal disagreements and verifiable defects."""
    )

    lines = [
        "# T3 Blind Review Packet — Project B1 (`proj-b1-sEMG-MRI`)",
        "",
        "> **Human Operator Note:** Send this exact prompt independently to 2+ distinct model families (e.g., Gemini / Claude / GPT). Do NOT paste the main model's proposed solution. Compare divergences yourself; never let a proposing model act as final judge.",
        "",
        mode_block,
        "",
        "## Goal",
        goal.strip(),
        "",
        "## Factual Constraints",
        "- Unit system: `mm - s - N - kPa/MPa` (`1 MPa = 1 N/mm^2`); Maya `cm` assets explicitly scaled `x 10.0 -> mm`.",
        "- Ethics & privacy: SFU REB / TCPS 2 compliant; anonymized participant IDs (`SUB-001`) only; zero PHI exported.",
    ]
    for c in constraints:
        lines.append(f"- {c.strip()}")

    if files:
        lines.extend(["", "## Raw Source Materials"])
        for p in files:
            rel = p.relative_to(ROOT).as_posix()
            content = p.read_text(encoding="utf-8")
            lang = p.suffix.lstrip(".") or "text"
            lines.extend([f"\n### `{rel}`", f"```{lang}", content.rstrip(), "```"])

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a sanitized T3 cross-model blind review packet")
    parser.add_argument("--goal", required=True, help="Raw problem statement or decision question")
    parser.add_argument("--constraint", action="append", default=[], help="Factual constraint (repeatable)")
    parser.add_argument("--files", nargs="*", default=[], help="Whitelisted relative paths to include")
    parser.add_argument("--scientific", action="store_true", help="Use scientific evidence-split derivation prompt")
    parser.add_argument("--slug", default="review", help="Short label for output filename")
    args = parser.parse_args()

    validated: list[Path] = []
    for raw_path in args.files:
        try:
            validated.append(validate_whitelisted_file(raw_path))
        except Exception as exc:
            print(f"[BLOCKED] {exc}", file=sys.stderr)
            return 1

    packet = build_packet(args.goal, args.constraint, validated, scientific=args.scientific)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    safe_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", args.slug).strip("_") or "review"
    out_path = OUT_DIR / f"{ts}_{safe_slug}.md"
    out_path.write_text(packet, encoding="utf-8")
    print(f"[OK] Blind review packet written to {out_path} ({len(packet)} chars, {len(validated)} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
