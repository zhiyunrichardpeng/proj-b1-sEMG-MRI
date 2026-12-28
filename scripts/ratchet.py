"""Shrink-Only Lint, Architecture & SFU REB PHI Ratchet (T0 Layer 4).

Allows legacy issues to exist at their recorded baseline while strictly
forbidding any increase. Hard-enforces zero `PROTOTYPE-SHORTCUT:` leaks in `src/`
and zero tracked medical imaging/PHI files. Run `--tighten` to lower baselines
and `--self-test` to prove every detector genuinely catches violations.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BASELINE_PATH = ROOT / ".verify" / "ratchet_baseline.json"
MAX_FILE_LINES = 650

# Core math, metrics, de-identification, and contract modules must stay free of presentation imports.
CORE_MODULES = {
    "config_loader.py",
    "deidentify.py",
    "error_metrics.py",
    "registration.py",
    "semg_placeholder.py",
    "sim_adapter.py",
}
FORBIDDEN_CORE_IMPORTS = {
    "matplotlib",
    "pyvista",
    "build_phase_reports",
    "generate_showcase_video",
}
FORBIDDEN_TRACKED_MEDICAL_EXTS = {".dcm", ".nii", ".gz", ".mb", ".ma"}


def _venv_exe(root: Path, name: str) -> str:
    win = root / ".venv" / "Scripts" / f"{name}.exe"
    if win.is_file():
        return str(win)
    unix = root / ".venv" / "bin" / name
    if unix.is_file():
        return str(unix)
    return name


def _iter_py_files(base: Path) -> list[Path]:
    if not base.is_dir():
        return []
    return sorted(
        p
        for p in base.rglob("*.py")
        if "__pycache__" not in p.parts and p.name != "enable_maya2023_commandport.py"
    )


def count_missing_encoding(paths: list[Path]) -> list[str]:
    """Find text-mode open()/read_text()/write_text() calls missing encoding=."""
    hits: list[str] = []
    for path in paths:
        try:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(path))
        except (OSError, SyntaxError):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
            if "encoding" in kw_names:
                continue

            is_non_file_open = (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "open"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in {"Image", "webbrowser"}
            )
            is_open = (isinstance(node.func, ast.Name) and node.func.id == "open") or (
                isinstance(node.func, ast.Attribute) and node.func.attr == "open" and not is_non_file_open
            )
            if is_open:
                mode_arg: str | None = None
                if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                    mode_arg = node.args[1].value
                elif (
                    isinstance(node.func, ast.Attribute)
                    and len(node.args) >= 1
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    mode_arg = node.args[0].value
                for kw in node.keywords:
                    if kw.arg == "mode" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                        mode_arg = kw.value.value
                if mode_arg is not None and "b" in mode_arg:
                    continue
                hits.append(f"{path}:{node.lineno}: open() without explicit encoding=")
            elif isinstance(node.func, ast.Attribute) and node.func.attr in {"read_text", "write_text"}:
                hits.append(f"{path}:{node.lineno}: .{node.func.attr}() without explicit encoding=")
    return hits


def count_arch_boundary(src_dir: Path) -> list[str]:
    """Ensure core biomechanics/metric/privacy modules do not import presentation/report modules."""
    hits: list[str] = []
    for filename in sorted(CORE_MODULES):
        path = src_dir / filename
        if not path.is_file():
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (OSError, SyntaxError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in FORBIDDEN_CORE_IMPORTS or alias.name in FORBIDDEN_CORE_IMPORTS:
                        hits.append(f"{path}:{node.lineno}: forbidden import '{alias.name}' in core module")
            elif isinstance(node, ast.ImportFrom) and node.module:
                parts = node.module.split(".")
                if any(p in FORBIDDEN_CORE_IMPORTS for p in parts):
                    hits.append(f"{path}:{node.lineno}: forbidden import from '{node.module}' in core module")
    return hits


def count_oversized_files(src_dir: Path, max_lines: int = MAX_FILE_LINES) -> list[str]:
    hits: list[str] = []
    for path in _iter_py_files(src_dir):
        lines = path.read_text(encoding="utf-8").splitlines()
        if len(lines) > max_lines:
            hits.append(f"{path.name}: {len(lines)} lines (> {max_lines})")
    return hits


def count_prototype_shortcut_leaks(src_dir: Path) -> list[str]:
    pattern = re.compile(r"PROTOTYPE-SHORTCUT:")
    hits: list[str] = []
    for path in _iter_py_files(src_dir):
        for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if pattern.search(line):
                hits.append(f"{path}:{idx}: PROTOTYPE-SHORTCUT leaked outside spike/")
    return hits


def count_phi_and_medical_leaks(root: Path) -> list[str]:
    """SFU REB Guard: ensure no raw DICOM/NIfTI/Maya binaries sit inside tracked code/docs/reports."""
    hits: list[str] = []
    for folder_name in ("src", "tests", "scripts", "docs", "configs", "phase_report"):
        folder = root / folder_name
        if not folder.is_dir():
            continue
        for path in folder.rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            name_upper = path.name.upper()
            if name_upper == "DICOMDIR" or path.suffix.lower() in FORBIDDEN_TRACKED_MEDICAL_EXTS:
                hits.append(f"{path.relative_to(root).as_posix()}: forbidden medical/binary file in tracked folder")
    return hits


def count_ruff_issues(root: Path, targets: list[str]) -> tuple[int, str]:
    ruff = _venv_exe(root, "ruff")
    existing = [t for t in targets if (root / t).exists()]
    if not existing:
        return 0, ""
    proc = subprocess.run(
        [ruff, "check", "--output-format", "json", *existing],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    try:
        items = json.loads(proc.stdout or "[]")
        sample = "\n".join(
            f"  {it.get('filename')}:{it.get('location', {}).get('row')}: [{it.get('code')}] {it.get('message')}"
            for it in items[:10]
        )
        return len(items), sample
    except json.JSONDecodeError:
        return 1, proc.stderr or proc.stdout


def count_pyright_errors(root: Path, targets: list[str]) -> tuple[int, str]:
    pyright = _venv_exe(root, "pyright")
    python_exe = _venv_exe(root, "python")
    existing = [t for t in targets if (root / t).exists()]
    if not existing:
        return 0, ""
    proc = subprocess.run(
        [pyright, "--outputjson", "--pythonpath", python_exe, *existing],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    try:
        data = json.loads(proc.stdout or "{}")
        summary = data.get("summary", {})
        err_count = int(summary.get("errorCount", 0))
        diags = [d for d in data.get("generalDiagnostics", []) if d.get("severity") == "error"]
        sample = "\n".join(
            f"  {d.get('file')}:{d.get('range', {}).get('start', {}).get('line', 0) + 1}: {d.get('message')}"
            for d in diags[:8]
        )
        return err_count, sample
    except json.JSONDecodeError:
        return 1, proc.stderr or proc.stdout


def collect_metrics(root: Path, include_external: bool = True) -> tuple[dict[str, int], dict[str, str]]:
    src_dir = root / "src"
    scripts_dir = root / "scripts"
    py_files = _iter_py_files(src_dir) + _iter_py_files(scripts_dir)

    enc_hits = count_missing_encoding(py_files)
    arch_hits = count_arch_boundary(src_dir)
    size_hits = count_oversized_files(src_dir)
    leak_hits = count_prototype_shortcut_leaks(src_dir)
    phi_hits = count_phi_and_medical_leaks(root)

    metrics: dict[str, int] = {
        "missing_encoding": len(enc_hits),
        "arch_boundary": len(arch_hits),
        "oversized_files": len(size_hits),
        "prototype_shortcut_leaks": len(leak_hits),
        "phi_medical_leaks": len(phi_hits),
    }
    details: dict[str, str] = {
        "missing_encoding": "\n".join(f"  {h}" for h in enc_hits[:8]),
        "arch_boundary": "\n".join(f"  {h}" for h in arch_hits[:8]),
        "oversized_files": "\n".join(f"  {h}" for h in size_hits[:8]),
        "prototype_shortcut_leaks": "\n".join(f"  {h}" for h in leak_hits[:8]),
        "phi_medical_leaks": "\n".join(f"  {h}" for h in phi_hits[:8]),
    }

    if include_external:
        ruff_n, ruff_sample = count_ruff_issues(root, ["src", "tests", "scripts"])
        pyright_n, pyright_sample = count_pyright_errors(root, ["src", "scripts"])
        metrics["ruff_lint"] = ruff_n
        metrics["pyright_errors"] = pyright_n
        details["ruff_lint"] = ruff_sample
        details["pyright_errors"] = pyright_sample

    return metrics, details


def run_self_test() -> int:
    """Deliberately inject one error per ratchet rule to prove checks really fail."""
    with tempfile.TemporaryDirectory(prefix="ratchet_selftest_") as tmp:
        tmp_root = Path(tmp)
        src = tmp_root / "src"
        src.mkdir()
        docs = tmp_root / "docs"
        docs.mkdir()

        bad_core = src / "config_loader.py"
        lines = [
            "import matplotlib.pyplot as plt",
            "# PROTOTYPE-SHORTCUT: fake shortcut leaked into src",
            "def f(p):",
            "    return open(p, 'r').read()",
        ] + [f"x_{i} = {i}" for i in range(MAX_FILE_LINES + 5)]
        bad_core.write_text("\n".join(lines) + "\n", encoding="utf-8")
        (docs / "leaked_scan.dcm").write_bytes(b"DICM")

        metrics, _ = collect_metrics(tmp_root, include_external=False)
        expected_nonzero = [
            "missing_encoding",
            "arch_boundary",
            "oversized_files",
            "prototype_shortcut_leaks",
            "phi_medical_leaks",
        ]
        failed = [k for k in expected_nonzero if metrics.get(k, 0) <= 0]
        if failed:
            print(f"[SELF-TEST FAIL] Ratchet failed to catch injected errors: {failed} (got {metrics})")
            return 1

        bad_syntax = src / "undef.py"
        bad_syntax.write_text("print(definitely_undefined_symbol)\n", encoding="utf-8")
        ruff = _venv_exe(ROOT, "ruff")
        proc = subprocess.run(
            [ruff, "check", "--select", "E9,F63,F7,F82", str(bad_syntax)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if proc.returncode == 0:
            print("[SELF-TEST FAIL] Ruff failed to catch undefined symbol.")
            return 1

    print("[SELF-TEST PASS] All ratchet detectors (including SFU REB PHI guard) and hard-ruff gate caught injected violations.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Shrink-Only Lint, Architecture & SFU REB PHI Ratchet")
    parser.add_argument("--init", action="store_true", help="Write initial baseline file")
    parser.add_argument("--force", action="store_true", help="Overwrite existing baseline with --init")
    parser.add_argument("--tighten", action="store_true", help="Lower baseline counts where metrics improved")
    parser.add_argument("--self-test", action="store_true", help="Verify checks fail on deliberate violations")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    metrics, details = collect_metrics(ROOT, include_external=True)

    if args.init:
        if BASELINE_PATH.exists() and not args.force:
            print(f"Baseline already exists at {BASELINE_PATH}. Use --tighten or --init --force.")
            return 1
        BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
        baseline: dict[str, Any] = dict(metrics)
        baseline["prototype_shortcut_leaks"] = 0
        baseline["phi_medical_leaks"] = 0
        BASELINE_PATH.write_text(json.dumps(baseline, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Wrote initial ratchet baseline to {BASELINE_PATH}: {baseline}")
        return 0

    if not BASELINE_PATH.is_file():
        print(f"[RATCHET FAIL] Missing baseline {BASELINE_PATH}. Run with --init first.")
        return 1

    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    regressions: list[str] = []
    improvements: list[str] = []

    for key, current in sorted(metrics.items()):
        limit = int(baseline.get(key, 0))
        if current > limit:
            regressions.append(f"  - {key}: {current} > baseline {limit}")
            if details.get(key):
                regressions.append(details[key])
        elif current < limit:
            improvements.append(f"  - {key}: {current} < baseline {limit}")

    if args.tighten:
        if regressions:
            print("[RATCHET FAIL] Cannot tighten while regressions exist:\n" + "\n".join(regressions))
            return 1
        new_baseline = {k: min(int(baseline.get(k, v)), v) for k, v in metrics.items()}
        new_baseline["prototype_shortcut_leaks"] = 0
        new_baseline["phi_medical_leaks"] = 0
        BASELINE_PATH.write_text(json.dumps(new_baseline, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"[RATCHET TIGHTENED] Updated {BASELINE_PATH}: {new_baseline}")
        return 0

    if regressions:
        print("[RATCHET FAIL] Quality regression detected (shrink-only gate):\n" + "\n".join(regressions))
        return 1

    print("[RATCHET PASS] All metrics <= baseline:", json.dumps(metrics, sort_keys=True))
    if improvements:
        print("Improvements detected (run `python scripts/ratchet.py --tighten` to lock in):\n" + "\n".join(improvements))
    return 0


if __name__ == "__main__":
    sys.exit(main())
