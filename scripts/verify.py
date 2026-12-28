"""Single-command T0 Local Mechanical Gate (< 2 min, 0 LLM tokens).

Runs:
  1. Hard syntax / undefined-name check (`ruff E9,F63,F7,F82`)
  2. Shrink-Only Lint, Architecture & SFU REB PHI Ratchet (`scripts/ratchet.py`)
  3. Unit & anti-hallucination test suite (`pytest`)
  4. Real-entry smoke run (real YAML config + sEMG placeholder contract check)
  5. Writes `.local/verify.stamp` on pass.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

from verify_stamp import write_stamp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _venv_exe(name: str) -> str:
    win = ROOT / ".venv" / "Scripts" / f"{name}.exe"
    if win.is_file():
        return str(win)
    unix = ROOT / ".venv" / "bin" / name
    if unix.is_file():
        return str(unix)
    return name


def _run_step(label: str, cmd: list[str]) -> tuple[bool, float]:
    t0 = time.perf_counter()
    print(f"\n==> [T0] {label}")
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    proc = subprocess.run(
        cmd,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    dt = time.perf_counter() - t0
    stdout = (proc.stdout or "").strip()
    stderr = (proc.stderr or "").strip()
    if stdout:
        print(stdout)
    if stderr:
        print(stderr, file=sys.stderr)
    if proc.returncode != 0:
        print(f"[FAIL] {label} exited with code {proc.returncode} ({dt:.2f}s)")
        return False, dt
    print(f"[PASS] {label} ({dt:.2f}s)")
    return True, dt


def run_real_entry_smoke() -> tuple[bool, float]:
    """Real-entry smoke run: load real MRI biomechanics config & validate sEMG placeholder."""
    t0 = time.perf_counter()
    print("\n==> [T0] Real-entry smoke run (config_loader + SFU REB policy + sEMG placeholder)")
    try:
        from src.config_loader import load_mri_biomechanics_params
        from src.semg_placeholder import build_placeholder_bundle, evaluate_semg_alignment

        cfg = load_mri_biomechanics_params()
        ethics = cfg["ethics_and_privacy"]
        if ethics.get("id_prefix") != "SUB-" or not ethics.get("require_non_reidentification_notice"):
            raise AssertionError("SFU REB ethics config missing required anonymization settings.")

        tissues = cfg["priority_tissues_v15"]
        for required in ("orbicularis_oris", "orbicularis_oculi_l", "frontalis", "skull", "mandible"):
            if required not in tissues:
                raise AssertionError(f"Missing required v15 priority tissue: {required}")

        bundle = build_placeholder_bundle(participant_id="SUB-001", expression_id="AU12")
        eval_res = evaluate_semg_alignment(bundle, sim_time_s=[0.0, 0.5, 1.0])
        if eval_res["status"] != "placeholder_pending_teammate":
            raise AssertionError(f"Unexpected sEMG placeholder status: {eval_res}")

        dt = time.perf_counter() - t0
        print(
            f"[PASS] Real-entry smoke run ({len(tissues)} priority tissues, "
            f"SFU REB policy=OK, sEMG={eval_res['status']}) ({dt:.2f}s)"
        )
        return True, dt
    except Exception as exc:
        dt = time.perf_counter() - t0
        print(f"[FAIL] Real-entry smoke run: {exc} ({dt:.2f}s)", file=sys.stderr)
        return False, dt


def main() -> int:
    t_start = time.perf_counter()
    py = _venv_exe("python")
    ruff = _venv_exe("ruff")

    steps: list[tuple[str, list[str]]] = [
        ("Hard syntax & undefined check (ruff E9/F63/F7/F82)", [ruff, "check", "--select", "E9,F63,F7,F82", "src", "tests", "scripts"]),
        ("Shrink-Only Lint, Architecture & SFU REB PHI Ratchet", [py, "scripts/ratchet.py"]),
        ("Pytest verification suite", [py, "-m", "pytest", "-q", "-m", "not slow and not maya"]),
    ]

    for label, cmd in steps:
        ok, _ = _run_step(label, cmd)
        if not ok:
            print("\n[T0 VERIFY FAILED] Fix the issue above and re-run `scripts/verify.py`.")
            return 1

    ok, _ = run_real_entry_smoke()
    if not ok:
        print("\n[T0 VERIFY FAILED] Real-entry smoke test failed.")
        return 1

    total = time.perf_counter() - t_start
    stamp = write_stamp(duration_sec=total, check_level="T0-full", root=ROOT)
    print(f"\n[T0 VERIFY PASS] All gates green in {total:.2f}s | stamp={stamp['worktree_hash'][:12]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
