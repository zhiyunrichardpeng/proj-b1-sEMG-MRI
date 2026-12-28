"""Environment & repository integrity tests (T1)."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_required_project_structure_exists() -> None:
    expected_dirs = [
        ".agents",
        ".claude",
        ".verify",
        "configs",
        "data",
        "docs",
        "docs/adr",
        "docs/templates",
        "phase_report",
        "scripts",
        "scripts/maya",
        "spike",
        "src",
        "tests",
    ]
    for rel in expected_dirs:
        assert (ROOT / rel).is_dir(), f"Missing required directory: {rel}"

    expected_files = [
        "AGENTS.md",
        "CLAUDE.md",
        "CODING_STANDARDS.md",
        "README.md",
        "project_plan.html",
        "pyproject.toml",
        "requirements.txt",
        "requirements-dev.txt",
        "configs/mri_biomechanics_params.yaml",
        "docs/INDEX.md",
        "docs/glossary.md",
        "scripts/verify.py",
        "scripts/ratchet.py",
        "scripts/maya/connect_maya2023_mcp.ps1",
    ]
    for rel in expected_files:
        assert (ROOT / rel).is_file(), f"Missing required file: {rel}"


def test_project_plan_has_all_40_tasks_and_7_phases() -> None:
    html = (ROOT / "project_plan.html").read_text(encoding="utf-8")
    for p in range(1, 8):
        assert f"Phase {p}:" in html, f"project_plan.html missing Phase {p}"
    for i in range(1, 41):
        assert f'id: "T{i}"' in html, f"project_plan.html missing task T{i}"
