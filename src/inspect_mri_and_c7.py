"""Multi-Contrast MRI (`SUB-001`) & C7_RenderBench / Maya v15 Geometry Inspector (`T4`).

Produces:
  - Structured anonymized JSON inventory (`outputs/phase1/t4_mri_c7_summary.json`)
  - Orthogonal internal MRI QC gallery (`phase_report/assets/phase1/t4_sub001_mri_sequences_qc.png`)
  - Voxel-spacing & anisotropy comparison chart (`phase_report/assets/phase1/t4_sub001_resolution_audit.png`)
  - C7 Ziva VFX 2.2 v15 tissue & expression motion chart (`phase_report/assets/phase1/t4_c7_v15_summary.png`)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.config_loader import load_mri_biomechanics_params

ROOT = Path(__file__).resolve().parents[1]


def inspect_c7_renderbench(c7_root: Path) -> dict[str, Any]:
    """Audit `C7_RenderBench_v1_Shared` static v15 anatomy and dynamic Ziva VFX 2.2 sequences."""
    data_dir = c7_root / "data"
    if not data_dir.is_dir():
        raise FileNotFoundError(f"C7_RenderBench data directory not found: {data_dir}")

    static_z = np.load(data_dir / "static.npz", allow_pickle=True)
    muscles_z = np.load(data_dir / "static_muscles.npz", allow_pickle=True)
    eyes_z = np.load(data_dir / "v15_uv_and_eyes.npz", allow_pickle=True)
    rest_lm = json.loads((data_dir / "v15_rest_landmarks.json").read_text(encoding="utf-8"))

    scene_unit_mm = float(static_z["scene_unit_mm"])
    skull_v = static_z["skull_verts"]
    skull_bbox_mm = (skull_v.max(axis=0) - skull_v.min(axis=0)) * scene_unit_mm

    mesh_names = [str(x) for x in muscles_z["mesh_names"].tolist()]
    named_muscles = [m for m in mesh_names if not m.startswith("polySurface")]

    tiers: dict[str, list[dict[str, Any]]] = {"tier_a": [], "tier_b": []}
    for tier_name in ("tier_a", "tier_b"):
        tier_dir = data_dir / tier_name
        if not tier_dir.is_dir():
            continue
        for seq_dir in sorted(p for p in tier_dir.iterdir() if p.is_dir()):
            info_path = seq_dir / "info.json"
            geom_path = seq_dir / "geometry.npz"
            if not info_path.is_file():
                continue
            info = json.loads(info_path.read_text(encoding="utf-8"))
            entry: dict[str, Any] = {
                "sequence": info.get("sequence", seq_dir.name),
                "physics_provenance": info.get("physics_provenance", "unknown"),
                "n_frames": int(info.get("n_frames", 0)),
                "oor_max_move_mm": float(info.get("oor_max_move_mm", 0.0)),
                "skin_max_move_mm": float(info.get("skin_max_move_mm", 0.0)),
                "landmark_max_move_mm": float(info.get("landmark_max_move_mm", 0.0)),
                "jaw_rotation_deg": float(info.get("jaw_rotation_deg", 0.0)),
                "ziva_solve_s": float(info.get("ziva_solve_s", 0.0)),
                "has_geometry_npz": geom_path.is_file(),
            }
            tiers[tier_name].append(entry)

    return {
        "c7_root": str(c7_root),
        "scene_unit_mm": scene_unit_mm,
        "static_counts": {
            "skull_verts": int(static_z["skull_verts"].shape[0]),
            "skull_tris": int(static_z["skull_tris"].shape[0]),
            "skin_tris": int(static_z["skin_tris"].shape[0]),
            "oor_tris": int(static_z["oor_tris"].shape[0]),
            "jaw_tris": int(static_z["jaw_tris"].shape[0]),
            "teeth_up_verts": int(static_z["teeth_up_verts"].shape[0]),
            "teeth_down_verts": int(static_z["teeth_down_verts"].shape[0]),
            "eye_l_verts": int(eyes_z["eye_l_verts"].shape[0]),
            "eye_r_verts": int(eyes_z["eye_r_verts"].shape[0]),
            "tongue_verts": int(eyes_z["tongue_verts"].shape[0]),
            "total_muscle_meshes": len(mesh_names),
            "named_anatomical_meshes": len(named_muscles),
            "muscle_verts_total": int(muscles_z["muscle_verts"].shape[0]),
            "muscle_tris_total": int(muscles_z["muscle_tris"].shape[0]),
        },
        "skull_bbox_mm": [round(float(x), 2) for x in skull_bbox_mm.tolist()],
        "rest_landmark_groups": list(rest_lm.keys()),
        "named_anatomical_meshes": named_muscles,
        "tiers": tiers,
    }


def _normalize_slice(slc: np.ndarray) -> np.ndarray:
    arr = slc.astype(np.float32)
    lo, hi = np.percentile(arr, [1, 99.5])
    if hi <= lo:
        return np.zeros_like(arr)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


def render_phase1_figures(
    mri_manifest: dict[str, Any],
    mri_dir: Path,
    c7_summary: dict[str, Any],
    assets_dir: Path,
) -> dict[str, str]:
    """Generate anonymized Phase 1 visual figures for `phase1_report.html`."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import SimpleITK as sitk

    assets_dir.mkdir(parents=True, exist_ok=True)
    generated: dict[str, str] = {}

    # 1. Orthogonal internal anatomy QC contact sheet (Key Head MRI sequences — zero PHI)
    series_list = mri_manifest.get("series", [])
    preferred_keys = [
        ("SDY00004", "SRS00001", "Primary 3D Anatomy"),
        ("SDY00004", "SRS00004", "Jackie Baseline"),
        ("SDY00004", "SRS00002", "T1 Coronal Reformat"),
        ("SDY00004", "SRS00003", "T1 Sagittal Reformat"),
        ("SDY00004", "SRS00011", "Full Lower-Face FOV"),
        ("SDY00003", "SRS00003", "C-Spine Sagittal"),
    ]
    selected: list[tuple[dict[str, Any], str]] = []
    for sdy, srs, role in preferred_keys:
        for item in series_list:
            if item["study_folder"] == sdy and item["series_folder"] == srs:
                desc = item["technical_tags"].get("SeriesDescription", srs)
                selected.append((item, f"{desc} ({role})"))
                break

    if selected:
        fig, axes = plt.subplots(2, 3, figsize=(15, 10), facecolor="#0f172a")
        for ax, (item, label) in zip(axes.ravel(), selected, strict=False):
            img = sitk.ReadImage(str(mri_dir / item["nifti_file"]))
            vol = sitk.GetArrayFromImage(img)
            mid_z = vol.shape[0] // 2
            # For Jackie's T2W series, show slice 15 (orbital mid-plane) for direct comparison
            if item["series_folder"] == "SRS00004" and item["study_folder"] == "SDY00004" and vol.shape[0] > 15:
                mid_z = 15
            ax.imshow(_normalize_slice(vol[mid_z]), cmap="gray", aspect="equal")
            sp = item["spacing_xyz_mm"]
            ax.set_title(
                f"{label}\nshape={tuple(item['shape_zyx'])} | spacing=({sp[0]:.2f}, {sp[1]:.2f}, {sp[2]:.2f}) mm | z={mid_z}",
                color="#f8fafc",
                fontsize=9.5,
                pad=8,
            )
            ax.axis("off")
        for ax in axes.ravel()[len(selected) :]:
            ax.axis("off")
        fig.suptitle(
            f"Participant {mri_manifest['participant_id']} (SFU REB Anonymized) — Multi-Contrast Internal MRI Sequence QC",
            color="#ffffff",
            fontsize=13,
            fontweight="bold",
            y=0.98,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
        p_qc = assets_dir / "t4_sub001_mri_sequences_qc.png"
        fig.savefig(p_qc, dpi=150, facecolor=fig.get_facecolor())
        plt.close(fig)
        generated["mri_qc"] = p_qc.name

    # 2. Voxel Spacing & Anisotropy Ratio Audit across all Head MRI Series
    head_series = [s for s in series_list if s["study_folder"] == "SDY00004"]
    if head_series:
        labels = [
            f"{s['series_folder']}: {s['technical_tags'].get('SeriesDescription', s['series_folder'])[:22]}"
            for s in head_series
        ]
        slice_mm = [s["spacing_xyz_mm"][2] for s in head_series]
        inplane_mm = [s["spacing_xyz_mm"][0] for s in head_series]
        aniso = [s["anisotropy_ratio"] for s in head_series]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5), facecolor="#ffffff")
        y = np.arange(len(labels))
        ax1.barh(y - 0.18, inplane_mm, height=0.35, label="In-Plane Spacing (mm)", color="#2563eb")
        ax1.barh(y + 0.18, slice_mm, height=0.35, label="Through-Plane Slice Spacing (mm)", color="#f59e0b")
        ax1.set_yticks(y)
        ax1.set_yticklabels(labels, fontsize=8.5)
        ax1.invert_yaxis()
        ax1.set_xlabel("Voxel Spacing (mm)")
        ax1.set_title("SUB-001 Head MRI (SDY00004): In-Plane vs. Slice Spacing")
        ax1.grid(axis="x", alpha=0.3)
        ax1.legend(fontsize=8.5)

        colors = ["#0f9d58" if a <= 2.0 else ("#f59e0b" if a <= 5.0 else "#dc2626") for a in aniso]
        ax2.barh(y, aniso, color=colors)
        ax2.axvline(2.0, color="#0f9d58", linestyle="--", linewidth=1.2, label="Near-Isotropic Threshold (2.0x)")
        ax2.set_yticks(y)
        ax2.set_yticklabels([s["series_folder"] for s in head_series], fontsize=8.5)
        ax2.invert_yaxis()
        ax2.set_xlabel("Anisotropy Ratio (max / min spacing)")
        ax2.set_title("Through-Plane Anisotropy Ratio (Lower = Better 3D Fidelity)")
        ax2.grid(axis="x", alpha=0.3)
        ax2.legend(fontsize=8.5)

        fig.tight_layout()
        p_res = assets_dir / "t4_sub001_resolution_audit.png"
        fig.savefig(p_res, dpi=150)
        plt.close(fig)
        generated["resolution_audit"] = p_res.name

    # 3. C7_RenderBench Ziva VFX 2.2 Tier-A Motion & Solve-Time Audit
    tier_a = c7_summary.get("tiers", {}).get("tier_a", [])
    if tier_a:
        seq_names = [s["sequence"] for s in tier_a]
        oor_mm = [s["oor_max_move_mm"] for s in tier_a]
        skin_mm = [s["skin_max_move_mm"] for s in tier_a]
        lm_mm = [s["landmark_max_move_mm"] for s in tier_a]
        solve_s = [s["ziva_solve_s"] for s in tier_a]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.2), facecolor="#ffffff")
        x = np.arange(len(seq_names))
        w = 0.26
        ax1.bar(x - w, oor_mm, width=w, label="OOR Muscle Max Disp (mm)", color="#7c3aed")
        ax1.bar(x, skin_mm, width=w, label="Skin Max Disp (mm)", color="#2563eb")
        ax1.bar(x + w, lm_mm, width=w, label="300-Landmark Max Disp (mm)", color="#0d9488")
        ax1.set_xticks(x)
        ax1.set_xticklabels(seq_names, rotation=28, ha="right", fontsize=8.5)
        ax1.set_ylabel("Peak 3D Displacement (mm)")
        ax1.set_title("Lab Ziva VFX 2.2 (C7 Tier-A): Peak Tissue Displacements")
        ax1.grid(axis="y", alpha=0.3)
        ax1.legend(fontsize=8.5)

        ax2.bar(x, solve_s, color="#0369a1")
        ax2.set_xticks(x)
        ax2.set_xticklabels(seq_names, rotation=28, ha="right", fontsize=8.5)
        ax2.set_ylabel("Ziva FEM Solve Wall-Clock Time (s)")
        ax2.set_title("Ziva VFX 2.2 Simulation Runtime per Sequence")
        ax2.grid(axis="y", alpha=0.3)

        fig.tight_layout()
        p_c7 = assets_dir / "t4_c7_v15_summary.png"
        fig.savefig(p_c7, dpi=150)
        plt.close(fig)
        generated["c7_summary"] = p_c7.name

    return generated


def run_phase1_inspection(participant_id: str = "SUB-001") -> dict[str, Any]:
    """Run full Phase 1 geometry inspection across anonymized SUB-001 MRI and C7_RenderBench."""
    cfg = load_mri_biomechanics_params()
    mri_dir = ROOT / "data" / "mri_local" / participant_id
    inv_path = mri_dir / f"{participant_id}_mri_inventory.json"
    if not inv_path.is_file():
        raise FileNotFoundError(f"Run `python -m src.deidentify` first; missing {inv_path}")

    mri_manifest = json.loads(inv_path.read_text(encoding="utf-8"))
    c7_root = Path(cfg["local_data_paths"]["c7_renderbench_root"])
    c7_summary = inspect_c7_renderbench(c7_root)

    assets_dir = ROOT / "phase_report" / "assets" / "phase1"
    figures = render_phase1_figures(mri_manifest, mri_dir, c7_summary, assets_dir)

    summary = {
        "participant_id": participant_id,
        "mri_series_count": mri_manifest["n_exported_series"],
        "mri_excluded_studies": mri_manifest["excluded_studies"],
        "c7_summary": c7_summary,
        "figures": figures,
    }
    out_path = ROOT / "outputs" / "phase1" / "t4_mri_c7_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect anonymized MRI + C7_RenderBench geometry (T4)")
    parser.add_argument("--participant-id", default="SUB-001")
    args = parser.parse_args()
    summary = run_phase1_inspection(participant_id=args.participant_id)
    print(
        f"[OK] Inspected {summary['mri_series_count']} MRI series + "
        f"{len(summary['c7_summary']['tiers']['tier_a'])} C7 Tier-A sequences -> "
        f"figures={list(summary['figures'].values())}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
