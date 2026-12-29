"""Phase 4 (`T19`–`T24`, MVP v0.1): End-to-End Dual-Modality MRI + sEMG Automated Validation Pipeline.

Single-command CLI integrating:
  1. Anonymized `SUB-001` 14-tissue MRI-derived meshes (`outputs/phase3/meshes/`, LPS `mm`)
  2. Real lab `C7_RenderBench_v1_Shared` Ziva VFX 2.2 FEM meshes & trajectories (`mm`)
  3. Real 60-subject sEMG audit ground truth (`outputs/phase1/t5_semg_audit_summary.json`)
  4. Skull-anchored Umeyama + trimmed ICP registration (`det(R) == +1`)
  5. All 3 quantitative error pillars (Structural, Kinematic, Energy) + Real Geodesic Fridlund sEMG Alignment
  6. 3D signed-error heatmap renders & JSON/CSV export bundle.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import trimesh

from src.error_metrics import (
    compute_kinematic_trajectory_metrics_mm,
    compute_soft_tissue_depth_mm,
    compute_surface_distance_metrics_mm,
    compute_surface_energy_proxy_mj,
)
from src.semg_metrics import evaluate_real_semg_alignment, evaluate_virtual_electrode_deformation
from src.spatial_registration import (
    apply_transform,
    load_c7_v15_anatomical_meshes_mm,
    map_fridlund_electrodes_to_v15_mm,
    register_c7_to_mri_skull_anchored,
)

ROOT = Path(__file__).resolve().parents[1]
C7_DATA_DIR = Path(
    r"C:\Users\zpa18\OneDrive - Simon Fraser University (1sfu)\physically based facial model"
    r"\Eugene-lab-summer26\proj-c7-ai-render-acceleration\C7_RenderBench_v1_Shared\data"
)

SHARED_V15_MRI_TISSUES: tuple[str, ...] = (
    "skull",
    "mandible",
    "eyeball_l",
    "eyeball_r",
    "orbicularis_oris",
    "orbicularis_oculi_l",
    "orbicularis_oculi_r",
    "frontalis",
    "tongue",
    "skin_and_subcutis",
)


def _crop_c7_to_mri_z_fov(c7_pts: np.ndarray, mri_pts: np.ndarray, pad_mm: float = 4.0) -> np.ndarray:
    """Restrict C7 full-head/neck vertices to SUB-001's axial MRI FOV so neck cutoff does not bias HD95."""
    z_lo = float(mri_pts[:, 2].min()) - pad_mm
    z_hi = float(mri_pts[:, 2].max()) + pad_mm
    keep = (c7_pts[:, 2] >= z_lo) & (c7_pts[:, 2] <= z_hi)
    return c7_pts[keep] if int(keep.sum()) >= 50 else c7_pts


def _registration_figure(
    path: Path, participant_id: str, mri: dict[str, trimesh.Trimesh],
    aligned: dict[str, np.ndarray], triangles: dict[str, np.ndarray],
) -> None:
    """Compare registered anatomy at one parallel scale in physical LPS mm."""
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    from src.phase3_mesh_and_qa import _BACKGROUND, _render_panel, _tissue_legend

    names = ("skull", "mandible", "eyeball_l", "eyeball_r", "orbicularis_oris")
    maya = {name: trimesh.Trimesh(aligned[name], triangles[name], process=False) for name in names}
    surfaces = [group[name] for group in (mri, maya) for name in names]
    bounds = np.vstack([mesh.bounds for mesh in surfaces])
    center = (bounds.min(axis=0) + bounds.max(axis=0)) / 2
    radius = 0.54 * float(np.ptp(bounds[:, [0, 2]], axis=0).max())
    panels = [
        (f"A   {participant_id} MRI anatomy", mri, names, None),
        ("B   Registered Maya v15 anatomy", maya, names, None),
        ("C   Point-to-surface registration error (mm)", maya, ("skull", "mandible", "orbicularis_oris"), mri),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(18, 8.5), facecolor=_BACKGROUND)
    try:
        fig.suptitle("Skull-anchored registration", color="#0f172a", fontsize=20, weight="bold", y=0.97)
        fig.subplots_adjust(left=0.015, right=0.985, top=0.85, bottom=0.18, wspace=0.025)
        for ax, (label, meshes, tissues, targets) in zip(axes, panels, strict=True):
            ax.imshow(_render_panel(meshes, tissues, center, radius, targets=targets))
            ax.set_title(label, color="#334155", fontsize=13, weight="bold", pad=12)
            ax.axis("off")
        _tissue_legend(fig, set(names), len(names))
        bar = fig.colorbar(
            ScalarMappable(norm=Normalize(0, 10), cmap="viridis"),
            cax=fig.add_axes((0.705, 0.148, 0.235, 0.018)), orientation="horizontal",
            ticks=range(0, 11, 2), extend="max",
        )
        bar.set_label("Surface Distance (mm)", color="#0f172a")
        bar.ax.tick_params(colors="#334155")
        fig.text(0.34, 0.125, "MRI and registered Maya v15 share the same anterior view and scale in LPS mm.",
                 ha="center", color="#334155", fontsize=11)
        fig.savefig(path, dpi=200)
    finally:
        plt.close(fig)


def run_phase4_mvp_pipeline(participant_id: str = "SUB-001") -> dict[str, Any]:
    """Execute Phase 4 MVP v0.1 automated validation pipeline (`T19`–`T24`)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pyvista as pv

    t0 = time.perf_counter()
    mri_mesh_dir = ROOT / "outputs" / "phase3" / "meshes"
    out_dir = ROOT / "outputs" / "phase4"
    assets_dir = ROOT / "phase_report" / "assets" / "phase4"
    out_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load C7_RenderBench v15 neutral anatomy (mm) & register to SUB-001 MRI (T19-T20)
    c7_verts, c7_tris, sc_mm = load_c7_v15_anatomical_meshes_mm(C7_DATA_DIR)
    reg = register_c7_to_mri_skull_anchored(c7_verts, mri_mesh_dir, participant_id=participant_id)
    rot = np.asarray(reg["rotation"], dtype=np.float64)
    trans = np.asarray(reg["translation_mm"], dtype=np.float64)
    scale = float(reg["scale_factor_c7_to_sub001"])

    c7_aligned: dict[str, np.ndarray] = {k: apply_transform(v, rot, trans, scale) for k, v in c7_verts.items()}

    # 2. Pillar I (T21): Structural Integrity & Soft-Tissue Depth across all 13 shared v15↔MRI tissues
    tissue_rows: list[dict[str, Any]] = []
    signed_error_skin_mm: np.ndarray | None = None
    mri_meshes: dict[str, trimesh.Trimesh] = {}

    for tname in SHARED_V15_MRI_TISSUES:
        m_path = mri_mesh_dir / f"{participant_id}_{tname}.stl"
        if not m_path.is_file() or tname not in c7_aligned:
            continue
        m_obj = trimesh.load(str(m_path), force="mesh")
        assert isinstance(m_obj, trimesh.Trimesh)
        mri_meshes[tname] = m_obj
        mri_v = np.asarray(m_obj.vertices, dtype=np.float64)
        c7_v = _crop_c7_to_mri_z_fov(c7_aligned[tname], mri_v)

        # For skin_and_subcutis, v15 is an anterior face mask while SUB-001 MRI is a full 360-deg head:
        # crop MRI skin to v15's 3D anterior face bounding box (+6 mm) for fair face-to-face comparison!
        if tname == "skin_and_subcutis":
            lo_b = c7_v.min(axis=0) - 6.0
            hi_b = c7_v.max(axis=0) + 6.0
            in_face = np.all((mri_v >= lo_b[None, :]) & (mri_v <= hi_b[None, :]), axis=1)
            mri_v_cmp = mri_v[in_face] if int(in_face.sum()) >= 500 else mri_v
        else:
            mri_v_cmp = mri_v

        # Subsample dense meshes deterministically for fast exact KD-tree distance queries
        rng = np.random.default_rng(101)
        mri_eval = mri_v_cmp[rng.choice(len(mri_v_cmp), min(len(mri_v_cmp), 12000), replace=False)]
        c7_eval = c7_v[rng.choice(len(c7_v), min(len(c7_v), 12000), replace=False)]

        dm = compute_surface_distance_metrics_mm(c7_eval, mri_eval)
        if tname == "skin_and_subcutis":
            # Full-vertex signed error on C7 skin for 3D PyVista heatmap
            dm_full = compute_surface_distance_metrics_mm(c7_aligned["skin_and_subcutis"], mri_eval)
            signed_error_skin_mm = np.asarray(dm_full["signed_errors_a_mm"], dtype=np.float64)

        c_mri = mri_v.mean(axis=0)
        c_c7 = c7_v.mean(axis=0)
        centroid_err_mm = float(np.linalg.norm(c_c7 - c_mri))

        tissue_rows.append(
            {
                "tissue": tname,
                "hd95_mm": dm["hd95_mm"],
                "assd_mm": dm["assd_mm"],
                "rmsd_mm": dm["rmsd_mm"],
                "mean_signed_mm": dm["mean_signed_mm"],
                "centroid_err_mm": round(centroid_err_mm, 2),
                "c7_verts_in_fov": int(len(c7_v)),
                "mri_verts": int(len(mri_v)),
            }
        )

    tissue_df = pd.DataFrame(tissue_rows)
    tissue_df.to_csv(out_dir / "t21_t23_per_tissue_metrics.csv", index=False)

    # Soft-tissue depth comparison (skin-to-skull/mandible)
    mri_bone = np.vstack([np.asarray(mri_meshes["skull"].vertices), np.asarray(mri_meshes["mandible"].vertices)])
    c7_bone = np.vstack([c7_aligned["skull"], c7_aligned["mandible"]])
    depth_mri = compute_soft_tissue_depth_mm(np.asarray(mri_meshes["skin_and_subcutis"].vertices)[::5], mri_bone[::5])
    depth_c7 = compute_soft_tissue_depth_mm(
        _crop_c7_to_mri_z_fov(c7_aligned["skin_and_subcutis"], np.asarray(mri_meshes["skin_and_subcutis"].vertices)),
        c7_bone,
    )

    # 3. Pillar II & III (T22-T23): Ziva VFX 2.2 Kinematics, Neo-Hookean Energy & Real sEMG Alignment
    core_seqs = ("AU12", "AU22", "AU25", "happy_compound", "phoneme_AA")
    elec_v15 = map_fridlund_electrodes_to_v15_mm(c7_verts["skin_and_subcutis"])
    seq_metrics: dict[str, dict[str, Any]] = {}

    for seq in core_seqs:
        g = np.load(C7_DATA_DIR / "tier_a" / seq / "geometry.npz", allow_pickle=True)
        skin_seq = g["skin_verts"].astype(np.float64) * sc_mm
        oor_seq = g["oor_verts"].astype(np.float64) * sc_mm
        lm_seq = g["landmarks"].astype(np.float64) * sc_mm

        # Compare nonlinear Ziva FEM path against linear-interpolation (LBS-like) reference path
        t_frac = np.linspace(0.0, 1.0, len(lm_seq))[:, None, None]
        lin_ref = lm_seq[0:1] + t_frac * (lm_seq[-1:] - lm_seq[0:1])
        kin_nonlin = compute_kinematic_trajectory_metrics_mm(lm_seq, lin_ref)

        # Membrane Neo-Hookean strain energy at apex frame on OOR & Skin (cited Young's moduli: OOR 35 kPa, Skin 25 kPa)
        en_oor = compute_surface_energy_proxy_mj(oor_seq[0], oor_seq[-1], c7_tris["orbicularis_oris"], thickness_mm=6.0, youngs_kpa=35.0)
        en_skin = compute_surface_energy_proxy_mj(skin_seq[0], skin_seq[-1], c7_tris["skin_and_subcutis"], thickness_mm=4.0, youngs_kpa=25.0)

        # Evaluate geodesic Fridlund virtual electrodes on Ziva FEM skin deformation
        site_deform: dict[str, dict[str, Any]] = {}
        for ch, pair in elec_v15.items():
            site_deform[ch] = evaluate_virtual_electrode_deformation(skin_seq[0], skin_seq[-1], pair, radius=10.0, layer_depth=5.0)

        seq_metrics[seq] = {
            "n_frames": int(len(lm_seq)),
            "oor_max_disp_mm": round(float(np.linalg.norm(oor_seq[-1] - oor_seq[0], axis=1).max()), 2),
            "skin_max_disp_mm": round(float(np.linalg.norm(skin_seq[-1] - skin_seq[0], axis=1).max()), 2),
            "nonlinear_vs_linear_path": kin_nonlin,
            "oor_strain_energy_mj": en_oor["total_strain_energy_mj"],
            "skin_strain_energy_mj": en_skin["total_strain_energy_mj"],
            "skin_max_edge_stretch_pct": en_skin["max_edge_stretch_pct"],
            "virtual_electrodes_peak": site_deform,
        }

    # Cross-link with real MaM 20-participant sEMG recruitment matrix from T5!
    t5_path = ROOT / "outputs" / "phase1" / "t5_semg_audit_summary.json"
    semg_alignment: dict[str, Any] = {}
    if t5_path.is_file():
        t5 = json.loads(t5_path.read_text(encoding="utf-8"))
        mam_rec = t5["mam_public"]["recruitment_median"]
        # Pair Ziva sequences with MaM tasks across the 11 bilateral muscles
        task_pairs = [
            ("AU12", "Smile-Closed"),
            ("happy_compound", "happy"),
            ("AU22", "Lip-Pucker"),
        ]
        for z_seq, m_task in task_pairs:
            if m_task not in mam_rec:
                continue
            h_vec = {k: float(v) for k, v in mam_rec[m_task].items()}
            # Aggregate Ziva FEM regional displacement/strain per bilateral muscle at Fridlund sites
            s_vec: dict[str, float] = {}
            pk = seq_metrics[z_seq]["virtual_electrodes_peak"]
            for m_name in h_vec:
                lr_vals = [abs(float(pk[c]["eps_regional_fiber_pct"])) for c in (f"{m_name}_l", f"{m_name}_r") if c in pk]
                s_vec[m_name] = float(np.mean(lr_vals)) if lr_vals else 0.0
            semg_alignment[f"{z_seq}_vs_{m_task}"] = evaluate_real_semg_alignment(h_vec, s_vec, active_threshold=0.10)

    # ------------------------------------------------------------------
    # Figures for Phase 4 MVP Report
    # ------------------------------------------------------------------
    pv.OFF_SCREEN = True

    fig_reg = assets_dir / "t20_skull_anchored_registration_qc.png"
    _registration_figure(fig_reg, participant_id, mri_meshes, c7_aligned, c7_tris)

    # Fig 2 (T21): Signed Surface Error Heatmap (3D PyVista Skin Error + Per-Tissue HD95/ASSD Bar Chart)
    bnds = mri_meshes["skin_and_subcutis"].bounds
    focal = tuple(float(x) for x in (0.5 * (bnds[0] + bnds[1])))
    pl2 = pv.Plotter(window_size=[760, 700], off_screen=True)
    pl2.set_background("#f4f6f9")  # type: ignore[call-arg]
    skin_pv = pv.wrap(trimesh.Trimesh(
        c7_aligned["skin_and_subcutis"], c7_tris["skin_and_subcutis"], process=False,
    ))
    assert signed_error_skin_mm is not None
    skin_pv["signed_err_mm"] = np.clip(signed_error_skin_mm, -15.0, 15.0)
    pl2.add_mesh(skin_pv, scalars="signed_err_mm", cmap="coolwarm", clim=[-15.0, 15.0], smooth_shading=True, scalar_bar_args={"title": "Signed Error (mm)", "color": "#0f172a"})
    pl2.camera.focal_point = focal
    pl2.camera.position = (focal[0] + 160.0, focal[1] - 420.0, focal[2] + 40.0)
    pl2.camera.up = (0.0, 0.0, 1.0)
    tmp_skin_png = out_dir / "_tmp_skin_heatmap.png"
    pl2.screenshot(str(tmp_skin_png))
    pl2.close()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 6.2), facecolor="#f4f6f9", gridspec_kw={"width_ratios": [1.0, 1.25]})
    ax1.imshow(plt.imread(str(tmp_skin_png)))
    ax1.axis("off")
    ax1.set_title("3D Signed Surface Error Map (v15 Skin vs. SUB-001 MRI)", fontsize=10.5, fontweight="bold")

    y_pos = np.arange(len(tissue_df))
    ax2.barh(y_pos - 0.18, tissue_df["assd_mm"], height=0.35, color="#0284c7", label="ASSD (Mean Surface Error, mm)")
    ax2.barh(y_pos + 0.18, tissue_df["hd95_mm"], height=0.35, color="#f59e0b", label="HD95 (95th-Pct Error, mm)")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(tissue_df["tissue"], fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Surface Error Between Registered Maya v15 & SUB-001 MRI (mm)")
    ax2.set_title("Pillar I (T21): Per-Tissue Structural Surface Alignment (Cross-Subject Neutral)")
    ax2.legend(fontsize=8.5)
    ax2.grid(axis="x", alpha=0.3)
    fig.suptitle("Phase 4 (T21): Structural Integrity & Signed Surface Error Dashboard (MVP v0.1)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig_err = assets_dir / "t21_structural_signed_error_heatmap.png"
    fig.savefig(fig_err, dpi=150)
    plt.close(fig)

    # Fig 3 (T22-T24): Kinematics, Neo-Hookean Strain Energy & Real MaM sEMG Alignment Dashboard
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.2), facecolor="#ffffff")
    s_names = list(core_seqs)
    ax1.bar(np.arange(len(s_names)) - 0.18, [seq_metrics[s]["oor_max_disp_mm"] for s in s_names], width=0.35, color="#ef4444", label="OOR Max Excursion (mm)")
    ax1.bar(np.arange(len(s_names)) + 0.18, [seq_metrics[s]["skin_max_disp_mm"] for s in s_names], width=0.35, color="#0284c7", label="Skin Max Excursion (mm)")
    ax1.set_xticks(range(len(s_names)))
    ax1.set_xticklabels(s_names, rotation=22, ha="right", fontsize=8.5)
    ax1.set_ylabel("Peak 3D Displacement (mm)")
    ax1.set_title("Pillar II (T22): Ziva VFX 2.2 Peak Excursions")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.3)

    ax2.bar(np.arange(len(s_names)) - 0.18, [seq_metrics[s]["oor_strain_energy_mj"] for s in s_names], width=0.35, color="#9333ea", label="OOR Membrane Energy (mJ)")
    ax2.bar(np.arange(len(s_names)) + 0.18, [seq_metrics[s]["skin_strain_energy_mj"] for s in s_names], width=0.35, color="#0f9d58", label="Skin Membrane Energy (mJ)")
    ax2.set_xticks(range(len(s_names)))
    ax2.set_xticklabels(s_names, rotation=22, ha="right", fontsize=8.5)
    ax2.set_ylabel("Neo-Hookean Strain Energy (mJ)")
    ax2.set_title("Pillar III (T23): Internal Strain Energy Proxy")
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.3)

    if semg_alignment:
        p_keys = list(semg_alignment.keys())
        rhos = [semg_alignment[k].get("spearman_rho", 0.0) for k in p_keys]
        recalls = [semg_alignment[k].get("agonist_recall", 0.0) for k in p_keys]
        ax3.bar(np.arange(len(p_keys)) - 0.18, rhos, width=0.35, color="#2563eb", label="Spearman ρ (11 Muscles)")
        ax3.bar(np.arange(len(p_keys)) + 0.18, recalls, width=0.35, color="#16a34a", label="Agonist Recall (Ziva FEM)")
        ax3.set_xticks(range(len(p_keys)))
        ax3.set_xticklabels([k.replace("_vs_", "\nvs ") for k in p_keys], fontsize=8.5)
        ax3.set_ylim(-0.2, 1.15)
        ax3.axhline(0.0, color="#64748b", lw=0.8)
        ax3.set_ylabel("Correlation / Recall Score")
        ax3.set_title("Real sEMG Alignment (Ziva FEM vs. MaM n=20)")
        ax3.legend(fontsize=8)
        ax3.grid(axis="y", alpha=0.3)

    fig.suptitle("Phase 4 (T22–T24): MVP v0.1 Automated Kinematics, Strain Energy & Real sEMG Alignment", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig_mvp = assets_dir / "t22_t24_kinematics_energy_semg_mvp.png"
    fig.savefig(fig_mvp, dpi=150)
    plt.close(fig)

    assd_arr = tissue_df["assd_mm"].to_numpy(dtype=np.float64)
    hd95_arr = tissue_df["hd95_mm"].to_numpy(dtype=np.float64)
    summary = {
        "participant_id": participant_id,
        "runtime_s": round(time.perf_counter() - t0, 2),
        "registration": {k: v for k, v in reg.items() if k not in ("rotation", "translation_mm")},
        "registration_matrix_3x3": np.round(rot, 6).tolist(),
        "registration_translation_mm": np.round(trans, 3).tolist(),
        "structural_summary": {
            "n_shared_tissues": len(tissue_df),
            "mean_assd_mm": round(float(np.mean(assd_arr)), 2),
            "median_assd_mm": round(float(np.median(assd_arr)), 2),
            "mean_hd95_mm": round(float(np.mean(hd95_arr)), 2),
            "soft_tissue_depth_mri_mm": depth_mri,
            "soft_tissue_depth_c7_mm": depth_c7,
            "per_tissue": tissue_rows,
        },
        "ziva_fem_sequences": {
            k: {kk: vv for kk, vv in v.items() if kk != "virtual_electrodes_peak"} for k, v in seq_metrics.items()
        },
        "real_semg_alignment_mam_20p": semg_alignment,
        "figures": [fig_reg.name, fig_err.name, fig_mvp.name],
    }
    out_json = out_dir / "t19_t24_mvp_validation_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 4 MVP v0.1 Dual-Modality MRI + sEMG Validation Pipeline")
    parser.add_argument("--participant-id", default="SUB-001")
    args = parser.parse_args()
    out = run_phase4_mvp_pipeline(participant_id=args.participant_id)
    print(
        f"[OK] Phase 4 MVP completed in {out['runtime_s']}s | "
        f"scale={out['registration']['scale_factor_c7_to_sub001']} | "
        f"skull_icp_rmse={out['registration']['skull_icp_trimmed_rmse_mm']} mm | "
        f"median_ASSD={out['structural_summary']['median_assd_mm']} mm"
    )
    print("Real sEMG Alignment (Ziva FEM vs MaM 20p):", json.dumps(out["real_semg_alignment_mam_20p"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
