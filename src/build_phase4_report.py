"""Build self-contained `phase_report/phase4_report.html` (MVP v0.1, `T19`–`T24`)."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from src.build_semg_audit_report import electrode_placement, teammate_findings
from src.config_loader import load_mri_biomechanics_params

ROOT = Path(__file__).resolve().parents[1]


def _esc(v: Any) -> str:
    return html.escape(str(v))


def build_phase4_html(participant_id: str = "SUB-001") -> Path:
    cfg = load_mri_biomechanics_params()
    s = json.loads((ROOT / "outputs" / "phase4" / "t19_t24_mvp_validation_summary.json").read_text(encoding="utf-8"))
    reg = s["registration"]
    st = s["structural_summary"]
    seqs = s["ziva_fem_sequences"]
    semg = s["real_semg_alignment_mam_20p"]

    tissue_rows = []
    for r in st["per_tissue"]:
        tissue_rows.append(
            f"<tr><td><strong>{_esc(r['tissue'])}</strong></td>"
            f"<td>{r['assd_mm']:.2f} mm</td><td>{r['hd95_mm']:.2f} mm</td>"
            f"<td>{r['rmsd_mm']:.2f} mm</td><td>{r['mean_signed_mm']:+.2f} mm</td>"
            f"<td>{r['centroid_err_mm']:.2f} mm</td></tr>"
        )

    seq_rows = []
    for sq, d in seqs.items():
        kin = d["nonlinear_vs_linear_path"]
        seq_rows.append(
            f"<tr><td><code>{_esc(sq)}</code></td><td>{d['n_frames']}</td>"
            f"<td>{d['oor_max_disp_mm']:.2f} mm</td><td>{d['skin_max_disp_mm']:.2f} mm</td>"
            f"<td>{kin['rmse_3d_mm']:.3f} mm (r={kin['temporal_pearson_r']:.3f})</td>"
            f"<td>{d['oor_strain_energy_mj']:.2f} mJ</td><td>{d['skin_strain_energy_mj']:.2f} mJ</td></tr>"
        )

    semg_rows = []
    for k, d in semg.items():
        semg_rows.append(
            f"<tr><td><code>{_esc(k)}</code></td><td>{d.get('n_shared_channels', 0)}</td>"
            f"<td><strong>{d.get('spearman_rho', 0.0):+.3f}</strong> (p={d.get('spearman_p', 1.0):.3f})</td>"
            f"<td>{d.get('agonist_recall', 0.0) * 100:.1f}%</td>"
            f"<td><code>{_esc(', '.join(d.get('missing_agonists', [])) or 'None')}</code></td></tr>"
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Phase 4 Visual &amp; Anti-Hallucination Report (T19–T24, MVP v0.1) — Project B1</title>
<style>
  :root {{ --bg:#f8fafc; --surface:#ffffff; --border:#e2e8f0; --text:#0f172a; --muted:#475569; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); line-height:1.55; }}
  .wrap {{ max-width:1260px; margin:0 auto; padding:28px 22px 64px; }}
  header {{ background:linear-gradient(135deg,#0f172a 0%,#0369a1 55%,#1d4ed8 100%); color:#fff; border-radius:16px; padding:28px 32px; margin-bottom:22px; }}
  header h1 {{ margin:6px 0 8px; font-size:26px; }}
  header p {{ margin:0; color:#e0f2fe; max-width:940px; }}
  .pills {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:14px; }}
  .pill {{ background:rgba(255,255,255,0.16); border:1px solid rgba(255,255,255,0.28); border-radius:999px; padding:4px 12px; font-size:12.5px; color:#fff; text-decoration:none; }}
  .ethics {{ background:#fff7ed; border:1px solid #fdba74; border-left:5px solid #c2410c; border-radius:10px; padding:12px 16px; margin-bottom:20px; font-size:13.5px; color:#7c2d12; }}
  .cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:14px; margin-bottom:22px; }}
  .card {{ background:var(--surface); border:1px solid var(--border); border-radius:12px; padding:16px 18px; }}
  .card .k {{ font-size:11.5px; text-transform:uppercase; color:var(--muted); font-weight:700; }}
  .card .v {{ font-size:21px; font-weight:800; margin:4px 0; }}
  .card .s {{ font-size:12.5px; color:var(--muted); }}
  section {{ background:var(--surface); border:1px solid var(--border); border-radius:12px; padding:20px 24px; margin-bottom:22px; }}
  h2 {{ margin:0 0 12px; font-size:19px; border-bottom:2px solid var(--border); padding-bottom:8px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; margin-top:10px; }}
  th, td {{ border:1px solid var(--border); padding:8px 10px; text-align:left; vertical-align:top; }}
  th {{ background:#f1f5f9; font-weight:700; }}
  figure {{ margin:16px 0; text-align:center; background:#fafcff; border:1px solid var(--border); border-radius:10px; padding:12px; }}
  figure img {{ max-width:100%; border-radius:8px; border:1px solid var(--border); }}
  .takeaway {{ border-left:3px solid #2563eb; background:#f8fafc; margin:8px auto 0; max-width:1060px;
    text-align:left; padding:9px 13px; border-radius:6px; font-size:13px; color:#1e293b; }}
  figcaption {{ font-size:12.5px; color:var(--muted); margin-top:8px; }}
  code {{ background:#f1f5f9; color:#0f172a; padding:1px 5px; border-radius:4px; font-size:12px; }}
  header code {{ background:rgba(255,255,255,0.16); color:#ffffff; border:1px solid rgba(255,255,255,0.24); }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div style="font-size:12px;text-transform:uppercase;letter-spacing:0.1em;opacity:0.85;">Project B1 · Phase 4 Completion &amp; MVP v0.1 Cutoff (T19–T24)</div>
    <h1>Skull-Anchored MRI Registration, Geodesic Fridlund Sensors &amp; Automated Three-Pillar Validation Pipeline</h1>
    <p>Unified end-to-end MVP v0.1 CLI aligning lab Maya <code>v15</code> / Ziva VFX 2.2 (<code>C7_RenderBench</code>) meshes to SFU REB anonymized <code>{participant_id}</code> 14-tissue MRI in physical <code>mm</code>, evaluating Structural Integrity (T21), Kinematics (T22), Neo-Hookean Strain Energy (T23), and live 20-subject MaM sEMG alignment.</p>
    <div class="pills">
      <a class="pill" href="phase3_report.html">← Phase 3</a>
      <a class="pill" href="semg_audit_report.html">T5 sEMG Audit</a>
      <a class="pill" href="phase5_report.html">Phase 5 Report →</a>
      <a class="pill" href="../project_plan.html">Master Plan (T1–T40)</a>
      <span class="pill">MVP v0.1 Status: 24 / 24 Tasks Verified</span>
    </div>
  </header>

  <div class="ethics">
    <strong>SFU REB / TCPS 2 &amp; MaM License Ethics &amp; Non-Re-Identification Notice (ADR-0003):</strong> {_esc(cfg['ethics_and_privacy']['non_reidentification_notice'])}
  </div>

  <div class="cards">
    <div class="card"><div class="k">Skull-Anchored ICP (T20)</div><div class="v">{reg['skull_icp_trimmed_rmse_mm']:.2f} mm</div><div class="s">det(R) = {reg['det_rotation']} · scale = {reg['scale_factor_c7_to_sub001']:.3f}× · {reg['icp_iterations']} iters</div></div>
    <div class="card"><div class="k">Structural Alignment (T21)</div><div class="v">{st['median_assd_mm']:.2f} mm ASSD</div><div class="s">Across {st['n_shared_tissues']} shared v15↔MRI tissues (mean HD95 = {st['mean_hd95_mm']:.2f} mm)</div></div>
    <div class="card"><div class="k">Soft-Tissue Depth (T21)</div><div class="v">{st['soft_tissue_depth_mri_mm']['median_mm']} vs {st['soft_tissue_depth_c7_mm']['median_mm']} mm</div><div class="s">Median skin-to-bone depth: SUB-001 MRI vs. C7 v15</div></div>
    <div class="card"><div class="k">End-to-End MVP Speed (T24)</div><div class="v">{s['runtime_s']:.2f} s</div><div class="s">Single CLI run · MRI + Ziva FEM + Real MaM sEMG</div></div>
  </div>

  <section>
    <h2>1. Skull-Anchored Spatial Registration &amp; Landmark Correspondence (T19–T20)</h2>
    <p><strong>Independent GRACE + MedSAM2 MRI segmentation.</strong> Copying artist stencils onto
    {_esc(participant_id)} and scoring them against the same Maya v15 head created an “inverse crime”
    that concealed genuine cross-subject anatomy. Phase 3 now excludes all Maya v15 geometry from masks
    and meshes. Only MRI bone and globe landmarks guide the thin frontalis and OOC sheets.
    Phase 4 registers the held-out artist model to this independent anatomy.</p>
    <figure>
      <img src="assets/phase4/t20_skull_anchored_registration_qc.png" alt="Skull-Anchored Registration QC" />
      <figcaption><strong>Figure 1 (T20):</strong> Three-panel comparison of {_esc(participant_id)} MRI and skull-registered Maya v15 with local error in mm. Landmark RMSE improved from {reg['rigid_landmark_rmse_mm']:.2f} mm (rigid) to {reg['similarity_landmark_rmse_mm']:.2f} mm (similarity) and trimmed bone ICP = {reg['skull_icp_trimmed_rmse_mm']:.2f} mm.</figcaption>
      <div class="takeaway"><strong>Why we show this:</strong> Three side-by-side panels replace overlapping meshes so cross-subject alignment errors can be read in millimeters.
        <strong>Conclusion:</strong> Panel C shows local residuals after skull fitting. The fit can reduce error on the skull itself.</div>
    </figure>
  </section>

  <section>
    <h2>2. Pillar I — Structural Integrity &amp; Signed Surface Error Map (T21)</h2>
    <figure>
      <img src="assets/phase4/t21_structural_signed_error_heatmap.png" alt="Signed Surface Error Heatmap" />
      <figcaption><strong>Figure 2 (T21):</strong> Left: 3D signed surface-to-surface error heatmap (<code>mm</code>) on registered <code>v15</code> skin vs. <code>SUB-001</code> MRI. Right: Per-tissue ASSD and HD95 across all {st['n_shared_tissues']} shared anatomical structures (cross-subject baseline prior to subject-specific warping).</figcaption>
      <div class="takeaway"><strong>Why we show this:</strong> The signed error map locates millimeter offsets hidden by overlapping meshes in a cross-subject comparison.
        <strong>Conclusion:</strong> Panel C and Figure 2 now capture cross-subject anatomical differences without circularity. Segmentation uncertainty and registration error also contribute to the measured distances.</div>
    </figure>
    <table>
      <thead><tr><th>Shared v15 ↔ MRI Tissue</th><th>ASSD (mm)</th><th>HD95 (mm)</th><th>RMSD (mm)</th><th>Mean Signed (mm)</th><th>Centroid Δ (mm)</th></tr></thead>
      <tbody>{''.join(tissue_rows)}</tbody>
    </table>
  </section>

  <section>
    <h2>3. Pillars II &amp; III — Kinematics, Neo-Hookean Strain Energy &amp; Cross-cohort sEMG Comparison (T22–T24)</h2>
    <figure>
      <img src="assets/phase4/t22_t24_kinematics_energy_semg_mvp.png" alt="MVP Kinematics Energy and sEMG Dashboard" />
      <figcaption><strong>Figure 3 (T22–T24):</strong> Peak 3D excursions, Neo-Hookean membrane strain energy (<code>mJ</code>) across 5 core Ziva VFX 2.2 sequences, and real 20-subject MaM sEMG recruitment alignment evaluated via geodesic Fridlund sensors.</figcaption>
      <div class="takeaway"><strong>Why we show this:</strong> Comparing excursion, energy and recruitment tests whether the same regions respond across modalities.
        <strong>Conclusion:</strong> The unpaired MaM and Ziva data support regional comparisons only, without identifying an individual activation response.</div>
    </figure>
    <table>
      <thead><tr><th>Ziva Sequence</th><th>Frames</th><th>OOR Peak</th><th>Skin Peak</th><th>Nonlinear vs. Linear Path</th><th>OOR Energy</th><th>Skin Energy</th></tr></thead>
      <tbody>{''.join(seq_rows)}</tbody>
    </table>
    <table style="margin-top:16px">
      <thead><tr><th>Ziva FEM vs. MaM sEMG Pairing</th><th>Shared Muscles</th><th>Spearman ρ (p-value)</th><th>Agonist Recall</th><th>Missing Agonists</th></tr></thead>
      <tbody>{''.join(semg_rows)}</tbody>
    </table>
  </section>
  {teammate_findings()}
  <section>
    <h2>3D Fridlund Virtual Electrode Placement Map</h2>
    {electrode_placement()}
  </section>
</div>
</body>
</html>
"""
    out_html = ROOT / "phase_report" / "phase4_report.html"
    out_html.write_text(doc, encoding="utf-8")
    return out_html


def main() -> int:
    p = build_phase4_html()
    print(f"[OK] Generated self-contained Phase 4 report: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
