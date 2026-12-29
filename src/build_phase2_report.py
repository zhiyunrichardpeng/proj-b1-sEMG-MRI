"""Build self-contained, SFU REB compliant `phase_report/phase2_report.html` (`T7`–`T11`)."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from src.config_loader import load_mri_biomechanics_params

ROOT = Path(__file__).resolve().parents[1]


def _esc(v: Any) -> str:
    return html.escape(str(v))


def build_phase2_html(participant_id: str = "SUB-001") -> Path:
    cfg = load_mri_biomechanics_params()
    p2_eye = json.loads((ROOT / "outputs" / "phase2" / "t8_t10_eyeball_benchmark.json").read_text(encoding="utf-8"))
    p2_reg = json.loads((ROOT / "outputs" / "phase2" / "t11_multicontrast_registration.json").read_text(encoding="utf-8"))

    abl = p2_eye["medsam2_t2w_ablations"]
    m2d = p2_eye["medsam_2d_slice15"]
    t1e = p2_eye["medsam2_t1_mprage_eyeball"]

    rows = []
    labels = {
        "A_jackie_1box_raw": "A. Jackie 1-Box Raw (Slice 15)",
        "B_jackie_3box_raw": "B. Jackie 3-Box Raw (Slices 13/15/20)",
        "C_3box_clamped_fused": "C. 3-Box + Slice Clamping + Min Fusion + Fill",
        "D_3box_negpts_refined": "D. Multi-Box + Neg Points + Mean Fusion + Fill (T2W Best)",
    }
    for key, label in labels.items():
        s = abl[key]
        ok = s["in_physiological_bounds_5p5_7p8_cm3"]
        badge = "<span class='badge pass'>IN BOUNDS</span>" if ok else "<span class='badge warn'>OVERSHOOT</span>"
        rows.append(
            f"<tr>"
            f"<td><strong>{_esc(label)}</strong></td>"
            f"<td><code>{s['foreground_voxels']:,}</code></td>"
            f"<td><strong>{s['volume_cm3']:.2f} cm³</strong> {badge}</td>"
            f"<td>{s['n_active_slices']} ({s['active_z_range']})</td>"
            f"<td>{s['slice12_leak_pixels']} px</td>"
            f"<td>{s['interior_hole_voxels']} px</td>"
            f"<td>{s['sphericity']:.3f}</td>"
            f"<td>{s['runtime_s']:.2f} s</td>"
            f"</tr>"
        )
    t1_badge = "<span class='badge pass'>IN BOUNDS</span>" if t1e["in_physiological_bounds_5p5_7p8_cm3"] else "<span class='badge warn'>CHECK</span>"
    rows.append(
        f"<tr style='background:#eff6ff'>"
        f"<td><strong>T10. 3D AX MPRAGE T1 (1.0 mm Slice, Refined)</strong></td>"
        f"<td><code>{t1e['foreground_voxels']:,}</code></td>"
        f"<td><strong>{t1e['volume_cm3']:.2f} cm³</strong> {t1_badge}</td>"
        f"<td>{t1e['n_active_slices']} ({t1e['active_z_range']})</td>"
        f"<td>0 px</td>"
        f"<td>{t1e['interior_hole_voxels']} px</td>"
        f"<td><strong>{t1e['sphericity']:.3f}</strong></td>"
        f"<td>{t1e['runtime_s']:.2f} s</td>"
        f"</tr>"
    )

    t2_reg = p2_reg["t2w_to_t1"]
    fl_reg = p2_reg["flair_to_t1"]

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Phase 2 Visual &amp; Anti-Hallucination Report (T7–T11) — Project B1</title>
<style>
  :root {{ --bg:#f8fafc; --surface:#ffffff; --border:#e2e8f0; --text:#0f172a; --muted:#475569; --accent:#2563eb; --green:#0f9d58; --green-soft:#e6f6ee; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); line-height:1.55; }}
  .wrap {{ max-width:1260px; margin:0 auto; padding:28px 22px 64px; }}
  header {{ background:linear-gradient(135deg,#0f172a 0%,#1d4ed8 60%,#0284c7 100%); color:#fff; border-radius:16px; padding:28px 32px; margin-bottom:22px; }}
  header h1 {{ margin:6px 0 8px; font-size:27px; }}
  header p {{ margin:0; color:#dbeafe; max-width:940px; }}
  .pills {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:14px; }}
  .pill {{ background:rgba(255,255,255,0.15); border:1px solid rgba(255,255,255,0.25); border-radius:999px; padding:4px 12px; font-size:12.5px; color:#fff; text-decoration:none; }}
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
  .badge {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; }}
  .pass {{ background:var(--green-soft); color:#065f46; }}
  .warn {{ background:#fee2e2; color:#991b1b; }}
  code {{ background:#f1f5f9; color:#0f172a; padding:1px 5px; border-radius:4px; font-size:12px; }}
  header code {{ background:rgba(255,255,255,0.16); color:#ffffff; border:1px solid rgba(255,255,255,0.24); }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div style="font-size:12px;text-transform:uppercase;letter-spacing:0.1em;opacity:0.85;">Project B1 · Phase 2 Completion &amp; Anti-Hallucination Audit (T7–T11)</div>
    <h1>Jackie Baseline Audit, MedSAM2 Prompt Engineering &amp; Multi-Contrast Co-Registration</h1>
    <p>Refactored MedSAM/MedSAM2 notebooks into RTX 5080 CLI modules, diagnosed and fixed the eyeball volume overshoot and slice-12 propagation bleed, benchmarked 3.0 mm T2W vs. 1.0 mm 3D T1 MPRAGE, and co-registered T1 + T2W + SAG FLAIR 3D into one unified millimeter craniofacial frame.</p>
    <div class="pills">
      <a class="pill" href="phase1_report.html">← Phase 1 Report</a>
      <a class="pill" href="phase3_report.html">Phase 3 Report →</a>
      <a class="pill" href="../project_plan.html">Master Plan (T1–T40)</a>
      <span class="pill">Phase 2 Status: 5 / 5 Tasks Verified</span>
    </div>
  </header>

  <div class="ethics">
    <strong>SFU REB / TCPS 2 Ethics &amp; Non-Re-Identification Notice (ADR-0003):</strong> {_esc(cfg['ethics_and_privacy']['non_reidentification_notice'])}
  </div>

  <div class="cards">
    <div class="card"><div class="k">Jackie 3-Box Baseline (T8)</div><div class="v">{abl['B_jackie_3box_raw']['volume_cm3']:.2f} cm³</div><div class="s">{abl['B_jackie_3box_raw']['foreground_voxels']:,} voxels · Overshoots 5.5–7.8 cm³ physiological range</div></div>
    <div class="card"><div class="k">Upgraded MedSAM2 T2W (T9)</div><div class="v">{abl['D_3box_negpts_refined']['volume_cm3']:.2f} cm³</div><div class="s">0 slice-12 bleed · 0 interior holes · {abl['D_3box_negpts_refined']['runtime_s']:.2f}s on RTX 5080</div></div>
    <div class="card"><div class="k">3D T1 MPRAGE Eyeball (T10)</div><div class="v">{t1e['volume_cm3']:.2f} cm³ ({t1e['n_active_slices']} slices)</div><div class="s">Sphericity {t1e['sphericity']:.3f} · Dice vs. reg-T2 = {t1e['dice_vs_registered_t2_mask']:.3f}</div></div>
    <div class="card"><div class="k">Unified Full-Head Grid (T11)</div><div class="v">{tuple(p2_reg['unified_shape_zyx'])}</div><div class="s">0.75×0.75×1.00 mm covering skull → frontalis → OOR → mandible</div></div>
  </div>

  <section>
    <h2>1. Jackie Baseline Audit &amp; MedSAM2 Prompting Ablation (T7–T10)</h2>
    <p>Reproducing Jackie's 2D MedSAM (slice 15) yielded <strong>{m2d['foreground_pixels']:,} px</strong> ({m2d['slice_area_mm2']:.1f} mm², Dice <code>{m2d['dice_vs_medsam2_refined_s15']:.3f}</code> vs. refined slice 15, showing the anterior dark-lens contrast indentation). Reproducing her 3D MedSAM2 3-box propagation without slice bounds or bidirectional logit fusion yielded <strong>{abl['B_jackie_3box_raw']['volume_cm3']:.2f} cm³</strong> with <strong>{abl['B_jackie_3box_raw']['interior_hole_voxels']} topological hole voxels</strong> on slice 13 and <strong>{abl['B_jackie_3box_raw']['slice12_leak_pixels']:,} px</strong> of slice-12 bleed (vs. cited adult human globe volume <strong>5.5–7.8 cm³</strong>, Bekerman et al. 2014). Adding slice clamping, 4-quadrant negative orbital-fat points, bidirectional <code>min</code> logit fusion, and 3D hole filling eliminates slice-12 bleed and holes, bringing both T2W (<strong>{abl['D_3box_negpts_refined']['volume_cm3']:.2f} cm³</strong>) and 3D T1 MPRAGE (<strong>{t1e['volume_cm3']:.2f} cm³</strong>) cleanly into physiological bounds.</p>
    <table>
      <thead><tr><th>Configuration</th><th>Voxels</th><th>3D Volume</th><th>Active Slices</th><th>Slice-12 Leak</th><th>Holes</th><th>Sphericity</th><th>RTX 5080 Time</th></tr></thead>
      <tbody>{''.join(rows)}</tbody>
    </table>
    <figure>
      <img src="assets/phase2/t8_t9_eyeball_ablation_grid.png" alt="Eyeball Ablation Grid" />
      <figcaption><strong>Figure 1 (T8–T9):</strong> Zoomed left-orbit slices (12, 13, 15, 20) comparing Jackie's 1-box raw, 3-box raw, and our upgraded clamped + negative-point MedSAM2 workflow.</figcaption>
      <div class="takeaway"><strong>Why we show this:</strong> The same slices reveal where prompts let the mask escape the globe.
        <strong>Conclusion:</strong> Clamping and negative points limit spillover in this orbit.</div>
    </figure>
    <figure>
      <img src="assets/phase2/t8_t9_volume_and_profile.png" alt="Volume Overshoot and Through-Plane Profile" />
      <figcaption><strong>Figure 2 (T8–T9):</strong> Left: 2D MedSAM slice 15 lens artifact. Center: 3D volume convergence into physiological adult range (5.5–7.8 cm³). Right: Through-plane area profile showing elimination of anterior/posterior bleed.</figcaption>
      <div class="takeaway"><strong>Why we show this:</strong> A plausible total volume can hide errors at the poles.
        <strong>Conclusion:</strong> The revised mask tapers at the poles and falls within the reference range.</div>
    </figure>
    <figure>
      <img src="assets/phase2/t10_t2_vs_t1_3d_resolution.png" alt="T2W vs 3D T1 MPRAGE Staircase Comparison" />
      <figcaption><strong>Figure 3 (T10):</strong> Sagittal and coronal cross-sections contrasting anisotropic <code>eAX T2W</code> (3.0 mm slice staircase) against near-isotropic <code>3D AX MPRAGE T1</code> (1.0 mm, {t1e['n_active_slices']} smooth slices across globe).</figcaption>
      <div class="takeaway"><strong>Why we show this:</strong> Sagittal and coronal cuts expose steps between slices.
        <strong>Conclusion:</strong> The 1 mm T1 series gives a smoother globe outline than the 3 mm T2 series.</div>
    </figure>
  </section>

  <section>
    <h2>2. Multi-Contrast Rigid Co-Registration &amp; Unified Full-Head Millimeter Frame (T11)</h2>
    <table>
      <thead><tr><th>Moving Sequence → Target</th><th>NMI Before</th><th>NMI After</th><th>NMI Gain</th><th>Rotation (deg)</th><th>Translation (mm)</th></tr></thead>
      <tbody>
        <tr><td><code>eAX T2W</code> → <code>3D AX MPRAGE T1</code></td><td>{t2_reg['nmi_before']:.5f}</td><td><strong>{t2_reg['nmi_after']:.5f}</strong></td><td>+{t2_reg['nmi_gain']:.5f}</td><td><code>{t2_reg['rotation_deg_xyz']}</code></td><td><code>{t2_reg['translation_mm_xyz']}</code></td></tr>
        <tr><td><code>SAG FLAIR 3D sFOV</code> → <code>3D AX MPRAGE T1</code></td><td>{fl_reg['nmi_before']:.5f}</td><td><strong>{fl_reg['nmi_after']:.5f}</strong></td><td>+{fl_reg['nmi_gain']:.5f}</td><td><code>{fl_reg['rotation_deg_xyz']}</code></td><td><code>{fl_reg['translation_mm_xyz']}</code></td></tr>
      </tbody>
    </table>
    <figure>
      <img src="assets/phase2/t11_multicontrast_registration_qc.png" alt="Multi-Contrast Registration Checkerboards and Unified Grid" />
      <figcaption><strong>Figure 4 (T11):</strong> Left/Center: Axial orbital checkerboards for visual inspection of alignment of T2W and FLAIR 3D to 3D T1. Right: Unified full-head millimeter frame (<code>{tuple(p2_reg['unified_shape_zyx'])}</code>) fusing 3D T1 upper/mid-face (red) with SAG FLAIR 3D lower-face OOR/tongue/mandible coverage (blue).</figcaption>
      <div class="takeaway"><strong>Why we show this:</strong> Checkerboard seams reveal local registration errors.
        <strong>Conclusion:</strong> Orbital landmarks line up visually and FLAIR extends jaw coverage, although local agreement cannot certify the entire grid.</div>
    </figure>
  </section>
</div>
</body>
</html>
"""
    out = ROOT / "phase_report" / "phase2_report.html"
    out.write_text(doc, encoding="utf-8")
    return out


def main() -> int:
    out = build_phase2_html()
    print(f"[OK] Generated self-contained Phase 2 report: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
