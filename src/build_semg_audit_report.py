"""Build self-contained `phase_report/semg_audit_report.html` for the `T5` sEMG Catch-Up Sprint."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from src.config_loader import load_mri_biomechanics_params

ROOT = Path(__file__).resolve().parents[1]


def _esc(v: Any) -> str:
    return html.escape(str(v))


def build_semg_audit_html() -> Path:
    cfg = load_mri_biomechanics_params()
    s = json.loads((ROOT / "outputs" / "phase1" / "t5_semg_audit_summary.json").read_text(encoding="utf-8"))
    mim = s["mimetic_2015"]
    mam = s["mam_public"]
    mef = s["mefam1"]
    el = s["fridlund_electrodes_and_geodesic_fix"]

    swap_rows = []
    for ch, d in mam["swap_diagnostics"].items():
        swap_rows.append(
            f"<tr><td><strong>{_esc(ch)}</strong></td>"
            f"<td><code>{_esc(d['top_mediapipe_blendshape'])}</code> ({d['top_r']:+.3f})</td>"
            f"<td>{d['r_browInnerUp']:+.3f}</td><td>{d['r_eyeBlinkLeft']:+.3f}</td>"
            f"<td>{d['r_noseSneerLeft']:+.3f}</td><td>{d['r_mouthSmileLeft']:+.3f}</td><td>{d['r_mouthPucker']:+.3f}</td></tr>"
        )

    geo_rows = []
    for ch, g in el["shift_stability_comparison"].items():
        geo_rows.append(
            f"<tr><td><strong>{_esc(ch)}</strong></td>"
            f"<td><code>{_esc(g['base_mode'])}</code></td>"
            f"<td>{g['base_eps_chord_pct']:+.2f}% / {g['base_eps_regional_pct']:+.2f}%</td>"
            f"<td>{g['flat_shift_max_surface_gap_mm']:.2f} mm → <strong>{g['geodesic_shift_max_surface_gap_mm']:.3f} mm</strong></td>"
            f"<td>{g['flat_chord_std_pct']:.2f}% → <strong>{g['geodesic_regional_std_pct']:.2f}%</strong></td></tr>"
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>T5 sEMG Catch-Up &amp; Teammate Audit Report — Project B1</title>
<style>
  :root {{ --bg:#f8fafc; --surface:#ffffff; --border:#e2e8f0; --text:#0f172a; --muted:#475569; --accent:#0f766e; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); line-height:1.55; }}
  .wrap {{ max-width:1260px; margin:0 auto; padding:28px 22px 64px; }}
  header {{ background:linear-gradient(135deg,#0f172a 0%,#0f766e 60%,#0284c7 100%); color:#fff; border-radius:16px; padding:28px 32px; margin-bottom:22px; }}
  header h1 {{ margin:6px 0 8px; font-size:26px; }}
  header p {{ margin:0; color:#ccfbf1; max-width:940px; }}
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
  figcaption {{ font-size:12.5px; color:var(--muted); margin-top:8px; }}
  code {{ background:#f1f5f9; padding:1px 5px; border-radius:4px; font-size:12px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div style="font-size:12px;text-transform:uppercase;letter-spacing:0.1em;opacity:0.85;">Project B1 · T5 sEMG Catch-Up &amp; Teammate Audit Report</div>
    <h1>Replacing sEMG Placeholder with 3 Real Cohorts (MaM + Mimetic 2015 + MEFaM1) &amp; Oleh/Nikolay Audit</h1>
    <p>Ingested all 3 NFS facial sEMG datasets (60 total participants; {s['total_human_subjects']} included after author QC), reproduced Mimetic 2048 Hz onset ordering, proved the MaM channel-swap status across {mam['n_schaede_clips_for_swap_proof']} Schaede clips via MediaPipe cross-correlation, audited 25-subject MEFaM1 lower-face speech muscles, and fixed Nikolay's flat XY electrode shift bug with true 3D surface-geodesic projection.</p>
    <div class="pills">
      <a class="pill" href="../project_plan.html">Master Plan (T1–T40)</a>
      <a class="pill" href="qa_notes.html">Discord Q&amp;A Recap</a>
      <a class="pill" href="phase1_report.html">Phase 1</a>
      <a class="pill" href="phase4_report.html">Phase 4 Report →</a>
    </div>
  </header>

  <div class="ethics">
    <strong>SFU REB / TCPS 2 &amp; MaM License Non-Re-Identification Notice (ADR-0003):</strong> {_esc(cfg['ethics_and_privacy']['non_reidentification_notice'])} MaM imagery publication is restricted to <code>consent.csv == Yes</code> ({mam['consent_publication_yes_count']}/{mam['n_participants']} participants); zero face videos or raw EMG files are committed to Git.
  </div>

  <div class="cards">
    <div class="card"><div class="k">Mimetic 2015 (2048 Hz)</div><div class="v">W = {mim['kendall_w_between_participants']:.2f}</div><div class="s">Zyg → Oculi (+{mim['lags_vs_zygomaticus']['orb_oculi']['median_lag_ms']} ms) → Oris (+{mim['lags_vs_zygomaticus']['orb_oris']['median_lag_ms']} ms)</div></div>
    <div class="card"><div class="k">MaM_Public (Jena)</div><div class="v">{mam['n_participants']}p · {mam['n_synced_usable_clips']:,} Clips</div><div class="s">Guarded {mam['n_empty_csv_guarded']} empty CSVs · 22-ch sEMG + 7 SOTA 3DMMs</div></div>
    <div class="card"><div class="k">MEFaM1 (1000 Hz)</div><div class="v">{mef['n_subjects_loaded']} Subjects</div><div class="s">8 lower-face speech muscles (median {mef['median_duration_s']} s/subj)</div></div>
    <div class="card"><div class="k">Geodesic Electrode Fix</div><div class="v">0.000 mm Gap</div><div class="s">22 Fridlund sites mapped onto v15 Ziva skin &amp; stabilized</div></div>
  </div>

  <section>
    <h2>1. Mimetic Interfaces 2015 (2048 Hz) — Verified Smile Onset Sequence</h2>
    <figure>
      <img src="assets/semg_audit/{_esc(mim['figure'])}" alt="Mimetic 2015 Onset Reproduction" />
      <figcaption><strong>Figure 1:</strong> Reproduced millisecond-precision onset latencies across {mim['n_participants']} included participants × 10 voluntary smiles ({mim['n_trials_total']} trials). Confirms <code>zygomaticus → orb_oculi (+{mim['lags_vs_zygomaticus']['orb_oculi']['median_lag_ms']} ms, p={mim['lags_vs_zygomaticus']['orb_oculi']['wilcoxon_p']}) → orb_oris (+{mim['lags_vs_zygomaticus']['orb_oris']['median_lag_ms']} ms, p={mim['lags_vs_zygomaticus']['orb_oris']['wilcoxon_p']})</code> with Kendall's <code>W = {mim['kendall_w_between_participants']:.2f}</code>.</figcaption>
    </figure>
  </section>

  <section>
    <h2>2. MaM_Public (n=20) — Quantitative Channel-Swap Proof &amp; 20-Subject Recruitment Matrix</h2>
    <figure>
      <img src="assets/semg_audit/{_esc(mam['figure'])}" alt="MaM Channel Swap Proof and Recruitment Matrix" />
      <figcaption><strong>Figure 2:</strong> Left: 22 sEMG × 16 MediaPipe blendshape Pearson correlation matrix across {mam['n_schaede_clips_for_swap_proof']} Schaede clips directly settling channel-swap hypotheses. Right: 20-participant median hold activation &amp; % active across 8 FACS tasks.</figcaption>
    </figure>
    <table>
      <thead><tr><th>MaM sEMG Channel</th><th>Strongest MediaPipe Blendshape (r)</th><th>browInnerUp</th><th>eyeBlinkL</th><th>noseSneerL</th><th>mouthSmileL</th><th>mouthPucker</th></tr></thead>
      <tbody>{''.join(swap_rows)}</tbody>
    </table>
  </section>

  <section>
    <h2>3. MEFaM1 (n=25, 1000 Hz) — Lower/Mid-Face Speech Muscle Coverage</h2>
    <figure>
      <img src="assets/semg_audit/{_esc(mef['figure'])}" alt="MEFaM1 25-Subject Audit" />
      <figcaption><strong>Figure 3:</strong> Dynamic speech/rest linear-envelope SNR (95th/10th percentile) and inter-muscle co-activation matrix across all {mef['n_subjects_loaded']} unique MEFaM1 subjects (loaded from unique <code>Subject01..25.txt</code> after our audit discovered that upstream <code>Subject02..25.mat</code> files accidentally duplicated <code>Subject01.mat</code>!).</figcaption>
    </figure>
  </section>

  <section>
    <h2>4. Fridlund Virtual Electrode Callout (Q1) &amp; Geodesic Stabilization Fix (Q5)</h2>
    <figure>
      <img src="assets/semg_audit/{_esc(el['figure'])}" alt="Fridlund Virtual Electrodes and Geodesic Fix" />
      <figcaption><strong>Figure 4:</strong> Left: Explicit callout of <code>Lips L/R</code>, <code>Eye L/R</code>, and <code>Frontalis L/R</code> on the lab <code>v15</code> facial surface (answering Richard's Q1). Right: Eliminating Nikolay's flat XY shift detachment gap (down to <code>0.000 mm</code>) and reducing 5 mm perturbation strain variance via regional fiber-strain integration on <code>C7_RenderBench/happy_compound</code>.</figcaption>
    </figure>
    <table>
      <thead><tr><th>Fridlund Site</th><th>Contraction Mode (Ziva Happy)</th><th>Chord / Regional Strain</th><th>Max Surface Gap (Flat → Geodesic)</th><th>5 mm Shift SD (Flat → Regional)</th></tr></thead>
      <tbody>{''.join(geo_rows)}</tbody>
    </table>
  </section>
</div>
</body>
</html>
"""
    out_html = ROOT / "phase_report" / "semg_audit_report.html"
    out_html.write_text(doc, encoding="utf-8")
    return out_html


def main() -> int:
    p = build_semg_audit_html()
    print(f"[OK] Generated self-contained T5 sEMG Audit report: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
