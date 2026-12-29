"""Offline C7 skin comparison. Run python -m src.build_lbs_vs_fem_animation."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import TypedDict

import numpy as np
import pyvista as pv
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, to_hex
from matplotlib.figure import Figure
from numpy.typing import NDArray
from PIL import Image

from src.sim_adapter import load_c7_static_geometry_mm, load_c7_tier_a_sequence_mm

REPORT = Path(__file__).resolve().parents[1] / "phase_report"
NAMES = ("phoneme_AA", "AU12", "happy_compound")
LABELS = ("LBS Linear Path", "Ziva VFX 2.2 Nonlinear FEM", "|FEM − LBS| Error Heatmap (mm)")
INK = "#0f172a"
Points = NDArray[np.float64]
Pixels = NDArray[np.uint8]


class Frame(TypedDict):
    source: int
    mean: float
    maximum: float
    jpeg: str


class Clip(TypedDict):
    frames: list[Frame]
    limit: float
    motion: str


def _paths(skin: Points) -> tuple[Points, Points, Points]:
    """Use the first maximum vertex excursion as the common endpoint."""
    peak = int(np.argmax(np.linalg.norm(skin - skin[0], axis=2).max(axis=1)))
    if not peak:
        raise ValueError("Expected a moving Tier-A sequence")
    fem = skin[:peak + 1]
    lbs = np.linspace(fem[0], fem[-1], len(fem))
    return lbs, fem, np.linalg.norm(fem - lbs, axis=2)


def _render(plot: pv.Plotter, faces: NDArray[np.int32], lbs: Points, fem: Points,
            error: Points, limit: float) -> Pixels:
    for col, vertices in enumerate((lbs, fem, fem)):
        plot.subplot(0, col)
        plot.renderer.set_background("#f4f6f9")
        mesh = pv.PolyData(vertices, faces)
        if col == 2:
            plot.add_mesh(mesh, name="skin", render=False, scalars=error, clim=(0, limit), cmap="inferno",
                          show_scalar_bar=False, smooth_shading=True, ambient=0.68, diffuse=0.32)
        else:
            plot.add_mesh(mesh, name="skin", render=False, color="#e6baa1", smooth_shading=True, ambient=0.23,
                          diffuse=0.77, specular=0.24, specular_power=30)
        # Y-up with nose toward negative Z. Lock all views in mm.
        plot.camera_position = [(85, -80, -380), (0, -85, 0), (0, 1, 0)]
        plot.camera.parallel_projection = True
        plot.camera.parallel_scale = 92
        plot.reset_camera_clipping_range()
    plot.render()
    return np.asarray(plot.screenshot(return_img=True), dtype=np.uint8)[:, :, :3].copy()


def _strip(images: list[Pixels], error: Points, limit: float) -> bytes:
    fig = Figure(figsize=(13, 8.5), facecolor="white", layout="constrained")
    axes = fig.subplots(2, 3)
    worst = int(error.max(axis=1).argmax())
    for row, (i, label) in enumerate(((worst, "Largest gap"), (len(images)-1, "Peak motion"))):
        for col, panel in enumerate(np.split(images[i], 3, axis=1)):
            ax = axes[row, col]
            ax.imshow(panel)
            ax.axis("off")
            if row == 0:
                ax.set_title(LABELS[col], color=INK, weight="bold", pad=10)
            if col == 0:
                caption = f"{label}  /  {i:02d}\nMax {error[i].max():.2f} mm"
                ax.text(0.04, 0.94, caption, transform=ax.transAxes, color=INK, weight="bold",
                        va="top", bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9})
    fig.colorbar(ScalarMappable(Normalize(0, limit), cmap="inferno"), ax=axes[:, 2].tolist(),
                 label="Skin vertex difference (mm)", shrink=0.85, aspect=38)
    fig.suptitle("C7   /   Phoneme AA     ·     Linear and simulated paths meet at peak motion",
                 color=INK, fontsize=16, weight="bold")
    stream = io.BytesIO()
    fig.savefig(stream, format="png", dpi=180)
    return stream.getvalue()


def _clip(plot: pv.Plotter, faces: NDArray[np.int32], name: str) -> tuple[Clip, list[Pixels], bytes]:
    data = load_c7_tier_a_sequence_mm(name)
    if data["physics_provenance"] != "ziva_fem":
        raise ValueError(f"Unexpected physics source for {name}")
    lbs, fem, error = _paths(data["skin_verts_mm"])
    limit = max(0.5, float(np.ceil(error.max() * 2) / 2))
    oor = data["oor_verts_mm"]
    skin_mm = np.linalg.norm(fem[-1] - fem[0], axis=1).max()
    oor_mm = np.linalg.norm(oor - oor[0], axis=2).max()
    motion = f"Peak excursion · Skin {skin_mm:.2f} mm   /   OOR {oor_mm:.2f} mm   /   Jaw {data['jaw_max_angle_deg']:.2f}°"
    frames: list[Frame] = []
    images: list[Pixels] = []
    for i, delta in enumerate(error):
        images.append(_render(plot, faces, lbs[i], fem[i], delta, limit))
        frames.append(Frame(source=int(data["frames"][i]), mean=round(float(delta.mean()), 4),
                            maximum=round(float(delta.max()), 4), jpeg=""))
    png = _strip(images, error, limit) if name == NAMES[0] else b""
    return Clip(frames=frames, limit=limit, motion=motion), images, png


def build() -> tuple[str, bytes]:
    """Render every source sample and bound the complete UTF-8 payload."""
    triangles = load_c7_static_geometry_mm()["skin_tris"]
    faces = np.column_stack((np.full(len(triangles), 3, dtype=np.int32), triangles)).ravel()
    clips: dict[str, Clip] = {}
    images: list[Pixels] = []
    strip = b""
    plot = pv.Plotter(shape=(1, 3), border=False, off_screen=True, window_size=[1350, 414])
    try:
        for name in NAMES:
            clips[name], frames, png = _clip(plot, faces, name)
            images.extend(frames)
            strip = strip or png
    finally:
        plot.close()
    records = [frame for clip in clips.values() for frame in clip["frames"]]
    colors = ",".join(to_hex(colormaps["inferno"](i / 20)) for i in range(21))
    for quality in (92, 88, 83, 78, 70, 60, 50):
        for frame, pixels in zip(records, images, strict=True):
            buf = io.BytesIO()
            Image.fromarray(pixels).save(buf, "JPEG", quality=quality, optimize=True)
            frame["jpeg"] = base64.b64encode(buf.getvalue()).decode("ascii")
        html = PAGE.replace("@COLORS@", colors).replace("@DATA@", json.dumps(clips, separators=(",", ":")))
        if len(html.encode("utf-8")) <= 4_000_000:
            return html, strip
    raise ValueError("C7 player exceeds 4 MB")


def main() -> None:
    html, strip = build()
    assets = REPORT / "assets" / "phase5"
    assets.mkdir(parents=True, exist_ok=True)
    (assets / "t29_lbs_vs_fem_keyframes.png").write_bytes(strip)
    (REPORT / "lbs_vs_fem_animation.html").write_text(html, encoding="utf-8", newline="\n")


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>C7 · Facial motion lab</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:3vw;max-width:1440px;background:#f4f6f9;color:#0f172a;
font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
header,nav,.line{display:flex;align-items:center;gap:12px;flex-wrap:wrap;justify-content:space-between}
h1{font-size:clamp(24px,3vw,40px);letter-spacing:-.045em;margin:0}
small,label{font-size:13px;color:#475569}strong{color:#03675f}section{background:white;margin:20px 0;
border-radius:16px;box-shadow:0 6px 30px #13263a0c;overflow:hidden}
.grid{display:grid;grid-template-columns:repeat(3,1fr);text-align:center;align-items:center;
font-weight:650;font-size:clamp(11px,1.35vw,18px);padding:14px 0}
.grid>*{padding:0 6px}.grid>*+*{border-left:1px solid #ccd5df}
img{width:100%;display:block}nav,.line{padding:12px 18px}nav{border-block:1px solid #e2e8f0}
button,select{background:white;color:inherit;font:inherit;border-radius:8px;padding:8px 12px;border:1px solid #cbd5e1;cursor:pointer}
button:hover{background:#e2e8f0}#play{background:#075e59;color:white;min-width:88px}
input{flex:1;min-width:120px;accent-color:#08756d;cursor:pointer}
i{display:inline-block;width:15vw;height:10px;background:linear-gradient(90deg,@COLORS@);border-radius:4px}
b{display:block;font-size:1.45em}p{max-width:92ch}footer{border-top:1px solid #ccd5df;padding-top:12px}
</style>
<header><div><strong>C7 &nbsp; / &nbsp; RENDERBENCH &nbsp; · &nbsp; TIER A</strong>
<h1>How facial motion diverges</h1></div>
<label>Sequence &nbsp; <select id="seq"></select></label></header>
<section><div class="grid"><span>LBS Linear Path</span><span>Ziva VFX 2.2 Nonlinear FEM</span>
<span>|FEM − LBS| Error Heatmap (mm)</span></div>
<img id="view" width="1350" style="height:auto" alt="Matched views of linear skin, simulated skin and vertex differences">
<div class="line"><small id="motion"></small><small>0 &nbsp; <i></i> &nbsp; <span id="limit"></span> mm</small></div>
<nav><button id="play" aria-keyshortcuts="Space">Play</button>
<button id="prev" aria-label="Previous frame">◀</button><input id="time" aria-label="Frame" type="range" min="0" value="0">
<button id="next" aria-label="Next frame">▶</button>
<label>Speed <select id="speed"><option value=".25">0.25×</option><option value=".5">0.5×</option>
<option value="1" selected>1×</option><option value="1.5">1.5×</option><option value="2">2×</option></select></label></nav>
<div class="grid"><span>Frame <b id="frame"></b></span><span>Mean |FEM − LBS| (mm)<b id="mean"></b></span>
<span>Max |FEM − LBS| (mm)<b id="max"></b></span></div></section>
<small>Space to play or pause · 12 frames/s at 1× · <span id="source"></span> · All skin vertices · Fixed scale per sequence</small>
<p>During speech and smiles, the lips and cheeks can accelerate at different times and follow curved paths.
The LBS proxy moves each vertex straight from rest to peak at constant speed, so it can distort the mouth between matching endpoints.</p>
<p><strong>C7 Benchmark Deficit: LBS 1.723 mm vs. FEM Residual Surrogate 0.253 mm (6.8× reduction)</strong><br>
<small>Separate benchmark. The player compares endpoint interpolation with recorded Ziva FEM geometry.</small></p>
<footer><small>SFU REB Non-Re-Identification Data Use Notice — Users must NOT attempt to reconstruct, match,
or recover the identity of any human participant from derived metrics, anonymized masks, or visual figures.</small></footer>
<script>
const clips=@DATA@;
const el=id=>document.getElementById(id), seq=el('seq'), time=el('time'), play=el('play');
for(const name of Object.keys(clips)) seq.add(new Option(name,name));
let index=0, timer=null;
function show(i){
 const clip=clips[seq.value], n=clip.frames.length;
 index=(i+n)%n;
 const f=clip.frames[index];
 time.max=n-1;
 time.value=index;
 el('view').src='data:image/jpeg;base64,'+f.jpeg;
 el('motion').textContent=clip.motion;
 el('limit').textContent=clip.limit.toFixed(1);
 el('source').textContent='C7 source frame '+f.source;
 el('frame').textContent=index+' / '+(n-1);
 el('mean').textContent=f.mean.toFixed(4);
 el('max').textContent=f.maximum.toFixed(4);
}
function run(on){
 clearInterval(timer);
 timer=on?setInterval(()=>show(index+1),1000/(12*Number(el('speed').value))):null;
 play.textContent=on?'Pause':'Play';
}
function seek(i){run(false);show(i)}
play.onclick=()=>run(timer===null);
el('prev').onclick=()=>seek(index-1);
el('next').onclick=()=>seek(index+1);
el('speed').onchange=()=>run(timer!==null);
time.oninput=()=>seek(Number(time.value));
seq.onchange=()=>show(0);
document.addEventListener('keydown',e=>{
 if(e.code==='Space' && e.target.tagName!=='SELECT'){
  e.preventDefault();
  if(!e.repeat) play.click();
 }
});
show(0);
</script></html>"""


if __name__ == "__main__":
    main()
