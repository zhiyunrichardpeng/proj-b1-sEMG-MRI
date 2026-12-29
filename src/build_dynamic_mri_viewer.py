"""Build the private offline report with python -m src.build_dynamic_mri_viewer."""

from __future__ import annotations

import base64
import json
import sys
from collections.abc import Mapping, Sequence
from contextlib import closing
from io import BytesIO
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
import SimpleITK as sitk
from numpy.typing import NDArray
from PIL import Image, ImageColor

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(ROOT))

Pixels = NDArray[np.uint8]
Record = dict[str, Any]
REPORT = ROOT / "phase_report"
SPEECH_COLORS = {
    "tongue": "#ed64ac",
    "upper_lip_oor": "#42d6ff",
    "lower_lip_chin": "#ffc962",
    "soft_palate_velum": "#52e4af",
}
CREDIT = (
    "Biomedizinische NMR Forschungs GmbH (Max Planck Institute for Biophysical Chemistry), "
    "CC BY-SA 3.0 via Wikimedia Commons (open-access dynamic mid-sagittal speech MRI benchmark "
    "supplementing USC 75-Speaker prior to SFU SCAI/REB T36). Cropped in time, resized and "
    "annotated with MedSAM2. Speech adaptation licensed under CC BY-SA 3.0."
)


def _uri(image: Image.Image, fmt: str, **options: Any) -> str:
    stream = BytesIO()
    image.save(stream, format=fmt, **options)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def encode_gray_jpeg_b64(gray: Pixels) -> str:
    return _uri(Image.fromarray(gray).convert("L"), "JPEG", quality=78, optimize=True)


def _palette_image(labels: Pixels, colors: Mapping[int, str]) -> Image.Image:
    palette = [0, 0, 0] * (max(colors, default=0) + 1)
    for index, color in colors.items():
        palette[3 * index : 3 * index + 3] = ImageColor.getrgb(color)
    image = Image.fromarray(labels)
    image.putpalette(palette)
    image.info["transparency"] = 0
    return image


def encode_label_overlay_png_b64(labels: Pixels, colors: Mapping[int, str]) -> str:
    return _uri(_palette_image(labels, colors), "PNG", optimize=True, transparency=0)


def _frame(raw: Pixels, mask: Pixels, colors: Mapping[int, str], **stats: Any) -> Record:
    return {"raw": encode_gray_jpeg_b64(raw), "mask": encode_label_overlay_png_b64(mask, colors), **stats}


def _centroid(mask: Pixels) -> NDArray[np.float64] | None:
    coords = np.argwhere(mask)
    return coords.mean(axis=0) if len(coords) else None


def _distance(a: NDArray[np.float64] | None, b: NDArray[np.float64] | None) -> float | None:
    return None if a is None or b is None else round(float(np.linalg.norm(a - b)), 2)


def _kinematics(tongue: Pixels, upper: Pixels, lower: Pixels) -> list[tuple[float | None, float | None]]:
    baseline = _centroid(tongue[0])
    return [
        (_distance(_centroid(u), _centroid(bottom)), _distance(_centroid(t), baseline))
        for t, u, bottom in zip(tongue, upper, lower, strict=True)
    ]


def _track(volume: Pixels) -> list[Pixels]:
    from src.medsam2_segment import (
        MedSAM2PromptSpec,
        load_medsam2_predictor,
        prepare_medsam2_frames,
        segment_volume_medsam2,
    )

    specs = [
        MedSAM2PromptSpec(
            boxes={0: [84, 112, 184, 188], 55: [84, 116, 184, 190]},
            points={0: ([[136, 152], [136, 98], [72, 120], [202, 152]], [1, 0, 0, 0])},
        ),
        MedSAM2PromptSpec(
            boxes={0: [58, 102, 86, 134], 55: [58, 102, 86, 134]},
            points={0: ([[70, 118], [115, 145], [40, 118]], [1, 0, 0])},
        ),
        MedSAM2PromptSpec(
            boxes={0: [62, 132, 106, 200], 55: [62, 138, 108, 204]},
            points={0: ([[78, 162], [132, 156], [42, 162]], [1, 0, 0])},
        ),
        MedSAM2PromptSpec(
            boxes={0: [132, 92, 182, 132], 55: [132, 92, 182, 132]},
            points={0: ([[156, 110], [136, 152], [156, 72]], [1, 0, 0])},
        ),
    ]
    _, device = load_medsam2_predictor()
    prepared = prepare_medsam2_frames(volume, device)
    return [segment_volume_medsam2(volume, spec, precomputed_frames=prepared) for spec in specs]


def _export_demo(volume: Pixels, labels: Pixels, colors: Mapping[int, str]) -> None:
    import imageio_ffmpeg

    path = REPORT / "assets/dynamic/rtmri_medsam2_demo.mp4"
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(
        str(path), (1024, 512), fps=30, quality=9, output_params=["-metadata", f"comment={CREDIT}"]
    )
    with closing(writer):
        next(writer)
        for gray, mask in zip(volume, labels, strict=True):
            raw = Image.fromarray(gray).convert("RGB")
            overlay = _palette_image(mask, colors).convert("RGBA")
            composite = Image.composite(overlay.convert("RGB"), raw, overlay.getchannel("A"))
            pair = Image.new("RGB", (512, 256))
            pair.paste(raw)
            pair.paste(Image.blend(raw, composite, 0.55), (256, 0))
            writer.send(pair.resize((1024, 512), Image.Resampling.LANCZOS).tobytes())


def _speech() -> Record:
    tab: Record = {
        "title": "Speech rtMRI", "provenance": "External open-access data",
        "note": CREDIT, "legend": SPEECH_COLORS, "clips": [],
    }
    path = ROOT / "data/open_rtmri/mpi_rtmri_speaking_en.ogv"
    if not path.is_file():
        tab["note"] = "Speech unavailable · mpi_rtmri_speaking_en.ogv is missing."
        return tab
    try:
        import imageio_ffmpeg

        with closing(imageio_ffmpeg.read_frames(str(path), pix_fmt="gray", bits_per_pixel=8)) as reader:
            width, height = next(reader)["size"]
            frames = [
                np.asarray(Image.frombytes("L", (width, height), buf).resize((256, 256)))
                for buf in islice(reader, 35, 125)
            ]
        if len(frames) != 90:
            raise ValueError("Speech clip ends before frame 124")
        volume = np.stack(frames)
        masks = _track(volume)
    except (ImportError, FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
        print(f"Speech skipped: {exc}", file=sys.stderr)
        tab["note"] = "Speech unavailable · check FFmpeg, source clip and MedSAM2 installation. " + CREDIT
        return tab
    labels = np.zeros_like(volume)
    for index, mask in enumerate(masks, 1):
        labels[mask > 0] = index
    colors = dict(enumerate(SPEECH_COLORS.values(), 1))
    metrics = _kinematics(*masks[:3])
    tab["clips"] = [
        {
            "name": "Real human speech · MedSAM2 tracking",
            "fps": 30,
            "frames": [
                _frame(raw, mask, colors, aperture=a, excursion=e)
                for raw, mask, (a, e) in zip(volume, labels, metrics, strict=True)
            ],
        }
    ]
    try:
        _export_demo(volume, labels, colors)
    except Exception as exc:
        print(f"Optional MP4 export failed: {exc}", file=sys.stderr)
    return tab


def _plane_frame(
    gray: Pixels, labels: Pixels, spacing: tuple[float, float], colors: Mapping[int, str], **stats: Any
) -> Record:
    width, height = gray.shape[1] * spacing[0], gray.shape[0] * spacing[1]
    scale = 256 / max(width, height)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    raw = np.asarray(Image.fromarray(gray).resize(size, Image.Resampling.LANCZOS))
    mask = np.asarray(Image.fromarray(labels).resize(size, Image.Resampling.NEAREST))
    return _frame(raw, mask, colors, visible=[int(i) for i in np.unique(mask) if i], **stats)


def _sweep(mri: sitk.Image, atlas: sitk.Image, colors: Mapping[int, str]) -> list[Record]:
    raw = sitk.GetArrayViewFromImage(mri)
    labels = sitk.GetArrayViewFromImage(atlas)
    clips = []
    for axis, name in enumerate(("Sagittal", "Coronal", "Axial")):
        spacing = [s for i, s in enumerate(mri.GetSpacing()) if i != axis]
        count = mri.GetSize()[axis]
        frames = []
        for index in np.linspace(0, count - 1, min(54, count)).round().astype(int):
            voxel = [0, 0, 0]
            voxel[axis] = int(index)
            point = mri.TransformIndexToPhysicalPoint(voxel)
            # Signed distance along the positive image axis, including LPS origin.
            normal = np.asarray(mri.GetDirection()).reshape(3, 3)[:, axis]
            position = round(float(np.dot(point, normal)), 2)
            step = 1 if axis == 2 else -1
            gray = raw.take(index, axis=2 - axis)[::step]
            mask = labels.take(index, axis=2 - axis)[::step]
            frames.append(
                _plane_frame(
                    gray, mask, (spacing[0], spacing[1]), colors, mm=position, voxel=f"{'xyz'[axis]} = {index}"
                )
            )
        clips.append({"name": name, "fps": 10, "frames": frames})
    return clips


def _expressions(mri: sitk.Image, atlas: sitk.Image, colors: Mapping[int, str], oor: int) -> list[Record]:
    """Evaluate Phase 5's Gaussian fields only on the output slab, in physical LPS mm."""
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(atlas)
    if not stats.HasLabel(oor) or mri.GetSize()[0] <= 160:
        return []
    slab = mri[160:161, :, :]
    indices = np.indices(tuple(reversed(slab.GetSize())), dtype=float)[::-1]
    affine = np.asarray(slab.GetDirection()).reshape(3, 3) @ np.diag(slab.GetSpacing())
    offset = np.subtract(slab.GetOrigin(), stats.GetCentroid(oor))
    dx, dy, dz = np.einsum("ij,j...->i...", affine, indices) + offset[:, None, None, None]
    env = np.exp(-0.5 * ((dx / 32) ** 2 + (dy / 26) ** 2 + (dz / 24) ** 2))
    lower = env / (1 + np.exp((dz + 2) / 8))
    peaks = {
        "AU25 Jaw Open": (-0.8 * np.tanh(dx / 25) * lower, 2.2 * lower, -4.8 * lower),
        "AU12 Smile": (4.2 * np.tanh(dx / 18) * env, 2.8 * env, 2.4 * env),
    }
    clips = []
    _, sy, sz = slab.GetSpacing()
    for name, components in peaks.items():
        peak = np.stack(components, axis=-1)
        frames = []
        for alpha in np.linspace(0, 1, 12):
            field = sitk.GetImageFromArray(peak * alpha, isVector=True)
            field.CopyInformation(slab)
            transform = sitk.DisplacementFieldTransform(field)
            raw = sitk.Resample(mri, slab, transform, sitk.sitkLinear, 0, sitk.sitkFloat32)
            mask = sitk.Resample(atlas, slab, transform, sitk.sitkNearestNeighbor)
            gray = sitk.GetArrayFromImage(raw)[::-1, :, 0].round().astype(np.uint8)
            labels = sitk.GetArrayFromImage(mask)[::-1, :, 0]
            frames.append(_plane_frame(gray, labels, (sy, sz), colors, drive=round(float(alpha) * 100)))
        clips.append({"name": name, "fps": 12, "frames": frames + frames[::-1]})
    return clips


def _anatomy() -> list[Record]:
    from src.medsam_segment import normalize_to_uint8
    from src.phase3_mesh_and_qa import TISSUE_COLORS_2D_HEX, _atlas_path
    from src.phase3_multitissue_segment import TISSUE_LABEL_IDS

    colors = {i: TISSUE_COLORS_2D_HEX[name] for name, i in TISSUE_LABEL_IDS.items()}
    legend = {name: colors[i] for name, i in TISSUE_LABEL_IDS.items()}
    warp: Record = {
        "title": "SUB-001 · Expression",
        "provenance": "Synthetic AU12 / AU25 DIR",
        "legend": legend,
        "ids": TISSUE_LABEL_IDS,
        "clips": [],
        "note": "Synthesized Phase 5 Diffeomorphic Expression Warp on Neutral SUB-001 3T MRI "
        "(Pending SFU SCAI / Kuali REB T36 In-Vivo Dynamic Acquisition)",
    }
    sweep: Record = {
        "title": "SUB-001 · 3D sweep",
        "provenance": "Direct MRI + landmark-guided sheets",
        "legend": legend,
        "ids": TISSUE_LABEL_IDS,
        "clips": [],
        "note": "14-tissue atlas · T1 / FLAIR blend · Positions along each slice normal in LPS mm.",
    }
    registered = ROOT / "outputs/phase2/registered"
    paths = [registered / f"SUB-001_unified_{seq}.nii.gz" for seq in ("t1", "flair")]
    directory = ROOT / "outputs/phase3"
    metrics_path = directory / "t12_t15_multitissue_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {}
    paths.append(_atlas_path(directory, "SUB-001", metrics))
    if metrics.get("segmentation_mode") == "atlas_guided_hybrid_v15" or not all(path.is_file() for path in paths):
        for tab in (warp, sweep):
            tab["note"] = "Unavailable · requires registered T1, FLAIR and the independent Phase 3 atlas. " + tab["note"]
        return [warp, sweep]
    t1, flair, atlas = [sitk.DICOMOrient(sitk.ReadImage(str(path)), "LPS") for path in paths]
    for image in (flair, atlas):
        if image.GetSize() != t1.GetSize() or any(
            not np.allclose(getattr(image, key)(), getattr(t1, key)(), rtol=0, atol=1e-5)
            for key in ("GetOrigin", "GetSpacing", "GetDirection")
        ):
            raise ValueError("SUB-001 registered MRI and atlas grids differ")
    blend = normalize_to_uint8(sitk.GetArrayViewFromImage(t1)).astype(np.float32) * 0.6
    blend += normalize_to_uint8(sitk.GetArrayViewFromImage(flair)) * np.float32(0.4)
    mri = sitk.GetImageFromArray(blend.round().astype(np.uint8))
    mri.CopyInformation(t1)
    atlas = sitk.Cast(atlas, sitk.sitkUInt8)
    warp["clips"] = _expressions(mri, atlas, colors, TISSUE_LABEL_IDS["orbicularis_oris"])
    if not warp["clips"]:
        warp["note"] += " · Requires sagittal index 160 and an orbicularis oris mask."
    sweep["clips"] = _sweep(mri, atlas, colors)
    return [warp, sweep]


def render_dynamic_viewer_html(tabs: Sequence[Mapping[str, Any]]) -> str:
    payload = json.dumps(tabs, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return _HTML.replace("__DATA__", payload.replace("<", "\\u003c"))


def main() -> None:
    html = render_dynamic_viewer_html([_speech(), *_anatomy()])
    REPORT.mkdir(parents=True, exist_ok=True)
    target = REPORT / "dynamic_mri_viewer.html"
    target.write_text(html, encoding="utf-8")
    print(f"{target.name} · {target.stat().st_size / 1e6:.2f} MB")


_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dynamic MRI | Project B1</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#090f18;color:#e9eff9;font:15px/1.5 system-ui,sans-serif}
main{max-width:1160px;margin:auto;padding:22px}header,nav,.row,.modes{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header{justify-content:space-between}h1{font-size:26px;letter-spacing:-.7px;margin:0}
small,h2{font-size:11px;letter-spacing:1.6px;text-transform:uppercase;color:#79dcd3}
a,button,select{color:inherit;font:inherit;background:#1b283a;border:1px solid #33465d;padding:7px 13px;border-radius:9px;cursor:pointer}
a{text-decoration:none;border-radius:24px;font-size:13px}button:hover,a:hover,select:hover{border-color:#85e3da}
button[aria-pressed=true],#play{background:#83e6da;color:#09201e;font-weight:650}
#sources{margin-top:16px;font-size:13px;color:#ccdaed}
#sources h2{font-size:16px;letter-spacing:0;text-transform:none;color:#f1f5f9;margin:0 0 10px}
#sources dl{display:grid;grid-template-columns:minmax(165px,21%) 1fr;gap:8px 16px;margin:0}
#sources dd{margin:0}#sources dt{font-weight:700;font-size:12px}
.fact{color:#83e6da}.external{color:#96ceff}.inferred{color:#ffd38d}
.pill{display:inline-block;margin-left:8px;background:#0b1422;border:1px solid currentColor;border-radius:20px;
padding:2px 8px;font-size:11px;font-weight:700;vertical-align:middle}
@media(max-width:620px){#sources dl{grid-template-columns:1fr}#sources dd{margin-bottom:6px}}
.notice{background:#281b26;border-left:3px solid #cb4059;padding:10px 16px;color:#f6dbe1;font-size:13px;margin:18px 0}
#note,footer,#hint{color:#adc0d8;font-size:13px}section,aside{background:#111c2b;border:1px solid #26374d;border-radius:16px;min-width:0;padding:16px}
.grid{display:grid;grid-template-columns:1fr 280px;gap:14px}.screen{background:#020509;border-radius:10px;margin:14px 0;overflow:hidden}
canvas{display:block;width:100%;height:clamp(300px,49vh,530px);object-fit:contain}
#caption{text-align:center;white-space:pre;color:#b4c6df;padding:7px;font-size:12px}
input{accent-color:#83e6da;vertical-align:middle;cursor:pointer;min-width:0}#timeline,#opacity{flex:1}
output,#metrics{font:14px/1.7 ui-monospace,monospace;color:#91eee1;white-space:pre-line}
#speed,#mode{margin-left:auto}.row+.row,h2{margin-top:16px}h2:first-child{margin-top:0}
#legend div{padding:4px 0;font-size:13px}i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:9px}
.dim{opacity:.45}footer{margin:14px 0}button:disabled{opacity:.5;cursor:default}
@media(max-width:820px){.grid{grid-template-columns:1fr}#legend{columns:2}main{padding:12px}canvas{height:360px}}
</style></head><body><main>
<header><div><small>Project B1 / MRI lab</small><h1>Dynamic MRI viewer</h1></div>
<nav><a href="phase1_report.html">Phase 1</a><a href="phase3_report.html">Phase 3</a>
<a href="phase5_report.html">Phase 5</a><a href="../project_plan.html">Project plan</a></nav></header>
<section id="sources" aria-labelledby="source-title">
<h2 id="source-title">Data Provenance</h2>
<dl>
<dt class="fact">Fact Data (Direct SUB-001 MRI)</dt>
<dd>Raw 3T T1 and FLAIR slices supply the registered blend in Tab 3.
GRACE (<code>lab-smile/GRACE</code> UNETR) and MedSAM2 independently segment skin, skull, mandible,
eyeballs, tongue, temporalis, masseter and orbicularis oris (OOR) from MRI.
Phase 3 uses zero Maya v15 geometry for labels or meshes.</dd>
<dt class="external">External Open-Access Data</dt>
<dd><strong>Tab 1 shows real human speech.</strong> Mid-sagittal rtMRI at 30 fps from Biomedizinische NMR Forschungs GmbH
/ Max Planck Institute (CC BY-SA 3.0). MedSAM2 tracks the tongue, lips and velum during video processing.
Offline playback shows the saved tracking overlays.</dd>
<dt class="inferred">Landmark-Guided / Synthetically Warped</dt>
<dd>Partial-volume effects at 0.75 × 0.75 × 1.00 mm limit visibility of the thin subdermal
frontalis and orbicularis oculi (OOC) sheets. Only SUB-001 MRI bone and globe landmarks guide them.<br>
<strong>Tab 2 motion is synthetic.</strong> Phase 5 uses AU12 Smile and AU25 Jaw Open DIR warps
of neutral SUB-001 MRI. These are not real dynamic scans. Acquisition is pending SFU SCAI/REB T36.</dd>
</dl></section>
<div class="notice"><strong>SFU REB / TCPS 2 Non-Re-Identification Notice</strong><br>
You must NOT attempt to reconstruct, match, or recover the identity of any human participant from derived metrics,
anonymized masks, or visual figures. Keep participant images private.</div>
<div class="modes" id="tabs"></div><p id="note"></p>
<div class="grid" id="panel"><section>
<div class="row"><select id="clip" aria-label="Sequence"></select>
<select id="mode" aria-label="View mode"><option>Overlay</option><option>Side-by-Side</option></select></div>
<div class="screen"><canvas tabindex="0" id="viewer" aria-label="MRI and segmentation"></canvas><div id="caption"></div></div>
<div class="row"><input type="range" id="timeline" min="0" value="0" aria-label="Frame"><output id="position"></output></div>
<div class="row"><button id="prev" aria-label="Previous frame">◀</button><button id="play">Play</button>
<button id="next" aria-label="Next frame">▶</button><select id="speed" aria-label="Playback speed">
<option>0.25x</option><option>0.5x</option><option selected>1x</option><option>1.5x</option><option>2x</option>
</select></div>
<div class="row"><label><input type="checkbox" id="overlay" checked> Segmentation</label>
<label for="opacity">Opacity</label><input type="range" id="opacity" min="0" max="100" value="55"><output id="pct">55%</output></div>
</section><aside><h2>Live observation</h2><div id="metrics"></div><p id="hint"></p>
<h2>Tissue legend</h2><div id="legend"></div></aside></div>
<footer>Space · play / pause &nbsp; ← → · step one frame &nbsp; / &nbsp; Offline playback</footer>
<script type="application/json" id="datasets">__DATA__</script>
<script>
'use strict';
const $=id=>document.getElementById(id), tabs=JSON.parse($('datasets').textContent);
const canvas=$('viewer'), ctx=canvas.getContext('2d'), slider=$('timeline');
let active, clip, frames=[], index=0, timer=0, generation=0;
function pause(){
  cancelAnimationFrame(timer); timer=0; $('play').textContent='Play';
}
function toggle(){
  if(timer){pause();return}
  let last=performance.now(), fraction=0;
  function tick(now){
    fraction+=(now-last)*clip.fps*parseFloat($('speed').value)/1000;
    last=now;
    const steps=Math.floor(fraction);
    if(steps){fraction-=steps; show(index+steps)}
    timer=requestAnimationFrame(tick);
  }
  timer=requestAnimationFrame(tick); $('play').textContent='Pause';
}
function show(n){
  index=(n+frames.length)%frames.length;
  slider.value=index;
  const f=clip.frames[index], [raw,mask]=frames[index];
  const side=$('mode').selectedIndex===1, w=raw.naturalWidth, h=raw.naturalHeight;
  canvas.width=w*(side?2:1); canvas.height=h;
  ctx.drawImage(raw,0,0);
  if(side)ctx.drawImage(raw,w,0);
  if($('overlay').checked){
    ctx.globalAlpha=Number($('opacity').value)/100;
    ctx.drawImage(mask,side?w:0,0);ctx.globalAlpha=1;
  }
  $('pct').textContent=$('opacity').value+'%';
  $('caption').textContent=(side?'Raw MRI                 |                 ':'')+
    ($('overlay').checked?'MRI + Segmentation':'Raw MRI');
  const pos=f.mm==null?(index/clip.fps).toFixed(2)+' s':f.mm.toFixed(2)+' mm';
  $('position').textContent=(index+1)+' / '+frames.length+' · '+pos;
  const px=v=>v==null?'—':v.toFixed(1)+' px';
  $('metrics').textContent=f.visible?
    (f.voxel??'x = 160')+' · '+f.visible.length+' tissues'+
    (f.drive==null?'\\nSlice '+pos:'\\nWarp amplitude '+f.drive+'%'):
    'Lip aperture  '+px(f.aperture)+'\\nTongue shift  '+px(f.excursion);
  for(const row of $('legend').children)
    row.classList.toggle('dim',!!f.visible && !f.visible.includes(Number(row.dataset.id)));
}
async function loadClip(){
  pause();
  const token=++generation;
  clip=active.clips[$('clip').selectedIndex];
  slider.max=clip.frames.length-1;
  $('hint').textContent='Decoding frames…';
  $('metrics').textContent='';canvas.width=1;
  frames=[];
  for(const id of ['play','prev','next','timeline'])$(id).disabled=true;
  const decode=async uri=>{const img=new Image();img.src=uri;await img.decode();return img};
  try{
    const images=await Promise.all(clip.frames.map(f=>Promise.all([decode(f.raw),decode(f.mask)])));
    if(token!==generation)return;
    frames=images;
    for(const id of ['play','prev','next','timeline'])$(id).disabled=false;
    $('hint').textContent=clip.fps+' fps · '+(clip.frames[0].visible?
      'Bright entries are visible in this slice.':'Lip centroid distance and tongue displacement from frame 1. — indicates missing tracking.');
    show(0);
  }catch(err){if(token===generation)$('hint').textContent='Could not decode this sequence.'}
}
function selectTab(tab){
  active=tab;
  Array.from($('tabs').children).forEach((b,i)=>b.setAttribute('aria-pressed',String(tabs[i]===tab)));
  $('clip').replaceChildren(...tab.clips.map(c=>new Option(c.name)));
  $('legend').replaceChildren();
  for(const [name,color] of Object.entries(tab.legend)){
    const row=document.createElement('div'), dot=document.createElement('i');
    row.dataset.id=tab.ids?.[name]??0;dot.style.background=color;
    row.append(dot,name.replaceAll('_',' '));$('legend').append(row);
  }
  $('note').textContent=[tab,...tabs.filter(t=>!t.clips.length)].map(t=>t.note).join('  •  ');
  loadClip();
}
const sources=['External open-access data','Synthetic AU12 / AU25 DIR','Direct MRI + landmark-guided sheets'];
for(const [i,tab] of tabs.entries()){
  const b=document.createElement('button');b.textContent=tab.title;b.disabled=!tab.clips.length;
  const pill=document.createElement('span');
  pill.className='pill '+(['external','inferred','fact'][i]??'');
  pill.textContent=tab.provenance??sources[i]??'Unspecified';
  b.append(pill);
  b.onclick=()=>selectTab(tab);$('tabs').append(b);
}
$('clip').onchange=loadClip;
for(const id of ['clip','mode','speed'])$(id).addEventListener('change',()=>canvas.focus());
$('play').onclick=toggle;
function step(delta){pause();show(index+delta)}
$('prev').onclick=()=>step(-1);$('next').onclick=()=>step(1);
slider.oninput=()=>{pause();show(Number(slider.value))};
for(const id of ['mode','opacity','overlay'])$(id).oninput=()=>{if(frames.length)show(index)};
document.addEventListener('keydown',e=>{
  if(!frames.length||e.altKey||e.ctrlKey||e.metaKey||(e.target.tagName==='SELECT'&&e.key!==' '))return;
  if(e.code==='Space'){e.preventDefault();if(!e.repeat)toggle()}
  if(['ArrowLeft','ArrowRight'].includes(e.key)&&e.target!==$('opacity')){
    e.preventDefault();step(e.key==='ArrowLeft'?-1:1);
  }
});
const first=tabs.find(t=>t.clips.length);
if(first)selectTab(first);
else{$('panel').style.display='none';$('note').textContent=tabs.map(t=>t.note).join(' • ')}
</script></main></body></html>"""


if __name__ == "__main__":
    main()
