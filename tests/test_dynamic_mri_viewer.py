"""Offline checks for the embedded MRI player."""

from __future__ import annotations

import base64
import json
from io import BytesIO

import numpy as np
import SimpleITK as sitk
from PIL import Image

from src.build_dynamic_mri_viewer import (
    _expressions,
    _kinematics,
    _sweep,
    encode_gray_jpeg_b64,
    encode_label_overlay_png_b64,
    render_dynamic_viewer_html,
)


def _decode(uri: str, kind: str) -> Image.Image:
    header, data = uri.split(",", 1)
    assert header == f"data:image/{kind};base64"
    image = Image.open(BytesIO(base64.b64decode(data, validate=True)))
    assert image.format == kind.upper()
    image.load()
    return image


def test_frame_encoding() -> None:
    labels = np.array([[0, 1, 14], [14, 1, 0]], dtype=np.uint8)
    gray = _decode(encode_gray_jpeg_b64(labels * 16), "jpeg")
    assert gray.mode == "L" and gray.size == (3, 2)
    overlay = _decode(encode_label_overlay_png_b64(labels, {1: "#123456", 14: "#abcdef"}), "png")
    rgba = np.asarray(overlay.convert("RGBA"))
    np.testing.assert_array_equal(rgba[..., 3], (labels != 0) * 255)
    assert tuple(rgba[0, 1, :3]) == (18, 52, 86)
    assert tuple(rgba[0, 2, :3]) == (171, 205, 239)


def test_viewer_embeds_all_tabs_and_controls() -> None:
    pixels = np.zeros((4, 4), dtype=np.uint8)
    frame = {"raw": encode_gray_jpeg_b64(pixels), "mask": encode_label_overlay_png_b64(pixels, {})}
    tabs = [
        {"title": name, "note": "</script>", "legend": {}, "clips": [{"name": name, "fps": 30, "frames": [frame]}]}
        for name in ("Speech", "Expression", "Sweep")
    ]
    html = render_dynamic_viewer_html(tabs)
    for token in (
        "<canvas",
        'id="play"',
        "Play",
        "Pause",
        '<input type="range" id="timeline"',
        'id="speed"',
        '<input type="range" id="opacity"',
        "SFU REB / TCPS 2 Non-Re-Identification Notice",
        "phase1_report.html",
        "phase3_report.html",
        "phase5_report.html",
        "../project_plan.html",
    ):
        assert token in html
    assert "<script src=" not in html and "fetch(" not in html
    payload = html.split('<script type="application/json" id="datasets">')[1].split("</script>")[0]
    assert json.loads(payload) == tabs


def test_centroid_distances_and_missing_mask() -> None:
    masks = np.zeros((3, 3, 8, 8), dtype=np.uint8)
    masks[0, 0, 1, 1:3] = masks[0, 1, 5, 4:6] = 1
    masks[1, :, 1, 1] = masks[2, :2, 5, 4] = 1
    assert _kinematics(*masks) == [(5.0, 0.0), (5.0, 5.0), (None, None)]


def test_synthetic_physical_sweep_and_expression_cycle() -> None:
    labels = np.zeros((8, 12, 162), dtype=np.uint8)
    labels[2:6, 3:9, 158:] = 6
    atlas = sitk.GetImageFromArray(labels)
    atlas.SetSpacing((0.5, 1.0, 3.0))
    atlas.SetOrigin((-80.0, 10.0, -9.0))
    mri = sitk.GetImageFromArray(labels * 30)
    mri.CopyInformation(atlas)
    colors = {6: "#ef4444"}
    sagittal, coronal, axial = _sweep(mri, atlas, colors)
    assert len(sagittal["frames"]) == 54
    assert sagittal["frames"][-1]["mm"] == 0.5
    assert coronal["frames"][0]["mm"] == 10.0
    assert axial["frames"][-1]["mm"] == 12.0
    assert _decode(sagittal["frames"][-1]["raw"], "jpeg").size == (128, 256)
    clips = _expressions(mri, atlas, colors, 6)
    assert len(clips) == 2
    for clip in clips:
        frames = clip["frames"]
        assert len(frames) == 24 and frames[0] == frames[-1]
        assert frames[11]["drive"] == 100
        assert frames[0]["mask"] != frames[11]["mask"]
        assert frames[0]["raw"] != frames[11]["raw"]
