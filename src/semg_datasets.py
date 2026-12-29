"""Production sEMG Ground-Truth Dataset Loaders (`T5` Catch-Up, replacing placeholder).

Unifies all three NFS biological-ground-truth facial sEMG cohorts (60 participants total):
  1. MaM_Public (Jena / EIFER CVPR 2025): 20 participants, 2,692 paired 22-ch 30 Hz RMS clips
     + frontal video + 7 pre-fitted SOTA 3DMMs (EIFER, SMIRK, EMOCAv2, DECA, Deep3DFace, FOCUS, MediaPipe).
     Enforces `MaM_License.pdf` and `consent.csv` publication permissions.
  2. Mimetic Interfaces 2015 (Tampere): 15 participants (12 included × 10 voluntary smiles),
     raw 2048 Hz sEMG for millisecond-precision onset ordering (CC BY 4.0).
  3. MEFaM1 (25 subjects): raw 1000 Hz 8-channel lower/mid-face articulation sEMG
     (Risorius, DAO, Platysma, Mentalis, Buccinator, Levator Labii, Zygomaticus, Masseter).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_SEMG_ROOT = Path(
    r"\\bbysvm-nfs1.its.sfu.ca\GrUViLab\Data\richardPeng\SFU_PhD_cloud\5-dataset\biological-ground-truth"
)

MIMETIC_MUSCLES: tuple[str, ...] = ("corrugator", "zygomaticus", "orb_oris", "orb_oculi")
MIMETIC_INCLUDED_PIDS: tuple[int, ...] = (1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, 15)
MIMETIC_FS_HZ: float = 2048.0
MIMETIC_SMILE_LABEL: int = 2

MEFAM1_CHANNELS: tuple[str, ...] = (
    "Risorius",
    "Depressor Anguli Oris",
    "Platysma",
    "Mentalis",
    "Buccinator",
    "Levator Labii Superioris",
    "Zygomaticus Major/Minor",
    "Masseter",
)
MEFAM1_FS_HZ: float = 1000.0

MAM_FS_HZ: float = 30.0

# Mapping from MaM 22 Fridlund channels to lab Maya v15 / a3-stochastic-V1 model tissues
MAM_CHANNEL_TO_V15_TISSUE: dict[str, str | None] = {
    "Orbicularis Oris_l": "OOR",
    "Orbicularis Oris_r": "OOR",
    "Orbicularis Oculi_l": "OOC_l",
    "Orbicularis Oculi_r": "OOC_r",
    "Medialer Frontalis_l": "frontalis",
    "Medialer Frontalis_r": "frontalis",
    "Lateraler Frontalis_l": "frontalis",
    "Lateraler Frontalis_r": "frontalis",
    "Zygomaticus_l": None,
    "Zygomaticus_r": None,
    "Levator Labii Superioris_l": None,
    "Levator Labii Superioris_r": None,
    "Depressor Ang. Oris_l": None,
    "Depressor Ang. Oris_r": None,
    "Mentalis_l": None,
    "Mentalis_r": None,
    "Corrugator Supercilii_l": None,
    "Corrugator Supercilii_r": None,
    "Depressor Supercilii Procerus_l": None,
    "Depressor Supercilii Procerus_r": None,
    "Masseter_l": None,
    "Masseter_r": None,
}


def resolve_semg_root(semg_root: Path | None = None) -> Path:
    """Resolve the biological-ground-truth NFS directory."""
    p = Path(semg_root) if semg_root is not None else DEFAULT_SEMG_ROOT
    if not p.exists():
        raise FileNotFoundError(f"sEMG dataset root not accessible: {p}")
    return p


def load_fridlund_electrodes(path: Path | None = None) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load Oleh & Richard's 22-channel Fridlund virtual electrode placement JSON."""
    p = path or (ROOT / "configs" / "fridlund_electrodes.json")
    raw = json.loads(p.read_text(encoding="utf-8-sig"))
    positions = {
        ch: np.asarray([el["rest_position"] for el in spec["electrodes"]], dtype=np.float64)
        for ch, spec in raw["channels"].items()
    }
    meta = {
        "mesh": raw.get("mesh", ""),
        "source": raw.get("source", ""),
        "units_per_cm": float(raw.get("units_per_cm", 15.8)),
        "landmarks": raw.get("landmarks", {}),
    }
    return positions, meta


def load_mam_index(semg_root: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    """Load `MaM.csv` merged with `MaM_3DMM.csv` plus binding `consent.csv`."""
    root = resolve_semg_root(semg_root) / "MaM_Public"
    df = pd.read_csv(root / "MaM.csv", dtype={"pid": str})
    d3 = pd.read_csv(root / "MaM_3DMM.csv", dtype={"pid": str})
    extra_cols = [c for c in d3.columns if c not in df.columns or c == "index"]
    df = df.merge(d3[extra_cols], on="index", how="left")
    consent = pd.read_csv(root / "consent.csv", dtype={"ID": str})
    return df, consent, root


def load_mam_clip_emg_and_mediapipe(
    mam_root: Path,
    emg_rel: str,
    mp_rel: str | None = None,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Safely read one MaM clip's sEMG CSV (guarding 32 header-only files) and optional MediaPipe CSV."""
    emg_path = mam_root / emg_rel
    if not emg_path.is_file():
        return None, None
    emg = pd.read_csv(emg_path, index_col=0)
    if emg.empty:
        return None, None
    emg = emg.clip(lower=0.0)

    mp: pd.DataFrame | None = None
    if isinstance(mp_rel, str) and mp_rel:
        mp_path = mam_root / mp_rel
        if mp_path.is_file():
            mp = pd.read_csv(mp_path)
            n = min(len(emg), len(mp))
            if n < 5:
                return None, None
            emg = emg.iloc[:n].reset_index(drop=True)
            mp = mp.iloc[:n].reset_index(drop=True)
    return emg, mp


def load_mam_session_refs(
    df: pd.DataFrame,
    mam_root: Path,
    q: float = 95.0,
) -> tuple[dict[tuple[str, str], pd.Series], dict[tuple[str, str], pd.Series]]:
    """Compute per-session 95th-percentile reference effort and Face-At-Rest baseline medians."""
    usable: pd.DataFrame = df.loc[df["emg"].notna() & (df["sync_grade"] <= 1)].copy()
    sch: pd.DataFrame = usable.loc[usable["mode"] == "schaede"].copy()
    refs: dict[tuple[str, str], pd.Series] = {}
    rests: dict[tuple[str, str], pd.Series] = {}

    for key, grp in sch.groupby(["pid", "rec"]):
        pid_s, rec_s = str(key[0]), str(key[1])  # type: ignore[index]
        frames: list[pd.DataFrame] = []
        for rec_row in grp.to_dict(orient="records"):
            e, _ = load_mam_clip_emg_and_mediapipe(mam_root, str(rec_row["emg"]))
            if e is None:
                continue
            frames.append(e)
            if str(rec_row["task"]) == "Face-At-Rest":
                rests[(pid_s, rec_s)] = e.median()
        if frames:
            refs[(pid_s, rec_s)] = pd.concat(frames, ignore_index=True).quantile(q / 100.0)
    return refs, rests


def load_mimetic_phase_a(pid: int, semg_root: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Load one Mimetic Interfaces 2015 Phase A participant (2048 Hz raw sEMG, labels)."""
    from matio import load_from_mat  # type: ignore[import-not-found]

    mim_dir = (
        resolve_semg_root(semg_root)
        / "published"
        / "Mimetic_Interfaces-Facial_Surface_EMG_Dataset_2015"
        / "Data"
    )
    mat_path = mim_dir / f"data{pid:02d}A.mat"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        loaded: Any = load_from_mat(mat_path)
        props = loaded["D"].properties
    names = [str(np.squeeze(n)) for n in props["varnames"].ravel()]
    cols = dict(zip(names, (np.asarray(d) for d in props["data"].ravel()), strict=True))
    return np.asarray(cols["Eraw"], dtype=np.float64), np.asarray(cols["L"], dtype=np.int64).ravel()


def load_mefam1_subject(subject_num: int, semg_root: Path | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Load one unique MEFaM1 participant (`Subject01`..`Subject25`, 1000 Hz raw 8-channel sEMG).

    Audit note: In the upstream MEFaM1 archive, `Subject02..25.mat` accidentally duplicate `Subject01.mat`,
    whereas `Subject01..25.txt` contain each participant's true unique 8-channel recording! We therefore
    load `Subject{nn}.txt` (falling back to `.mat` only if `.txt` is absent).
    """
    mef_dir = resolve_semg_root(semg_root) / "Dataset Facial Electromayogram(MEFaM1)"
    sub_dir = mef_dir / f"Subject{subject_num:02d}"
    txt_path = sub_dir / f"Subject{subject_num:02d}.txt"
    mat_path = sub_dir / f"Subject{subject_num:02d}.mat"

    source_kind = "txt_unique"
    if txt_path.is_file():
        df_txt = pd.read_csv(txt_path, sep="\t", skiprows=10, header=None, engine="c", on_bad_lines="skip")
        raw_adc = df_txt.iloc[:, :8].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64, copy=True)
    elif mat_path.is_file():
        source_kind = "mat_fallback"
        mat = sio.loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)
        raw_adc = np.asarray(mat["DataInformation"].Data, dtype=np.float64)
    else:
        raise FileNotFoundError(f"MEFaM1 subject {subject_num:02d} files not found in {sub_dir}")

    for c_i in range(raw_adc.shape[1]):
        col = raw_adc[:, c_i]
        bad = ~np.isfinite(col)
        if np.any(bad):
            col[bad] = float(np.nanmedian(col))
            raw_adc[:, c_i] = col
    data_mv = (raw_adc - raw_adc.mean(axis=0, keepdims=True)) / 1000.0
    meta = {
        "subject_id": f"MEFAM-{subject_num:02d}",
        "source_kind": source_kind,
        "fs_hz": MEFAM1_FS_HZ,
        "n_samples": int(data_mv.shape[0]),
        "duration_s": round(float(data_mv.shape[0]) / MEFAM1_FS_HZ, 2),
        "n_channels": int(data_mv.shape[1]),
        "channels": list(MEFAM1_CHANNELS),
        "device": "Biometric DATALOG EMG MWX8",
    }
    return data_mv, meta
