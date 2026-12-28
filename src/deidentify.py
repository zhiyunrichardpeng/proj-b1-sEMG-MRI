"""SFU REB / TCPS 2 DICOM Audit, PHI Stripping & Anonymized NIfTI Exporter (`T3`).

Strictly adheres to `docs/adr/0003-sfu-reb-privacy-and-anonymization.md`:
  - Excludes clinical `Documents` studies (`SDY00000`–`SDY00002`) and series.
  - Reads ONLY technical MR acquisition tags (never exports patient/site/date PHI).
  - Writes clean NIfTI-1 `.nii.gz` volumes preserving exact SimpleITK LPS/RAS affine
    and physical millimeter spacing into gitignored `data/mri_local/<participant_id>/`.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from src.config_loader import is_valid_participant_id, load_mri_biomechanics_params

ROOT = Path(__file__).resolve().parents[1]

# DICOM PS3.15 PHI fields that MUST NEVER appear in exported metadata or NIfTI headers.
FORBIDDEN_PHI_KEYS = {
    "PatientName",
    "PatientID",
    "PatientBirthDate",
    "PatientBirthTime",
    "PatientSex",
    "PatientAge",
    "PatientAddress",
    "PatientTelephoneNumbers",
    "OtherPatientIDs",
    "OtherPatientNames",
    "InstitutionName",
    "InstitutionAddress",
    "ReferringPhysicianName",
    "PerformingPhysicianName",
    "OperatorsName",
    "PhysiciansOfRecord",
    "AccessionNumber",
    "StudyDate",
    "SeriesDate",
    "AcquisitionDate",
    "ContentDate",
    "StudyTime",
    "SeriesTime",
    "AcquisitionTime",
    "StudyID",
    "DeviceSerialNumber",
}

# Strictly whitelisted non-identifying MRI physics / geometry tags.
ALLOWED_TECH_TAGS = (
    "Modality",
    "SeriesNumber",
    "SeriesDescription",
    "ProtocolName",
    "Manufacturer",
    "MagneticFieldStrength",
    "SliceThickness",
    "SpacingBetweenSlices",
    "RepetitionTime",
    "EchoTime",
    "InversionTime",
    "FlipAngle",
    "Rows",
    "Columns",
    "MRAcquisitionType",
    "ScanningSequence",
)


def sanitize_slug(text: str) -> str:
    """Convert a technical MRI series description into a clean ASCII filename slug."""
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", text.strip()).strip("_").lower()
    return cleaned or "series"


def extract_technical_dicom_metadata(dcm: Any) -> dict[str, Any]:
    """Return ONLY whitelisted non-identifying physics tags from a pydicom Dataset."""
    out: dict[str, Any] = {}
    for tag in ALLOWED_TECH_TAGS:
        val = getattr(dcm, tag, None)
        if val is None:
            continue
        if isinstance(val, (int, float)):
            out[tag] = val
        else:
            s = str(val).strip()
            if s:
                out[tag] = s
    return out


def strip_phi_dict(raw_meta: dict[str, Any]) -> dict[str, Any]:
    """Remove any DICOM PHI keys from an arbitrary dictionary (defense-in-depth)."""
    forbidden_lower = {k.lower() for k in FORBIDDEN_PHI_KEYS}
    return {k: v for k, v in raw_meta.items() if k.lower() not in forbidden_lower}


def find_phi_keys_in_object(obj: Any, prefix: str = "") -> list[str]:
    """Recursively detect any forbidden PHI key names inside a JSON-serializable object."""
    forbidden_lower = {k.lower() for k in FORBIDDEN_PHI_KEYS}
    hits: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            path = f"{prefix}.{k}" if prefix else str(k)
            if str(k).lower() in forbidden_lower:
                hits.append(path)
            hits.extend(find_phi_keys_in_object(v, path))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            hits.extend(find_phi_keys_in_object(item, f"{prefix}[{idx}]"))
    return hits


def export_anonymized_mri_archive(
    dicom_root: Path | None = None,
    out_dir: Path | None = None,
    participant_id: str | None = None,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Audit OneDrive DICOMDAT, skip clinical Documents, and export anonymized NIfTI volumes."""
    import nibabel as nib
    import numpy as np
    import pydicom
    import SimpleITK as sitk

    config = cfg or load_mri_biomechanics_params()
    ethics = config["ethics_and_privacy"]
    pid = participant_id or str(ethics["default_participant_id"])
    if not is_valid_participant_id(pid, config):
        raise ValueError(f"Invalid SFU REB participant ID '{pid}' (must match prefix '{ethics['id_prefix']}NNN').")

    src_root = dicom_root or Path(config["local_data_paths"]["mri_dicom_root"])
    dicomdat = src_root / "DICOMDAT" if (src_root / "DICOMDAT").is_dir() else src_root
    if not dicomdat.is_dir():
        raise FileNotFoundError(f"DICOMDAT directory not found: {dicomdat}")

    target_dir = out_dir or (ROOT / "data" / "mri_local" / pid)
    target_dir.mkdir(parents=True, exist_ok=True)

    excluded_studies = set(ethics.get("excluded_dicom_studies", []))
    excluded_descs = {d.lower() for d in ethics.get("excluded_series_descriptions", [])}

    exported_series: list[dict[str, Any]] = []
    skipped_items: list[dict[str, str]] = []

    for sdy_dir in sorted(p for p in dicomdat.iterdir() if p.is_dir()):
        if sdy_dir.name in excluded_studies:
            skipped_items.append({"study": sdy_dir.name, "reason": "excluded_clinical_documents_study"})
            continue

        for srs_dir in sorted(p for p in sdy_dir.iterdir() if p.is_dir()):
            series_ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(srs_dir)) or []
            if not series_ids:
                skipped_items.append({"study": sdy_dir.name, "series": srs_dir.name, "reason": "no_gdcm_series"})
                continue

            for idx, sid in enumerate(series_ids):
                files = list(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(srs_dir), sid))
                if not files:
                    continue

                dcm0 = pydicom.dcmread(files[0], stop_before_pixels=True, force=True)
                tech = extract_technical_dicom_metadata(dcm0)
                desc = str(tech.get("SeriesDescription", f"{sdy_dir.name}_{srs_dir.name}"))
                if desc.lower() in excluded_descs:
                    skipped_items.append(
                        {"study": sdy_dir.name, "series": srs_dir.name, "reason": f"excluded_description:{desc}"}
                    )
                    continue

                reader = sitk.ImageSeriesReader()
                reader.SetFileNames(files)
                img = reader.Execute()
                arr = sitk.GetArrayFromImage(img)

                spacing = [round(float(x), 6) for x in img.GetSpacing()]
                origin = [round(float(x), 6) for x in img.GetOrigin()]
                direction = [round(float(x), 6) for x in img.GetDirection()]
                anisotropy = round(max(spacing) / max(min(spacing), 1e-9), 3)

                slug = sanitize_slug(desc)
                suffix = f"_{idx}" if len(series_ids) > 1 else ""
                nii_name = f"{pid}_{sdy_dir.name}_{srs_dir.name}{suffix}_{slug}.nii.gz"
                nii_path = target_dir / nii_name
                sitk.WriteImage(img, str(nii_path))

                # Scrub NIfTI header descriptive bytes to explicit SFU REB anonymized tag
                nii_obj = nib.load(str(nii_path))
                if isinstance(nii_obj, nib.Nifti1Image):
                    hdr = nii_obj.header
                    hdr["descrip"] = f"SFU_REB_ANONYMIZED:{pid}".encode("ascii")[:80]
                    hdr["aux_file"] = b""
                    hdr["db_name"] = b""
                    nib.save(nii_obj, str(nii_path))

                p1, p50, p99 = (float(x) for x in np.percentile(arr.astype(np.float32), [1, 50, 99]))
                record: dict[str, Any] = {
                    "participant_id": pid,
                    "study_folder": sdy_dir.name,
                    "series_folder": srs_dir.name,
                    "nifti_file": nii_name,
                    "n_dicom_files": len(files),
                    "shape_zyx": [int(x) for x in arr.shape],
                    "spacing_xyz_mm": spacing,
                    "origin_xyz_mm": origin,
                    "direction_lps": direction,
                    "anisotropy_ratio": anisotropy,
                    "fov_xyz_mm": [
                        round(spacing[0] * arr.shape[2], 2),
                        round(spacing[1] * arr.shape[1], 2),
                        round(spacing[2] * arr.shape[0], 2),
                    ],
                    "intensity_percentiles_1_50_99": [round(p1, 2), round(p50, 2), round(p99, 2)],
                    "technical_tags": strip_phi_dict(tech),
                }
                exported_series.append(record)

    manifest: dict[str, Any] = {
        "participant_id": pid,
        "ethics_notice": ethics["non_reidentification_notice"],
        "excluded_studies": sorted(excluded_studies),
        "n_exported_series": len(exported_series),
        "n_skipped_items": len(skipped_items),
        "skipped": skipped_items,
        "series": exported_series,
    }

    phi_hits = find_phi_keys_in_object(manifest)
    if phi_hits:
        raise RuntimeError(f"SFU REB PHI audit failed on manifest keys: {phi_hits}")

    manifest_path = target_dir / f"{pid}_mri_inventory.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Export SFU REB anonymized NIfTI volumes from DICOMDAT")
    parser.add_argument("--participant-id", default=None, help="Anonymized participant ID (default from config)")
    parser.add_argument("--dicom-root", type=Path, default=None, help="Override MRI Data root path")
    parser.add_argument("--out-dir", type=Path, default=None, help="Override output directory")
    args = parser.parse_args()

    manifest = export_anonymized_mri_archive(
        dicom_root=args.dicom_root,
        out_dir=args.out_dir,
        participant_id=args.participant_id,
    )
    print(
        f"[OK] Exported {manifest['n_exported_series']} anonymized NIfTI series for {manifest['participant_id']} "
        f"(skipped {manifest['n_skipped_items']} excluded/non-image items)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
