"""TDD unit tests for SFU REB PHI stripping & de-identification (`src/deidentify.py`)."""

from __future__ import annotations

from types import SimpleNamespace

from src.deidentify import (
    extract_technical_dicom_metadata,
    find_phi_keys_in_object,
    sanitize_slug,
    strip_phi_dict,
)


def test_extract_technical_metadata_drops_all_phi_fields() -> None:
    fake_dcm = SimpleNamespace(
        PatientName="Jane^Doe",
        PatientID="123456789",
        PatientBirthDate="19900101",
        InstitutionName="General Hospital",
        StudyDate="20250101",
        Modality="MR",
        SeriesNumber=301,
        SeriesDescription="3D AX MPRAGE T1",
        MagneticFieldStrength=3.0,
        SliceThickness=1.0,
    )
    tech = extract_technical_dicom_metadata(fake_dcm)
    assert tech["Modality"] == "MR"
    assert tech["SeriesNumber"] == 301
    assert tech["SeriesDescription"] == "3D AX MPRAGE T1"
    assert find_phi_keys_in_object(tech) == []
    for forbidden in ("PatientName", "PatientID", "PatientBirthDate", "InstitutionName", "StudyDate"):
        assert forbidden not in tech


def test_strip_phi_dict_and_recursive_detector() -> None:
    dirty = {
        "participant_id": "SUB-001",
        "PatientName": "SECRET",
        "nested": {"ReferringPhysicianName": "Dr. X", "SliceThickness": 3.0},
    }
    hits = find_phi_keys_in_object(dirty)
    assert "PatientName" in hits
    assert "nested.ReferringPhysicianName" in hits

    cleaned = strip_phi_dict({"PatientID": "999", "SeriesDescription": "eAX T2W"})
    assert cleaned == {"SeriesDescription": "eAX T2W"}


def test_sanitize_slug() -> None:
    assert sanitize_slug("3D AX MPRAGE T1") == "3d_ax_mprage_t1"
    assert sanitize_slug("eSAG T2 S/I") == "esag_t2_s_i"


def test_exported_sub001_nifti_headers_have_zero_phi() -> None:
    import json
    from pathlib import Path

    import nibabel as nib

    root = Path(__file__).resolve().parents[1]
    inv_path = root / "data" / "mri_local" / "SUB-001" / "SUB-001_mri_inventory.json"
    if not inv_path.is_file():
        return
    inv = json.loads(inv_path.read_text(encoding="utf-8"))
    assert inv["participant_id"] == "SUB-001"
    assert inv["n_exported_series"] >= 12
    assert find_phi_keys_in_object(inv) == []
    for excluded in ("SDY00000", "SDY00001", "SDY00002"):
        assert excluded in inv["excluded_studies"]
        assert all(s["study_folder"] != excluded for s in inv["series"])

    # Spot-check real exported NIfTI header tags
    first = inv["series"][0]
    nii = nib.load(str(inv_path.parent / first["nifti_file"]))
    assert isinstance(nii, nib.Nifti1Image)
    descrip = bytes(nii.header["descrip"]).decode("ascii", errors="ignore").strip("\x00 ")
    assert descrip == "SFU_REB_ANONYMIZED:SUB-001"

