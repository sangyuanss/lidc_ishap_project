
from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pydicom
from pydicom.dataset import Dataset

from .paper_specs import LABEL_FIELD, SEMANTIC_CONCEPT_MEANINGS

LOGGER = logging.getLogger(__name__)

SEG_SOP_CLASS_UID = "1.2.840.10008.5.1.4.1.1.66.4"
COMPREHENSIVE_3D_SR_UID = "1.2.840.10008.5.1.4.1.1.88.34"
COMPREHENSIVE_SR_UID = "1.2.840.10008.5.1.4.1.1.88.33"
ENHANCED_SR_UID = "1.2.840.10008.5.1.4.1.1.88.22"
BASIC_TEXT_SR_UID = "1.2.840.10008.5.1.4.1.1.88.11"

SEG_RE = re.compile(r"Nodule\s+(?P<nodule>\d+)\s*-\s*Annotation\s+(?P<annotation>\d+)", re.I)
SR_RE = re.compile(r"Nodule\s+(?P<nodule>\d+)\s*-\s*Annotation\s+(?P<annotation>\d+)\s*measurements", re.I)


@dataclass(slots=True)
class CTSeriesInfo:
    patient_id: str
    study_instance_uid: str
    series_instance_uid: str
    file_paths: List[Path]
    sop_instance_uids: List[str]
    z_positions: List[float]
    slice_thickness: float
    slice_spacing: float
    inconsistent_spacing: bool
    missing_slices: bool


@dataclass(slots=True)
class AnnotationRecord:
    patient_id: str
    study_instance_uid: str
    source_series_uid: str
    seg_series_uid: str
    sr_series_uid: str
    nodule_id: str
    annotation_id: str
    group_id: str
    seg_path: Path
    sr_path: Path
    seg_sop_instance_uid: str
    sr_sop_instance_uid: str


def read_dicom_header(path: Path) -> Optional[Dataset]:
    try:
        return pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
    except Exception:
        return None


def iter_dicom_files(root: Path) -> Iterator[Path]:
    for path in root.rglob("*"):
        if path.is_file():
            yield path


def parse_annotation_identity(ds: Dataset) -> Tuple[Optional[str], Optional[str]]:
    candidates: List[str] = []
    for attr in ["SeriesDescription", "ContentDescription", "SegmentDescription"]:
        value = getattr(ds, attr, None)
        if value:
            candidates.append(str(value))

    if getattr(ds, "Modality", "") == "SEG":
        for seg_item in getattr(ds, "SegmentSequence", []):
            for attr in ["SegmentLabel", "SegmentDescription", "TrackingID"]:
                value = getattr(seg_item, attr, None)
                if value:
                    candidates.append(str(value))

    pattern = SEG_RE if getattr(ds, "Modality", "") == "SEG" else SR_RE
    for text in candidates:
        match = pattern.search(text)
        if match:
            return match.group("nodule"), match.group("annotation")

    return None, None


def _series_uid_from_references(ds: Dataset) -> Optional[str]:
    if hasattr(ds, "ReferencedSeriesSequence") and ds.ReferencedSeriesSequence:
        return str(ds.ReferencedSeriesSequence[0].SeriesInstanceUID)

    for evidence_attr in ["CurrentRequestedProcedureEvidenceSequence", "PertinentOtherEvidenceSequence"]:
        seq = getattr(ds, evidence_attr, None)
        if not seq:
            continue
        for study_item in seq:
            for series_item in getattr(study_item, "ReferencedSeriesSequence", []):
                if hasattr(series_item, "SeriesInstanceUID"):
                    return str(series_item.SeriesInstanceUID)
    return None


def index_ct_series(ct_root: Path, min_slice_count: int = 2, tol: float = 1e-3) -> Dict[str, CTSeriesInfo]:
    by_series: Dict[str, List[Tuple[Path, Dataset]]] = {}
    for path in iter_dicom_files(ct_root):
        ds = read_dicom_header(path)
        if ds is None:
            continue
        modality = str(getattr(ds, "Modality", ""))
        if modality != "CT":
            continue
        series_uid = str(getattr(ds, "SeriesInstanceUID", ""))
        if not series_uid:
            continue
        by_series.setdefault(series_uid, []).append((path, ds))

    results: Dict[str, CTSeriesInfo] = {}
    for series_uid, items in by_series.items():
        if len(items) < min_slice_count:
            continue
        sortable = []
        for path, ds in items:
            ipp = getattr(ds, "ImagePositionPatient", None)
            z = float(ipp[2]) if ipp and len(ipp) >= 3 else float(getattr(ds, "SliceLocation", len(sortable)))
            sortable.append((z, path, ds))
        sortable.sort(key=lambda x: x[0])

        z_positions = [z for z, _, _ in sortable]
        diffs = np.diff(z_positions)
        non_zero_diffs = np.array([abs(d) for d in diffs if abs(d) > tol], dtype=float)
        if len(non_zero_diffs) == 0:
            slice_spacing = float(getattr(sortable[0][2], "SpacingBetweenSlices", getattr(sortable[0][2], "SliceThickness", 0.0)))
            inconsistent = False
            missing = False
        else:
            slice_spacing = float(np.median(non_zero_diffs))
            inconsistent = bool(np.max(np.abs(non_zero_diffs - slice_spacing)) > tol)
            missing = bool(np.any(non_zero_diffs > slice_spacing + tol))

        first_ds = sortable[0][2]
        info = CTSeriesInfo(
            patient_id=str(getattr(first_ds, "PatientID", "")),
            study_instance_uid=str(getattr(first_ds, "StudyInstanceUID", "")),
            series_instance_uid=series_uid,
            file_paths=[path for _, path, _ in sortable],
            sop_instance_uids=[str(getattr(ds, "SOPInstanceUID", "")) for _, _, ds in sortable],
            z_positions=z_positions,
            slice_thickness=float(getattr(first_ds, "SliceThickness", 0.0)),
            slice_spacing=float(slice_spacing),
            inconsistent_spacing=inconsistent,
            missing_slices=missing,
        )
        results[series_uid] = info
    return results


def _extract_series_uid_for_seg(ds: Dataset) -> Optional[str]:
    uid = _series_uid_from_references(ds)
    if uid:
        return uid
    pf = getattr(ds, "PerFrameFunctionalGroupsSequence", None)
    if pf:
        for item in pf:
            deriv = getattr(item, "DerivationImageSequence", None)
            if deriv:
                for d_item in deriv:
                    src_seq = getattr(d_item, "SourceImageSequence", None)
                    if src_seq:
                        ref = src_seq[0]
                        return str(getattr(ref, "ReferencedSeriesInstanceUID", "")) or None
    return None


def _extract_series_uid_for_sr(ds: Dataset) -> Optional[str]:
    uid = _series_uid_from_references(ds)
    if uid:
        return uid
    return None


def index_standardized_annotations(standardized_root: Path) -> List[AnnotationRecord]:
    seg_map: Dict[Tuple[str, str, str, str], Dict[str, object]] = {}
    sr_map: Dict[Tuple[str, str, str, str], Dict[str, object]] = {}

    for path in iter_dicom_files(standardized_root):
        ds = read_dicom_header(path)
        if ds is None:
            continue
        modality = str(getattr(ds, "Modality", ""))
        if modality not in {"SEG", "SR"}:
            continue

        if modality == "SEG" or getattr(ds, "SOPClassUID", "") == SEG_SOP_CLASS_UID:
            nodule_id, annotation_id = parse_annotation_identity(ds)
            source_series_uid = _extract_series_uid_for_seg(ds)
            patient_id = str(getattr(ds, "PatientID", ""))
            study_uid = str(getattr(ds, "StudyInstanceUID", ""))
            if not (nodule_id and annotation_id and source_series_uid):
                LOGGER.debug("Skipping SEG without enough identifiers: %s", path)
                continue
            key = (patient_id, source_series_uid, nodule_id, annotation_id)
            seg_map[key] = {
                "path": path,
                "series_uid": str(getattr(ds, "SeriesInstanceUID", "")),
                "sop_uid": str(getattr(ds, "SOPInstanceUID", "")),
                "study_uid": study_uid,
            }
        elif modality == "SR" or getattr(ds, "SOPClassUID", "") in {
            COMPREHENSIVE_3D_SR_UID,
            COMPREHENSIVE_SR_UID,
            ENHANCED_SR_UID,
            BASIC_TEXT_SR_UID,
        }:
            nodule_id, annotation_id = parse_annotation_identity(ds)
            source_series_uid = _extract_series_uid_for_sr(ds)
            patient_id = str(getattr(ds, "PatientID", ""))
            study_uid = str(getattr(ds, "StudyInstanceUID", ""))
            if not (nodule_id and annotation_id and source_series_uid):
                LOGGER.debug("Skipping SR without enough identifiers: %s", path)
                continue
            key = (patient_id, source_series_uid, nodule_id, annotation_id)
            sr_map[key] = {
                "path": path,
                "series_uid": str(getattr(ds, "SeriesInstanceUID", "")),
                "sop_uid": str(getattr(ds, "SOPInstanceUID", "")),
                "study_uid": study_uid,
            }

    records: List[AnnotationRecord] = []
    for key in sorted(set(seg_map).intersection(sr_map)):
        patient_id, source_series_uid, nodule_id, annotation_id = key
        seg_item = seg_map[key]
        sr_item = sr_map[key]
        group_id = f"{patient_id}|{source_series_uid}|N{int(nodule_id):03d}"
        records.append(
            AnnotationRecord(
                patient_id=patient_id,
                study_instance_uid=str(seg_item["study_uid"]),
                source_series_uid=source_series_uid,
                seg_series_uid=str(seg_item["series_uid"]),
                sr_series_uid=str(sr_item["series_uid"]),
                nodule_id=str(nodule_id),
                annotation_id=str(annotation_id),
                group_id=group_id,
                seg_path=Path(seg_item["path"]),
                sr_path=Path(sr_item["path"]),
                seg_sop_instance_uid=str(seg_item["sop_uid"]),
                sr_sop_instance_uid=str(sr_item["sop_uid"]),
            )
        )
    return records


def flatten_sr_content(items: Sequence[Dataset]) -> Iterator[Dataset]:
    for item in items:
        yield item
        if hasattr(item, "ContentSequence") and item.ContentSequence:
            yield from flatten_sr_content(item.ContentSequence)


def _extract_code_meaning(item: Dataset, attr: str) -> Optional[str]:
    seq = getattr(item, attr, None)
    if seq and len(seq) > 0 and hasattr(seq[0], "CodeMeaning"):
        return str(seq[0].CodeMeaning)
    return None


def _extract_numeric_prefix(text: str) -> Optional[int]:
    match = re.search(r"(^|)(\d+)\s*out\s*of\s*5", text, flags=re.I)
    if match:
        return int(match.group(2))
    match = re.search(r"(^|)(\d+)(?!\d)", text)
    if match:
        return int(match.group(2) if match.lastindex and match.lastindex >= 2 else match.group(1))
    return None


def extract_semantic_features_from_sr(sr_path: Path) -> Dict[str, Optional[float]]:
    ds = pydicom.dcmread(str(sr_path), force=True)
    result: Dict[str, Optional[float]] = {field: None for field in list(SEMANTIC_CONCEPT_MEANINGS.keys())}

    content = getattr(ds, "ContentSequence", None)
    if not content:
        return result

    for item in flatten_sr_content(content):
        concept_name = _extract_code_meaning(item, "ConceptNameCodeSequence")
        if not concept_name:
            continue
        for field, meanings in SEMANTIC_CONCEPT_MEANINGS.items():
            if concept_name not in meanings:
                continue
            value = None
            value_type = str(getattr(item, "ValueType", ""))
            if value_type == "CODE":
                meaning = _extract_code_meaning(item, "ConceptCodeSequence") or ""
                value = _extract_numeric_prefix(meaning)
            elif value_type in {"NUM", "NUMERIC"} and hasattr(item, "MeasuredValueSequence"):
                try:
                    value = float(item.MeasuredValueSequence[0].NumericValue)
                except Exception:
                    value = None
            elif value_type in {"TEXT", "UIDREF", "PNAME"}:
                text_value = str(getattr(item, "TextValue", ""))
                value = _extract_numeric_prefix(text_value)
            if value is not None:
                result[field] = float(value)
            break
    return result


def extract_sr_measurements(sr_path: Path) -> Dict[str, Optional[float]]:
    ds = pydicom.dcmread(str(sr_path), force=True)
    mapping = {
        "Volume": "sr_volume_mm3",
        "Diameter": "sr_diameter_mm",
        "Surface area of mesh": "sr_surface_area_mm2",
    }
    result: Dict[str, Optional[float]] = {v: None for v in mapping.values()}
    content = getattr(ds, "ContentSequence", None)
    if not content:
        return result
    for item in flatten_sr_content(content):
        concept_name = _extract_code_meaning(item, "ConceptNameCodeSequence")
        if concept_name not in mapping:
            continue
        if hasattr(item, "MeasuredValueSequence") and item.MeasuredValueSequence:
            try:
                result[mapping[concept_name]] = float(item.MeasuredValueSequence[0].NumericValue)
            except Exception:
                pass
    return result


def load_ct_series_image(file_paths: Sequence[Path]):
    import SimpleITK as sitk

    reader = sitk.ImageSeriesReader()
    reader.SetFileNames([str(p) for p in file_paths])
    image = reader.Execute()
    return image


def build_mask_from_seg(seg_path: Path, ct_series: CTSeriesInfo) -> np.ndarray:
    ds = pydicom.dcmread(str(seg_path), force=True)
    seg_arr = ds.pixel_array
    if seg_arr.ndim == 2:
        seg_arr = seg_arr[np.newaxis, :, :]
    if seg_arr.ndim == 4:
        seg_arr = seg_arr[..., 0]

    uid_to_index = {uid: idx for idx, uid in enumerate(ct_series.sop_instance_uids)}
    mask = np.zeros((len(ct_series.file_paths), int(ds.Rows), int(ds.Columns)), dtype=np.uint8)

    per_frames = getattr(ds, "PerFrameFunctionalGroupsSequence", None)
    if per_frames is None:
        raise RuntimeError(f"SEG without PerFrameFunctionalGroupsSequence: {seg_path}")

    for frame_idx, frame in enumerate(per_frames):
        referenced_uid = None
        deriv = getattr(frame, "DerivationImageSequence", None)
        if deriv:
            for deriv_item in deriv:
                src_seq = getattr(deriv_item, "SourceImageSequence", None)
                if src_seq:
                    referenced_uid = str(getattr(src_seq[0], "ReferencedSOPInstanceUID", ""))
                    if referenced_uid:
                        break
        if referenced_uid is None:
            plane = getattr(frame, "PlanePositionSequence", None)
            if plane:
                z = float(plane[0].ImagePositionPatient[2])
                diffs = np.abs(np.array(ct_series.z_positions, dtype=float) - z)
                slice_idx = int(np.argmin(diffs))
            else:
                continue
        else:
            if referenced_uid not in uid_to_index:
                continue
            slice_idx = uid_to_index[referenced_uid]

        mask[slice_idx] = np.maximum(mask[slice_idx], (seg_arr[frame_idx] > 0).astype(np.uint8))

    return mask
