
from __future__ import annotations

import argparse
import logging
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import SimpleITK as sitk
from radiomics import featureextractor

from .common import ensure_dir, setup_logging
from .dicom_standardized import (
    AnnotationRecord,
    CTSeriesInfo,
    build_mask_from_seg,
    extract_semantic_features_from_sr,
    extract_sr_measurements,
    index_ct_series,
    index_standardized_annotations,
    load_ct_series_image,
)
from .paper_specs import LABEL_FIELD, SEMANTIC_FIELDS

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Strict reproduction feature extraction using original CT + standardized DICOM SEG/SR annotations."
    )
    parser.add_argument("--ct_root", required=True, type=str, help="Root directory of original LIDC-IDRI CT DICOM files.")
    parser.add_argument(
        "--standardized_root",
        required=True,
        type=str,
        help="Root directory of the standardized DICOM annotation collection (SEG/SR).",
    )
    parser.add_argument("--params", default="configs/radiomics_strict.yaml", type=str)
    parser.add_argument("--output_csv", default="outputs/lidc_features_strict.csv", type=str)
    parser.add_argument("--max_records", default=0, type=int, help="Optional cap on annotation records for debugging.")
    parser.add_argument("--crop_pad", default=2, type=int)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def crop_image_and_mask(image: sitk.Image, mask_np: np.ndarray, pad: int = 2) -> Tuple[sitk.Image, sitk.Image]:
    positions = np.argwhere(mask_np > 0)
    if positions.size == 0:
        raise ValueError("Mask is empty.")
    zmin, ymin, xmin = positions.min(axis=0)
    zmax, ymax, xmax = positions.max(axis=0)
    zmin = max(0, int(zmin) - pad)
    ymin = max(0, int(ymin) - pad)
    xmin = max(0, int(xmin) - pad)
    zmax = min(mask_np.shape[0] - 1, int(zmax) + pad)
    ymax = min(mask_np.shape[1] - 1, int(ymax) + pad)
    xmax = min(mask_np.shape[2] - 1, int(xmax) + pad)

    size = [int(xmax - xmin + 1), int(ymax - ymin + 1), int(zmax - zmin + 1)]
    index = [int(xmin), int(ymin), int(zmin)]

    roi_filter = sitk.RegionOfInterestImageFilter()
    roi_filter.SetSize(size)
    roi_filter.SetIndex(index)
    cropped_image = roi_filter.Execute(image)

    cropped_mask_np = mask_np[zmin : zmax + 1, ymin : ymax + 1, xmin : xmax + 1].astype(np.uint8)
    cropped_mask = sitk.GetImageFromArray(cropped_mask_np)
    cropped_mask.CopyInformation(cropped_image)
    return cropped_image, cropped_mask


def label_from_semantics(semantic: Dict[str, Optional[float]]) -> Optional[int]:
    score = semantic.get(LABEL_FIELD)
    if score is None or (isinstance(score, float) and np.isnan(score)):
        return None
    if score < 3:
        return 0
    if score > 3:
        return 1
    return None


def row_from_record(
    record: AnnotationRecord,
    ct_info: CTSeriesInfo,
    ct_image: sitk.Image,
    extractor: featureextractor.RadiomicsFeatureExtractor,
    crop_pad: int,
) -> Dict[str, object]:
    semantic = extract_semantic_features_from_sr(record.sr_path)
    label = label_from_semantics(semantic)
    if label is None:
        raise ValueError("Ambiguous malignancy score 3 or missing malignancy score.")

    mask_np = build_mask_from_seg(record.seg_path, ct_info)
    if mask_np.sum() == 0:
        raise ValueError("Empty segmentation mask.")

    cropped_image, cropped_mask = crop_image_and_mask(ct_image, mask_np, pad=crop_pad)
    raw_features = extractor.execute(cropped_image, cropped_mask)
    measurements = extract_sr_measurements(record.sr_path)

    row: Dict[str, object] = {
        "sample_id": f"{record.patient_id}_N{int(record.nodule_id):03d}_A{int(record.annotation_id):02d}",
        "patient_id": record.patient_id,
        "study_instance_uid": record.study_instance_uid,
        "source_series_uid": record.source_series_uid,
        "seg_series_uid": record.seg_series_uid,
        "sr_series_uid": record.sr_series_uid,
        "nodule_id": int(record.nodule_id),
        "annotation_id": int(record.annotation_id),
        "group_id": record.group_id,
        "seg_path": str(record.seg_path),
        "sr_path": str(record.sr_path),
        "ct_file_count": len(ct_info.file_paths),
        "slice_thickness": ct_info.slice_thickness,
        "slice_spacing": ct_info.slice_spacing,
        "inconsistent_spacing": int(ct_info.inconsistent_spacing),
        "missing_slices": int(ct_info.missing_slices),
        LABEL_FIELD: float(semantic[LABEL_FIELD]),
        "label": label,
        "label_text": "malignant" if label == 1 else "benign",
    }

    for field in SEMANTIC_FIELDS:
        row[field] = float(semantic[field]) if semantic[field] is not None else np.nan
    row.update(measurements)

    for key, value in raw_features.items():
        if key.startswith("diagnostics_"):
            continue
        try:
            row[key] = float(value)
        except Exception:
            pass
    return row


def main() -> None:
    args = parse_args()
    setup_logging(args.verbose)

    ct_root = Path(args.ct_root)
    standardized_root = Path(args.standardized_root)
    out_path = Path(args.output_csv)
    ensure_dir(out_path.parent)

    extractor = featureextractor.RadiomicsFeatureExtractor(args.params)
    ct_series_index = index_ct_series(ct_root)
    annotation_records = index_standardized_annotations(standardized_root)

    if args.max_records > 0:
        annotation_records = annotation_records[: args.max_records]

    LOGGER.info("Indexed %d CT series and %d paired SEG/SR annotation records.", len(ct_series_index), len(annotation_records))

    rows: List[Dict[str, object]] = []
    skipped = 0
    image_cache: Dict[str, sitk.Image] = {}

    for idx, record in enumerate(annotation_records, start=1):
        ct_info = ct_series_index.get(record.source_series_uid)
        if ct_info is None:
            skipped += 1
            continue
        if ct_info.slice_thickness >= 3.0 or ct_info.inconsistent_spacing or ct_info.missing_slices:
            skipped += 1
            continue

        try:
            if record.source_series_uid not in image_cache:
                image_cache[record.source_series_uid] = load_ct_series_image(ct_info.file_paths)
            ct_image = image_cache[record.source_series_uid]
            row = row_from_record(record, ct_info, ct_image, extractor, crop_pad=args.crop_pad)
            rows.append(row)
        except Exception:
            skipped += 1
            LOGGER.warning("Failed on %s", record.seg_path)
            traceback.print_exc()

        if idx % 25 == 0:
            LOGGER.info("Processed %d/%d records | kept=%d skipped=%d", idx, len(annotation_records), len(rows), skipped)

    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    LOGGER.info("Saved %d rows to %s", len(df), out_path.resolve())
    LOGGER.info("Skipped %d records", skipped)


if __name__ == "__main__":
    main()
