
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedKFold
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler

from .paper_specs import NON_FEATURE_COLUMNS, SEMANTIC_FIELDS

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class PreprocessArtifacts:
    semantic_columns: List[str]
    radiomics_columns: List[str]
    scaler: StandardScaler
    imputer: SimpleImputer
    discretizer: KBinsDiscretizer


def setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="[%(levelname)s] %(message)s",
    )


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def feature_columns(df: pd.DataFrame) -> List[str]:
    cols = []
    for col in df.columns:
        if col in NON_FEATURE_COLUMNS:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            cols.append(col)
    return cols


def split_feature_sets(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    all_features = feature_columns(df)
    semantic = [c for c in SEMANTIC_FIELDS if c in all_features]
    radiomics = [c for c in all_features if c not in semantic]
    return semantic, radiomics


def fit_preprocessor(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, PreprocessArtifacts]:
    semantic_cols, radiomics_cols = split_feature_sets(train_df)

    train_out = train_df.copy()
    test_out = test_df.copy()

    if radiomics_cols:
        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        disc = KBinsDiscretizer(n_bins=5, encode="ordinal", strategy="quantile")

        X_train_rad = imputer.fit_transform(train_df[radiomics_cols])
        X_test_rad = imputer.transform(test_df[radiomics_cols])
        X_train_rad = scaler.fit_transform(X_train_rad)
        X_test_rad = scaler.transform(X_test_rad)
        X_train_rad = disc.fit_transform(X_train_rad) + 1.0
        X_test_rad = disc.transform(X_test_rad) + 1.0

        train_out.loc[:, radiomics_cols] = X_train_rad
        test_out.loc[:, radiomics_cols] = X_test_rad
    else:
        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        disc = KBinsDiscretizer(n_bins=5, encode="ordinal", strategy="quantile")

    return train_out, test_out, PreprocessArtifacts(
        semantic_columns=semantic_cols,
        radiomics_columns=radiomics_cols,
        scaler=scaler,
        imputer=imputer,
        discretizer=disc,
    )


def compute_metrics(y_true: Sequence[int], y_prob: Sequence[float], threshold: float = 0.5) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sen = tp / (tp + fn) if (tp + fn) else 0.0
    spe = tn / (tn + fp) if (tn + fp) else 0.0
    acc = accuracy_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else np.nan
    return {"SEN": sen, "SPE": spe, "ACC": acc, "AUC": auc}


def rsd(values: Sequence[float]) -> float:
    arr = np.asarray(values, dtype=float)
    mean = np.nanmean(arr)
    std = np.nanstd(arr, ddof=1) if arr.size > 1 else 0.0
    if np.isclose(mean, 0.0):
        return np.nan
    return float(std / mean * 100.0)


def summarize_metrics(metric_rows: List[Dict[str, float]]) -> Dict[str, float]:
    summary: Dict[str, float] = {}
    for metric in ["SEN", "SPE", "ACC", "AUC"]:
        vals = [row[metric] for row in metric_rows]
        summary[f"mean_{metric}"] = float(np.nanmean(vals))
        summary[f"RSD_{metric}"] = rsd(vals)
    return summary


def build_balanced_paper_split(
    df: pd.DataFrame,
    random_state: int = 42,
    train_nodules_per_class: int = 750,
    test_nodules_per_class: int = 150,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    required_cols = {"group_id", "patient_id", "label"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for paper split: {sorted(missing)}")

    nodules = (
        df.groupby("group_id")
        .agg(patient_id=("patient_id", "first"), nodule_label=("label", "mean"))
        .reset_index()
    )
    nodules["nodule_label"] = (nodules["nodule_label"] >= 0.5).astype(int)

    train_groups: List[str] = []
    test_groups: List[str] = []

    rng = np.random.default_rng(random_state)

    for label in [0, 1]:
        class_nodules = nodules[nodules["nodule_label"] == label].copy()
        class_nodules = class_nodules.sample(frac=1.0, random_state=random_state + label).reset_index(drop=True)

        chosen_test = []
        used_patients = set()
        for _, row in class_nodules.iterrows():
            if row["patient_id"] in used_patients:
                continue
            chosen_test.append(row["group_id"])
            used_patients.add(row["patient_id"])
            if len(chosen_test) >= test_nodules_per_class:
                break

        remaining = class_nodules[~class_nodules["group_id"].isin(chosen_test)].copy()
        chosen_train = []
        used_train_patients = set(remaining[remaining["group_id"].isin(chosen_train)]["patient_id"].tolist())
        for _, row in remaining.iterrows():
            if row["patient_id"] in used_patients:
                continue
            chosen_train.append(row["group_id"])
            used_train_patients.add(row["patient_id"])
            if len(chosen_train) >= train_nodules_per_class:
                break

        if len(chosen_test) < test_nodules_per_class or len(chosen_train) < train_nodules_per_class:
            raise RuntimeError(
                f"Not enough nodules to create requested split for class {label}: "
                f"test={len(chosen_test)}, train={len(chosen_train)}"
            )

        test_groups.extend(chosen_test)
        train_groups.extend(chosen_train)

    train_df = df[df["group_id"].isin(train_groups)].copy().reset_index(drop=True)
    test_df = df[df["group_id"].isin(test_groups)].copy().reset_index(drop=True)

    split_manifest = pd.DataFrame(
        {
            "group_id": train_groups + test_groups,
            "split": ["train"] * len(train_groups) + ["test"] * len(test_groups),
        }
    )
    return train_df, test_df, split_manifest


def save_json(obj: Dict, path: Path) -> None:
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
