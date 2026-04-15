
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.feature_selection import SelectKBest, chi2, f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import HalvingRandomSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from .common import fit_preprocessor
from .paper_specs import FEATURE_SELECTOR_ORDER, MODEL_ORDER, NON_FEATURE_COLUMNS, XGB_HYPERPARAM_SPACE

try:
    from skrebate import ReliefF
except Exception:  # pragma: no cover
    ReliefF = None

try:
    import pymrmr
except Exception:  # pragma: no cover
    pymrmr = None


@dataclass(slots=True)
class SelectionResult:
    method: str
    selected_columns: List[str]
    selected_indices: np.ndarray


MODEL_FACTORY = {
    "LG": lambda random_state=42: LogisticRegression(max_iter=2000, random_state=random_state),
    "SVM": lambda random_state=42: SVC(probability=True, kernel="rbf", random_state=random_state),
    "KNN": lambda random_state=42: KNeighborsClassifier(n_neighbors=5),
    "NB": lambda random_state=42: GaussianNB(),
    "DT": lambda random_state=42: DecisionTreeClassifier(random_state=random_state),
    "RF": lambda random_state=42: RandomForestClassifier(n_estimators=300, random_state=random_state, n_jobs=-1),
    "MLP": lambda random_state=42: MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=400, random_state=random_state),
    "XGB": lambda random_state=42: XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        n_jobs=-1,
        random_state=random_state,
    ),
}


def feature_matrix(df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
    X = df[[c for c in df.columns if c not in NON_FEATURE_COLUMNS and pd.api.types.is_numeric_dtype(df[c])]].copy()
    y = df["label"].astype(int).to_numpy()
    return X, y


def _kbest(method: str, X: pd.DataFrame, y: np.ndarray, k: int, random_state: int = 42) -> SelectionResult:
    score_func = {
        "CHSQ": chi2,
        "MUIF": mutual_info_classif,
        "ANOVA": f_classif,
    }[method]
    selector = SelectKBest(score_func=score_func, k=min(k, X.shape[1]))
    selector.fit(X, y)
    mask = selector.get_support()
    cols = X.columns[mask].tolist()
    return SelectionResult(method=method, selected_columns=cols, selected_indices=np.where(mask)[0])


def _relief(X: pd.DataFrame, y: np.ndarray, k: int) -> SelectionResult:
    if ReliefF is None:
        raise RuntimeError("scikit-rebate is required for ReliefF.")
    selector = ReliefF(n_features_to_select=min(k, X.shape[1]), n_neighbors=100)
    selector.fit(X.to_numpy(), y)
    scores = np.asarray(selector.feature_importances_)
    idx = np.argsort(scores)[::-1][: min(k, len(scores))]
    cols = X.columns[idx].tolist()
    return SelectionResult(method="RELF", selected_columns=cols, selected_indices=idx)


def _mrmr(X: pd.DataFrame, y: np.ndarray, k: int) -> SelectionResult:
    if pymrmr is None:
        raise RuntimeError("pymrmr is required for MRMR.")
    work = X.copy().astype(float).round().astype(int)
    work.insert(0, "label", y.astype(int))
    cols = pymrmr.mRMR(work, "MIQ", min(k, X.shape[1]))
    idx = np.array([X.columns.get_loc(c) for c in cols], dtype=int)
    return SelectionResult(method="MRMR", selected_columns=list(cols), selected_indices=idx)


def select_features(method: str, X: pd.DataFrame, y: np.ndarray, k: int, random_state: int = 42) -> SelectionResult:
    if method in {"CHSQ", "MUIF", "ANOVA"}:
        return _kbest(method, X, y, k=k, random_state=random_state)
    if method == "RELF":
        return _relief(X, y, k=k)
    if method == "MRMR":
        return _mrmr(X, y, k=k)
    raise ValueError(f"Unknown selection method: {method}")


def fit_model(model_name: str, X_train: pd.DataFrame, y_train: np.ndarray, random_state: int = 42):
    model = MODEL_FACTORY[model_name](random_state=random_state)
    model.fit(X_train, y_train)
    return model


def predict_proba_binary(model, X: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        if proba.ndim == 2:
            return proba[:, 1]
        return proba
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
        return scores
    preds = model.predict(X)
    return np.asarray(preds, dtype=float)


def tune_xgb_with_halving(
    X: pd.DataFrame,
    y: np.ndarray,
    random_state: int = 42,
    cv_splits: int = 10,
    factor: int = 3,
    n_candidates: int = 40,
):
    estimator = MODEL_FACTORY["XGB"](random_state=random_state)
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    search = HalvingRandomSearchCV(
        estimator=estimator,
        param_distributions=XGB_HYPERPARAM_SPACE,
        factor=factor,
        random_state=random_state,
        scoring="roc_auc",
        cv=cv,
        resource="n_samples",
        max_resources="auto",
        min_resources="smallest",
        n_candidates=n_candidates,
        refit=True,
        n_jobs=1,
        verbose=0,
    )
    search.fit(X, y)
    return search
