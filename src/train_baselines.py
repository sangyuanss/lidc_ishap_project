
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .common import compute_metrics, ensure_dir, fit_preprocessor, setup_logging, summarize_metrics
from .modeling import feature_matrix, fit_model, predict_proba_binary, select_features
from .paper_specs import FEATURE_SELECTOR_ORDER, MODEL_ORDER


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the 5 x 8 baseline comparison from the paper.")
    parser.add_argument("--train_csv", required=True, type=str)
    parser.add_argument("--output_csv", default="outputs/baseline_results.csv", type=str)
    parser.add_argument("--top_k", default=500, type=int)
    parser.add_argument("--random_state", default=42, type=int)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(args.verbose)

    df = pd.read_csv(args.train_csv)
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=args.random_state)

    rows: List[Dict[str, float]] = []
    for selector_name in FEATURE_SELECTOR_ORDER:
        for model_name in MODEL_ORDER:
            metric_rows = []
            for fold_idx, (train_idx, val_idx) in enumerate(skf.split(df, df["label"].astype(int)), start=1):
                fold_train = df.iloc[train_idx].reset_index(drop=True)
                fold_val = df.iloc[val_idx].reset_index(drop=True)
                fold_train_prep, fold_val_prep, _ = fit_preprocessor(fold_train, fold_val)
                X_train, y_train = feature_matrix(fold_train_prep)
                X_val, y_val = feature_matrix(fold_val_prep)
                selection = select_features(selector_name, X_train, y_train, k=args.top_k, random_state=args.random_state + fold_idx)
                X_train_sel = X_train[selection.selected_columns]
                X_val_sel = X_val[selection.selected_columns]
                model = fit_model(model_name, X_train_sel, y_train, random_state=args.random_state + fold_idx)
                y_prob = predict_proba_binary(model, X_val_sel)
                metric_rows.append(compute_metrics(y_val, y_prob))
            summary = summarize_metrics(metric_rows)
            summary.update({"feature_selector": selector_name, "model": model_name})
            rows.append(summary)
            print(f"done {selector_name}_{model_name}")

    out = pd.DataFrame(rows)
    ensure_dir(Path(args.output_csv).parent)
    out.to_csv(args.output_csv, index=False)
    print(out.sort_values("mean_AUC", ascending=False).head(10).to_string(index=False))


if __name__ == "__main__":
    main()
