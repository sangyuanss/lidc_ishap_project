
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import shap

from .common import compute_metrics, ensure_dir, feature_columns, fit_preprocessor, save_json, setup_logging
from .modeling import feature_matrix, predict_proba_binary, select_features, tune_xgb_with_halving


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the paper's MRMR + XGBoost path and export SHAP plots.")
    parser.add_argument("--train_csv", required=True, type=str)
    parser.add_argument("--test_csv", required=True, type=str)
    parser.add_argument("--output_dir", default="outputs/xgb_shap", type=str)
    parser.add_argument("--top_k", default=500, type=int)
    parser.add_argument("--random_state", default=42, type=int)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(args.verbose)
    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)

    train_df = pd.read_csv(args.train_csv)
    test_df = pd.read_csv(args.test_csv)
    train_prep, test_prep, _ = fit_preprocessor(train_df, test_df)
    X_train, y_train = feature_matrix(train_prep)
    X_test, y_test = feature_matrix(test_prep)

    selection = select_features("MRMR", X_train, y_train, k=args.top_k, random_state=args.random_state)
    X_train_sel = X_train[selection.selected_columns]
    X_test_sel = X_test[selection.selected_columns]

    search = tune_xgb_with_halving(X_train_sel, y_train, random_state=args.random_state)
    model = search.best_estimator_
    y_prob = predict_proba_binary(model, X_test_sel)
    metrics = compute_metrics(y_test, y_prob)
    metrics["best_params"] = search.best_params_
    save_json(metrics, output_dir / "metrics.json")

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test_sel)

    plt.figure()
    shap.summary_plot(shap_values, X_test_sel, show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(output_dir / "shap_summary_top20.png", dpi=200, bbox_inches="tight")
    plt.close()

    if X_test_sel.shape[0] > 0:
        plt.figure()
        shap.plots.waterfall(shap.Explanation(values=shap_values[0], base_values=explainer.expected_value, data=X_test_sel.iloc[0].values, feature_names=X_test_sel.columns.tolist()), show=False)
        plt.tight_layout()
        plt.savefig(output_dir / "shap_waterfall_sample0.png", dpi=200, bbox_inches="tight")
        plt.close()

    pd.DataFrame({"feature": X_train_sel.columns}).to_csv(output_dir / "selected_features.csv", index=False)
    print(metrics)


if __name__ == "__main__":
    main()
