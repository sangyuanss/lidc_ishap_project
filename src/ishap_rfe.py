
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import StratifiedKFold

from .common import compute_metrics, ensure_dir, fit_preprocessor, save_json, setup_logging
from .modeling import feature_matrix, predict_proba_binary, select_features, tune_xgb_with_halving


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Approximate the paper's ISHAP loop with adaptive RFE + halving random search.")
    parser.add_argument("--train_csv", required=True, type=str)
    parser.add_argument("--test_csv", required=True, type=str)
    parser.add_argument("--output_dir", default="outputs/ishap", type=str)
    parser.add_argument("--initial_k", default=500, type=int)
    parser.add_argument("--alpha", default=0.1, type=float)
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

    initial = select_features("MRMR", X_train, y_train, k=args.initial_k, random_state=args.random_state)
    current_features = initial.selected_columns.copy()

    history: List[Dict[str, object]] = []
    best_state: Dict[str, object] | None = None

    while len(current_features) >= 20:
        X_curr = X_train[current_features]
        search = tune_xgb_with_halving(X_curr, y_train, random_state=args.random_state + len(current_features))
        best_model = search.best_estimator_
        best_auc = float(search.best_score_)

        cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=args.random_state)
        shap_accumulator = np.zeros(len(current_features), dtype=float)
        fold_count = 0
        for train_idx, val_idx in cv.split(X_curr, y_train):
            X_tr = X_curr.iloc[train_idx]
            X_va = X_curr.iloc[val_idx]
            y_tr = y_train[train_idx]
            fold_model = type(best_model)(**best_model.get_params())
            fold_model.fit(X_tr, y_tr)
            explainer = shap.TreeExplainer(fold_model)
            sv = explainer.shap_values(X_va)
            shap_accumulator += np.abs(np.asarray(sv)).mean(axis=0)
            fold_count += 1
        shap_mean = shap_accumulator / max(fold_count, 1)
        order = np.argsort(shap_mean)[::-1]
        ranked_features = [current_features[i] for i in order]

        state = {
            "n_features": len(current_features),
            "cv_auc": best_auc,
            "best_params": search.best_params_,
            "features": current_features.copy(),
            "ranked_features": ranked_features,
            "shap_mean": shap_mean[order].tolist(),
        }
        history.append(state)
        if best_state is None or best_auc > best_state["cv_auc"]:
            best_state = state

        remove_count = max(1, int(round(args.alpha * len(current_features))))
        if len(current_features) - remove_count < 1:
            break
        current_features = ranked_features[:-remove_count]

    if best_state is None:
        raise RuntimeError("ISHAP loop did not produce any state.")

    best_features = best_state["features"]
    final_search = tune_xgb_with_halving(X_train[best_features], y_train, random_state=args.random_state)
    final_model = final_search.best_estimator_
    y_prob = predict_proba_binary(final_model, X_test[best_features])
    metrics = compute_metrics(y_test, y_prob)
    metrics["selected_feature_count"] = len(best_features)
    metrics["best_params"] = final_search.best_params_

    save_json(metrics, output_dir / "metrics.json")
    save_json({"history": history, "best_state": best_state}, output_dir / "history.json")
    pd.DataFrame({"feature": best_features}).to_csv(output_dir / "best_features.csv", index=False)

    hist_df = pd.DataFrame({"n_features": [h["n_features"] for h in history], "cv_auc": [h["cv_auc"] for h in history]})
    hist_df.to_csv(output_dir / "cv_history.csv", index=False)
    plt.figure()
    plt.plot(hist_df["n_features"], hist_df["cv_auc"], marker="o")
    plt.gca().invert_xaxis()
    plt.xlabel("Number of features")
    plt.ylabel("CV AUC")
    plt.tight_layout()
    plt.savefig(output_dir / "cv_auc_vs_feature_count.png", dpi=200, bbox_inches="tight")
    plt.close()

    explainer = shap.TreeExplainer(final_model)
    sv = explainer.shap_values(X_test[best_features])
    plt.figure()
    shap.summary_plot(sv, X_test[best_features], show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(output_dir / "shap_summary_best.png", dpi=200, bbox_inches="tight")
    plt.close()

    print(metrics)


if __name__ == "__main__":
    main()
