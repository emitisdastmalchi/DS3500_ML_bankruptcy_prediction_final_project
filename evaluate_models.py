"""Feature 3 (Risha): compare the logistic regression with a random forest and two baselines.

Run from the project root:  python evaluate_models.py
Creates models/rf_model.joblib and models/metrics.json (the API reads metrics.json).
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from prepare_data import ratio_cols
from train_model import clean_path, model_path, split_by_company, target, test_path

rf_path = "models/rf_model.joblib"
metrics_path = "models/metrics.json"
threshold = 0.5       # same cutoff train_model.py uses for the logistic regression
altman_cutoff = 1.81  # Altman's "distress zone" is a Z-score below 1.81


def altman_z(df):
    """Altman Z-score built from the 5 ratios already in the data (lower = more distress)"""
    return (
        1.2 * df["working_capital_to_assets"]
        + 1.4 * df["retained_earnings_to_assets"]
        + 3.3 * df["ebit_to_assets"]
        + 0.6 * df["market_value_to_liabilities"]
        + 1.0 * df["sales_to_assets"]
    )


def build_random_forest():
    """depth is limited so the saved file stays small and the trees don't memorize the data"""
    return RandomForestClassifier(
        n_estimators=100,
        max_depth=8,
        min_samples_leaf=20,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42,
    )


def score_model(y_true, scores, preds):
    """metrics for one model. scores rank risk (higher = riskier), preds are 0/1 calls"""
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def evaluate_all(test, lr_model, rf_model):
    """score the two baselines and the two trained models on the same test rows"""
    y = test[target].to_numpy()
    x = test[ratio_cols]
    zeros = np.zeros(len(y), dtype=int)
    z = altman_z(test)
    lr_probs = lr_model.predict_proba(x)[:, 1]
    rf_probs = rf_model.predict_proba(x)[:, 1]
    return {
        "never_bankrupt": score_model(y, zeros, zeros),
        "altman_z": score_model(y, -z, (z < altman_cutoff).astype(int)),
        "logistic_regression": score_model(y, lr_probs, (lr_probs >= threshold).astype(int)),
        "random_forest": score_model(y, rf_probs, (rf_probs >= threshold).astype(int)),
    }


def explain_models(test, lr_model, rf_model):
    """which ratios matter: permutation importance for both models, plus the LR coefficients"""
    importance = {}
    for name, model in [("logistic_regression", lr_model), ("random_forest", rf_model)]:
        result = permutation_importance(
            model, test[ratio_cols], test[target],
            scoring="average_precision", n_repeats=5, random_state=42, n_jobs=-1,
        )
        rows = [
            {"feature": f, "importance": float(m)}
            for f, m in zip(ratio_cols, result.importances_mean)
        ]
        importance[name] = sorted(rows, key=lambda r: -r["importance"])

    # the pipeline standardizes inputs, so coefficients are comparable across ratios
    coefs = lr_model[-1].coef_[0]
    coefficients = [
        {
            "feature": f,
            "coefficient": float(c),
            "effect": "raises risk" if c > 0 else "lowers risk",
        }
        for f, c in zip(ratio_cols, coefs)
    ]
    coefficients.sort(key=lambda r: -abs(r["coefficient"]))
    return importance, coefficients


def build_report(train, test, lr_model, rf_model):
    importance, coefficients = explain_models(test, lr_model, rf_model)
    return {
        "test_set": {
            "rows": int(len(test)),
            "companies": int(test["company_name"].nunique()),
            "bankrupt": int(test[target].sum()),
            "base_rate": float(test[target].mean()),
            "train_rows": int(len(train)),
            "threshold": threshold,
            "altman_cutoff": altman_cutoff,
        },
        "models": evaluate_all(test, lr_model, rf_model),
        "importance": importance,
        "coefficients": coefficients,
    }


if __name__ == "__main__":
    df = pd.read_csv(clean_path)
    train, split_test = split_by_company(df)
    test = pd.read_csv(test_path)

    # make sure we are scoring on companies the models never trained on
    if set(split_test["company_name"]) != set(test["company_name"]):
        raise SystemExit("data/test_set.csv does not match the company split, re-run train_model.py")

    lr_model = joblib.load(model_path)
    rf_model = build_random_forest()
    rf_model.fit(train[ratio_cols], train[target])
    joblib.dump(rf_model, rf_path, compress=3)

    report = build_report(train, test, lr_model, rf_model)
    with open(metrics_path, "w") as f:
        json.dump(report, f, indent=2)

    info = report["test_set"]
    print(f"test rows: {info['rows']}, bankrupt: {info['bankrupt']} ({info['base_rate']:.2%})")
    print(f"{'model':22} {'recall':>7} {'precision':>10} {'roc-auc':>8} {'pr-auc':>7}")
    for name, m in report["models"].items():
        print(f"{name:22} {m['recall']:7.3f} {m['precision']:10.3f} {m['roc_auc']:8.3f} {m['pr_auc']:7.3f}")
    print(f"saved {rf_path} and {metrics_path}")
