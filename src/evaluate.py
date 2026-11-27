"""
Final exam: evaluate the saved model on the locked test set (never seen during training).
Also picks the decision threshold - using TRAIN data only, so the test stays honest.

Input:  models/model.joblib, data/processed/train.csv, data/processed/test.csv
Output: reports/metrics.json, reports/figures/*.png
Run from the project root:  python -m src.evaluate
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")                      # save charts to files, don't open windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
                             accuracy_score, classification_report, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.config import load_config, path
from src.registry import attach_metrics

def choose_threshold(model, X_train, y_train, cv_folds) -> float:
    """Find the probability cut-off with the best F1, using out-of-fold predictions on TRAIN."""
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    oof_proba = cross_val_predict(clone(model), X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_train, oof_proba)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def metrics_at(y_true, proba, threshold) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "threshold": round(threshold, 4),
        "roc_auc": round(roc_auc_score(y_true, proba), 4),
        "f1": round(f1_score(y_true, pred), 4),
        "precision": round(precision_score(y_true, pred), 4),
        "recall": round(recall_score(y_true, pred), 4),
        "accuracy": round(accuracy_score(y_true, pred), 4),
    }


def save_figures(y_test, proba, threshold, fig_dir):
    fig_dir.mkdir(parents=True, exist_ok=True)
    pred = (proba >= threshold).astype(int)

    ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["repaid", "default"], cmap="Blues")
    plt.title(f"Confusion matrix (threshold {threshold:.2f})")
    plt.savefig(fig_dir / "confusion_matrix.png", dpi=120, bbox_inches="tight"); plt.close()

    RocCurveDisplay.from_predictions(y_test, proba)
    plt.plot([0, 1], [0, 1], "k--", label="random")
    plt.title("ROC curve (test set)"); plt.legend()
    plt.savefig(fig_dir / "roc_curve.png", dpi=120, bbox_inches="tight"); plt.close()

    PrecisionRecallDisplay.from_predictions(y_test, proba)
    plt.title("Precision-Recall curve (test set)")
    plt.savefig(fig_dir / "precision_recall_curve.png", dpi=120, bbox_inches="tight"); plt.close()


def main():
    cfg = load_config()
    target = cfg["target"]

    model = joblib.load(path(cfg["model"]["output_path"]))
    train = pd.read_csv(path(cfg["paths"]["train_data"]), parse_dates=["application_date"])
    test = pd.read_csv(path(cfg["paths"]["test_data"]), parse_dates=["application_date"])
    X_train, y_train = train.drop(columns=target), train[target]
    X_test, y_test = test.drop(columns=target), test[target]

    threshold = choose_threshold(model, X_train, y_train, cfg["model"]["cv_folds"])
    proba = model.predict_proba(X_test)[:, 1]

    default_05 = metrics_at(y_test, proba, 0.5)
    tuned = metrics_at(y_test, proba, threshold)

    print("TEST SET RESULTS")
    print(pd.DataFrame({"threshold 0.50": default_05, f"tuned {threshold:.2f}": tuned}))
    print("\nClassification report (tuned threshold):")
    print(classification_report(y_test, (proba >= threshold).astype(int), target_names=["repaid", "default"]))

    metrics = {"test_rows": len(X_test), "default_threshold": default_05, "tuned_threshold": tuned}
    path(cfg["reports"]["metrics"]).write_text(json.dumps(metrics, indent=2))
    attach_metrics(metrics)                       # store results with the model version
    save_figures(y_test, proba, threshold, path(cfg["reports"]["figures_dir"]))
    print(f"Saved metrics -> {cfg['reports']['metrics']}")
    print(f"Saved charts  -> {cfg['reports']['figures_dir']}/")


if __name__ == "__main__":
    main()