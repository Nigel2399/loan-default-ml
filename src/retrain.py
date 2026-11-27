"""
Champion vs challenger retraining.
  champion   = the model in production now (models/model.joblib)
  challenger = same model recipe, retrained on OLD train data + NEW labelled data
The challenger is promoted only if it is clearly better on RECENT data
and not much worse on the OLD test set.

Input:  data/processed/train.csv, data/processed/test.csv, new labelled batch (see config)
Output: a new version in the registry (promoted or rejected) + reports/retrain_report.json
Run from the project root:  python -m src.retrain
"""
import json
from datetime import datetime

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from src import evaluate
from src.clean_data import clean
from src.config import load_config, path
from src.registry import _load, save_new_version, use_version


def auc(model, X, y) -> float:
    return round(roc_auc_score(y, model.predict_proba(X)[:, 1]), 4)


def main():
    cfg = load_config()
    rc = cfg["retrain"]
    target = cfg["target"]

    # ---------- data ----------
    old_train = pd.read_csv(path(cfg["paths"]["train_data"]), parse_dates=["application_date"])
    old_test = pd.read_csv(path(cfg["paths"]["test_data"]), parse_dates=["application_date"])
    new = clean(pd.read_csv(path(rc["new_labelled_data"]), parse_dates=["application_date"]))

    new_train, recent_holdout = train_test_split(
        new, test_size=rc["recent_holdout_size"], stratify=new[target], random_state=42)
    combined = pd.concat([old_train, new_train], ignore_index=True)

    X_comb, y_comb = combined.drop(columns=target), combined[target]
    X_recent, y_recent = recent_holdout.drop(columns=target), recent_holdout[target]
    X_old, y_old = old_test.drop(columns=target), old_test[target]
    print(f"\nOld train: {len(old_train):,}   New labelled: {len(new_train):,}   "
          f"Recent holdout: {len(recent_holdout):,}   Old test: {len(old_test):,}")

    # ---------- champion vs challenger ----------
    champion = joblib.load(path(cfg["model"]["output_path"]))
    champion_version = _load()["current"]

    challenger = clone(champion).fit(X_comb, y_comb)      # same recipe + settings, more data

    cv = StratifiedKFold(n_splits=cfg["model"]["cv_folds"], shuffle=True, random_state=42)
    challenger_cv = round(cross_val_score(clone(champion), X_comb, y_comb, cv=cv, scoring="roc_auc").mean(), 4)

    scores = pd.DataFrame({
        "champion": [auc(champion, X_recent, y_recent), auc(champion, X_old, y_old)],
        "challenger": [auc(challenger, X_recent, y_recent), auc(challenger, X_old, y_old)],
    }, index=["ROC-AUC on RECENT data", "ROC-AUC on OLD test"])
    print(f"\nChampion = {champion_version}\n")
    print(scores)

    gain_recent = scores.loc["ROC-AUC on RECENT data", "challenger"] - scores.loc["ROC-AUC on RECENT data", "champion"]
    drop_old = scores.loc["ROC-AUC on OLD test", "champion"] - scores.loc["ROC-AUC on OLD test", "challenger"]
    promote = gain_recent >= rc["min_improvement"] and drop_old <= rc["max_drop_on_old_test"]

    # ---------- register the challenger (always recorded, promoted only if better) ----------
    champion_info = next(v for v in _load()["versions"] if v["version"] == champion_version)
    winner = champion_info["winner"]
    report = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "winner": winner,
        "calibrated": hasattr(champion, "calibrated_classifiers_"),
        "train_rows": len(X_comb),
        "retrained_from": champion_version,
        "candidates": {winner: {"best_cv_score": challenger_cv}},
    }
    version = save_new_version(challenger, report)

    if promote:
        combined.to_csv(path(cfg["paths"]["train_data"]), index=False)   # new reference data
        path(cfg["reports"]["training_report"]).write_text(json.dumps(report, indent=2))
        print(f"\nPROMOTED: {version} is now the production model "
              f"(+{gain_recent:.4f} AUC on recent data)")
        print("Re-tuning the decision threshold for the new model...")
        evaluate.main()
    else:
        use_version(champion_version)
        print(f"\nREJECTED: {version} kept in registry, {champion_version} stays in production "
              f"(gain {gain_recent:+.4f}, old-test drop {drop_old:+.4f})")

    summary = {"champion": champion_version, "challenger": version, "promoted": bool(promote),
               "gain_on_recent": round(float(gain_recent), 4), "drop_on_old_test": round(float(drop_old), 4),
               "scores": scores.to_dict()}
    path("reports/retrain_report.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()