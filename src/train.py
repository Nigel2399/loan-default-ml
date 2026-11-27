"""
Tune the top-2 models from notebooks/02_experiments.ipynb, keep the best one,
retrain it on ALL training data and save the full pipeline (preprocessing + model).

Input:  data/processed/train.csv
Output: models/model.joblib, reports/training_report.json
Run from the project root:  python -m src.train
"""
import json
import time
from datetime import datetime

import joblib
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from src.config import load_config, path
from src.features import build_preprocessor


def make_pipeline(model) -> Pipeline:
    return Pipeline([("preprocess", build_preprocessor()), ("model", model)])


def build_searches(cfg, cv):
    scoring = cfg["model"]["scoring"]

    # Logistic Regression: small grid -> try EVERY combination
    lr_search = GridSearchCV(
        make_pipeline(LogisticRegression(max_iter=2000, class_weight="balanced")),
        param_grid={
            "model__C": [0.01, 0.1, 1, 10],
            "model__solver": ["lbfgs", "liblinear"],
        },
        scoring=scoring, cv=cv, n_jobs=-1,
    )

    # Gradient Boosting: big search space -> try N RANDOM combinations
    gb_search = RandomizedSearchCV(
        make_pipeline(HistGradientBoostingClassifier(class_weight="balanced", random_state=42)),
        param_distributions={
            "model__learning_rate": loguniform(0.01, 0.3),
            "model__max_depth": randint(2, 8),
            "model__max_iter": randint(100, 500),
            "model__min_samples_leaf": randint(20, 200),
            "model__l2_regularization": uniform(0, 1),
        },
        n_iter=cfg["model"]["n_iter_random_search"],
        scoring=scoring, cv=cv, n_jobs=-1, random_state=42,
    )
    return {"Logistic Regression": lr_search, "Gradient Boosting": gb_search}


def main():
    cfg = load_config()
    target = cfg["target"]

    train = pd.read_csv(path(cfg["paths"]["train_data"]), parse_dates=["application_date"])
    X, y = train.drop(columns=target), train[target]

    cv = StratifiedKFold(n_splits=cfg["model"]["cv_folds"], shuffle=True, random_state=42)
    results = {}

    for name, search in build_searches(cfg, cv).items():
        start = time.time()
        search.fit(X, y)                      # tunes AND refits the best version on all train data
        results[name] = {
            "best_cv_score": round(search.best_score_, 4),
            "best_params": {k: (round(float(v), 4) if isinstance(v, float) else v)
                            for k, v in search.best_params_.items()},
            "seconds": round(time.time() - start, 1),
            "estimator": search.best_estimator_,
        }
        print(f"{name:20s} CV {cfg['model']['scoring']} = {search.best_score_:.4f}   "
              f"({results[name]['seconds']}s)  {results[name]['best_params']}")

    winner = max(results, key=lambda k: results[k]["best_cv_score"])
    print(f"\nWinner: {winner}")
    
    # calibrate probabilities so "0.30" really means ~30% chance of default
    final_model = results[winner]["estimator"]
    if cfg["model"].get("calibrate", False):
        final_model = CalibratedClassifierCV(final_model, method="sigmoid", cv=cv).fit(X, y)
        print("Calibrated probabilities with CalibratedClassifierCV (sigmoid)")
    # save the whole pipeline (preprocessing + model) as ONE file
    model_path = path(cfg["model"]["output_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, model_path)
    print(f"Saved model -> {model_path}")

    # save a small report so you know later how this model was made
    report = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "winner": winner,
        "calibrated": cfg["model"].get("calibrate", False),
        "train_rows": len(X),
        "candidates": {k: {kk: vv for kk, vv in v.items() if kk != "estimator"} for k, v in results.items()},
    }
    report_path = path(cfg["reports"]["training_report"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2))
    print(f"Saved report -> {report_path}")


if __name__ == "__main__":
    main()