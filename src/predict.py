"""
Score NEW loan applicants with the trained model.
This is how the model is used after training (e.g. a nightly batch job in a bank).

Input:  a CSV of applicants in the same format as the raw data (no 'default' column)
Output: the same rows + default_probability + decision
Run from the project root:
    python -m src.predict --input data/new/applicants.csv --output reports/predictions.csv
"""
import argparse
import json

import joblib
import pandas as pd

from src.clean_data import clean
from src.config import load_config, path


def load_threshold(cfg) -> float:
    metrics_file = path(cfg["reports"]["metrics"])
    if metrics_file.exists():
        return json.loads(metrics_file.read_text())["tuned_threshold"]["threshold"]
    return 0.5                                     # fallback if evaluate.py hasn't been run


def predict(df: pd.DataFrame, model, threshold: float) -> pd.DataFrame:
    df = clean(df)                                 # same cleaning as training data
    proba = model.predict_proba(df)[:, 1]          # Pipeline does preprocessing automatically
    out = df.copy()
    out["default_probability"] = proba.round(3)
    out["decision"] = ["REJECT" if p >= threshold else "APPROVE" for p in proba]
    return out


def main():
    parser = argparse.ArgumentParser(description="Predict loan default for new applicants")
    parser.add_argument("--input", required=True, help="CSV of new applicants")
    parser.add_argument("--output", default="reports/predictions.csv", help="where to save results")
    args = parser.parse_args()

    cfg = load_config()
    model = joblib.load(path(cfg["model"]["output_path"]))
    threshold = load_threshold(cfg)

    applicants = pd.read_csv(path(args.input), parse_dates=["application_date"])
    results = predict(applicants, model, threshold)

    out_path = path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_path, index=False)

    print(f"\nThreshold used: {threshold:.2f}")
    print(results[["loan_id", "credit_score", "annual_income", "default_probability", "decision"]].to_string(index=False))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()