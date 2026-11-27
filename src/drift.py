"""
Data drift check: are new applicants different from the data the model was trained on?
Uses PSI (Population Stability Index), the standard drift metric in banking.

    PSI < 0.10       OK      - no real change
    0.10 - 0.25      WARN    - some change, keep an eye on it
    > 0.25           ALERT   - big change, consider retraining

Input:  data/processed/train.csv (reference) + a CSV of new applicants
Output: reports/drift_report.csv
Run from the project root:
    python -m src.drift --input data/new/batch_drifted.csv
"""
import argparse
import sys

import numpy as np
import pandas as pd

from src.clean_data import clean
from src.config import load_config, path
from src.features import NOMINAL_COLS, ORDINAL_COLS

NUMERIC_TO_CHECK = [
    "age", "employment_years", "annual_income", "credit_score", "num_existing_loans",
    "num_late_payments_2y", "loan_amount", "loan_term_months", "interest_rate", "debt_to_income",
]
CATEGORICAL_TO_CHECK = NOMINAL_COLS + ORDINAL_COLS
WARN, ALERT = 0.10, 0.25
EPS = 1e-4                                         # avoids log(0) for empty bins


def psi(ref_pct: np.ndarray, new_pct: np.ndarray) -> float:
    ref_pct, new_pct = np.clip(ref_pct, EPS, None), np.clip(new_pct, EPS, None)
    return float(np.sum((new_pct - ref_pct) * np.log(new_pct / ref_pct)))


def numeric_psi(ref: pd.Series, new: pd.Series, bins: int = 10) -> float:
    ref, new = ref.dropna(), new.dropna()
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))   # 10 equal-size groups of TRAIN
    edges[0], edges[-1] = -np.inf, np.inf
    ref_pct = np.histogram(ref, edges)[0] / len(ref)
    new_pct = np.histogram(new, edges)[0] / len(new)
    return psi(ref_pct, new_pct)


def categorical_psi(ref: pd.Series, new: pd.Series) -> tuple[float, list]:
    ref_pct = ref.value_counts(normalize=True)
    new_pct = new.value_counts(normalize=True)
    cats = ref_pct.index.union(new_pct.index)
    unseen = sorted(set(new_pct.index) - set(ref_pct.index))
    return psi(ref_pct.reindex(cats, fill_value=0).values, new_pct.reindex(cats, fill_value=0).values), unseen


def status(value: float) -> str:
    return "ALERT" if value > ALERT else "WARN" if value > WARN else "OK"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="CSV of new applicants")
    parser.add_argument("--output", default="reports/drift_report.csv")
    args = parser.parse_args()

    cfg = load_config()
    ref = pd.read_csv(path(cfg["paths"]["train_data"]))
    new = clean(pd.read_csv(path(args.input)))

    rows = []
    for col in NUMERIC_TO_CHECK:
        value = numeric_psi(ref[col], new[col])
        rows.append({"feature": col, "type": "numeric", "psi": round(value, 4), "status": status(value),
                     "train_mean": round(ref[col].mean(), 2), "new_mean": round(new[col].mean(), 2),
                     "unseen_categories": ""})
    for col in CATEGORICAL_TO_CHECK:
        value, unseen = categorical_psi(ref[col], new[col])
        rows.append({"feature": col, "type": "categorical", "psi": round(value, 4), "status": status(value),
                     "train_mean": None, "new_mean": None, "unseen_categories": ", ".join(unseen)})

    report = pd.DataFrame(rows).sort_values("psi", ascending=False)
    out = path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(out, index=False)

    print("\nDATA DRIFT REPORT  (new data vs training data)")
    print(report[["feature", "psi", "status", "train_mean", "new_mean", "unseen_categories"]]
          .fillna("").to_string(index=False))

    n_alert = (report["status"] == "ALERT").sum()
    n_warn = (report["status"] == "WARN").sum()
    print(f"\nALERT: {n_alert}   WARN: {n_warn}   OK: {len(report) - n_alert - n_warn}")
    print(f"Saved -> {out}")

    if n_alert:
        print("\n>>> Significant drift detected - consider retraining the model.")
        sys.exit(2)                                # non-zero exit code so pipelines/CI can react


if __name__ == "__main__":
    main()