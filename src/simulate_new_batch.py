"""
Simulate a month of NEW loan applicants (no 'default' column yet - we don't know the answer).
--drift makes the batch look different from training data, like after an economic downturn.

Output: data/new/batch_normal.csv  or  data/new/batch_drifted.csv
        (+ "_labelled" in the name with --labelled)
Run from the project root:
    python -m src.simulate_new_batch
    python -m src.simulate_new_batch --drift
    python -m src.simulate_new_batch --drift --labelled
"""
import argparse

import numpy as np

from src.config import path
from src.generate_data import generate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--drift", action="store_true", help="make the batch look different")
    parser.add_argument("--labelled", action="store_true",
                        help="include the real outcome (default) - as if months have passed")
    parser.add_argument("--rows", type=int, default=3000)
    args = parser.parse_args()

    rng = np.random.default_rng(7)
    df = generate(n=args.rows, seed=99)

    if args.drift:
        # economic downturn: lower credit scores, higher rates, more unemployed, a brand-new loan type
        df["credit_score"] = (df["credit_score"] - 60).clip(300, 900)
        df["interest_rate"] = (df["interest_rate"] + 3).round(2)
        unemployed = rng.random(len(df)) < 0.12
        df.loc[unemployed, "employment_type"] = "unemployed"
        df.loc[rng.random(len(df)) < 0.10, "loan_purpose"] = "crypto_investment"
        name = "batch_drifted.csv"

        # what really happened months later: everyone is a bit riskier,
        # and crypto loans default MUCH more (a pattern the current model has never seen)
        crypto = df["loan_purpose"] == "crypto_investment"
        extra_risk = np.where(crypto, 0.45, 0.08)
        df["default"] = (df["default"].astype(bool) | (rng.random(len(df)) < extra_risk)).astype(int)
    else:
        name = "batch_normal.csv"

    if args.labelled:
        name = name.replace(".csv", "_labelled.csv")
    else:
        df = df.drop(columns="default")                # outcome not known yet

    out = path("data/new") / name
    df.to_csv(out, index=False)
    print(f"Saved {len(df):,} new applicants -> {out}")


if __name__ == "__main__":
    main()