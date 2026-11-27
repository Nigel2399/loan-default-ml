"""
Clean the raw loan data: fix the problems found in notebooks/01_eda.ipynb.
Missing values are NOT filled here - that happens later inside the sklearn Pipeline.

Input:  data/raw/loans.csv
Output: data/processed/loans_clean.csv
Run from the project root:  python src/clean_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "loans.csv"
CLEAN_PATH = PROJECT_ROOT / "data" / "processed" / "loans_clean.csv"

VALID_AGE = (18, 100)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    start = len(df)

    # 1. Remove duplicate rows
    df = df.drop_duplicates(subset="loan_id", keep="first")
    print(f"Removed duplicates:        {start - len(df)}")

    # 2. Fix inconsistent category spelling: ' Salaried ' / 'SALARIED' -> 'salaried'
    df["employment_type"] = df["employment_type"].str.strip().str.lower()
    print(f"employment_type values:    {sorted(df['employment_type'].unique())}")

    # 3. Impossible values -> NaN (the Pipeline will fill them later)
    bad_age = ~df["age"].between(*VALID_AGE)
    bad_income = df["annual_income"] < 0
    df.loc[bad_age, "age"] = np.nan
    df.loc[bad_income, "annual_income"] = np.nan
    print(f"Impossible ages -> NaN:    {bad_age.sum()}")
    print(f"Negative incomes -> NaN:   {bad_income.sum()}")

    return df.reset_index(drop=True)


def main():
    df = pd.read_csv(RAW_PATH, parse_dates=["application_date"])
    print(f"Raw shape:   {df.shape}")
    df = clean(df)
    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_PATH, index=False)
    print(f"Clean shape: {df.shape} -> {CLEAN_PATH}")
    print("\nMissing values left (filled later by the Pipeline):")
    print(df.isna().sum()[lambda s: s > 0])


if __name__ == "__main__":
    main()