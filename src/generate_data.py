"""
Generate a synthetic loan-application dataset that mimics messy real-world data.
In a real company this data would be pulled from a database / data warehouse.

Output: data/raw/loans.csv
Run from the project root:  python src/generate_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_ROWS = 20_000
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "data" / "raw" / "loans.csv"


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def generate(n: int = N_ROWS, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # ---------- applicant profile ----------
    employment_type = rng.choice(
        ["salaried", "self_employed", "unemployed", "retired"], n, p=[0.62, 0.25, 0.07, 0.06]
    )
    age = np.where(employment_type == "retired", rng.integers(58, 71, n), rng.integers(21, 60, n))

    employment_years = np.clip(rng.normal((age - 21) * 0.5, 3), 0, None).round(1)
    employment_years = np.where(employment_type == "unemployed", 0, employment_years)

    education = rng.choice(["high_school", "bachelors", "masters", "phd"], n, p=[0.30, 0.45, 0.20, 0.05])
    base_income = pd.Series(education).map(
        {"high_school": 300_000, "bachelors": 600_000, "masters": 900_000, "phd": 1_200_000}
    ).to_numpy()
    income = base_income * rng.lognormal(0, 0.4, n) * (1 + employment_years * 0.03)
    income = np.where(employment_type == "unemployed", income * 0.1, income)
    income = np.where(employment_type == "retired", income * 0.5, income)
    income = (income / 100).round() * 100

    marital_status = rng.choice(["single", "married", "divorced"], n, p=[0.40, 0.52, 0.08])
    home_ownership = rng.choice(["rent", "own", "mortgage"], n, p=[0.45, 0.30, 0.25])
    city_tier = rng.choice(["tier_1", "tier_2", "tier_3"], n, p=[0.40, 0.35, 0.25])

    # ---------- credit history ----------
    edu_bonus = pd.Series(education).map({"high_school": -20, "bachelors": 0, "masters": 15, "phd": 25}).to_numpy()
    credit_score = np.clip(rng.normal(700, 70, n) + edu_bonus, 300, 900).round().astype(int)
    num_existing_loans = rng.poisson(1.0, n)
    num_late_payments_2y = rng.poisson(np.clip((760 - credit_score) / 80, 0.05, None))

    # ---------- loan details ----------
    loan_purpose = rng.choice(
        ["debt_consolidation", "home_improvement", "education", "business", "medical", "car", "personal"],
        n, p=[0.25, 0.15, 0.12, 0.12, 0.08, 0.13, 0.15],
    )
    loan_term_months = rng.choice([12, 24, 36, 48, 60], n, p=[0.10, 0.20, 0.35, 0.15, 0.20])
    loan_amount = np.clip((income * rng.uniform(0.1, 1.5, n) / 1000).round() * 1000, 20_000, None)
    interest_rate = np.clip(8 + (900 - credit_score) / 40 + rng.normal(0, 1, n), 7, 30).round(2)
    has_cosigner = rng.random(n) < 0.15

    yearly_emi = loan_amount * (1 + interest_rate / 100 * loan_term_months / 24) / (loan_term_months / 12)
    debt_to_income = np.clip((yearly_emi + num_existing_loans * 0.05 * income) / np.maximum(income, 1), 0, 5).round(3)

    start = np.datetime64("2022-01-01")
    application_date = start + rng.integers(0, 4 * 365, n).astype("timedelta64[D]")

    # ---------- target: did the borrower default? ----------
    logit = (
        -2.4
        + 1.2 * (debt_to_income - 0.4)
        - 0.012 * (credit_score - 700)
        + 0.30 * num_late_payments_2y
        + 0.15 * num_existing_loans
        + np.select([employment_type == "unemployed", employment_type == "self_employed"], [1.3, 0.35], 0)
        - 0.6 * has_cosigner
        + 0.04 * (interest_rate - 12)
        - 0.015 * (age - 40)
        + 0.3 * (home_ownership == "rent")
        + rng.normal(0, 0.5, n)
    )
    default = (rng.random(n) < _sigmoid(logit)).astype(int)

    df = pd.DataFrame({
        "loan_id": [f"LN{100000 + i}" for i in range(n)],
        "application_date": application_date,
        "age": age,
        "employment_type": employment_type,
        "employment_years": employment_years,
        "education": education,
        "marital_status": marital_status,
        "home_ownership": home_ownership,
        "city_tier": city_tier,
        "annual_income": income,
        "credit_score": credit_score,
        "num_existing_loans": num_existing_loans,
        "num_late_payments_2y": num_late_payments_2y,
        "loan_purpose": loan_purpose,
        "loan_amount": loan_amount,
        "loan_term_months": loan_term_months,
        "interest_rate": interest_rate,
        "debt_to_income": debt_to_income,
        "has_cosigner": has_cosigner,
        "default": default,
    })

    return _make_messy(df, rng)


def _make_messy(df: pd.DataFrame, rng) -> pd.DataFrame:
    """Inject the kind of problems real data always has."""
    df = df.astype({"credit_score": "float64", "age": "float64"})
    n = len(df)

    # 1. Missing values
    for col, frac in {"annual_income": 0.04, "employment_years": 0.07, "credit_score": 0.03,
                      "education": 0.03, "home_ownership": 0.02}.items():
        idx = rng.choice(n, int(n * frac), replace=False)
        df.loc[idx, col] = np.nan

    # 2. Inconsistent category spelling (typed by hand in different systems)
    idx = rng.choice(n, int(n * 0.05), replace=False)
    variants = rng.choice(["upper", "title", "space"], len(idx))
    for i, v in zip(idx, variants):
        val = df.at[i, "employment_type"]
        df.at[i, "employment_type"] = val.upper() if v == "upper" else val.title() if v == "title" else f" {val} "

    # 3. Impossible values (data-entry errors)
    df.loc[rng.choice(n, 25, replace=False), "age"] = rng.choice([0, 150, 999], 25)
    df.loc[rng.choice(n, 15, replace=False), "annual_income"] = -1

    # 4. Duplicate rows (same record loaded twice)
    dups = df.sample(150, random_state=1)
    df = pd.concat([df, dups], ignore_index=True)

    return df.sample(frac=1, random_state=2).reset_index(drop=True)


def main():
    df = generate()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {df.shape[0]:,} rows x {df.shape[1]} columns -> {OUTPUT_PATH}")
    print(f"Default rate: {df['default'].mean():.1%}")
    print(df.head())


if __name__ == "__main__":
    main()