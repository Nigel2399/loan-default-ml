"""
Feature engineering + preprocessing, built entirely from sklearn pieces.
Everything here is fitted on TRAIN data only, then re-used unchanged on test/new data.

Used by: src/train.py (Step 7), src/predict.py (Step 10)
Quick check from the project root:  python -m src.features
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

# ---------- which columns go where ----------
DROP_COLS = ["loan_id", "application_date"]          # IDs / dates: not useful as raw inputs

NUMERIC_COLS = [
    "age", "employment_years", "annual_income", "credit_score",
    "num_existing_loans", "num_late_payments_2y", "loan_amount",
    "loan_term_months", "interest_rate", "debt_to_income",
    # created by FeatureEngineer below:
    "loan_to_income", "monthly_payment_est",
]
ORDINAL_COLS = ["education"]                          # has a natural order
EDUCATION_ORDER = [["high_school", "bachelors", "masters", "phd"]]
NOMINAL_COLS = ["employment_type", "marital_status", "home_ownership", "city_tier", "loan_purpose"]
BOOL_COLS = ["has_cosigner"]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Custom sklearn transformer: adds new columns built from existing ones."""

    def fit(self, X, y=None):
        return self                                   # nothing to learn

    def transform(self, X):
        X = X.copy()
        X["loan_to_income"] = X["loan_amount"] / X["annual_income"]
        X["monthly_payment_est"] = X["loan_amount"] / X["loan_term_months"]
        X["has_cosigner"] = X["has_cosigner"].astype(int)
        return X.drop(columns=DROP_COLS, errors="ignore")


def build_preprocessor() -> Pipeline:
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),          # fills blanks (problem #4)
        ("scale", StandardScaler()),
    ])
    ordinal = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OrdinalEncoder(categories=EDUCATION_ORDER)),
    ])
    nominal = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    columns = ColumnTransformer([
        ("num", numeric, NUMERIC_COLS),
        ("ord", ordinal, ORDINAL_COLS),
        ("nom", nominal, NOMINAL_COLS),
        ("bool", "passthrough", BOOL_COLS),
    ])

    return Pipeline([
        ("engineer", FeatureEngineer()),
        ("columns", columns),
    ])


if __name__ == "__main__":
    from src.config import load_config, path

    cfg = load_config()
    train = pd.read_csv(path(cfg["paths"]["train_data"]), parse_dates=["application_date"])
    X = train.drop(columns=cfg["target"])

    pre = build_preprocessor()
    X_ready = pre.fit_transform(X)

    names = pre.named_steps["columns"].get_feature_names_out()
    print(f"Input:  {X.shape[0]} rows x {X.shape[1]} columns (with blanks + text)")
    print(f"Output: {X_ready.shape[0]} rows x {X_ready.shape[1]} columns (all numbers)")
    print(f"Blanks left: {int(np.isnan(X_ready).sum())}")
    print("\nFirst 10 output columns:", list(names[:10]))