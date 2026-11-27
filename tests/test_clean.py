"""Tests for src/clean_data.py"""
import numpy as np
import pandas as pd

from src.clean_data import clean


def make_raw():
    return pd.DataFrame({
        "loan_id": ["A", "A", "B", "C"],                     # A is duplicated
        "employment_type": [" Salaried ", " Salaried ", "SELF_EMPLOYED", "retired"],
        "age": [30, 30, 999, 45],                             # 999 is impossible
        "annual_income": [500000, 500000, 300000, -1],        # -1 is impossible
    })


def test_removes_duplicates():
    assert clean(make_raw())["loan_id"].tolist() == ["A", "B", "C"]


def test_fixes_category_spelling():
    assert set(clean(make_raw())["employment_type"]) == {"salaried", "self_employed", "retired"}


def test_impossible_values_become_nan():
    df = clean(make_raw())
    assert np.isnan(df.loc[df["loan_id"] == "B", "age"].iloc[0])
    assert np.isnan(df.loc[df["loan_id"] == "C", "annual_income"].iloc[0])


def test_does_not_change_input():
    raw = make_raw()
    clean(raw)
    assert len(raw) == 4                                      # original untouched