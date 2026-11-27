"""Tests for src/features.py"""
import numpy as np
import pandas as pd
import pytest

from src.config import load_config, path
from src.features import build_preprocessor


@pytest.fixture(scope="module")
def train_X():
    cfg = load_config()
    train_file = path(cfg["paths"]["train_data"])
    if not train_file.exists():
        pytest.skip("train.csv not found - run src.split_data first")
    df = pd.read_csv(train_file, parse_dates=["application_date"])
    return df.drop(columns=cfg["target"])


def test_output_has_no_blanks(train_X):
    out = build_preprocessor().fit_transform(train_X)
    assert not np.isnan(out).any()


def test_same_row_count(train_X):
    out = build_preprocessor().fit_transform(train_X)
    assert out.shape[0] == len(train_X)


def test_unknown_category_does_not_crash(train_X):
    pre = build_preprocessor().fit(train_X)
    new = train_X.head(1).copy()
    new["loan_purpose"] = "wedding"                           # never seen in training
    assert pre.transform(new).shape[0] == 1