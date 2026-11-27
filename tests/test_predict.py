"""Tests for src/predict.py (needs a trained model)"""
import joblib
import pandas as pd
import pytest

from src.config import load_config, path
from src.predict import predict


@pytest.fixture(scope="module")
def model():
    cfg = load_config()
    model_file = path(cfg["model"]["output_path"])
    if not model_file.exists():
        pytest.skip("model.joblib not found - run src.train first")
    return joblib.load(model_file)


@pytest.fixture(scope="module")
def applicants():
    return pd.read_csv(path("data/new/applicants.csv"), parse_dates=["application_date"])


def test_probabilities_between_0_and_1(model, applicants):
    out = predict(applicants, model, threshold=0.5)
    assert out["default_probability"].between(0, 1).all()


def test_decision_values(model, applicants):
    out = predict(applicants, model, threshold=0.5)
    assert set(out["decision"]) <= {"APPROVE", "REJECT"}


def test_risky_applicant_scores_higher(model, applicants):
    out = predict(applicants, model, threshold=0.5).set_index("loan_id")
    assert out.loc["NEW002", "default_probability"] > out.loc["NEW001", "default_probability"]