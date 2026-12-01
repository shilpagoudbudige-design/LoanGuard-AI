"""Tests for the scoring engine. Run:  python -m pytest -q"""
import json

import joblib
import pandas as pd
import pytest

import config
from ml.features import RAW_FEATURES
from ml.scoring import build_report, classify, explain_rows, risk_score


def test_classify_default_thresholds():
    assert classify(0.05) == "Low Risk"
    assert classify(0.20) == "Medium Risk"
    assert classify(0.50) == "Medium Risk"
    assert classify(0.51) == "High Risk"


def test_classify_custom_thresholds():
    assert classify(0.25, low=0.3, high=0.6) == "Low Risk"


def test_risk_score_range():
    assert risk_score(0.0) == 1000
    assert risk_score(1.0) == 0
    assert risk_score(0.05) == 950


needs_model = pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="train the model first (python -m ml.train)")

LOW = dict(age=45, annual_income=120000, employment_length=12, loan_amount=10000, loan_term=36, interest_rate=7.0,
           debt_to_income=15, credit_score=790, num_existing_loans=1, num_credit_inquiries=0,
           previous_delinquencies=0, revolving_utilization=10, monthly_debt_payments=1200,
           loan_purpose="car", home_ownership="OWN")
HIGH = dict(age=24, annual_income=28000, employment_length=0.5, loan_amount=18000, loan_term=60, interest_rate=26,
            debt_to_income=62, credit_score=480, num_existing_loans=6, num_credit_inquiries=7,
            previous_delinquencies=4, revolving_utilization=95, monthly_debt_payments=1300,
            loan_purpose="small_business", home_ownership="RENT")


@needs_model
def test_model_orders_risk_sensibly():
    model = joblib.load(config.MODEL_PATH)
    meta = json.loads(config.METADATA_PATH.read_text())
    X = pd.DataFrame([LOW, HIGH])[RAW_FEATURES]
    p = model.predict_proba(X)[:, 1]
    assert p[0] < p[1]
    factors = explain_rows(model, X, meta["reference_values"])
    assert len(factors[1]) > 0 and factors[1][0]["effect_points"] > 0
    assert "default probability" in build_report("Test", float(p[1]), classify(p[1]), risk_score(p[1]), factors[1])
