"""Feature definitions and small helper transformers (shared by training and the API)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

TARGET = "default_status"
ID_COLUMN = "customer_id"

RAW_NUMERIC = [
    "age", "annual_income", "employment_length", "loan_amount", "loan_term",
    "interest_rate", "debt_to_income", "credit_score", "num_existing_loans",
    "num_credit_inquiries", "previous_delinquencies", "revolving_utilization",
    "monthly_debt_payments",
]
RAW_CATEGORICAL = ["loan_purpose", "home_ownership"]
RAW_FEATURES = RAW_NUMERIC + RAW_CATEGORICAL

DERIVED_NUMERIC = ["loan_to_income", "payment_to_income"]
MODEL_NUMERIC = RAW_NUMERIC + DERIVED_NUMERIC

LOAN_PURPOSES = ["debt_consolidation", "credit_card", "home_improvement", "car",
                 "major_purchase", "medical", "small_business", "other"]
HOME_OWNERSHIP = ["RENT", "MORTGAGE", "OWN", "OTHER"]

FEATURE_LABELS = {
    "age": "Age", "annual_income": "Annual income", "employment_length": "Employment length",
    "loan_amount": "Loan amount", "loan_term": "Loan term", "interest_rate": "Interest rate",
    "debt_to_income": "Debt-to-income ratio", "credit_score": "Credit score",
    "num_existing_loans": "Number of existing loans",
    "num_credit_inquiries": "Recent credit inquiries",
    "previous_delinquencies": "Previous delinquencies",
    "revolving_utilization": "Revolving credit utilization",
    "monthly_debt_payments": "Monthly debt payments",
    "loan_purpose": "Loan purpose", "home_ownership": "Home ownership",
}


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create ratio features. Uses only the row itself, so there is no data leakage."""
    out = df.copy()
    income = pd.to_numeric(out["annual_income"], errors="coerce").replace(0, np.nan)
    out["loan_to_income"] = pd.to_numeric(out["loan_amount"], errors="coerce") / income
    out["payment_to_income"] = (pd.to_numeric(out["monthly_debt_payments"], errors="coerce") * 12) / income
    out = out.replace([np.inf, -np.inf], np.nan)
    return out


class Winsorizer(TransformerMixin, BaseEstimator):
    """Clips extreme values to the 1st / 99th percentile learned from TRAINING data only."""

    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.low_ = np.quantile(X, self.lower, axis=0)
        self.high_ = np.quantile(X, self.upper, axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.low_, self.high_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)
