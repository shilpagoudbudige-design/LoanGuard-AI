"""Risk scoring + explanation engine (no web code here, so it is easy to test)."""
import numpy as np
import pandas as pd

from config import HIGH_RISK_MIN, LOW_RISK_MAX
from ml.features import FEATURE_LABELS, RAW_FEATURES

SCORE_EXPLANATION = (
    "Credit Risk Score = round(1000 x (1 - default probability)). A 5% default probability gives 950; "
    "a 60% default probability gives 400. Higher score = lower risk. The default probability comes from "
    "a calibrated machine-learning model trained on a synthetic dataset. This is NOT a bank credit "
    "bureau score such as CIBIL or FICO."
)

INCREASE_TEXT = {
    "age": "Younger age profile is associated with higher risk in this data",
    "annual_income": "Lower annual income increases risk",
    "employment_length": "Short employment history increases risk",
    "loan_amount": "High loan amount increases risk",
    "loan_term": "Longer loan term increases risk",
    "interest_rate": "High interest rate increases risk",
    "debt_to_income": "High debt-to-income ratio increases risk",
    "credit_score": "Low credit score increases risk",
    "num_existing_loans": "Many existing loans increase risk",
    "num_credit_inquiries": "Many recent credit inquiries increase risk",
    "previous_delinquencies": "Previous delinquencies increase risk",
    "revolving_utilization": "High revolving credit utilization increases risk",
    "monthly_debt_payments": "High monthly debt payments increase risk",
    "loan_purpose": "This loan purpose has a higher observed default rate",
    "home_ownership": "This home-ownership status has a higher observed default rate",
}
DECREASE_TEXT = {
    "age": "Age profile reduces risk in this data",
    "annual_income": "Strong annual income reduces risk",
    "employment_length": "Long employment history reduces risk",
    "loan_amount": "Modest loan amount reduces risk",
    "loan_term": "Shorter loan term reduces risk",
    "interest_rate": "Low interest rate reduces risk",
    "debt_to_income": "Low debt-to-income ratio reduces risk",
    "credit_score": "Strong credit score reduces risk",
    "num_existing_loans": "Few existing loans reduce risk",
    "num_credit_inquiries": "Few recent credit inquiries reduce risk",
    "previous_delinquencies": "Clean repayment history (no delinquencies) reduces risk",
    "revolving_utilization": "Low revolving credit utilization reduces risk",
    "monthly_debt_payments": "Low monthly debt payments reduce risk",
    "loan_purpose": "This loan purpose has a lower observed default rate",
    "home_ownership": "This home-ownership status has a lower observed default rate",
}


def classify(prob, low=None, high=None):
    """prob is a fraction (0-1). Returns Low / Medium / High Risk using configurable thresholds."""
    low = LOW_RISK_MAX if low is None else low
    high = HIGH_RISK_MIN if high is None else high
    if prob < low:
        return "Low Risk"
    if prob <= high:
        return "Medium Risk"
    return "High Risk"


def risk_score(prob):
    """0-1000 score. Higher = safer."""
    return int(np.clip(round(1000 * (1 - float(prob))), 0, 1000))


def _display_value(feature, value):
    if feature in ("annual_income", "loan_amount", "monthly_debt_payments"):
        return f"{float(value):,.0f}"
    if feature in ("debt_to_income", "revolving_utilization", "interest_rate"):
        return f"{float(value):.1f}%"
    if feature == "employment_length":
        return f"{float(value):.1f} yrs"
    if feature == "loan_term":
        return f"{int(value)} months"
    if isinstance(value, (int, float, np.integer, np.floating)):
        return f"{float(value):g}"
    return str(value)


def explain_rows(model, X: pd.DataFrame, reference: dict, top_n=6):
    """Model-agnostic 'what-if' explanation.

    For each feature we replace the applicant's value with a typical value (training median / most
    common category) and see how much the default probability changes.
      effect > 0  -> this feature pushes the predicted risk UP versus a typical applicant
      effect < 0  -> this feature pushes the predicted risk DOWN
    These numbers describe the MODEL's behaviour. They are not proof of real-world cause and effect.
    """
    X = X[RAW_FEATURES].reset_index(drop=True)
    n = len(X)
    base = model.predict_proba(X)[:, 1]
    blocks = []
    for col in RAW_FEATURES:
        Xc = X.copy()
        Xc[col] = reference[col]
        blocks.append(Xc)
    probs = model.predict_proba(pd.concat(blocks, ignore_index=True))[:, 1].reshape(len(RAW_FEATURES), n)
    delta = base[None, :] - probs  # fraction points

    results = []
    for j in range(n):
        items = []
        for i, col in enumerate(RAW_FEATURES):
            d = float(delta[i, j]) * 100
            if abs(d) < 0.1:
                continue
            up = d > 0
            items.append({
                "feature": col,
                "label": FEATURE_LABELS[col],
                "value": _display_value(col, X.loc[j, col]),
                "effect_points": round(d, 2),
                "direction": "increases risk" if up else "reduces risk",
                "text": f"{(INCREASE_TEXT if up else DECREASE_TEXT)[col]} "
                        f"({FEATURE_LABELS[col]}: {_display_value(col, X.loc[j, col])}; "
                        f"about {abs(d):.1f} percentage points vs a typical applicant).",
            })
        items.sort(key=lambda r: abs(r["effect_points"]), reverse=True)
        results.append(items[:top_n])
    return results


def build_report(name, default_prob, category, score, factors):
    pct = default_prob * 100
    who = name if name else "The applicant"
    ups = [f for f in factors if f["effect_points"] > 0][:3]
    downs = [f for f in factors if f["effect_points"] < 0][:3]
    lines = [
        f"{who} has an estimated default probability of {pct:.1f}% and an estimated repayment "
        f"probability of {100 - pct:.1f}%. This places the application in the {category} band "
        f"with a LoanGuard risk score of {score} out of 1000.",
    ]
    if ups:
        lines.append("Main factors raising the estimated risk: " + "; ".join(f["label"].lower() + f" ({f['value']})" for f in ups) + ".")
    if downs:
        lines.append("Main factors lowering the estimated risk: " + "; ".join(f["label"].lower() + f" ({f['value']})" for f in downs) + ".")
    advice = {
        "Low Risk": "Suggested reviewer action: standard review; the model sees few warning signs.",
        "Medium Risk": "Suggested reviewer action: manual review of the risk-raising factors and supporting documents.",
        "High Risk": "Suggested reviewer action: detailed manual review; consider a lower amount, a shorter term or additional safeguards.",
    }[category]
    lines.append(advice)
    lines.append("This is an educational decision-support estimate from a synthetic-data model. It does not approve or reject any loan.")
    return "\n\n".join(lines)
