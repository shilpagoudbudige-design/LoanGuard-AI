"""Loads the SAVED model once and turns applicant data into risk assessments."""
import json
from typing import Any, Dict, List

import joblib
import pandas as pd

import config
from ml.features import RAW_FEATURES
from ml.scoring import build_report, classify, explain_rows, risk_score


class ModelNotReady(RuntimeError):
    pass


class Predictor:
    def __init__(self):
        if not config.MODEL_PATH.exists() or not config.METADATA_PATH.exists():
            raise ModelNotReady("Model files not found. Train the model first: python -m ml.train")
        self.model = joblib.load(config.MODEL_PATH)
        with open(config.METADATA_PATH, encoding="utf-8") as f:
            self.metadata: Dict[str, Any] = json.load(f)
        self.reference = self.metadata["reference_values"]
        self.model_name = f"{self.metadata['best_model']} (calibrated: {self.metadata['calibration_method']})"

    def assess(self, applicants: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        df = pd.DataFrame(applicants)[RAW_FEATURES]
        probs = self.model.predict_proba(df)[:, 1]
        factors = explain_rows(self.model, df, self.reference)
        out = []
        for i, p in enumerate(probs):
            p = float(p)
            category = classify(p)
            score = risk_score(p)
            name = applicants[i].get("applicant_name")
            out.append({
                "default_probability": round(p * 100, 2),
                "repayment_probability": round((1 - p) * 100, 2),
                "risk_score": score,
                "risk_category": category,
                "top_factors": factors[i],
                "report": build_report(name, p, category, score, factors[i]),
                "model_name": self.model_name,
            })
        return out
