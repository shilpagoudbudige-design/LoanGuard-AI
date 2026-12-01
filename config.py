"""Central settings for LoanGuard AI. Beginners: you can change the values here."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# ---------- Files and folders ----------
DATA_PATH = BASE_DIR / "data" / "loan_data.csv"
ARTIFACT_DIR = BASE_DIR / "ml" / "artifacts"
PLOT_DIR = ARTIFACT_DIR / "plots"
MODEL_PATH = ARTIFACT_DIR / "loanguard_model.joblib"
METADATA_PATH = ARTIFACT_DIR / "model_metadata.json"
DB_PATH = Path(os.getenv("LOANGUARD_DB", str(BASE_DIR / "data" / "loanguard.db")))

# ---------- Risk category thresholds (configurable) ----------
# Default probability < LOW_RISK_MAX            -> Low Risk
# LOW_RISK_MAX <= probability <= HIGH_RISK_MIN  -> Medium Risk
# probability > HIGH_RISK_MIN                   -> High Risk
LOW_RISK_MAX = float(os.getenv("LOW_RISK_MAX", "0.20"))
HIGH_RISK_MIN = float(os.getenv("HIGH_RISK_MIN", "0.50"))

# ---------- Training settings ----------
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 3            # folds used while tuning hyperparameters
SEARCH_ITERATIONS = 12  # random combinations tried for Random Forest and XGBoost
USE_SMOTE = False       # True = use SMOTE (needs imbalanced-learn) instead of class weights

APP_VERSION = "1.0.0"
DISCLAIMER = (
    "LoanGuard AI is an educational decision-support tool trained on a synthetic dataset. "
    "It is not a bank credit bureau score (such as CIBIL or FICO) and must not be used to "
    "approve or reject real loan applications."
)
