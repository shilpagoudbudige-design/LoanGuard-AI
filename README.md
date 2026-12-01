# LoanGuard AI – Intelligent Loan Default Risk Prediction and Credit Scoring

An end-to-end machine-learning project: synthetic loan data → preprocessing pipeline → Logistic Regression vs
Random Forest vs XGBoost → calibrated probabilities → 0–1000 risk score → explanations → FastAPI + SQLite →
Bootstrap/Chart.js dashboard.

> **Educational decision-support tool.** Trained on a **synthetic** dataset. It is not a bank credit bureau score
> (CIBIL, FICO, etc.) and it never approves or rejects a real loan.

## 1. Run it on Windows (PowerShell)

Requirements: Windows 10/11, **Python 3.10** (3.11 or 3.12 also work; tick "Add Python to PATH"), internet for the
first install.

```powershell
cd path\to\loanguard-ai
powershell -ExecutionPolicy Bypass -File .\setup.ps1   # one time: venv + packages + training (~5-10 min)
powershell -ExecutionPolicy Bypass -File .\run.ps1     # start the app
```
Then open **http://127.0.0.1:8000** (dashboard) or **http://127.0.0.1:8000/docs** (Swagger API docs).
You can also double-click `setup.bat`, then `run.bat`.

Retrain any time: `.\train.ps1`. The app loads the **saved** model from `ml/artifacts/`; it never retrains on start-up.
The dashboard loads Bootstrap and Chart.js from a CDN, so the browser needs internet access.

Run the tests (optional): `.\venv\Scripts\python.exe -m pip install -r requirements-dev.txt` then
`.\venv\Scripts\python.exe -m pytest -q`.

## 2. Docker (optional)
```powershell
docker compose up --build
```
The model is trained while the image is built. Open http://localhost:8000.

## 3. Project structure
```
config.py                 settings: paths, risk thresholds, training options
data/loan_data.csv        synthetic dataset (6,025 rows)     data/DATA_DICTIONARY.md  every column explained
scripts/generate_dataset.py   recreates the dataset
ml/features.py            feature lists, ratio features, Winsorizer (outlier clipping)
ml/train.py               training, tuning, comparison, calibration, plots, saving
ml/scoring.py             risk category, 0-1000 score, explanations, report text
ml/artifacts/             saved model, metadata JSON, plots (created by training)
app/                      FastAPI backend (main, schemas, database, predictor) and static dashboard
tests/                    scoring and API tests
```

## 4. What the training script does (simple English)
1. **Clean**: removes duplicate rows, counts missing values and IQR outliers.
2. **Split**: 80% train / 20% test, keeping the same default rate in both.
3. **Pipeline** (fitted on training data only, so no leakage): ratio features → median/mode imputation →
   1%/99% outlier clipping → scaling → one-hot encoding → zero-variance feature removal → classifier.
4. **Imbalance**: only ~17% of loans default, so class weights are used (`scale_pos_weight` for XGBoost).
   Set `USE_SMOTE = True` in `config.py` to use SMOTE instead.
5. **Tuning + cross-validation**: GridSearchCV (Logistic Regression) and RandomizedSearchCV (Random Forest, XGBoost).
6. **Model choice**: the mean of cross-validated ROC-AUC and PR-AUC (training data only). Accuracy is *not* used to pick.
7. **Calibration**: compares none / sigmoid / isotonic by Brier score and keeps the best, so "30%" behaves like 30%.
8. **Evaluation on the untouched test set**: accuracy, precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix,
   ROC / PR / calibration plots. Precision/recall for the final model use a threshold picked on training data (best F1).
9. **Importance**: permutation importance, XGBoost importance, and an optional SHAP summary if `shap` is installed.

## 5. Risk score
- Default probability = calibrated model output (0–100%). Repayment probability = 100% − default probability.
- **Credit Risk Score = round(1000 × (1 − default probability))**. Higher is safer.
- Categories (change in `config.py` or env vars `LOW_RISK_MAX`, `HIGH_RISK_MIN`):
  Low < 20%, Medium 20–50%, High > 50%.

## 6. Explanations
For each prediction the app replaces one feature at a time with a typical training value (median / most common
category) and measures how the model's default probability changes. Positive = pushes risk up. This works for any model
and describes **model behaviour**, not proven real-world cause and effect. When one factor is already extreme,
single-feature effects can look small because several factors together drive the prediction.

## 7. API
| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Dashboard |
| GET | `/api/health` | Server, database and model status |
| GET | `/api/model-info` | Metrics, comparison, importances, thresholds |
| POST | `/api/predict` | Assess one applicant (201, saved to SQLite) |
| POST | `/api/predict/batch` | Assess up to 500 applicants |
| GET | `/api/analytics` | Dashboard numbers |
| GET | `/api/applications` | Saved assessments (`skip`, `limit`, `risk_category`) |
| GET | `/api/applications/{id}` | One full report (404 if missing) |

Errors: 422 invalid input, 404 not found, 503 model not trained, 500 unexpected.

## 8. Troubleshooting
- **"running scripts is disabled"**: use the `powershell -ExecutionPolicy Bypass -File ...` form shown above.
- **`py` / `python` not found**: install Python from python.org and tick *Add Python to PATH*.
- **Dashboard says model not loaded**: run `.\train.ps1`, then refresh.
- **Port 8000 busy**: edit `--port 8000` in `run.ps1`.
- **Delete saved applications**: stop the app and delete `data/loanguard.db`.

## 9. Limitations
Synthetic data (results do not transfer to real lending), no authentication, no fairness/bias audit, and the
explanations are model-behaviour summaries. Do not use for real credit decisions.
