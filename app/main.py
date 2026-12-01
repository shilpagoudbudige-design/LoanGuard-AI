"""FastAPI application: REST API + static dashboard."""
import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

import config
from app.database import Application, get_db, init_db
from app.predictor import ModelNotReady, Predictor
from app.schemas import ApplicantInput, BatchRequest, BatchResponse, PredictionResult
from ml.features import RAW_FEATURES

logger = logging.getLogger("loanguard")
STATIC_DIR = config.BASE_DIR / "app" / "static"
config.PLOT_DIR.mkdir(parents=True, exist_ok=True)

state = {"predictor": None, "error": None}


def load_predictor():
    try:
        state["predictor"] = Predictor()
        state["error"] = None
    except ModelNotReady as exc:
        state["predictor"], state["error"] = None, str(exc)
        logger.warning(str(exc))


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    load_predictor()
    yield


app = FastAPI(
    title="LoanGuard AI",
    description="Loan default risk prediction and credit scoring. " + config.DISCLAIMER,
    version=config.APP_VERSION, lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/artifacts", StaticFiles(directory=config.ARTIFACT_DIR), name="artifacts")


@app.exception_handler(Exception)
async def unhandled_error(_: Request, exc: Exception):
    logger.exception("Unhandled error", exc_info=exc)
    return JSONResponse(status_code=500, content={"detail": "Internal server error. See the server console."})


def require_predictor() -> Predictor:
    if state["predictor"] is None:
        load_predictor()  # maybe the model was trained after the server started
    if state["predictor"] is None:
        raise HTTPException(status_code=503, detail=state["error"] or "Model not available.")
    return state["predictor"]


def to_result(row: Application) -> dict:
    return {
        "application_id": row.id, "created_at": row.created_at, "applicant_name": row.applicant_name,
        "default_probability": row.default_probability, "repayment_probability": row.repayment_probability,
        "risk_score": row.risk_score, "risk_category": row.risk_category, "top_factors": row.top_factors,
        "report": row.report, "model_name": row.model_name,
        "inputs": {k: getattr(row, k) for k in RAW_FEATURES}, "disclaimer": config.DISCLAIMER,
    }


def save_rows(db: Session, payloads, results):
    rows = []
    for payload, res in zip(payloads, results):
        row = Application(applicant_name=payload.get("applicant_name"),
                          **{k: payload[k] for k in RAW_FEATURES}, **res)
        db.add(row)
        rows.append(row)
    db.commit()
    for r in rows:
        db.refresh(r)
    return rows


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health", tags=["System"])
def health(db: Session = Depends(get_db)):
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:  # noqa: BLE001
        db_ok = False
    return {"status": "ok" if (db_ok and state["predictor"]) else "degraded", "database": db_ok,
            "model_loaded": state["predictor"] is not None, "message": state["error"],
            "version": config.APP_VERSION}


@app.get("/api/model-info", tags=["Model"])
def model_info():
    return require_predictor().metadata


@app.post("/api/predict", response_model=PredictionResult, status_code=201, tags=["Prediction"])
def predict(payload: ApplicantInput, db: Session = Depends(get_db)):
    predictor = require_predictor()
    data = payload.model_dump()
    results = predictor.assess([data])
    row = save_rows(db, [data], results)[0]
    return to_result(row)


@app.post("/api/predict/batch", response_model=BatchResponse, status_code=201, tags=["Prediction"])
def predict_batch(batch: BatchRequest, db: Session = Depends(get_db)):
    predictor = require_predictor()
    data = [a.model_dump() for a in batch.applicants]
    rows = save_rows(db, data, predictor.assess(data))
    summary = {"Low Risk": 0, "Medium Risk": 0, "High Risk": 0}
    for r in rows:
        summary[r.risk_category] += 1
    return {"count": len(rows), "summary": summary, "results": [to_result(r) for r in rows]}


@app.get("/api/analytics", tags=["Analytics"])
def analytics(db: Session = Depends(get_db)):
    total = db.scalar(select(func.count(Application.id))) or 0
    by_cat = dict(db.execute(select(Application.risk_category, func.count(Application.id))
                             .group_by(Application.risk_category)).all())
    avg_prob = db.scalar(select(func.avg(Application.default_probability))) or 0
    avg_score = db.scalar(select(func.avg(Application.risk_score))) or 0
    probs = [p for (p,) in db.execute(select(Application.default_probability)).all()]
    bins = [0] * 10
    for p in probs:
        bins[min(int(p // 10), 9)] += 1
    by_purpose = [{"purpose": k, "count": c, "avg_default_probability": round(a, 2)} for k, c, a in db.execute(
        select(Application.loan_purpose, func.count(Application.id), func.avg(Application.default_probability))
        .group_by(Application.loan_purpose)).all()]
    model_summary = None
    if state["predictor"]:
        md = state["predictor"].metadata
        model_summary = {"best_model": md["best_model"], "calibration": md["calibration_method"],
                         "metrics": md["final_metrics_test"], "trained_at": md["trained_at"]}
    return {"total_applications": total,
            "low_risk": by_cat.get("Low Risk", 0), "medium_risk": by_cat.get("Medium Risk", 0),
            "high_risk": by_cat.get("High Risk", 0), "average_default_probability": round(avg_prob, 2),
            "average_risk_score": round(avg_score, 1), "probability_histogram": bins,
            "by_purpose": by_purpose, "model_summary": model_summary}


@app.get("/api/applications", tags=["Applications"])
def list_applications(skip: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=200),
                      risk_category: Optional[str] = Query(None, pattern="^(Low|Medium|High) Risk$"),
                      db: Session = Depends(get_db)):
    q = select(Application).order_by(Application.id.desc())
    count_q = select(func.count(Application.id))
    if risk_category:
        q = q.where(Application.risk_category == risk_category)
        count_q = count_q.where(Application.risk_category == risk_category)
    rows = db.scalars(q.offset(skip).limit(limit)).all()
    return {"total": db.scalar(count_q) or 0, "items": [
        {"application_id": r.id, "created_at": r.created_at, "applicant_name": r.applicant_name,
         "loan_amount": r.loan_amount, "loan_purpose": r.loan_purpose,
         "default_probability": r.default_probability, "risk_score": r.risk_score,
         "risk_category": r.risk_category} for r in rows]}


@app.get("/api/applications/{application_id}", response_model=PredictionResult, tags=["Applications"])
def get_application(application_id: int, db: Session = Depends(get_db)):
    row = db.get(Application, application_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Application {application_id} not found")
    return to_result(row)
