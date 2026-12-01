"""API tests. Needs a trained model.  Run:  python -m pytest -q"""
import os
import tempfile

os.environ["LOANGUARD_DB"] = os.path.join(tempfile.mkdtemp(), "test.db")

import pytest
from fastapi.testclient import TestClient

import config
from app.main import app
from tests.test_scoring import HIGH, LOW

pytestmark = pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="train the model first")


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_predict_and_fetch(client):
    r = client.post("/api/predict", json=HIGH)
    assert r.status_code == 201
    body = r.json()
    assert 0 <= body["default_probability"] <= 100
    assert abs(body["default_probability"] + body["repayment_probability"] - 100) < 0.05
    again = client.get(f"/api/applications/{body['application_id']}")
    assert again.status_code == 200 and again.json()["risk_score"] == body["risk_score"]


def test_validation_error(client):
    bad = dict(LOW, age=5)
    assert client.post("/api/predict", json=bad).status_code == 422


def test_not_found(client):
    assert client.get("/api/applications/999999").status_code == 404


def test_batch_and_analytics(client):
    r = client.post("/api/predict/batch", json={"applicants": [LOW, HIGH]})
    assert r.status_code == 201 and r.json()["count"] == 2
    a = client.get("/api/analytics").json()
    assert a["total_applications"] >= 2


def test_model_info_and_home(client):
    assert client.get("/api/model-info").status_code == 200
    assert client.get("/").status_code == 200
