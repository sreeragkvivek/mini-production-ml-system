"""Basic unit tests for schemas and inference integrity.   pytest -q"""
import json
import os

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient

from serving.app import app
from src import data_pipeline as dp

client = TestClient(app)
GOOD = {"gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
        "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
        "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 95.5, "TotalCharges": 190.0}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"]


def test_predict_valid_and_in_range():
    r = client.post("/predict", json={"customers": [GOOD]})
    assert r.status_code == 200
    p = r.json()["predictions"][0]
    assert 0.0 <= p["churn_probability"] <= 1.0 and p["fallback"] is False


def test_high_risk_profile_scores_higher_than_low_risk():
    low = {**GOOD, "tenure": 70, "Contract": "Two year", "InternetService": "DSL",
           "PaymentMethod": "Credit card (automatic)", "MonthlyCharges": 55.0,
           "TotalCharges": 3800.0}
    ps = client.post("/predict", json={"customers": [GOOD, low]}).json()["predictions"]
    assert ps[0]["churn_probability"] > ps[1]["churn_probability"]


@pytest.mark.parametrize("bad", [
    {**GOOD, "Contract": "Weekly"},
    {**GOOD, "tenure": -1},
    {**GOOD, "MonthlyCharges": "abc"},
    {k: v for k, v in GOOD.items() if k != "tenure"},
    {**GOOD, "extra": 1},
])
def test_malformed_rejected_422(bad):
    assert client.post("/predict", json={"customers": [bad]}).status_code == 422


def test_missing_optional_and_unseen_category_still_scored():
    r = client.post("/predict", json={"customers": [{**GOOD, "TotalCharges": None,
                                                     "PaymentMethod": "UPI AutoPay"}]})
    assert r.status_code == 200 and r.json()["predictions"][0]["fallback"] is False


def test_artifact_matches_offline_scores():
    """Service output == offline pipeline output (no train/serve skew)."""
    model = joblib.load(os.path.join(dp.ROOT, "artifacts", "model.joblib"))
    import pandas as pd
    offline = model.predict_proba(pd.DataFrame([GOOD]))[:, 1][0]
    online = client.post("/predict", json={"customers": [GOOD]}).json()["predictions"][0]
    assert abs(offline - online["churn_probability"]) < 1e-3


def test_threshold_in_metadata():
    meta = json.load(open(os.path.join(dp.ROOT, "artifacts", "metadata.json")))
    assert 0 < meta["threshold"] < 1
