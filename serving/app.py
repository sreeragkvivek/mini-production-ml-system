"""
app.py - FastAPI online inference service.

    uvicorn serving.app:app --host 0.0.0.0 --port 8000

Endpoints
  GET  /health    liveness + model metadata
  POST /predict   1..1000 customers per call, schema-validated

Graceful degradation: if the model artifact failed to load or scoring raises,
the service answers with the interpretable heuristic score and marks each
prediction `fallback: true` (logged as an error) instead of returning HTTP 500.
"""
from __future__ import annotations

import json
import logging
import os
import time

import joblib
import pandas as pd
from fastapi import FastAPI

from serving.schemas import Prediction, PredictRequest, PredictResponse
from src.heuristic import heuristic_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = os.environ.get("ARTIFACT_DIR", os.path.join(ROOT, "artifacts"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("churn-api")

app = FastAPI(title="Churn Prediction Service", version="1.0")

MODEL, META = None, {"model_version": "unavailable", "threshold": 0.5}
try:
    MODEL = joblib.load(os.path.join(ART, "model.joblib"))
    META = json.load(open(os.path.join(ART, "metadata.json")))
    log.info("loaded model %s thr=%.2f", META["model_version"], META["threshold"])
except Exception as e:  # service still starts -> heuristic fallback
    log.error("model load failed, running in FALLBACK mode: %s", e)


@app.get("/health")
def health():
    return {"status": "ok" if MODEL is not None else "degraded",
            "model_loaded": MODEL is not None,
            "model_name": META.get("model_name"),
            "model_version": META.get("model_version"),
            "threshold": META.get("threshold")}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    t0 = time.perf_counter()
    thr = float(META.get("threshold", 0.5))
    rows = [c.model_dump() for c in req.customers]
    try:
        if MODEL is None:
            raise RuntimeError("model not loaded")
        probs = MODEL.predict_proba(pd.DataFrame(rows))[:, 1]
        preds = [Prediction(churn_probability=round(float(p), 4), churn=bool(p >= thr))
                 for p in probs]
    except Exception as e:
        log.error("scoring failed, using heuristic fallback: %s", e)
        preds = []
        for r in rows:
            p = round(heuristic_score(r), 4)
            preds.append(Prediction(churn_probability=p, churn=p >= 0.5, fallback=True))
    ms = (time.perf_counter() - t0) * 1000
    log.info("scored n=%d in %.2f ms", len(rows), ms)
    return PredictResponse(model_version=META.get("model_version", "unavailable"),
                           threshold=thr, predictions=preds, latency_ms=round(ms, 3))
