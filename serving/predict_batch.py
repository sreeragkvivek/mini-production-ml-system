"""
predict_batch.py - production-style batch scoring CLI (the offline path).

    python -m serving.predict_batch --input data/sample_batch.csv --output scored.csv

* Reads unseen records, validates required columns, scores vectorised,
  writes customerID + probability + decision, logs status and throughput.
* Rows that fail coercion are scored with the heuristic and flagged.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time

import joblib
import numpy as np
import pandas as pd

from src import data_pipeline as dp
from src.heuristic import heuristic_scores

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("batch")


def run(inp: str, out: str, art: str) -> dict:
    t0 = time.perf_counter()
    model = joblib.load(os.path.join(art, "model.joblib"))
    meta = json.load(open(os.path.join(art, "metadata.json")))
    df = pd.read_csv(inp)
    missing = [c for c in dp.FEATURES if c not in df.columns]
    if missing:
        raise SystemExit(f"input missing required columns: {missing}")
    if "customerID" not in df:
        df["customerID"] = [f"row_{i}" for i in range(len(df))]
    X = dp.clean(df, dedupe=False)[dp.FEATURES].reset_index(drop=True)
    # rows with unusable numerics -> fallback
    bad = X[["tenure", "MonthlyCharges"]].isna().any(axis=1).values
    p = np.empty(len(X))
    if (~bad).any():
        p[~bad] = model.predict_proba(X[~bad])[:, 1]
    if bad.any():
        p[bad] = heuristic_scores(X[bad]).values
        log.warning("%d rows scored with heuristic fallback", int(bad.sum()))
    res = pd.DataFrame({"customerID": df["customerID"], "churn_probability": p.round(4),
                        "churn": p >= meta["threshold"], "fallback": bad,
                        "model_version": meta["model_version"]})
    res.to_csv(out, index=False)
    dt = time.perf_counter() - t0
    stats = {"rows": len(res), "seconds": round(dt, 3),
             "records_per_sec": round(len(res) / dt, 1), "flagged_churn": int(res.churn.sum())}
    log.info("batch done %s -> %s %s", inp, out, stats)
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default="scored.csv")
    ap.add_argument("--artifacts", default=os.path.join(dp.ROOT, "artifacts"))
    a = ap.parse_args()
    run(a.input, a.output, a.artifacts)
