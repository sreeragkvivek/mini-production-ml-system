"""
heuristic.py - interpretable rule-based churn score.

Used twice:
  1. as the BASELINE the ML model must beat (train.py), and
  2. as the FALLBACK scorer when the ML model cannot score a request
     (serving/app.py) - graceful degradation instead of a 500 error.

Rule (from domain knowledge + EDA): month-to-month contracts, short tenure,
fibre internet and electronic-check payment are the classic churn signals.
"""
from __future__ import annotations

import pandas as pd


def heuristic_score(row: dict) -> float:
    s = 0.10
    if row.get("Contract") == "Month-to-month":
        s += 0.30
    tenure = row.get("tenure")
    if tenure is not None and tenure == tenure and tenure < 12:  # tenure==tenure filters NaN
        s += 0.20
    if row.get("InternetService") == "Fiber optic":
        s += 0.15
    if row.get("PaymentMethod") == "Electronic check":
        s += 0.15
    return min(s, 0.95)


def heuristic_scores(df: pd.DataFrame) -> pd.Series:
    return df.apply(lambda r: heuristic_score(r.to_dict()), axis=1)
