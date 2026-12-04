"""
drift.py - feature drift monitoring (PSI + Kolmogorov-Smirnov).

Reference distributions are captured from the TRAINING partition at train time
(artifacts/reference_stats.json). A scheduled job compares each new scoring
batch against them.

Alert policy (see report, Phase 4):
  PSI < 0.10            stable
  0.10 <= PSI < 0.25    WARN  - investigate
  PSI >= 0.25 or KS p < 0.01 on a top-5 feature  ->  ALERT + trigger retraining

    python -m src.drift --batch data/new_batch.csv
    python -m src.drift --simulate        # demo: synthetic price-increase drift
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src import data_pipeline as dp

EPS = 1e-6
PSI_WARN, PSI_ALERT, KS_P_ALERT = 0.10, 0.25, 0.01


def build_reference(X_train: pd.DataFrame, bins: int = 10) -> dict:
    ref = {"numeric": {}, "categorical": {}}
    for c in dp.NUMERIC + dp.BINARY_NUMERIC:
        x = X_train[c].dropna().values
        edges = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)))
        counts, _ = np.histogram(x, bins=edges)
        ref["numeric"][c] = {"edges": edges.tolist(),
                             "props": (counts / counts.sum()).tolist(),
                             "sample": np.random.default_rng(0).choice(x, min(2000, len(x)),
                                                                        replace=False).tolist()}
    for c in dp.CATEGORICAL:
        ref["categorical"][c] = X_train[c].value_counts(normalize=True).to_dict()
    return ref


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    e, a = np.clip(expected, EPS, None), np.clip(actual, EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def drift_report(ref: dict, batch: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c, r in ref["numeric"].items():
        x = pd.to_numeric(batch[c], errors="coerce").dropna().values
        edges = np.array(r["edges"]); edges[0], edges[-1] = -np.inf, np.inf
        counts, _ = np.histogram(x, bins=edges)
        p = psi(np.array(r["props"]), counts / max(counts.sum(), 1))
        ks_p = float(ks_2samp(r["sample"], x).pvalue) if len(x) else np.nan
        rows.append((c, "numeric", p, ks_p))
    for c, props in ref["categorical"].items():
        cur = batch[c].value_counts(normalize=True).to_dict()
        cats = set(props) | set(cur)
        p = psi(np.array([props.get(k, 0) for k in cats]), np.array([cur.get(k, 0) for k in cats]))
        rows.append((c, "categorical", p, np.nan))
    df = pd.DataFrame(rows, columns=["feature", "type", "psi", "ks_pvalue"])
    df["status"] = np.where((df.psi >= PSI_ALERT) | (df.ks_pvalue < KS_P_ALERT), "ALERT",
                            np.where(df.psi >= PSI_WARN, "WARN", "ok"))
    return df.sort_values("psi", ascending=False)


def simulate_drifted_batch(n: int = 1000, seed: int = 1) -> pd.DataFrame:
    """Take test-like data and apply a realistic shift: 15 % price rise and a
    marketing push that moves customers onto month-to-month contracts."""
    s = dp.load_splits()
    b = s.X_test.sample(n, replace=True, random_state=seed).copy()
    rng = np.random.default_rng(seed)
    b["MonthlyCharges"] *= 1.15
    flip = rng.random(len(b)) < 0.30
    b.loc[flip, "Contract"] = "Month-to-month"
    b.loc[flip, "tenure"] = rng.integers(0, 6, flip.sum())
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch")
    ap.add_argument("--simulate", action="store_true")
    a = ap.parse_args()
    ref = json.load(open(os.path.join(dp.ROOT, "artifacts", "reference_stats.json")))
    s = dp.load_splits()
    print("== Held-out TEST batch vs training reference (expect: stable) ==")
    print(drift_report(ref, s.X_test).head(6).to_string(index=False))
    if a.simulate or not a.batch:
        print("\n== SIMULATED drifted batch (+15% price, contract mix shift) ==")
        print(drift_report(ref, simulate_drifted_batch()).head(6).to_string(index=False))
    if a.batch:
        print(f"\n== {a.batch} ==")
        print(drift_report(ref, pd.read_csv(a.batch)).to_string(index=False))


if __name__ == "__main__":
    main()
