"""
benchmark.py - empirical latency / throughput profiling (ablation experiment).

1. Starts the FastAPI service with uvicorn (or targets --url).
2. Fires N single-record requests sequentially -> p50/p95/p99 latency.
3. Fires N requests with C concurrent workers -> throughput under load.
4. Times payload sizes 1/10/100/1000 records per call.
5. Times the batch CLI -> records/sec.
6. Edge-case robustness: malformed payloads, missing values, unseen category.

    python -m serving.benchmark --n 300 --concurrency 8
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np
import pandas as pd

from src import data_pipeline as dp

ROOT = dp.ROOT


def pct(a, q):
    return float(np.percentile(a, q))


def sample_customers(n):
    s = dp.load_splits()
    X = s.X_test.sample(n, replace=True, random_state=0).copy()
    X["TotalCharges"] = X["TotalCharges"].astype(object).where(X["TotalCharges"].notna(), None)
    return X.to_dict(orient="records")


def wait_up(url, timeout=30):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if httpx.get(url + "/health", timeout=1).status_code == 200:
                return True
        except Exception:
            time.sleep(0.3)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=None)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--concurrency", type=int, default=8)
    a = ap.parse_args()

    proc = None
    url = a.url or "http://127.0.0.1:8765"
    if a.url is None:
        proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "serving.app:app",
                                 "--port", "8765", "--log-level", "warning"], cwd=ROOT)
        assert wait_up(url), "server did not start"
    out = {}
    try:
        cust = sample_customers(a.n)
        cli = httpx.Client(timeout=10)
        for c in cust[:20]:  # warm-up
            cli.post(url + "/predict", json={"customers": [c]})

        # ---- sequential single-record latency (client-observed, end-to-end)
        lat, server = [], []
        for c in cust:
            t0 = time.perf_counter()
            r = cli.post(url + "/predict", json={"customers": [c]})
            lat.append((time.perf_counter() - t0) * 1000)
            server.append(r.json()["latency_ms"])
        out["sequential"] = {"n": len(lat), "p50_ms": pct(lat, 50), "p95_ms": pct(lat, 95),
                             "p99_ms": pct(lat, 99), "mean_ms": statistics.mean(lat),
                             "server_model_p50_ms": pct(server, 50),
                             "server_model_p99_ms": pct(server, 99)}

        # ---- concurrent load
        def one(c):
            t0 = time.perf_counter()
            httpx.post(url + "/predict", json={"customers": [c]}, timeout=10)
            return (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        with ThreadPoolExecutor(a.concurrency) as ex:
            clat = list(ex.map(one, cust))
        wall = time.perf_counter() - t0
        out["concurrent"] = {"n": len(clat), "workers": a.concurrency,
                             "p50_ms": pct(clat, 50), "p95_ms": pct(clat, 95),
                             "p99_ms": pct(clat, 99), "req_per_sec": len(clat) / wall}

        # ---- payload-size ablation
        sizes = {}
        for k in [1, 10, 100, 1000]:
            ts = []
            for _ in range(10):
                t0 = time.perf_counter()
                cli.post(url + "/predict", json={"customers": (cust * 4)[:k]})
                ts.append((time.perf_counter() - t0) * 1000)
            sizes[k] = {"p50_ms": pct(ts, 50), "records_per_sec": k / (pct(ts, 50) / 1000)}
        out["payload_size"] = sizes

        # ---- robustness / edge cases
        good = dict(cust[0])
        cases = {
            "missing_TotalCharges": {**good, "TotalCharges": None},
            "unseen_payment_method": {**good, "PaymentMethod": "UPI AutoPay"},
            "extreme_monthly_charges": {**good, "MonthlyCharges": 9999.0},
            "invalid_contract_value": {**good, "Contract": "Weekly"},
            "negative_tenure": {**good, "tenure": -5},
            "missing_required_field": {k: v for k, v in good.items() if k != "tenure"},
            "unknown_extra_field": {**good, "hacker": 1},
            "string_for_number": {**good, "MonthlyCharges": "abc"},
        }
        rob = {}
        for name, payload in cases.items():
            r = cli.post(url + "/predict", json={"customers": [payload]})
            body = r.json()
            rob[name] = {"status": r.status_code,
                         "result": (body["predictions"][0] if r.status_code == 200
                                    else body["detail"][0]["msg"])}
        out["robustness"] = rob
    finally:
        if proc:
            proc.terminate(); proc.wait()

    # ---- batch path throughput
    big = pd.concat([pd.read_csv(dp.DATA_PATH)] * 15, ignore_index=True)  # ~105k rows
    tmp = os.path.join(ROOT, "data", "_bench_batch.csv"); big.to_csv(tmp, index=False)
    from serving.predict_batch import run
    out["batch_cli"] = run(tmp, os.path.join(ROOT, "data", "_bench_scored.csv"),
                           os.path.join(ROOT, "artifacts"))
    for f in ["_bench_batch.csv", "_bench_scored.csv"]:
        os.remove(os.path.join(ROOT, "data", f))

    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "reports", "benchmark.json"), "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
