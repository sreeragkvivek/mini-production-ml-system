# Mini Production ML System — Customer Churn Prediction

End-to-end, production-style ML system for **Option A: Customer Churn Prediction** (imbalanced binary classification), built for the BITS Pilani WILP *ML Model Engineering* assignment.

* Leak-free preprocessing (everything fitted inside an sklearn `Pipeline` on the training partition only)
* Baselines (prior, heuristic rule, logistic regression) vs **class-weighted, tuned LightGBM**
* Cost-based threshold tuning on the validation set; PR-AUC / Recall@Precision / F1-macro evaluation
* Serialized artifact (`joblib`) + metadata
* **Online path:** FastAPI `/health` and `/predict` with Pydantic validation and a heuristic fallback
* **Batch path:** `predict_batch.py` CLI
* Latency/throughput benchmark (p50/p95/p99), robustness checks, PSI + KS drift monitoring, unit tests

## Dataset

IBM Telco Customer Churn — 7,043 customers, 19 features, 26.5 % churners.
Source: <https://github.com/IBM/telco-customer-churn-on-icp4d> (also on Kaggle as `blastchar/telco-customer-churn`).
A copy is in `data/`; `src/data_pipeline.py` re-downloads it automatically if missing.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.data_pipeline          # check splits (60/20/20 stratified)
python -m src.train                  # baselines + tuning + artifacts + reports (~30 s)
pytest -q                            # 11 schema / inference-integrity tests
```

### Online inference (FastAPI)

```bash
uvicorn serving.app:app --port 8000          # add --workers 4 for multi-core serving

curl http://localhost:8000/health

curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "customers": [{
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
    "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 95.5, "TotalCharges": 190.0
  }]
}'
```

Interactive docs: <http://localhost:8000/docs>

### Batch scoring

```bash
python -m serving.predict_batch --input data/sample_batch.csv --output scored.csv
```

### Profiling & monitoring

```bash
python -m serving.benchmark --n 300 --concurrency 8   # writes reports/benchmark.json
python -m src.drift --simulate                        # PSI/KS drift report
python -m src.drift --batch path/to/new_batch.csv
```

## Repository layout

```
mini-production-ml-system/
├── README.md
├── requirements.txt          pinned dependencies
├── data/                     dataset + sample_batch.csv (auto-fetch in data_pipeline.py)
├── artifacts/                model.joblib, metadata.json, reference_stats.json
├── src/
│   ├── data_pipeline.py      ingestion, cleaning, leak-free split, preprocessor
│   ├── heuristic.py          rule baseline + serving fallback
│   ├── train.py              baselines, tuning, threshold, export
│   ├── evaluate.py           PR-AUC, Recall@P, F1-macro, cost, plots
│   └── drift.py              PSI + KS drift monitoring
├── serving/
│   ├── app.py                FastAPI service
│   ├── schemas.py            Pydantic schemas
│   ├── predict_batch.py      batch CLI
│   └── benchmark.py          latency / throughput profiling
├── reports/                  metrics.json, benchmark.json, figures
└── tests/test_service.py
```

## Results (held-out test set, n = 1,409)

| Model | PR-AUC | ROC-AUC | Recall@P≥0.60 | F1-macro | Expected cost (Rs) |
|---|---|---|---|---|---|
| Dummy (prior) | 0.265 | 0.500 | 0.000 | 0.423 | 29.9 L |
| Heuristic rule | 0.556 | 0.815 | 0.409 | 0.512 | 7.6 L |
| Logistic regression (balanced) | 0.633 | 0.843 | 0.623 | 0.559 | 6.9 L |
| **LightGBM (weighted, tuned)** | **0.659** | **0.849** | **0.695** | **0.634** | **6.9 L** |

Serving (1 uvicorn worker, 2 vCPU): p50 7.9 ms · p95 8.5 ms · p99 9.0 ms per single-record request; batch CLI ≈ 74,000 records/s.
