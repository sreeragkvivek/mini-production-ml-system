"""
train.py - baselines, model fitting, hyper-parameter tuning, threshold
selection and artifact export.

    python -m src.train

Outputs
  artifacts/model.joblib          full sklearn Pipeline (preprocessor + model)
  artifacts/metadata.json         threshold, metrics, versions, feature schema
  artifacts/reference_stats.json  training distributions for drift monitoring
  reports/metrics.json, reports/*.png
"""
from __future__ import annotations

import json
import os
import platform
import time

import joblib
import lightgbm as lgb
import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterSampler, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from src import data_pipeline as dp
from src import evaluate as ev
from src.drift import build_reference
from src.heuristic import heuristic_scores

ART = os.path.join(dp.ROOT, "artifacts")
REP = os.path.join(dp.ROOT, "reports")


def make_lgbm(**params) -> Pipeline:
    clf = lgb.LGBMClassifier(
        objective="binary",
        class_weight="balanced",       # cost-sensitive loss for the 26 % minority
        random_state=dp.SEED, n_jobs=-1, verbose=-1, **params)
    return Pipeline([("prep", dp.build_preprocessor()), ("model", clf)])


def tune_lgbm(X, y, n_iter=20):
    """Random search with 5-fold stratified CV on the TRAIN partition only.
    The preprocessor is inside the Pipeline, so each CV fold re-fits it on its
    own training folds -> no leakage across folds either."""
    space = {"n_estimators": [200, 300, 500, 800],
             "learning_rate": [0.01, 0.02, 0.03, 0.05],
             "num_leaves": [7, 15, 31],
             "min_child_samples": [20, 40, 80],
             "subsample": [0.7, 0.85, 1.0], "subsample_freq": [1],
             "colsample_bytree": [0.6, 0.8, 1.0],
             "reg_lambda": [0.0, 1.0, 5.0]}
    cv = StratifiedKFold(5, shuffle=True, random_state=dp.SEED)
    best, best_score, log = None, -1, []
    for params in ParameterSampler(space, n_iter=n_iter, random_state=dp.SEED):
        score = cross_val_score(make_lgbm(**params), X, y, cv=cv,
                                scoring="average_precision", n_jobs=1).mean()
        log.append({"params": params, "cv_pr_auc": float(score)})
        if score > best_score:
            best, best_score = params, score
    return best, best_score, log


def main():
    os.makedirs(ART, exist_ok=True); os.makedirs(REP, exist_ok=True)
    s = dp.load_splits()
    print(f"train={len(s.y_train)} val={len(s.y_val)} test={len(s.y_test)} "
          f"churn_rate={s.y_train.mean():.3f}")

    results, test_probs = {}, {}

    # ---------------- Baselines ----------------
    dummy = Pipeline([("prep", dp.build_preprocessor()),
                      ("model", DummyClassifier(strategy="prior"))]).fit(s.X_train, s.y_train)
    p_dummy_val = dummy.predict_proba(s.X_val)[:, 1]
    p_dummy = dummy.predict_proba(s.X_test)[:, 1]
    results["dummy_prior"] = ev.full_report(s.y_test, p_dummy, 0.5)

    p_rule_val = heuristic_scores(s.X_val).values
    p_rule = heuristic_scores(s.X_test).values
    thr_rule = ev.best_threshold(s.y_val, p_rule_val)
    results["heuristic_rule"] = ev.full_report(s.y_test, p_rule, thr_rule)
    test_probs["Heuristic rule"] = p_rule

    logreg = Pipeline([("prep", dp.build_preprocessor()),
                       ("model", LogisticRegression(max_iter=2000, class_weight="balanced"))])
    logreg.fit(s.X_train, s.y_train)
    p_lr_val = logreg.predict_proba(s.X_val)[:, 1]
    p_lr = logreg.predict_proba(s.X_test)[:, 1]
    thr_lr = ev.best_threshold(s.y_val, p_lr_val)
    results["logistic_regression"] = ev.full_report(s.y_test, p_lr, thr_lr)
    test_probs["Logistic regression (balanced)"] = p_lr

    # ---------------- Main model ----------------
    t0 = time.time()
    best_params, cv_score, search_log = tune_lgbm(s.X_train, s.y_train)
    model = make_lgbm(**best_params).fit(s.X_train, s.y_train)
    train_time = time.time() - t0
    p_val = model.predict_proba(s.X_val)[:, 1]
    p_test = model.predict_proba(s.X_test)[:, 1]
    thr = ev.best_threshold(s.y_val, p_val, objective="cost")
    results["lightgbm"] = ev.full_report(s.y_test, p_test, thr)
    results["lightgbm"]["val_pr_auc"] = float(ev.average_precision_score(s.y_val, p_val))
    results["lightgbm"]["cv_pr_auc"] = float(cv_score)
    results["lightgbm"]["train_time_s"] = round(train_time, 1)
    test_probs["LightGBM (weighted, tuned)"] = p_test

    # Model selection rule: highest VALIDATION PR-AUC among learned models
    val_ap = {"logistic_regression": ev.average_precision_score(s.y_val, p_lr_val),
              "lightgbm": ev.average_precision_score(s.y_val, p_val)}
    chosen = max(val_ap, key=val_ap.get)
    final, final_thr = (model, thr) if chosen == "lightgbm" else (logreg, thr_lr)
    print("validation PR-AUC:", {k: round(v, 4) for k, v in val_ap.items()}, "->", chosen)

    # ---------------- Artifacts ----------------
    joblib.dump(final, os.path.join(ART, "model.joblib"))
    meta = {
        "model_name": chosen, "model_version": time.strftime("%Y%m%d-%H%M%S"),
        "threshold": final_thr, "threshold_objective": "min expected cost on validation "
        f"(FN=Rs{ev.COST_FN:.0f}, FP=Rs{ev.COST_FP:.0f})",
        "features": dp.FEATURES, "numeric": dp.NUMERIC + dp.BINARY_NUMERIC,
        "categorical": dp.CATEGORICAL, "best_params": best_params,
        "test_metrics": results[chosen], "dataset": dp.DATA_URL,
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "lightgbm": lgb.__version__},
    }
    json.dump(meta, open(os.path.join(ART, "metadata.json"), "w"), indent=2)
    json.dump(build_reference(s.X_train), open(os.path.join(ART, "reference_stats.json"), "w"),
              indent=2)
    json.dump({"results": results, "search_log": search_log},
              open(os.path.join(REP, "metrics.json"), "w"), indent=2, default=float)

    ev.plot_curves(test_probs, s.y_test, os.path.join(REP, "pr_curves.png"))
    ev.plot_confusion(results[chosen]["confusion"], os.path.join(REP, "confusion_matrix.png"),
                      f"{chosen} @ thr={final_thr:.2f} (test)")
    _feature_importance(final, os.path.join(REP, "feature_importance.png"))

    print("\nTEST RESULTS")
    print(f"{'model':22s} {'PR-AUC':>7s} {'ROC':>6s} {'R@P60':>6s} {'F1mac':>6s} {'thr':>5s} {'cost(Rs)':>10s}")
    for k, r in results.items():
        print(f"{k:22s} {r['pr_auc']:7.3f} {r['roc_auc']:6.3f} {r['recall_at_p60']:6.3f} "
              f"{r['f1_macro']:6.3f} {r['threshold']:5.2f} {r['expected_cost_rs']:10,.0f}")


def _feature_importance(pipe, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m = pipe.named_steps["model"]
    names = pipe.named_steps["prep"].get_feature_names_out()
    imp = getattr(m, "feature_importances_", None)
    if imp is None:
        imp = np.abs(m.coef_[0])
    idx = np.argsort(imp)[-12:]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.barh([names[i].split("__")[-1] for i in idx], imp[idx], color="#2b6cb0")
    ax.set_title("Top feature importances (split gain count)")
    fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig)


if __name__ == "__main__":
    main()
