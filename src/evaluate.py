"""
evaluate.py - metric calculations, confusion matrix, PR curves.

Why these metrics (churn, ~26 % positive):
  * PR-AUC (average precision): focuses on the minority class; unlike accuracy
    it is not inflated by the 73 % "No churn" majority.
  * Recall @ Precision >= 0.60: the retention team can only call a limited
    number of customers; we want to catch as many churners as possible while
    keeping at least 60 % of calls on true churners.
  * F1-macro: balanced view of both classes at the operating threshold.
  * ROC-AUC reported for completeness / comparability with the literature.
  * Expected cost: FN (lost customer, ~Rs 8,000 CLV) vs FP (retention offer,
    ~Rs 1,000) - used to pick the operating threshold.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, roc_auc_score,
                             precision_score, recall_score, accuracy_score)

COST_FN = 8000.0   # missed churner: lost margin over expected remaining lifetime
COST_FP = 1000.0   # unnecessary retention discount


def recall_at_precision(y, p, min_precision=0.60) -> float:
    prec, rec, _ = precision_recall_curve(y, p)
    ok = prec >= min_precision
    return float(rec[ok].max()) if ok.any() else 0.0


def expected_cost(y, pred) -> float:
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return float(fn * COST_FN + fp * COST_FP)


def best_threshold(y, p, objective: str = "cost") -> float:
    """Tune the decision threshold on the VALIDATION set only."""
    grid = np.linspace(0.05, 0.95, 91)
    if objective == "cost":
        scores = [-expected_cost(y, (p >= t).astype(int)) for t in grid]
    else:
        scores = [f1_score(y, (p >= t).astype(int)) for t in grid]
    return float(grid[int(np.argmax(scores))])


def full_report(y, p, threshold: float) -> dict:
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "recall_at_p60": recall_at_precision(y, p, 0.60),
        "f1_macro": float(f1_score(y, pred, average="macro")),
        "f1_churn": float(f1_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred)),
        "accuracy": float(accuracy_score(y, pred)),
        "threshold": float(threshold),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "expected_cost_rs": expected_cost(y, pred),
    }


def plot_curves(curves: dict, y, out_path: str):
    """curves: {name: probability array}. Saves a PR-curve figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for name, p in curves.items():
        prec, rec, _ = precision_recall_curve(y, p)
        ax.plot(rec, prec, label=f"{name} (AP={average_precision_score(y, p):.3f})")
    ax.axhline(y.mean(), ls="--", color="grey", label=f"no-skill ({y.mean():.2f})")
    ax.axhline(0.60, ls=":", color="red", lw=1)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curves (test set)")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_confusion(cm: dict, out_path: str, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(m, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, m[i, j], ha="center", va="center",
                    color="white" if m[i, j] > m.max() / 2 else "black", fontsize=13)
    ax.set_xticks([0, 1], ["Pred stay", "Pred churn"])
    ax.set_yticks([0, 1], ["True stay", "True churn"])
    ax.set_title(title, fontsize=10); fig.tight_layout(); fig.savefig(out_path, dpi=160)
    plt.close(fig)
