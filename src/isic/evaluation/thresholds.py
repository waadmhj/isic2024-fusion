"""Threshold-dependent metrics: recall, precision, F1, specificity, confusion matrix.

Model scores are not calibrated probabilities (negatives are down-sampled in training) and
the prevalence is ~0.1%, so a fixed 0.5 cut-off is meaningless. Two operating points:

* best_f1   : the threshold that maximises F1
* screening : the highest threshold that still reaches the target recall (default 90%),
              i.e. how a triage tool would be operated

Thresholds are chosen in a cross-validated way: for fold k the threshold is picked on the
OOF predictions of the other folds and applied to fold k, so the reported numbers are
honest out-of-sample estimates. The pooled ("in-sample") threshold is also reported, as the
value to use when deploying the model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve


def best_f1_threshold(y, s) -> float:
    p, r, thr = precision_recall_curve(y, s)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return float(thr[int(np.argmax(f1))])


def recall_threshold(y, s, target: float = 0.90) -> float:
    fpr, tpr, thr = roc_curve(y, s)
    idx = int(np.searchsorted(tpr, target, side="left"))
    thr = thr[min(idx, len(thr) - 1)]
    return float(min(thr, np.max(s)))  # roc_curve's first threshold is +inf


def confusion(y, s, thr: float) -> dict:
    y = np.asarray(y).astype(int)
    pred = np.asarray(s) >= thr
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    recall = tp / max(tp + fn, 1)
    precision = tp / max(tp + fp, 1)
    return {"recall": recall, "precision": precision,
            "f1": 2 * precision * recall / max(precision + recall, 1e-12),
            "specificity": tn / max(tn + fp, 1), "flagged_pct": 100 * pred.mean(),
            "TP": tp, "FP": fp, "FN": fn, "TN": tn}


RULES = {
    "best_f1": lambda y, s, cfg: best_f1_threshold(y, s),
    "screening": lambda y, s, cfg: recall_threshold(y, s, cfg.evaluation.get("screening_recall", 0.90)),
}


def threshold_table(frame: pd.DataFrame, models: list[str], cfg) -> pd.DataFrame:
    """frame: one row per lesion with target, fold and one score column per model."""
    rows = []
    y_all = frame["target"].to_numpy()
    for m in models:
        s_all = frame[m].to_numpy()
        for rule, pick in RULES.items():
            # cross-validated: threshold from the other folds, applied to this fold
            pred_parts, y_parts = [], []
            for k in sorted(frame["fold"].unique()):
                inner = frame["fold"] != k
                if frame.loc[inner, "target"].nunique() < 2:
                    continue
                thr_k = pick(frame.loc[inner, "target"].to_numpy(), frame.loc[inner, m].to_numpy(), cfg)
                y_parts.append(frame.loc[~inner, "target"].to_numpy())
                pred_parts.append((frame.loc[~inner, m].to_numpy() >= thr_k).astype(float))
            cv = confusion(np.concatenate(y_parts), np.concatenate(pred_parts), 0.5)
            pooled_thr = pick(y_all, s_all, cfg)
            pooled = confusion(y_all, s_all, pooled_thr)
            rows.append({"model": m, "rule": rule, **{k: v for k, v in cv.items()},
                         "threshold (pooled)": pooled_thr, "f1 (pooled, optimistic)": pooled["f1"],
                         "recall (pooled)": pooled["recall"]})
    return pd.DataFrame(rows)


def threshold_curves(y, s, n: int = 200) -> pd.DataFrame:
    """Recall, precision and F1 over a grid of score quantiles (for plotting)."""
    qs = np.unique(np.quantile(s, np.linspace(0.5, 0.99999, n)))
    return pd.DataFrame([{"threshold": t, **confusion(y, s, t)} for t in qs])
