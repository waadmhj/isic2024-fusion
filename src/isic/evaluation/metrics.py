"""Metrics for an extremely imbalanced lesion-triage problem."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import auc, average_precision_score, brier_score_loss, roc_auc_score, roc_curve


def pauc_above_tpr(y_true, y_score, min_tpr: float = 0.80) -> float:
    """Official ISIC 2024 metric: partial ROC-AUC over the region TPR >= min_tpr.

    Computed, as in the competition code, by flipping labels and scores so the region
    becomes FPR <= 1 - min_tpr. Range [0, 1 - min_tpr] = [0, 0.2]; a random model gets
    (1 - min_tpr)^2 / 2 = 0.02.
    """
    y_true = np.asarray(y_true)
    v_gt = np.abs(y_true - 1)
    v_pred = -1.0 * np.asarray(y_score, dtype=float)
    max_fpr = abs(1 - min_tpr)
    fpr, tpr, _ = roc_curve(v_gt, v_pred)
    stop = np.searchsorted(fpr, max_fpr, "right")
    x_interp = [fpr[stop - 1], fpr[stop]]
    y_interp = [tpr[stop - 1], tpr[stop]]
    tpr = np.append(tpr[:stop], np.interp(max_fpr, x_interp, y_interp))
    fpr = np.append(fpr[:stop], max_fpr)
    return float(auc(fpr, tpr))


def specificity_at_sensitivity(y_true, y_score, sensitivity: float) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    idx = np.searchsorted(tpr, sensitivity, side="left")
    return float(1 - fpr[min(idx, len(fpr) - 1)])


def sensitivity_at_specificity(y_true, y_score, specificity: float) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    ok = fpr <= 1 - specificity
    return float(tpr[ok].max()) if ok.any() else 0.0


def topk_patient_sensitivity(df: pd.DataFrame, score_col: str = "pred", k: int = 15) -> float:
    """Share of malignant lesions that rank in the top-k of their own patient
    (the ISIC 2024 secondary metric: would the lesion reach a dermatologist's shortlist?)."""
    ranks = df.groupby("patient_id")[score_col].rank(ascending=False, method="first")
    pos = df["target"] == 1
    return float((ranks[pos] <= k).mean()) if pos.any() else float("nan")


def all_metrics(df: pd.DataFrame, score_col: str = "pred", min_tpr: float = 0.8, top_k: int = 15) -> dict:
    y, s = df["target"].to_numpy(), df[score_col].to_numpy()
    out = {
        "pAUC@80TPR": pauc_above_tpr(y, s, min_tpr),
        "ROC_AUC": float(roc_auc_score(y, s)),
        "PR_AUC": float(average_precision_score(y, s)),
        "spec@sens90": specificity_at_sensitivity(y, s, 0.90),
        "spec@sens95": specificity_at_sensitivity(y, s, 0.95),
        "sens@spec90": sensitivity_at_specificity(y, s, 0.90),
        f"top{top_k}_patient_sens": topk_patient_sensitivity(df, score_col, top_k),
        "n": int(len(y)), "n_pos": int(y.sum()),
    }
    if s.min() >= 0 and s.max() <= 1:
        out["brier"] = float(brier_score_loss(y, s))
    return out


def bootstrap_ci(df: pd.DataFrame, score_col: str = "pred", n_boot: int = 1000, min_tpr: float = 0.8,
                 seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Patient-level (cluster) bootstrap CI of pAUC: resample whole patients."""
    rng = np.random.default_rng(seed)
    df = df.reset_index(drop=True)
    groups = list(df.groupby("patient_id").indices.values())  # row positions per patient
    y, s = df["target"].to_numpy(), df[score_col].to_numpy()
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), size=len(groups))
        rows = np.concatenate([groups[p] for p in pick])
        yb = y[rows]
        if yb.min() == yb.max():
            continue
        vals.append(pauc_above_tpr(yb, s[rows], min_tpr))
    if not vals:
        return float("nan"), float("nan")
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))
