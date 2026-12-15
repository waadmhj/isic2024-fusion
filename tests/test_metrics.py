import numpy as np
import pandas as pd
import pytest

from isic.evaluation.metrics import (all_metrics, bootstrap_ci, pauc_above_tpr,
                                     specificity_at_sensitivity, topk_patient_sensitivity)


def test_pauc_bounds():
    y = np.array([0] * 900 + [1] * 100)
    assert pauc_above_tpr(y, y.astype(float)) == pytest.approx(0.2)
    assert pauc_above_tpr(y, -y.astype(float)) == pytest.approx(0.0, abs=1e-9)


def test_pauc_random_is_002():
    rng = np.random.default_rng(0)
    y = rng.random(200_000) < 0.05
    assert pauc_above_tpr(y.astype(int), rng.random(len(y))) == pytest.approx(0.02, abs=0.002)


def test_pauc_rank_invariant():
    rng = np.random.default_rng(1)
    y = (rng.random(5000) < 0.1).astype(int)
    s = y + rng.normal(0, 1, len(y))
    assert pauc_above_tpr(y, s) == pytest.approx(pauc_above_tpr(y, 1 / (1 + np.exp(-3 * s))))


def test_specificity_at_sensitivity_perfect():
    y = np.array([0, 0, 0, 1, 1])
    assert specificity_at_sensitivity(y, np.array([0.1, 0.2, 0.3, 0.8, 0.9]), 0.9) == 1.0


def test_topk_patient_sensitivity():
    df = pd.DataFrame({"patient_id": ["a"] * 3 + ["b"] * 3, "target": [1, 0, 0, 0, 0, 1],
                       "pred": [0.9, 0.1, 0.2, 0.9, 0.8, 0.1]})
    assert topk_patient_sensitivity(df, k=1) == 0.5
    assert topk_patient_sensitivity(df, k=3) == 1.0


def test_all_metrics_and_bootstrap():
    rng = np.random.default_rng(2)
    n = 3000
    df = pd.DataFrame({"patient_id": rng.integers(0, 60, n).astype(str),
                       "target": (rng.random(n) < 0.05).astype(int)})
    df["pred"] = np.clip(df["target"] * 0.5 + rng.random(n) * 0.6, 0, 1)
    m = all_metrics(df)
    assert 0.02 < m["pAUC@80TPR"] <= 0.2 and 0.5 < m["ROC_AUC"] <= 1
    lo, hi = bootstrap_ci(df, n_boot=50)
    assert lo <= m["pAUC@80TPR"] <= hi
