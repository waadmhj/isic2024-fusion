import numpy as np
import pandas as pd
import pytest

from isic.config import REPO_ROOT, load_config
from isic.evaluation.thresholds import best_f1_threshold, confusion, recall_threshold, threshold_table


def test_confusion_counts():
    c = confusion([1, 1, 0, 0, 0], [0.9, 0.2, 0.8, 0.1, 0.0], 0.5)
    assert (c["TP"], c["FN"], c["FP"], c["TN"]) == (1, 1, 1, 2)
    assert c["recall"] == 0.5 and c["precision"] == 0.5 and c["f1"] == pytest.approx(0.5)


def test_recall_threshold_reaches_target():
    rng = np.random.default_rng(0)
    y = (rng.random(20000) < 0.01).astype(int)
    s = y * 1.5 + rng.normal(0, 1, len(y))
    thr = recall_threshold(y, s, 0.9)
    assert confusion(y, s, thr)["recall"] >= 0.9
    assert confusion(y, s, best_f1_threshold(y, s))["f1"] > 0


def test_threshold_table_cross_validated():
    rng = np.random.default_rng(1)
    n = 6000
    df = pd.DataFrame({"target": (rng.random(n) < 0.02).astype(int), "fold": rng.integers(0, 3, n)})
    df["m"] = df["target"] + rng.normal(0, 0.7, n)
    cfg = load_config(REPO_ROOT / "configs" / "smoke.yaml")
    tab = threshold_table(df, ["m"], cfg)
    assert set(tab["rule"]) == {"best_f1", "screening"}
    assert (tab[["TP", "FP", "FN", "TN"]].sum(axis=1) == n).all()
    assert tab.set_index("rule").loc["screening", "recall"] > 0.8
