"""Late fusion.

* stacking: the image model's out-of-fold probability becomes one more GBDT feature
  (`img_pred`). Because every model shares the same patient-grouped folds, a training
  row's `img_pred` always comes from a CNN that never saw that row's fold.
* blend: weighted average of percentile ranks of several models; weights chosen on OOF
  pAUC over a coarse simplex grid (reported next to the equal-weight blend, since tuning
  weights on OOF is mildly optimistic).
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from isic.config import Config, Paths
from isic.data import schema
from isic.evaluation.metrics import pauc_above_tpr
from isic.training.common import OOF_KEYS, load_oof, load_test_pred, save_predictions
from isic.training.tabular import run_gbdt
from isic.utils import log, save_json


def run_stack(cfg: Config) -> dict:
    src = cfg.stack.image_source
    oof = load_oof(cfg, src)[[schema.ID, "pred"]].rename(columns={"pred": "img_pred"})
    test = load_test_pred(cfg, src)[[schema.ID, "pred"]].rename(columns={"pred": "img_pred"})
    return run_gbdt(cfg, kinds=[cfg.stack.model], extra_train=oof, extra_test=test, name_prefix="stack_")


def _simplex(n: int, step: float = 0.1):
    ticks = np.round(np.arange(0, 1 + 1e-9, step), 3)
    for w in itertools.product(ticks, repeat=n):
        if abs(sum(w) - 1) < 1e-6:
            yield np.array(w)


def run_blend(cfg: Config, members: list[str] | None = None) -> dict:
    paths = Paths(cfg)
    members = [m for m in (members or cfg.stack.blend_members) if (paths.oof / f"{m}.parquet").exists()]
    if len(members) < 2:
        log.warning("blend needs >= 2 trained members, found %s", members)
        return {}
    oof = None
    for m in members:
        o = load_oof(cfg, m)[OOF_KEYS + ["pred"]].rename(columns={"pred": m})
        oof = o if oof is None else oof.merge(o[[schema.ID, m]], on=schema.ID, how="inner")
    test = None
    for m in members:
        t = load_test_pred(cfg, m)[[schema.ID, "pred"]].rename(columns={"pred": m})
        test = t if test is None else test.merge(t, on=schema.ID, how="inner")

    r_oof = oof[members].rank(pct=True).to_numpy()
    r_test = test[members].rank(pct=True).to_numpy()
    y = oof[schema.TARGET].to_numpy()
    scores = [(pauc_above_tpr(y, r_oof @ w, cfg.evaluation.min_tpr), w) for w in _simplex(len(members))]
    best_score, best_w = max(scores, key=lambda t: t[0])
    equal = pauc_above_tpr(y, r_oof.mean(axis=1), cfg.evaluation.min_tpr)
    weights = dict(zip(members, best_w.round(2).tolist()))
    log.info("blend weights %s -> OOF pAUC %.4f (equal weights: %.4f)", weights, best_score, equal)
    save_json({"members": members, "weights": weights, "pAUC_tuned": best_score, "pAUC_equal": equal},
              paths.reports / "blend_weights.json")
    out = oof[OOF_KEYS].copy()
    out["pred"] = r_oof @ best_w
    out_test = pd.DataFrame({schema.ID: test[schema.ID], "pred": r_test @ best_w})
    return {"blend": save_predictions(cfg, "blend", out, out_test)}
