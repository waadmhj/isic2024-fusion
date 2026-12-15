"""Shared helpers for training stages: OOF/test prediction files and summaries."""
from __future__ import annotations

import pandas as pd

from isic.config import Config, Paths
from isic.data import schema
from isic.evaluation.metrics import all_metrics
from isic.utils import log, read_table, save_json, write_table

OOF_KEYS = [schema.ID, schema.PATIENT, "fold", schema.TARGET]


def save_predictions(cfg: Config, name: str, oof: pd.DataFrame, test: pd.DataFrame | None) -> dict:
    paths = Paths(cfg).ensure()
    write_table(oof, paths.oof / f"{name}.parquet")
    if test is not None:
        write_table(test, paths.test_preds / f"{name}.parquet")
    m = all_metrics(oof, "pred", cfg.evaluation.min_tpr, cfg.evaluation.top_k)
    per_fold = {int(f): all_metrics(g, "pred", cfg.evaluation.min_tpr)["pAUC@80TPR"]
                for f, g in oof.groupby("fold") if g[schema.TARGET].nunique() == 2}
    m["pAUC_per_fold"] = per_fold
    save_json(m, paths.reports / f"metrics_{name}.json")
    log.info("[%s] OOF pAUC=%.4f  AUC=%.4f  PR-AUC=%.4f  (n=%d, pos=%d)  per-fold=%s", name,
             m["pAUC@80TPR"], m["ROC_AUC"], m["PR_AUC"], m["n"], m["n_pos"],
             {k: round(v, 4) for k, v in per_fold.items()})
    return m


def load_oof(cfg: Config, name: str) -> pd.DataFrame:
    return read_table(Paths(cfg).oof / f"{name}.parquet")


def load_test_pred(cfg: Config, name: str) -> pd.DataFrame:
    return read_table(Paths(cfg).test_preds / f"{name}.parquet")
