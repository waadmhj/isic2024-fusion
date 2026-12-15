"""Write Kaggle submission files from the stored test predictions."""
from __future__ import annotations

import pandas as pd

from isic.config import Config, Paths
from isic.data import schema
from isic.utils import log, read_table


def write_submissions(cfg: Config) -> None:
    paths = Paths(cfg).ensure()
    order = pd.read_csv(paths.sample_submission)[[schema.ID]]
    available = sorted(p.stem for p in paths.test_preds.glob("*.parquet"))
    for name in available:
        pred = read_table(paths.test_preds / f"{name}.parquet")[[schema.ID, "pred"]]
        sub = order.merge(pred, on=schema.ID, how="left").rename(columns={"pred": schema.TARGET})
        if sub[schema.TARGET].isna().any():
            raise ValueError(f"{name}: {sub[schema.TARGET].isna().sum()} test ids without prediction")
        sub.to_csv(paths.submissions / f"submission_{name}.csv", index=False)
    chosen = cfg.submission.model if cfg.submission.model in available else (available[-1] if available else None)
    if chosen is None:
        raise SystemExit("no test predictions found")
    sub = pd.read_csv(paths.submissions / f"submission_{chosen}.csv")
    sub.to_csv(paths.outputs / "submission.csv", index=False)
    log.info("submission.csv <- %s (%d rows); per-model files in %s", chosen, len(sub), paths.submissions)
