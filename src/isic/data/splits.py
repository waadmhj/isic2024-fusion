"""Patient-grouped cross-validation folds and negative down-sampling."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from isic.data import schema


def assign_folds(df: pd.DataFrame, n_folds: int, seed: int) -> pd.Series:
    """StratifiedGroupKFold: every patient sits in exactly one fold, positives are spread
    evenly. Using one fold assignment for all models makes OOF stacking valid."""
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = np.full(len(df), -1, dtype=int)
    for k, (_, va) in enumerate(sgkf.split(df, df[schema.TARGET], df[schema.PATIENT])):
        folds[va] = k
    return pd.Series(folds, index=df.index, name="fold")


def downsample_negatives(df: pd.DataFrame, ratio: float | None, seed: int) -> pd.DataFrame:
    """Keep every positive and `ratio` negatives per positive (None -> keep everything)."""
    if ratio is None:
        return df
    pos = df[df[schema.TARGET] == 1]
    neg = df[df[schema.TARGET] == 0]
    n_neg = min(len(neg), int(round(max(len(pos), 1) * ratio)))
    neg = neg.sample(n=n_neg, random_state=seed)
    return pd.concat([pos, neg]).sample(frac=1.0, random_state=seed)
