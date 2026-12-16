"""Cleaning of the raw metadata and the fold-safe tabular transformer for neural nets."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from isic.data import schema

MISSING = "missing"


def clean_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Type fixes and normalisation that need no statistics (safe before splitting)."""
    df = df.copy()
    for c in schema.NUMERIC_RAW:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    if "age_approx" in df:
        df["age_approx"] = df["age_approx"].where(df["age_approx"].between(0, 110))
    for c in ("clin_size_long_diam_mm", "tbp_lv_areaMM2", "tbp_lv_perimeterMM", "tbp_lv_minorAxisMM"):
        if c in df:
            df[c] = df[c].where(df[c] >= 0)
    for c in schema.CATEGORICAL_RAW:
        if c in df:
            s = df[c].astype("string").str.strip().str.lower()
            df[c] = s.fillna(MISSING).replace({"": MISSING, "nan": MISSING}).astype(str)
    if "sex" in df:
        df["sex"] = df["sex"].where(df["sex"].isin(["male", "female"]), MISSING)
    drop = [c for c in schema.NON_INFORMATIVE if c in df]
    return df.drop(columns=drop)


class TabularTransformer:
    """Turns engineered features into dense float/int arrays for the fusion network.

    Fit on the training fold only: medians, clipping quantiles, scaling statistics and
    category vocabularies never see validation or test rows.
    """

    def __init__(self, num_cols: list[str], cat_cols: list[str], clip_q: float = 0.005):
        self.num_cols, self.cat_cols, self.clip_q = list(num_cols), list(cat_cols), clip_q

    def fit(self, df: pd.DataFrame) -> "TabularTransformer":
        x = df[self.num_cols].astype("float64").replace([np.inf, -np.inf], np.nan)
        self.medians = x.median().fillna(0.0)
        self.missing_cols = [c for c in self.num_cols if x[c].isna().any()]
        xi = x.fillna(self.medians)
        self.lo, self.hi = xi.quantile(self.clip_q), xi.quantile(1 - self.clip_q)
        xc = xi.clip(self.lo, self.hi, axis=1)
        self.mean, self.std = xc.mean(), xc.std().replace(0, 1.0).fillna(1.0)
        self.vocab = {c: {v: i + 1 for i, v in enumerate(sorted(df[c].astype(str).unique()))}
                      for c in self.cat_cols}  # 0 = unseen
        return self

    @property
    def num_feature_names(self) -> list[str]:
        return self.num_cols + [f"{c}__missing" for c in self.missing_cols]

    @property
    def cardinalities(self) -> list[int]:
        return [len(self.vocab[c]) + 1 for c in self.cat_cols]

    def transform(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        x = df[self.num_cols].astype("float64").replace([np.inf, -np.inf], np.nan)
        miss = x[self.missing_cols].isna().to_numpy(dtype=np.float32)
        xs = ((x.fillna(self.medians).clip(self.lo, self.hi, axis=1) - self.mean) / self.std)
        x_num = np.concatenate([xs.to_numpy(dtype=np.float32), miss], axis=1)
        x_cat = np.stack([df[c].astype(str).map(self.vocab[c]).fillna(0).to_numpy(dtype=np.int64)
                          for c in self.cat_cols], axis=1) if self.cat_cols else np.zeros((len(df), 0), np.int64)
        return x_num, x_cat

    def save(self, path: str | Path) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str | Path) -> "TabularTransformer":
        with open(path, "rb") as f:
            return pickle.load(f)
