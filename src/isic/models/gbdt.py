"""Gradient-boosted tree models on the engineered tabular features."""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_matrix(df: pd.DataFrame, num_cols: list[str], cat_cols: list[str], categories: dict,
                kind: str) -> pd.DataFrame:
    x = df[num_cols].astype("float32").copy()
    for c in cat_cols:
        if kind == "cat":
            x[c] = df[c].astype(str)
        else:  # lightgbm / xgboost: pandas categorical with a fixed vocabulary
            x[c] = pd.Categorical(df[c].astype(str), categories=categories[c])
    return x


def build_model(kind: str, params: dict, seed: int, cat_cols: list[str]):
    params = dict(params)
    if kind == "lgbm":
        import lightgbm as lgb

        return lgb.LGBMClassifier(random_state=seed, **params)
    if kind == "xgb":
        import xgboost as xgb

        return xgb.XGBClassifier(random_state=seed, enable_categorical=True, eval_metric="auc", **params)
    if kind == "cat":
        from catboost import CatBoostClassifier

        return CatBoostClassifier(random_seed=seed, cat_features=cat_cols, allow_writing_files=False, **params)
    raise ValueError(f"unknown GBDT kind {kind}")


def predict(model, x: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(x)[:, 1]


def feature_importance(model, kind: str, columns: list[str]) -> pd.Series:
    if kind == "lgbm":
        imp = model.booster_.feature_importance(importance_type="gain")
    elif kind == "xgb":
        score = model.get_booster().get_score(importance_type="gain")
        imp = [score.get(c, 0.0) for c in columns]
    else:
        imp = model.get_feature_importance()
    return pd.Series(np.asarray(imp, dtype=float), index=columns)
