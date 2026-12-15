"""Train the GBDT family with patient-grouped CV, seed bagging and negative down-sampling."""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

from isic.config import Config, Paths
from isic.data import schema
from isic.data.splits import downsample_negatives
from isic.models import gbdt
from isic.training.common import OOF_KEYS, save_predictions
from isic.utils import load_json, log, read_table, timer


def run_gbdt(cfg: Config, kinds: list[str] | None = None, extra_train: pd.DataFrame | None = None,
             extra_test: pd.DataFrame | None = None, name_prefix: str = "") -> dict:
    """Train each GBDT kind. `extra_train`/`extra_test` add columns (e.g. an image score for
    stacking); training rows are then restricted to those present in `extra_train`."""
    paths = Paths(cfg).ensure()
    spec = load_json(paths.feature_spec)
    df = read_table(paths.train_table)
    test = read_table(paths.test_table)
    num_cols, cat_cols = list(spec["numeric"]), list(spec["categorical"])
    if extra_train is not None:
        extra_cols = [c for c in extra_train.columns if c != schema.ID]
        df = df.merge(extra_train, on=schema.ID, how="inner")
        test = test.merge(extra_test, on=schema.ID, how="left")
        num_cols += extra_cols
        log.info("stacking with %s on %d rows", extra_cols, len(df))
    tc = cfg.tabular
    kinds = kinds or list(tc.models)
    results, member_oofs, member_tests = {}, [], []
    x_test = {k: gbdt.make_matrix(test, num_cols, cat_cols, spec["categories"], k) for k in set(kinds)}

    for kind in kinds:
        name = f"{name_prefix}{kind}"
        model_dir = paths.models / name
        model_dir.mkdir(parents=True, exist_ok=True)
        oof_parts, imps = [], []
        test_pred = np.zeros(len(test))
        with timer(f"train {name}"):
            for fold in range(cfg.n_folds):
                tr, va = df[df.fold != fold], df[df.fold == fold]
                x_va = gbdt.make_matrix(va, num_cols, cat_cols, spec["categories"], kind)
                pred_va = np.zeros(len(va))
                for seed in tc.seeds:
                    trs = downsample_negatives(tr, tc.neg_ratio, seed=seed + 1000 * fold)
                    x_tr = gbdt.make_matrix(trs, num_cols, cat_cols, spec["categories"], kind)
                    model = gbdt.build_model(kind, tc[kind], seed, cat_cols)
                    model.fit(x_tr, trs[schema.TARGET])
                    pred_va += gbdt.predict(model, x_va) / len(tc.seeds)
                    test_pred += gbdt.predict(model, x_test[kind]) / (len(tc.seeds) * cfg.n_folds)
                    imps.append(gbdt.feature_importance(model, kind, list(x_tr.columns)))
                    with open(model_dir / f"fold{fold}_seed{seed}.pkl", "wb") as f:
                        pickle.dump(model, f)
                part = va[OOF_KEYS].copy()
                part["pred"] = pred_va
                oof_parts.append(part)
        oof = pd.concat(oof_parts, ignore_index=True)
        test_df = pd.DataFrame({schema.ID: test[schema.ID], "pred": test_pred})
        imp = pd.concat(imps, axis=1).mean(axis=1).sort_values(ascending=False)
        imp.rename("gain").to_csv(paths.reports / f"importance_{name}.csv")
        with open(model_dir / "columns.pkl", "wb") as f:
            pickle.dump({"num": num_cols, "cat": cat_cols, "categories": spec["categories"]}, f)
        results[name] = save_predictions(cfg, name, oof, test_df)
        member_oofs.append(oof.set_index(schema.ID)["pred"])
        member_tests.append(test_df.set_index(schema.ID)["pred"])

    if len(kinds) > 1 and not name_prefix:  # equal-weight mean of the GBDT family
        mean_oof = pd.concat(member_oofs, axis=1).mean(axis=1).rename("pred")
        ens = df[OOF_KEYS].set_index(schema.ID).join(mean_oof, how="inner").reset_index()
        ens_test = pd.concat(member_tests, axis=1).mean(axis=1).rename("pred").reset_index()
        results["gbdt"] = save_predictions(cfg, "gbdt", ens, ens_test)
    return results
