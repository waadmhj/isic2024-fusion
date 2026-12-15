"""`prepare` stage: raw CSV -> cleaned + engineered + fold-assigned parquet tables."""
from __future__ import annotations

import h5py
import pandas as pd

from isic.config import Config, Paths
from isic.data import schema
from isic.data.preprocess import clean_metadata
from isic.data.splits import assign_folds
from isic.features.tabular import engineer_features
from isic.utils import log, save_json, write_table


def prepare(cfg: Config) -> None:
    paths = Paths(cfg).ensure()
    train = pd.read_csv(paths.train_meta, low_memory=False)
    test = pd.read_csv(paths.test_meta, low_memory=False)

    n0 = len(train)
    train = train.drop_duplicates(subset=schema.ID)
    with h5py.File(paths.train_hdf5, "r") as f:
        train["has_image"] = train[schema.ID].isin(set(f.keys()))
    log.info("train rows: %d (dropped %d duplicate ids, %d without image)",
             len(train), n0 - len(train), int((~train["has_image"]).sum()))

    # Guard against schema drift: a model input must exist in the test file too.
    not_in_test = [c for c in schema.NUMERIC_RAW + schema.CATEGORICAL_RAW if c in train and c not in test]
    if not_in_test:
        log.warning("dropping inputs absent from test metadata: %s", not_in_test)
        train = train.drop(columns=not_in_test)

    keep_train_only = [c for c in ("iddx_1", "iddx_3", "lesion_id") if c in train]  # reporting only
    labels = train[[schema.ID, schema.TARGET, *keep_train_only, "has_image"]]
    train_x = clean_metadata(train.drop(columns=[c for c in schema.TRAIN_ONLY if c in train] + ["has_image"]))
    test_x = clean_metadata(test)

    train_f, spec = engineer_features(train_x)
    test_f, _ = engineer_features(test_x)
    train_f = train_f.merge(labels, on=schema.ID, how="left")
    train_f["fold"] = assign_folds(train_f, cfg.n_folds, cfg.seed).values

    # categorical vocabularies come from train only; unseen test levels -> "missing"
    spec["categories"] = {c: sorted(train_f[c].astype(str).unique()) for c in spec["categorical"]}
    for c in spec["categorical"]:
        unseen = ~test_f[c].isin(spec["categories"][c])
        if unseen.any():
            log.warning("test column %s: %d unseen levels mapped to 'missing'", c, int(unseen.sum()))
            test_f.loc[unseen, c] = "missing"

    missing_in_test = [c for c in spec["numeric"] if c not in test_f]
    assert not missing_in_test, f"features missing in test: {missing_in_test}"

    write_table(train_f, paths.train_table)
    write_table(test_f, paths.test_table)
    save_json(spec, paths.feature_spec)
    fold_summary = train_f.groupby("fold").agg(rows=(schema.ID, "size"), positives=(schema.TARGET, "sum"),
                                               patients=(schema.PATIENT, "nunique"))
    log.info("features: %d numeric + %d categorical\n%s", len(spec["numeric"]),
             len(spec["categorical"]), fold_summary.to_string())
    save_json(fold_summary.reset_index().to_dict(orient="records"), paths.reports / "folds.json")
