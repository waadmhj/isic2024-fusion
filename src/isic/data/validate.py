"""Data-quality audit of the raw files -> outputs/reports/data_quality.{json,md}.

Covers the issues the rest of the pipeline has to handle: schema drift, duplicates,
missing values, constant columns, train-only (leaky) columns, class imbalance, patient
clustering, out-of-range values, image/metadata mismatches and undecodable images.
"""
from __future__ import annotations

import h5py
import numpy as np
import pandas as pd

from isic.config import Config, Paths
from isic.data import schema
from isic.data.images import decode_image
from isic.utils import log, save_json


def audit(cfg: Config, n_image_check: int = 2000) -> dict:
    paths = Paths(cfg).ensure()
    train = pd.read_csv(paths.train_meta, low_memory=False)
    test = pd.read_csv(paths.test_meta, low_memory=False)
    r: dict = {}

    r["shape"] = {"train": list(train.shape), "test": list(test.shape)}
    r["train_only_columns"] = sorted(set(train.columns) - set(test.columns))
    r["test_only_columns"] = sorted(set(test.columns) - set(train.columns))
    r["duplicate_ids"] = int(train[schema.ID].duplicated().sum())
    feat_cols = [c for c in train.columns if c not in schema.TRAIN_ONLY and c != schema.ID]
    r["duplicate_feature_rows"] = int(train.duplicated(subset=feat_cols).sum())

    miss = train.isna().mean().mul(100).round(3)
    r["missing_pct"] = miss[miss > 0].sort_values(ascending=False).to_dict()
    r["constant_columns"] = [c for c in train.columns if train[c].nunique(dropna=False) <= 1]

    y = train[schema.TARGET]
    r["class_balance"] = {"n": int(len(y)), "positive": int(y.sum()),
                          "positive_pct": round(100 * y.mean(), 4),
                          "imbalance_ratio": f"1:{int((1 - y.mean()) / max(y.mean(), 1e-12))}"}

    per_patient = train.groupby(schema.PATIENT)[schema.TARGET].agg(["size", "sum"])
    r["patients"] = {
        "n": int(len(per_patient)),
        "lesions_per_patient": per_patient["size"].describe().round(1).to_dict(),
        "patients_with_positive": int((per_patient["sum"] > 0).sum()),
        "test_patients_overlap_train": int(len(set(test[schema.PATIENT]) & set(train[schema.PATIENT]))),
    }

    checks = {
        "age_approx": (0, 100), "clin_size_long_diam_mm": (0, 100),
        "tbp_lv_nevi_confidence": (0, 100), "tbp_lv_dnn_lesion_confidence": (0, 100),
        "tbp_lv_eccentricity": (0, 1),
    }
    r["out_of_range"] = {c: int(((train[c] < lo) | (train[c] > hi)).sum())
                         for c, (lo, hi) in checks.items() if c in train}
    num = train[[c for c in schema.NUMERIC_RAW if c in train]]
    r["non_finite_numeric"] = int((~np.isfinite(num.to_numpy(dtype=float)) & num.notna().to_numpy()).sum())

    if "iddx_1" in train:
        r["iddx_1_counts"] = train["iddx_1"].value_counts(dropna=False).to_dict()
        indet = train["iddx_1"].astype(str).str.contains("Indeterminate", case=False)
        r["indeterminate_labelled_negative"] = int((indet & (y == 0)).sum())

    # image side
    with h5py.File(paths.train_hdf5, "r") as f:
        keys = set(f.keys())
        ids = train[schema.ID].tolist()
        r["images"] = {"in_hdf5": len(keys), "rows_without_image": len(set(ids) - keys),
                       "images_without_row": len(keys - set(ids))}
        rng = np.random.default_rng(cfg.seed)
        sample = rng.choice(ids, size=min(n_image_check, len(ids)), replace=False)
        sizes, bad = [], []
        for k in sample:
            try:
                img = decode_image(f[k][()])
                sizes.append(img.shape[:2])
            except Exception:  # noqa: BLE001
                bad.append(k)
        sizes = np.array(sizes)
        r["images"].update({
            "checked": len(sample), "undecodable": bad[:20], "n_undecodable": len(bad),
            "height": pd.Series(sizes[:, 0]).describe().round(1).to_dict() if len(sizes) else {},
            "width": pd.Series(sizes[:, 1]).describe().round(1).to_dict() if len(sizes) else {},
        })

    r["actions"] = _actions(r)
    save_json(r, paths.reports / "data_quality.json")
    (paths.reports / "data_quality.md").write_text(_to_markdown(r), encoding="utf-8")
    log.info("data quality report -> %s", paths.reports / "data_quality.md")
    return r


def _actions(r: dict) -> list[str]:
    a = [
        f"Drop train-only columns {r['train_only_columns']} from the features (label leakage).",
        f"Drop constant / non-informative columns {sorted(set(r['constant_columns']) | set(schema.NON_INFORMATIVE))}.",
        f"Imbalance {r['class_balance']['imbalance_ratio']}: down-sample negatives per epoch / per seed, "
        "evaluate with pAUC above 80% TPR, never with accuracy.",
        f"{r['patients']['n']} patients with ~{r['patients']['lesions_per_patient'].get('mean', 0):.0f} lesions each: "
        "StratifiedGroupKFold on patient_id so no patient appears in train and validation.",
        "Patient context: normalise lesion features within each patient (ugly-duckling sign).",
    ]
    if r["missing_pct"]:
        a.append(f"Missing values in {list(r['missing_pct'])}: native NaN handling for GBDTs; median "
                 "imputation + missing indicators for the neural network; 'missing' category for categoricals.")
    if r.get("indeterminate_labelled_negative"):
        a.append(f"{r['indeterminate_labelled_negative']} indeterminate lesions are labelled 0: kept as given "
                 "(competition definition) but reported as label noise.")
    if r["images"]["n_undecodable"] or r["images"]["rows_without_image"]:
        a.append("Rows without a decodable image are excluded from image/fusion training.")
    a.append("Images vary in size (tile crops): resized to a fixed square; optional DullRazor hair removal.")
    return a


def _to_markdown(r: dict) -> str:
    cb = r["class_balance"]
    lines = ["# Data quality report", "",
             f"* Train shape: {r['shape']['train']}, test shape: {r['shape']['test']}",
             f"* Positives: {cb['positive']} / {cb['n']} ({cb['positive_pct']}%) -> {cb['imbalance_ratio']}",
             f"* Patients: {r['patients']['n']} (with a positive: {r['patients']['patients_with_positive']}); "
             f"test/train patient overlap: {r['patients']['test_patients_overlap_train']}",
             f"* Duplicate ids: {r['duplicate_ids']}; duplicate feature rows: {r['duplicate_feature_rows']}",
             f"* Non-finite numeric values: {r['non_finite_numeric']}",
             f"* Images: {r['images']}", "",
             "## Missing values (%)", ""]
    lines += [f"* {k}: {v}" for k, v in r["missing_pct"].items()] or ["* none"]
    lines += ["", "## Train-only (leaky) columns", "", ", ".join(r["train_only_columns"]) or "none",
              "", "## Constant columns", "", ", ".join(r["constant_columns"]) or "none",
              "", "## Out-of-range counts", ""]
    lines += [f"* {k}: {v}" for k, v in r["out_of_range"].items()]
    lines += ["", "## How the pipeline handles these", ""] + [f"{i}. {a}" for i, a in enumerate(r["actions"], 1)]
    return "\n".join(lines) + "\n"
