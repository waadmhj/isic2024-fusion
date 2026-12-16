"""Exploratory data analysis figures -> outputs/figures/eda/."""
from __future__ import annotations

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from isic.config import Config, Paths  # noqa: E402
from isic.data import schema  # noqa: E402
from isic.data.images import decode_image  # noqa: E402
from isic.data.preprocess import clean_metadata  # noqa: E402
from isic.utils import log, read_table  # noqa: E402

BENIGN, MALIGNANT = "#4C78A8", "#E45756"


def run_eda(cfg: Config) -> None:
    paths = Paths(cfg).ensure()
    out = paths.figures / "eda"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 9})
    raw = pd.read_csv(paths.train_meta, low_memory=False)
    df = clean_metadata(raw)
    y = df[schema.TARGET]

    # 1. class balance (log scale: 1000:1)
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    counts = y.value_counts().sort_index()
    ax.bar(["benign", "malignant"], counts.values, color=[BENIGN, MALIGNANT])
    ax.set_yscale("log")
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom")
    ax.set(title=f"Class balance ({y.mean():.3%} malignant)", ylabel="lesions (log scale)")
    _save(fig, out / "01_class_balance.png")

    # 2. age distribution
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    bins = np.arange(0, 95, 5)
    for t, lab, c in ((0, "benign", BENIGN), (1, "malignant", MALIGNANT)):
        ax.hist(df.loc[y == t, "age_approx"].dropna(), bins=bins, density=True, alpha=0.55, color=c, label=lab)
    ax.set(xlabel="approximate age", ylabel="density", title="Age by class")
    ax.legend()
    _save(fig, out / "02_age_by_class.png")

    # 3. malignancy rate by site and by sex
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, col in zip(axes, ("anatom_site_general", "sex")):
        rate = df.groupby(col)[schema.TARGET].agg(["mean", "size"]).sort_values("mean")
        ax.barh(rate.index, rate["mean"] * 1000, color=MALIGNANT)
        ax.set(xlabel="malignant per 1,000 lesions", title=f"Malignancy rate by {col}")
    _save(fig, out / "03_rate_by_site_sex.png")

    # 4. lesions per patient
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    per = df.groupby(schema.PATIENT).size()
    ax.hist(per, bins=50, color=BENIGN)
    ax.set(xlabel="lesions per patient", ylabel="patients",
           title=f"{len(per):,} patients, median {per.median():.0f} lesions each")
    _save(fig, out / "04_lesions_per_patient.png")

    # 5. missingness
    miss = raw.isna().mean().sort_values(ascending=False)
    miss = miss[miss > 0]
    if len(miss):
        fig, ax = plt.subplots(figsize=(6, max(2.5, 0.25 * len(miss))))
        ax.barh(miss.index, miss.values * 100, color="#9D755D")
        ax.invert_yaxis()
        ax.set(xlabel="% missing", title="Missing values (train metadata; train-only columns included)")
        _save(fig, out / "05_missingness.png")

    # 6. univariate discrimination of numeric features
    try:
        feats = read_table(paths.train_table)
        spec_cols = [c for c in feats.columns if feats[c].dtype.kind == "f" and c not in (schema.TARGET,)]
        yy = feats[schema.TARGET]
        aucs = {c: roc_auc_score(yy, feats[c].fillna(feats[c].median())) for c in spec_cols
                if feats[c].nunique() > 1}
        s = pd.Series(aucs)
        s = (s - 0.5).abs().sort_values(ascending=False).head(25) + 0.5
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.barh(s.index, s.values, color=[MALIGNANT if c.endswith(("_pnorm", "_prank")) else BENIGN
                                          for c in s.index])
        ax.set_xlim(0.5, max(1.0, s.max()))
        ax.invert_yaxis()
        ax.set(xlabel="univariate ROC-AUC (direction-free)",
               title="Most discriminative single features\n(red = within-patient features)")
        _save(fig, out / "06_univariate_auc.png")
    except FileNotFoundError:
        log.info("run `prepare` first to include engineered features in the EDA")

    # 7. example images
    rng = np.random.default_rng(cfg.seed)
    pos = rng.choice(df.loc[y == 1, schema.ID], size=min(6, int(y.sum())), replace=False)
    neg = rng.choice(df.loc[y == 0, schema.ID], size=6, replace=False)
    fig, axes = plt.subplots(2, 6, figsize=(12, 4.4))
    with h5py.File(paths.train_hdf5, "r") as f:
        for row, ids, lab in ((0, neg, "benign"), (1, pos, "malignant")):
            for j, ax in enumerate(axes[row]):
                ax.axis("off")
                if j < len(ids):
                    ax.imshow(decode_image(f[ids[j]][()]))
                    ax.set_title(lab, fontsize=8, color=BENIGN if row == 0 else MALIGNANT)
    fig.suptitle("3D-TBP lesion tiles (ISIC 2024 / SLICE-3D)")
    _save(fig, out / "07_example_images.png")
    log.info("EDA figures -> %s", out)


def _save(fig, path) -> None:
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
