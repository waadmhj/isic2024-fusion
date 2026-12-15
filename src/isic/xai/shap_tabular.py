"""TreeSHAP explanations of the LightGBM model (exact, via LightGBM's pred_contrib).

Each fold model explains only rows of its own held-out fold, so the explanations
describe out-of-sample behaviour.
"""
from __future__ import annotations

import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402

from isic.config import Config, Paths  # noqa: E402
from isic.data import schema  # noqa: E402
from isic.data.splits import downsample_negatives  # noqa: E402
from isic.models.gbdt import make_matrix  # noqa: E402
from isic.utils import load_json, log, read_table  # noqa: E402


def explain_gbdt(cfg: Config, name: str = "lgbm") -> pd.DataFrame:
    paths = Paths(cfg).ensure()
    out = paths.xai / "tabular_shap"
    out.mkdir(parents=True, exist_ok=True)
    model_dir = paths.models / name
    cols = pickle.load(open(model_dir / "columns.pkl", "rb"))
    spec = load_json(paths.feature_spec)
    df = read_table(paths.train_table)
    n_pos = max(int(df[schema.TARGET].sum()), 1)
    ratio = max(1.0, cfg.xai.n_shap / n_pos - 1)
    sample = downsample_negatives(df, ratio, cfg.seed)  # every positive + random negatives

    vals, data, base = [], [], []
    for fold in range(cfg.n_folds):
        part = sample[sample.fold == fold]
        if part.empty:
            continue
        x = make_matrix(part, cols["num"], cols["cat"], cols["categories"], "lgbm")
        contrib = []
        for f in sorted(model_dir.glob(f"fold{fold}_seed*.pkl")):
            model = pickle.load(open(f, "rb"))
            contrib.append(model.predict(x, pred_contrib=True))
        contrib = np.mean(contrib, axis=0)
        vals.append(contrib[:, :-1])
        base.append(contrib[:, -1])
        xd = x.copy()
        for c in cols["cat"]:
            xd[c] = xd[c].cat.codes
        data.append(xd)
    values, data = np.vstack(vals), pd.concat(data)
    feature_names = list(data.columns)
    expl = shap.Explanation(values=values, base_values=np.concatenate(base),
                            data=data.to_numpy(dtype=float), feature_names=feature_names)

    plt.figure()
    shap.plots.beeswarm(expl, max_display=20, show=False)
    plt.title("LightGBM: SHAP values (log-odds), out-of-fold rows")
    plt.tight_layout()
    plt.savefig(out / "beeswarm.png", dpi=130)
    plt.close("all")

    imp = pd.Series(np.abs(values).mean(axis=0), index=feature_names).sort_values(ascending=False)
    imp.rename("mean_abs_shap").to_csv(out / "mean_abs_shap.csv")

    group_of = {c: g for g, cs in spec["groups"].items() for c in cs}
    group_of.update({c: "categorical" for c in cols["cat"]})
    group_of["img_pred"] = "image score"
    grouped = imp.groupby(lambda c: group_of.get(c, "other")).sum().sort_values()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    imp.head(20)[::-1].plot.barh(ax=axes[0], color="#4C78A8")
    axes[0].set(xlabel="mean |SHAP| (log-odds)", title="Top 20 features")
    (grouped / grouped.sum()).plot.barh(ax=axes[1], color="#E45756")
    axes[1].set(xlabel="share of total |SHAP|", title="Importance by feature group")
    fig.tight_layout()
    fig.savefig(out / "importance.png", dpi=130)
    plt.close(fig)

    y = pd.concat([sample[sample.fold == f][schema.TARGET] for f in range(cfg.n_folds)]).to_numpy()

    # dependence plots for the 4 strongest features
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
    for ax, feat in zip(axes, imp.index[:4]):
        j = feature_names.index(feat)
        for t, col, s_, a in ((0, "#4C78A8", 3, 0.3), (1, "#E45756", 10, 0.9)):
            m = y == t
            ax.scatter(data[feat].to_numpy()[m], values[m, j], s=s_, alpha=a, color=col,
                       label="malignant" if t else "benign")
        ax.set(xlabel=feat, ylabel="SHAP")
    axes[0].legend()
    fig.suptitle("SHAP dependence of the strongest features")
    fig.tight_layout()
    fig.savefig(out / "dependence.png", dpi=130)
    plt.close(fig)

    # local explanations: the three highest-scoring malignant lesions
    score = values.sum(axis=1)
    pos_idx = np.where(y == 1)[0]
    for rank, i in enumerate(pos_idx[np.argsort(-score[pos_idx])][:3]):
        plt.figure()
        shap.plots.waterfall(expl[i], max_display=12, show=False)
        plt.title(f"Malignant lesion explained (rank {rank + 1})")
        plt.tight_layout()
        plt.savefig(out / f"waterfall_malignant_{rank + 1}.png", dpi=130)
        plt.close("all")
    log.info("tabular SHAP -> %s (top: %s)", out, ", ".join(imp.index[:5]))
    return imp.to_frame("mean_abs_shap")
