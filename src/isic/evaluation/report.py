"""Model comparison: leaderboard, curves, calibration, subgroup analysis, modality use."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from isic.config import Config, Paths  # noqa: E402
from isic.data import schema  # noqa: E402
from isic.evaluation.metrics import all_metrics, bootstrap_ci, pauc_above_tpr  # noqa: E402
from isic.evaluation.thresholds import threshold_curves, threshold_table  # noqa: E402
from isic.utils import log, read_table  # noqa: E402

DESCRIPTIONS = {
    "lgbm": "LightGBM, tabular only",
    "xgb": "XGBoost, tabular only",
    "cat": "CatBoost, tabular only",
    "gbdt": "Mean of the GBDT family, tabular only",
    "image": "CNN, image only",
    "fusion": "Fusion network (image + tabular, intermediate fusion)",
    "fusion_img_head": "Fusion network, image auxiliary head",
    "fusion_tab_head": "Fusion network, tabular auxiliary head",
    "stack_lgbm": "Late fusion: LightGBM + CNN OOF score",
    "blend": "Rank blend of GBDT, fusion and stack",
}


def md_table(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    cols = list(df.columns)
    fmt = lambda v: format(v, floatfmt) if isinstance(v, (float, np.floating)) else str(v)  # noqa: E731
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def _style():
    plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.3, "font.size": 9})


def evaluate(cfg: Config, n_boot: int | None = None) -> pd.DataFrame:
    _style()
    paths = Paths(cfg).ensure()
    n_boot = cfg.evaluation.bootstrap if n_boot is None else n_boot
    oofs = {p.stem: read_table(p) for p in sorted(paths.oof.glob("*.parquet"))}
    if not oofs:
        raise SystemExit("no OOF predictions found - train some models first")
    common = set.intersection(*[set(o[schema.ID]) for o in oofs.values()])
    log.info("evaluating %d models on %d common rows", len(oofs), len(common))

    rows = []
    for name, o in oofs.items():
        oc = o[o[schema.ID].isin(common)].reset_index(drop=True)
        m = all_metrics(oc, "pred", cfg.evaluation.min_tpr, cfg.evaluation.top_k)
        lo, hi = bootstrap_ci(oc, "pred", n_boot, cfg.evaluation.min_tpr, cfg.seed) if n_boot else (np.nan, np.nan)
        own = pauc_above_tpr(o[schema.TARGET], o["pred"], cfg.evaluation.min_tpr)
        rows.append({"model": name, "description": DESCRIPTIONS.get(name, ""),
                     "pAUC@80TPR": m["pAUC@80TPR"], "95% CI": f"[{lo:.4f}, {hi:.4f}]",
                     "ROC_AUC": m["ROC_AUC"], "PR_AUC": m["PR_AUC"], "spec@sens90": m["spec@sens90"],
                     f"top{cfg.evaluation.top_k}_sens": m[f"top{cfg.evaluation.top_k}_patient_sens"],
                     "pAUC (all own rows)": own, "own rows": len(o)})
    lb = pd.DataFrame(rows).sort_values("pAUC@80TPR", ascending=False).reset_index(drop=True)
    lb.to_csv(paths.reports / "leaderboard.csv", index=False)
    first = oofs[next(iter(oofs))]
    n_pos = int(first.loc[first[schema.ID].isin(common), schema.TARGET].sum())
    (paths.reports / "leaderboard.md").write_text(
        "# Out-of-fold leaderboard\n\n"
        f"All models scored on the same {len(common):,} held-out rows ({n_pos} malignant), "
        f"patient-grouped {cfg.n_folds}-fold CV. pAUC@80TPR is the ISIC 2024 metric (max 0.2, random 0.02); "
        "CIs from a patient-level bootstrap. The blend's weights are tuned on these OOF scores, "
        "so its row is mildly optimistic.\n\n" + md_table(lb) + "\n", encoding="utf-8")
    log.info("\n%s", lb[["model", "pAUC@80TPR", "95% CI", "ROC_AUC", "PR_AUC"]].to_string(index=False))

    frame = None
    for name, o in oofs.items():
        oc = o[o[schema.ID].isin(common)][[schema.ID, schema.TARGET, "pred"]].rename(columns={"pred": name})
        frame = oc if frame is None else frame.merge(oc[[schema.ID, name]], on=schema.ID)
    _plot_curves(frame, list(lb["model"]), paths, cfg.evaluation.min_tpr)
    frame = frame.merge(first[[schema.ID, "fold"]], on=schema.ID)
    _thresholds(cfg, frame, list(lb["model"]), paths)
    _subgroups(cfg, frame, [m for m in ("fusion", "gbdt", "image", lb["model"][0]) if m in frame], paths)
    if "fusion" in oofs and "gate_img" in oofs["fusion"]:
        _modality_use(oofs["fusion"], paths)
    return lb


def _thresholds(cfg: Config, frame: pd.DataFrame, models: list[str], paths: Paths) -> None:
    """Recall / precision / F1 / specificity / confusion matrix at two operating points."""
    tab = threshold_table(frame, models, cfg)
    tab.to_csv(paths.reports / "threshold_metrics.csv", index=False)
    target = cfg.evaluation.get("screening_recall", 0.90)
    show = tab[["model", "rule", "recall", "precision", "f1", "specificity", "flagged_pct",
                "TP", "FP", "FN", "TN", "threshold (pooled)"]]
    with open(paths.reports / "leaderboard.md", "a", encoding="utf-8") as f:
        f.write("\n## Threshold metrics (recall, precision, F1, confusion matrix)\n\n"
                f"* `best_f1`: threshold maximising F1. `screening`: highest threshold keeping recall "
                f">= {target:.0%}.\n"
                "* Cross-validated: each fold's threshold is chosen on the other folds, so these are "
                "out-of-sample numbers. `threshold (pooled)` is the value to deploy with.\n"
                "* With ~0.1% prevalence, F1 is low even for strong models; read it with pAUC.\n\n"
                + md_table(show) + "\n")
    for rule in ("best_f1", "screening"):
        t = tab[tab.rule == rule].set_index("model")
        log.info("%s operating point:\n%s", rule,
                 t[["recall", "precision", "f1", "specificity", "TP", "FP", "FN"]].round(4).to_string())

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    y = frame[schema.TARGET].to_numpy()
    for m in models[:6]:
        c = threshold_curves(y, frame[m].to_numpy())
        for ax, col in zip(axes, ("recall", "precision", "f1")):
            ax.plot(c["flagged_pct"], c[col], lw=1.3, label=m)
    for ax, col in zip(axes, ("Recall", "Precision", "F1")):
        ax.set_xscale("log")
        ax.set(xlabel="% of lesions flagged as suspicious (log)", ylabel=col, title=f"{col} vs. alert rate")
    axes[0].axhline(target, ls="--", c="grey", lw=0.8)
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(paths.figures / "threshold_curves.png")
    plt.close(fig)


def _plot_curves(frame: pd.DataFrame, models: list[str], paths: Paths, min_tpr: float) -> None:
    y = frame[schema.TARGET].to_numpy()
    show = models[:8]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for m in show:
        fpr, tpr, _ = roc_curve(y, frame[m])
        axes[0].plot(fpr, tpr, lw=1.4, label=f"{m} ({pauc_above_tpr(y, frame[m], min_tpr):.4f})")
        p, r, _ = precision_recall_curve(y, frame[m])
        axes[1].plot(r, p, lw=1.4, label=m)
        if frame[m].between(0, 1).all() and not m.startswith(("blend",)):
            pt, pp = calibration_curve(y, frame[m], n_bins=10, strategy="quantile")
            axes[2].plot(pp, pt, marker="o", ms=3, lw=1.2, label=m)
    axes[0].axhspan(min_tpr, 1.0, color="#999999", alpha=0.12, label=f"pAUC region (TPR ≥ {min_tpr:.0%})")
    axes[0].plot([0, 1], [0, 1], ls="--", c="grey", lw=0.8)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC (legend: pAUC@80TPR)")
    axes[1].set(xlabel="Recall", ylabel="Precision", title=f"Precision-recall (prevalence {y.mean():.3%})")
    axes[2].plot([0, 1], [0, 1], ls="--", c="grey", lw=0.8)
    axes[2].set_xscale("log")
    axes[2].set_yscale("symlog", linthresh=1e-3)
    axes[2].set(xlabel="Mean predicted probability (log)", ylabel="Observed malignant fraction",
                title="Calibration\n(down-sampled training inflates probabilities)")
    for ax in axes:
        ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(paths.figures / "model_curves.png")
    plt.close(fig)


def _subgroups(cfg: Config, frame: pd.DataFrame, models: list[str], paths: Paths) -> None:
    """pAUC per subgroup (sex, site, age band, tile type, centre): a fairness / robustness check."""
    feats = read_table(paths.train_table)[[schema.ID, "sex", "anatom_site_general", "age_approx",
                                           "tbp_tile_type", "attribution"]]
    d = frame.merge(feats, on=schema.ID)
    d["age_band"] = pd.cut(d["age_approx"], [0, 40, 55, 70, 120], labels=["<40", "40-54", "55-69", "70+"])
    rows = []
    for col in ("sex", "anatom_site_general", "age_band", "tbp_tile_type", "attribution"):
        for level, g in d.groupby(col, observed=True):
            if g[schema.TARGET].sum() < 5 or g[schema.TARGET].nunique() < 2:
                continue
            for m in dict.fromkeys(models):
                rows.append({"attribute": col, "group": str(level)[:40], "model": m, "n": len(g),
                             "n_pos": int(g[schema.TARGET].sum()),
                             "pAUC": pauc_above_tpr(g[schema.TARGET], g[m], cfg.evaluation.min_tpr)})
    if not rows:
        return
    sub = pd.DataFrame(rows)
    sub.to_csv(paths.reports / "subgroup_pauc.csv", index=False)
    piv = sub.pivot_table(index=["attribute", "group"], columns="model", values="pAUC")
    fig, ax = plt.subplots(figsize=(9, max(3, 0.32 * len(piv))))
    piv.plot.barh(ax=ax, width=0.8)
    ax.axvline(0.02, ls="--", c="grey", lw=0.8)
    ax.set(xlabel="pAUC@80TPR", ylabel="", title="Subgroup performance (groups with ≥5 malignant lesions)")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(paths.figures / "subgroup_pauc.png")
    plt.close(fig)


def _modality_use(fusion_oof: pd.DataFrame, paths: Paths) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for t, lab, col in ((0, "benign", "#4C78A8"), (1, "malignant", "#E45756")):
        g = fusion_oof[fusion_oof[schema.TARGET] == t]
        axes[0].hist(g["gate_img"], bins=40, density=True, alpha=0.6, color=col, label=lab)
        axes[1].scatter(g["pred_tab"], g["pred_img"], s=4 if t == 0 else 14, alpha=0.3 if t == 0 else 0.9,
                        color=col, label=lab)
    axes[0].set(xlabel="mean gate value (1 = image evidence, 0 = tabular)", ylabel="density",
                title="How much the gated fusion weights the image")
    axes[1].set(xlabel="tabular-head probability", ylabel="image-head probability", xscale="log",
                yscale="log", title="Agreement of the two modality heads")
    for ax in axes:
        ax.legend()
    fig.tight_layout()
    fig.savefig(paths.figures / "fusion_modality_use.png")
    plt.close(fig)
