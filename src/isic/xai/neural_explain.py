"""Explanations of the fusion network (and the image CNN for comparison).

For selected out-of-fold cases (true positives, missed melanomas/carcinomas, false alarms)
each case card shows:
  * the lesion and Grad-CAM of the fused logit (where the image evidence is),
  * Grad-CAM of the image-only CNN on the same lesion,
  * the top tabular attributions (integrated gradients through the whole fusion net),
  * modality attribution by ablation: how much the logit drops when the image or the
    tabular branch is blanked (in-distribution thanks to modality dropout), plus the gate.
Global outputs: mean |IG| per tabular feature and per feature group, and the distribution
of modality contributions for malignant vs benign lesions.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from isic.config import Config, Paths  # noqa: E402
from isic.data import schema  # noqa: E402
from isic.data.images import LesionDataset, build_transforms, denormalize  # noqa: E402
from isic.data.preprocess import TabularTransformer  # noqa: E402
from isic.models.networks import build_network  # noqa: E402
from isic.utils import get_device, load_json, log, read_table  # noqa: E402
from isic.xai.attribution import GradCAM, integrated_gradients, last_conv_layer, overlay  # noqa: E402


class FoldModels:
    """Lazily loads the fold checkpoint that did NOT see a given lesion."""

    def __init__(self, cfg: Config, device):
        self.cfg, self.device, self.paths = cfg, device, Paths(cfg)
        self._fusion, self._image = {}, {}

    def fusion(self, fold: int):
        if fold not in self._fusion:
            tt = TabularTransformer.load(self.paths.models / "fusion" / f"fold{fold}_tabular.pkl")
            net = build_network("fusion", self.cfg, len(tt.num_feature_names), tt.cardinalities, pretrained=False)
            net.load_state_dict(torch.load(self.paths.models / "fusion" / f"fold{fold}.pt", map_location=self.device))
            self._fusion[fold] = (net.to(self.device).eval(), tt)
        return self._fusion[fold]

    def image(self, fold: int):
        ckpt = self.paths.models / "image" / f"fold{fold}.pt"
        if not ckpt.exists():
            return None
        if fold not in self._image:
            net = build_network("image", self.cfg, pretrained=False)
            net.load_state_dict(torch.load(ckpt, map_location=self.device))
            self._image[fold] = net.to(self.device).eval()
        return self._image[fold]


def _explain_one(row: pd.Series, feats: pd.DataFrame, models: FoldModels, cfg: Config, device) -> dict:
    fold = int(row["fold"])
    net, tt = models.fusion(fold)
    rec = feats.loc[[row[schema.ID]]]
    x_num, x_cat = tt.transform(rec)
    ds = LesionDataset([row[schema.ID]], Paths(cfg).train_hdf5, transform=build_transforms(cfg.image.img_size, False),
                       hair_removal=cfg.image.hair_removal)
    img = ds[0]["image"].unsqueeze(0).to(device)
    xn = torch.from_numpy(x_num).to(device)
    xc = torch.from_numpy(x_cat).to(device)
    size = tuple(img.shape[-2:])

    cam = GradCAM(last_conv_layer(net.backbone))
    fused_cam = cam(lambda: net(img, xn, xc)["logit"], size)[0]
    cam.remove()

    with torch.no_grad():
        feat = net.backbone(img)
        one = torch.ones(1, device=device)
        zero = torch.zeros(1, device=device)
        full = net.forward_features(feat, xn, xc)
        no_img = net.forward_features(feat, xn, xc, img_mask=zero, tab_mask=one)["logit"].item()
        no_tab = net.forward_features(feat, xn, xc, img_mask=one, tab_mask=zero)["logit"].item()
        cat_effects = {}
        for j, c in enumerate(tt.cat_cols):
            xc2 = xc.clone()
            xc2[0, j] = 0
            cat_effects[f"{c}={rec[c].iloc[0]}"] = full["logit"].item() - net.forward_features(feat, xn, xc2)["logit"].item()

    attr, gap = integrated_gradients(
        lambda p: net.forward_features(feat.expand(len(p), -1), p, xc.expand(len(p), -1))["logit"],
        xn[0], steps=cfg.xai.ig_steps)

    image_cam = None
    img_net = models.image(fold)
    if img_net is not None:
        cam2 = GradCAM(last_conv_layer(img_net.backbone))
        image_cam = cam2(lambda: img_net(img)["logit"], size)[0]
        cam2.remove()
        with torch.no_grad():
            image_only_prob = torch.sigmoid(img_net(img)["logit"]).item()
    else:
        image_only_prob = float("nan")

    logit = full["logit"].item()
    return {
        "rgb": denormalize(img[0]), "fused_cam": fused_cam, "image_cam": image_cam,
        "ig": pd.Series(attr, index=tt.num_feature_names), "ig_gap": gap, "cat_effects": cat_effects,
        "logit": logit, "prob": 1 / (1 + np.exp(-logit)), "image_only_prob": image_only_prob,
        "delta_img": logit - no_img, "delta_tab": logit - no_tab,
        "gate": full["gate"].item() if "gate" in full else float("nan"),
    }


def _case_card(case: dict, row: pd.Series, title: str, path) -> None:
    fig = plt.figure(figsize=(17, 4.4), layout="constrained")
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 1.7, 0.8])
    panels = [("lesion", case["rgb"]), ("Grad-CAM: fusion logit", overlay(case["rgb"], case["fused_cam"]))]
    if case["image_cam"] is not None:
        panels.append((f"Grad-CAM: image-only CNN (p={case['image_only_prob']:.3f})",
                       overlay(case["rgb"], case["image_cam"])))
    for k in range(3):
        ax = fig.add_subplot(gs[k])
        ax.axis("off")
        if k < len(panels):
            ax.imshow(panels[k][1])
            ax.set_title(panels[k][0], fontsize=9)
    ax = fig.add_subplot(gs[3])
    contrib = pd.concat([case["ig"], pd.Series(case["cat_effects"], dtype=float)])
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index[:10])[::-1]
    ax.barh([n[:40] for n in top.index], top.values,
            color=["#E45756" if v > 0 else "#4C78A8" for v in top.values])
    ax.axvline(0, c="k", lw=0.6)
    ax.tick_params(axis="y", labelsize=8)
    ax.set_xlabel("contribution to fused logit (red = towards malignant)")
    ax.set_title(f"Top tabular evidence (IG, completeness gap {case['ig_gap']:.3f})", fontsize=9)
    ax = fig.add_subplot(gs[4])
    ax.bar(["image", "tabular"], [case["delta_img"], case["delta_tab"]], color=["#F58518", "#54A24B"])
    ax.axhline(0, c="k", lw=0.6)
    gate = "" if np.isnan(case["gate"]) else f"\ngate = {case['gate']:.2f} (1 = image)"
    ax.set_ylabel("logit change when removed")
    ax.set_title(f"Modality contribution{gate}", fontsize=9)
    dx = row.get("iddx_3") if isinstance(row.get("iddx_3"), str) else row.get("iddx_1", "")
    fig.suptitle(f"{title}  |  {row[schema.ID]}  |  label {int(row[schema.TARGET])} ({dx})  |  "
                 f"fusion p = {case['prob']:.3f}", fontsize=11)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def explain_fusion(cfg: Config) -> None:
    paths = Paths(cfg).ensure()
    out = paths.xai / "fusion"
    out.mkdir(parents=True, exist_ok=True)
    device = get_device(cfg.device)
    oof = read_table(paths.oof / "fusion.parquet")
    table = read_table(paths.train_table)
    oof = oof.merge(table[[schema.ID] + [c for c in ("iddx_1", "iddx_3") if c in table]], on=schema.ID, how="left")
    feats = table.set_index(schema.ID, drop=False).rename_axis(None)
    models = FoldModels(cfg, device)
    n = cfg.xai.n_cases

    pos = oof[oof[schema.TARGET] == 1].sort_values("pred", ascending=False)
    neg = oof[oof[schema.TARGET] == 0].sort_values("pred", ascending=False)
    selections = {"true_positive": pos.head(n), "false_negative": pos.tail(n), "false_positive": neg.head(n)}
    for label, rows in selections.items():
        for i, (_, row) in enumerate(rows.iterrows()):
            case = _explain_one(row, feats, models, cfg, device)
            _case_card(case, row, label.replace("_", " "), out / f"{label}_{i + 1}.png")

    # global: IG over a sample + modality ablation statistics
    spec = load_json(paths.feature_spec)
    rng = np.random.default_rng(cfg.seed)
    k = cfg.xai.n_global_ig
    n_pos = min(len(pos), k // 2)  # random (not top-scored) cases, so the summary is representative
    sample = pd.concat([pos.iloc[rng.choice(len(pos), size=n_pos, replace=False)],
                        neg.iloc[rng.choice(len(neg), size=min(len(neg), k - n_pos), replace=False)]])
    igs, mod = [], []
    for _, row in sample.iterrows():
        c = _explain_one(row, feats, models, cfg, device)
        igs.append(c["ig"].abs())
        mod.append({"target": int(row[schema.TARGET]), "delta_img": c["delta_img"], "delta_tab": c["delta_tab"],
                    "gate": c["gate"]})
    ig = pd.concat(igs, axis=1).mean(axis=1).sort_values(ascending=False)
    ig.rename("mean_abs_ig").to_csv(out / "global_ig.csv")
    mod = pd.DataFrame(mod)
    mod.to_csv(out / "modality_ablation.csv", index=False)

    group_of = {c: g for g, cs in spec["groups"].items() for c in cs}
    grouped = ig.groupby(lambda c: "missing indicators" if c.endswith("__missing") else group_of.get(c, "other")).sum()
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    ig.head(20)[::-1].plot.barh(ax=axes[0], color="#4C78A8")
    axes[0].set(xlabel="mean |IG| on fused logit", title="Fusion net: top tabular features")
    (grouped / grouped.sum()).sort_values().plot.barh(ax=axes[1], color="#E45756")
    axes[1].set(xlabel="share of |IG|", title="Tabular attribution by feature group")
    m = mod.melt(id_vars="target", value_vars=["delta_img", "delta_tab"])
    data = [m[(m.target == t) & (m.variable == v)]["value"] for t in (0, 1) for v in ("delta_img", "delta_tab")]
    axes[2].boxplot(data, showfliers=False)
    axes[2].set_xticks([1, 2, 3, 4], ["benign\nimage", "benign\ntabular", "malignant\nimage", "malignant\ntabular"])
    axes[2].axhline(0, c="k", lw=0.6)
    axes[2].set(ylabel="logit drop when modality removed", title="Modality contribution (ablation)")
    fig.tight_layout()
    fig.savefig(out / "global_summary.png", dpi=130)
    plt.close(fig)
    summary = mod.groupby("target")[["delta_img", "delta_tab", "gate"]].mean()
    log.info("fusion XAI -> %s\nmean modality contributions (logit units):\n%s", out, summary.round(3).to_string())
