"""Cross-validated training of the image CNN and the image+tabular fusion network.

Per fold:
* each epoch sees all positives and a *fresh* random sample of negatives
  (`neg_ratio_train` per positive), so over the epochs the network sees far more of the
  ~400k benign lesions than a single fixed down-sample would show it;
* early stopping on pAUC of a down-sampled validation subset (`neg_ratio_monitor`);
* the best checkpoint predicts the held-out fold (`neg_ratio_val`, null = all of it) and
  the test set, optionally with flip test-time augmentation.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from isic.config import Config, Paths
from isic.data import schema
from isic.data.images import LesionDataset, build_transforms
from isic.data.preprocess import TabularTransformer
from isic.data.splits import downsample_negatives
from isic.evaluation.metrics import pauc_above_tpr
from isic.models.networks import build_network
from isic.training.common import OOF_KEYS, save_predictions
from isic.utils import get_device, load_json, log, read_table, seed_everything, timer


def binary_loss(logit: torch.Tensor, y: torch.Tensor, kind: str = "bce", gamma: float = 2.0) -> torch.Tensor:
    if kind == "focal":
        bce = F.binary_cross_entropy_with_logits(logit, y, reduction="none")
        p_t = torch.exp(-bce)
        return ((1 - p_t) ** gamma * bce).mean()
    return F.binary_cross_entropy_with_logits(logit, y)


def compute_loss(out: dict, y: torch.Tensor, cfg: Config) -> torch.Tensor:
    ic = cfg.image
    loss = binary_loss(out["logit"], y, ic.loss, ic.focal_gamma)
    if "logit_img" in out:  # deep supervision of each modality branch
        w = cfg.fusion.aux_weight
        loss = loss + w * (binary_loss(out["logit_img"], y, ic.loss, ic.focal_gamma)
                           + binary_loss(out["logit_tab"], y, ic.loss, ic.focal_gamma))
    return loss


def _batch_kwargs(batch: dict, device) -> dict:
    kw = {"image": batch["image"].to(device, non_blocking=True)}
    if "x_num" in batch:
        kw["x_num"] = batch["x_num"].to(device, non_blocking=True)
        kw["x_cat"] = batch["x_cat"].to(device, non_blocking=True)
    return kw


@torch.inference_mode()
def predict_dataset(model, ds: LesionDataset, device, batch_size: int, num_workers: int = 0,
                    tta: bool = False, desc: str = "predict") -> dict[str, np.ndarray]:
    model.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    outs = defaultdict(list)
    for batch in tqdm(loader, desc=desc, leave=False, mininterval=5):
        kw = _batch_kwargs(batch, device)
        img = kw.pop("image")
        views = [img, img.flip(3), img.flip(2)] if tta else [img]
        acc = {}
        for v in views:
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                o = model(v, **kw)
            for k, t in o.items():
                acc[k] = acc.get(k, 0) + t.float() / len(views)
        for k, t in acc.items():
            outs[k].append(t.cpu())
    return {k: torch.cat(v).numpy() for k, v in outs.items()}


def _outputs_to_frame(base: pd.DataFrame, out: dict) -> pd.DataFrame:
    sig = lambda a: 1 / (1 + np.exp(-a))  # noqa: E731
    base = base.copy()
    base["pred"] = sig(out["logit"])
    if "logit_img" in out:
        base["pred_img"] = sig(out["logit_img"])
        base["pred_tab"] = sig(out["logit_tab"])
    if "gate" in out:
        base["gate_img"] = out["gate"]
    return base


def run_neural(cfg: Config, kind: str, folds: list[int] | None = None) -> dict:
    assert kind in {"image", "fusion"}
    paths = Paths(cfg).ensure()
    device = get_device(cfg.device)
    ic = cfg.image
    spec = load_json(paths.feature_spec)
    df = read_table(paths.train_table)
    df = df[df["has_image"]].reset_index(drop=True)
    test = read_table(paths.test_table)
    model_dir = paths.models / kind
    model_dir.mkdir(parents=True, exist_ok=True)
    folds = list(range(cfg.n_folds)) if folds is None else folds
    log.info("training %s on %s | backbone=%s img=%d epochs=%d folds=%s", kind, device, ic.backbone,
             ic.img_size, ic.epochs, folds)
    pin = device.type == "cuda"
    oof_parts, test_parts = [], []

    for fold in folds:
        seed_everything(cfg.seed + fold)
        tr, va = df[df.fold != fold], df[df.fold == fold]
        va_final = downsample_negatives(va, ic.neg_ratio_val, cfg.seed)
        va_mon = downsample_negatives(va, ic.neg_ratio_monitor, cfg.seed + 1)

        tt = None
        if kind == "fusion":
            tt = TabularTransformer(spec["numeric"], spec["categorical"]).fit(tr)
            tt.save(model_dir / f"fold{fold}_tabular.pkl")

        def make_ds(frame: pd.DataFrame, train: bool, with_target: bool = True) -> LesionDataset:
            x_num, x_cat = tt.transform(frame) if tt is not None else (None, None)
            return LesionDataset(frame[schema.ID], paths.train_hdf5 if with_target else paths.test_hdf5,
                                 frame[schema.TARGET] if with_target else None,
                                 build_transforms(ic.img_size, train), x_num, x_cat, ic.hair_removal)

        model = build_network(kind, cfg, n_num=len(tt.num_feature_names) if tt else 0,
                              cat_cardinalities=tt.cardinalities if tt else None).to(device)
        head_ids = {id(p) for p in model.head_parameters()}
        opt = torch.optim.AdamW([
            {"params": [p for p in model.parameters() if id(p) not in head_ids], "lr": ic.lr},
            {"params": [p for p in model.parameters() if id(p) in head_ids], "lr": ic.lr * ic.head_lr_mult},
        ], weight_decay=ic.weight_decay)
        n_pos = int(tr[schema.TARGET].sum())
        n_epoch_rows = n_pos + min(len(tr) - n_pos, int(round(n_pos * ic.neg_ratio_train)))
        steps = max(1, n_epoch_rows // ic.batch_size)
        total, warm = steps * ic.epochs, max(1, steps * ic.warmup_epochs)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                                  0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        ckpt = model_dir / f"fold{fold}.pt"
        best, bad = -1.0, 0
        mon_ds = make_ds(va_mon, train=False)

        with timer(f"{kind} fold {fold}"):
            for epoch in range(ic.epochs):
                model.train()
                tr_e = downsample_negatives(tr, ic.neg_ratio_train, seed=cfg.seed + 1000 * fold + epoch)
                ds = make_ds(tr_e, train=True)
                loader = DataLoader(ds, batch_size=ic.batch_size, shuffle=True, num_workers=ic.num_workers,
                                    drop_last=len(ds) > ic.batch_size, pin_memory=pin,
                                    persistent_workers=False)
                running, seen = 0.0, 0
                for batch in tqdm(loader, desc=f"{kind} f{fold} e{epoch}", leave=False, mininterval=5):
                    kw = _batch_kwargs(batch, device)
                    y = batch["target"].to(device)
                    with torch.autocast(device.type, enabled=device.type == "cuda"):
                        out = model(**kw)
                        loss = compute_loss({k: v.float() for k, v in out.items()}, y, cfg)
                    opt.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    scaler.step(opt)
                    scaler.update()
                    sched.step()
                    running += loss.item() * len(y)
                    seen += len(y)
                mon = predict_dataset(model, mon_ds, device, ic.batch_size * 2, ic.num_workers, desc="monitor")
                score = pauc_above_tpr(va_mon[schema.TARGET], mon["logit"], cfg.evaluation.min_tpr)
                improved = score > best
                log.info("%s fold %d epoch %d | loss %.4f | monitor pAUC %.4f%s", kind, fold, epoch,
                         running / max(seen, 1), score, " *" if improved else "")
                if improved:
                    best, bad = score, 0
                    torch.save(model.state_dict(), ckpt)
                else:
                    bad += 1
                    if bad >= ic.patience:
                        log.info("early stopping")
                        break

        model.load_state_dict(torch.load(ckpt, map_location=device))
        out = predict_dataset(model, make_ds(va_final, train=False), device, ic.batch_size * 2,
                              ic.num_workers, tta=ic.tta, desc="oof")
        oof_parts.append(_outputs_to_frame(va_final[OOF_KEYS].reset_index(drop=True), out))
        out_t = predict_dataset(model, make_ds(test, train=False, with_target=False), device,
                                ic.batch_size * 2, ic.num_workers, tta=ic.tta, desc="test")
        test_parts.append(_outputs_to_frame(test[[schema.ID]].reset_index(drop=True), out_t))

    oof = pd.concat(oof_parts, ignore_index=True)
    pred_cols = [c for c in test_parts[0].columns if c != schema.ID]
    test_df = test_parts[0][[schema.ID]].copy()
    for c in pred_cols:
        test_df[c] = np.mean([t[c].to_numpy() for t in test_parts], axis=0)
    results = {kind: save_predictions(cfg, kind, oof, test_df)}
    if kind == "fusion":  # the auxiliary heads are single-modality models trained jointly
        for col, name in (("pred_img", "fusion_img_head"), ("pred_tab", "fusion_tab_head")):
            o = oof[OOF_KEYS + [col]].rename(columns={col: "pred"})
            t = test_df[[schema.ID, col]].rename(columns={col: "pred"})
            results[name] = save_predictions(cfg, name, o, t)
    return results
