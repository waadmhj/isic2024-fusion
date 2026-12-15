"""Attribution methods for the neural models: Grad-CAM (image) and integrated gradients (tabular)."""
from __future__ import annotations

from typing import Callable

import cv2
import numpy as np
import torch
import torch.nn as nn


def last_conv_layer(module: nn.Module) -> nn.Module:
    last = None
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            last = m
    if last is None:
        raise ValueError("no Conv2d layer found for Grad-CAM")
    return last


class GradCAM:
    """Grad-CAM (Selvaraju et al., 2017) on a convolutional layer.

    `score_fn` runs the forward pass and returns one scalar logit per image; the map shows
    where in the image the evidence for *that* logit lies (for the fusion net: the fused
    malignancy logit, i.e. the image evidence as the full model uses it).
    """

    def __init__(self, layer: nn.Module):
        self.acts = self.grads = None
        self._handle = layer.register_forward_hook(self._hook)

    def _hook(self, _m, _inp, out):
        self.acts = out
        if out.requires_grad:
            out.register_hook(lambda g: setattr(self, "grads", g))

    def __call__(self, score_fn: Callable[[], torch.Tensor], size: tuple[int, int]) -> np.ndarray:
        with torch.enable_grad():
            scores = score_fn()
            scores.sum().backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * self.acts).sum(dim=1)).detach().cpu().numpy()
        maps = []
        for c in cam:
            c = cv2.resize(c, size[::-1], interpolation=cv2.INTER_CUBIC)
            c = c - c.min()
            maps.append(c / (c.max() + 1e-8))
        return np.stack(maps)

    def remove(self) -> None:
        self._handle.remove()


def overlay(rgb01: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)[:, :, ::-1] / 255.0
    return np.clip((1 - alpha) * rgb01 + alpha * heat, 0, 1)


def integrated_gradients(f: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor,
                         baseline: torch.Tensor | None = None, steps: int = 32) -> tuple[np.ndarray, float]:
    """IG (Sundararajan et al., 2017) for one sample x of shape (d,).

    Returns attributions and the completeness gap |sum(attr) - (f(x) - f(baseline))|,
    a built-in sanity check that should be small.
    """
    baseline = torch.zeros_like(x) if baseline is None else baseline
    alphas = torch.linspace(0, 1, steps + 1, device=x.device).unsqueeze(1)
    path = (baseline + alphas * (x - baseline)).detach().requires_grad_(True)
    with torch.enable_grad():
        out = f(path)
        grads = torch.autograd.grad(out.sum(), path)[0]
    avg = ((grads[:-1] + grads[1:]) / 2).mean(dim=0)  # trapezoidal rule
    attr = ((x - baseline) * avg).detach()
    gap = float((attr.sum() - (out[-1] - out[0]).detach()).abs())
    return attr.cpu().numpy(), gap
