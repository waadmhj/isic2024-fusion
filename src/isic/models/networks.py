"""Neural networks: image-only CNN and the image + tabular fusion network."""
from __future__ import annotations

import timm
import torch
import torch.nn as nn

from isic.utils import log


def create_backbone(name: str, pretrained: bool) -> nn.Module:
    """timm backbone returning pooled features (num_classes=0). Falls back to random init
    if pretrained weights cannot be downloaded (e.g. an offline Kaggle notebook)."""
    try:
        return timm.create_model(name, pretrained=pretrained, num_classes=0)
    except Exception as exc:  # noqa: BLE001
        if not pretrained:
            raise
        log.warning("could not load pretrained weights for %s (%s); using random init", name, exc)
        return timm.create_model(name, pretrained=False, num_classes=0)


class ImageClassifier(nn.Module):
    """CNN baseline: backbone -> dropout -> linear logit."""

    def __init__(self, backbone: str, pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        self.backbone = create_backbone(backbone, pretrained)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.backbone.num_features, 1))

    def head_parameters(self):
        return self.head.parameters()

    def forward(self, image: torch.Tensor, **_) -> dict:
        return {"logit": self.head(self.backbone(image)).squeeze(1)}


class TabularEncoder(nn.Module):
    """Numeric features + learned embeddings of categoricals -> MLP -> d-dim vector."""

    def __init__(self, n_num: int, cat_cardinalities: list[int], hidden: int, out_dim: int, dropout: float):
        super().__init__()
        self.embeddings = nn.ModuleList(
            nn.Embedding(card, min(16, (card + 1) // 2 + 1)) for card in cat_cardinalities)
        in_dim = n_num + sum(e.embedding_dim for e in self.embeddings)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, out_dim), nn.LayerNorm(out_dim), nn.SiLU(),
        )

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        parts = [x_num] + [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        return self.mlp(torch.cat(parts, dim=1))


class FusionNet(nn.Module):
    """Intermediate (feature-level) fusion of a lesion image and its tabular record.

    image -> CNN -> proj -> z_img ┐
                                  ├─ fusion block -> MLP -> logit
    tabular -> encoder -> z_tab  ┘
    plus auxiliary single-modality heads on z_img and z_tab (deep supervision), which keep
    each branch informative and give a per-modality prediction for explanations.

    fusion types
      concat : [z_img, z_tab]
      gated  : g = sigmoid(W[z_img, z_tab]);  [g*z_img + (1-g)*z_tab,  z_img*z_tab]
               g is a learned per-sample, per-dimension weight on the image evidence.
      film   : the tabular vector predicts a scale/shift (FiLM) applied to the pooled image
               features before projection: "read the image in the light of the metadata".
    Modality dropout blanks one branch for a random subset of samples while training, so
    the network cannot rely on the (very strong) tabular side alone.
    """

    def __init__(self, backbone: str, pretrained: bool, n_num: int, cat_cardinalities: list[int],
                 fusion: str = "gated", embed_dim: int = 128, tab_hidden: int = 256,
                 dropout: float = 0.3, modality_dropout: float = 0.1):
        super().__init__()
        if fusion not in {"concat", "gated", "film"}:
            raise ValueError(f"unknown fusion type {fusion}")
        self.fusion, self.modality_dropout = fusion, modality_dropout
        self.backbone = create_backbone(backbone, pretrained)
        feat = self.backbone.num_features
        d = embed_dim
        self.img_proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(feat, d), nn.LayerNorm(d), nn.SiLU())
        self.tab_enc = TabularEncoder(n_num, cat_cardinalities, tab_hidden, d, dropout)
        if fusion == "gated":
            self.gate = nn.Sequential(nn.Linear(2 * d, d), nn.Sigmoid())
        if fusion == "film":
            self.film = nn.Linear(d, 2 * feat)
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)
        self.head = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d, 1))
        self.img_head = nn.Linear(d, 1)
        self.tab_head = nn.Linear(d, 1)

    def head_parameters(self):
        for name, p in self.named_parameters():
            if not name.startswith("backbone."):
                yield p

    def forward(self, image, x_num, x_cat, img_mask=None, tab_mask=None, **_) -> dict:
        return self.forward_features(self.backbone(image), x_num, x_cat, img_mask, tab_mask)

    def forward_features(self, f, x_num, x_cat, img_mask=None, tab_mask=None) -> dict:
        """Everything after the CNN; `f` are pooled backbone features. Masks (1 = keep,
        0 = blank) remove a modality, which the network has seen during training thanks to
        modality dropout; XAI uses them for modality-ablation attributions."""
        if self.training and self.modality_dropout > 0 and img_mask is None and tab_mask is None:
            u = torch.rand(f.shape[0], device=f.device)
            p = self.modality_dropout
            img_mask = (u >= p / 2).float()                       # drop image for u < p/2
            tab_mask = ((u < p / 2) | (u >= p)).float()            # drop tabular for p/2 <= u < p
        z_tab = self.tab_enc(x_num, x_cat)
        if tab_mask is not None:
            z_tab = z_tab * tab_mask.unsqueeze(1)
        if self.fusion == "film":
            gamma, beta = self.film(z_tab).chunk(2, dim=1)
            f = f * (1 + gamma) + beta
        z_img = self.img_proj(f)
        if img_mask is not None:
            z_img = z_img * img_mask.unsqueeze(1)
        out = {"logit_img": self.img_head(z_img).squeeze(1), "logit_tab": self.tab_head(z_tab).squeeze(1)}
        if self.fusion == "gated":
            g = self.gate(torch.cat([z_img, z_tab], dim=1))
            h = torch.cat([g * z_img + (1 - g) * z_tab, z_img * z_tab], dim=1)
            out["gate"] = g.mean(dim=1)
        else:
            h = torch.cat([z_img, z_tab], dim=1)
        out["logit"] = self.head(h).squeeze(1)
        return out


def build_network(kind: str, cfg, n_num: int = 0, cat_cardinalities: list[int] | None = None,
                  pretrained: bool | None = None) -> nn.Module:
    ic = cfg.image
    pretrained = ic.pretrained if pretrained is None else pretrained
    if kind == "image":
        return ImageClassifier(ic.backbone, pretrained)
    if kind == "fusion":
        fc = cfg.fusion
        return FusionNet(ic.backbone, pretrained, n_num, cat_cardinalities or [], fc.type, fc.embed_dim,
                         fc.tab_hidden, fc.dropout, fc.modality_dropout)
    raise ValueError(kind)
