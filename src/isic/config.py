"""YAML configuration with inheritance (`inherits:`) and dotted CLI overrides."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Iterable

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


class Config(dict):
    """A nested dict that also allows attribute access (cfg.image.epochs)."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key, value):
        self[key] = value


def _wrap(obj):
    if isinstance(obj, dict):
        return Config({k: _wrap(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_wrap(v) for v in obj]
    return obj


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def _read(path: Path) -> dict:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = raw.pop("inherits", None)
    if parent:
        raw = _merge(_read(path.parent / parent), raw)
    return raw


def load_config(path: str | Path = REPO_ROOT / "configs" / "default.yaml",
                overrides: Iterable[str] = ()) -> Config:
    """Load a config file; `overrides` are strings like "image.epochs=3"."""
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = REPO_ROOT / path
    raw = _read(path)
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"override must look like key=value, got {item!r}")
        node = raw
        *parents, leaf = key.strip().split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(value)
    cfg = _wrap(raw)
    cfg["config_file"] = str(path)
    return cfg


class Paths:
    """All file locations used by the pipeline, derived from cfg.paths."""

    def __init__(self, cfg: Config):
        base = Path(cfg.paths.base) if cfg.paths.get("base") else REPO_ROOT
        rel = lambda p: Path(p) if Path(p).is_absolute() else base / p  # noqa: E731
        self.raw = rel(cfg.paths.raw)
        self.processed = rel(cfg.paths.processed)
        self.outputs = rel(cfg.paths.outputs)
        d = cfg.data
        self.train_meta = self.raw / d.train_meta
        self.test_meta = self.raw / d.test_meta
        self.train_hdf5 = self.raw / d.train_hdf5
        self.test_hdf5 = self.raw / d.test_hdf5
        self.sample_submission = self.raw / d.sample_submission
        self.train_table = self.processed / "train_features.parquet"
        self.test_table = self.processed / "test_features.parquet"
        self.feature_spec = self.processed / "feature_spec.json"
        self.models = self.outputs / "models"
        self.oof = self.outputs / "oof"
        self.test_preds = self.outputs / "test_preds"
        self.reports = self.outputs / "reports"
        self.figures = self.outputs / "figures"
        self.xai = self.outputs / "xai"
        self.submissions = self.outputs / "submissions"

    def ensure(self) -> "Paths":
        for p in (self.raw, self.processed, self.models, self.oof, self.test_preds,
                  self.reports, self.figures, self.xai, self.submissions):
            p.mkdir(parents=True, exist_ok=True)
        return self
