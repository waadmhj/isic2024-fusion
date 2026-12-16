"""Data acquisition from the Kaggle competition `isic-2024-challenge`.

Only the files the pipeline needs are fetched (the competition also ships a folder of
401k loose JPEGs that duplicates train-image.hdf5). Requirements:

1. a Kaggle account that has accepted the competition rules
   (https://www.kaggle.com/competitions/isic-2024-challenge/rules), and
2. credentials: `kaggle auth login`, the KAGGLE_API_TOKEN variable, or ~/.kaggle/kaggle.json.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import h5py
import pandas as pd

from isic.config import Config, Paths
from isic.data import schema
from isic.utils import log

REQUIRED = ["train-metadata.csv", "test-metadata.csv", "sample_submission.csv",
            "train-image.hdf5", "test-image.hdf5"]


def _unzip_if_needed(target: Path) -> None:
    archive = target.with_name(target.name + ".zip")
    if archive.exists():
        log.info("extracting %s", archive.name)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(target.parent)
        archive.unlink()


def download(cfg: Config, force: bool = False) -> None:
    paths = Paths(cfg).ensure()
    try:
        # Importing kaggle authenticates immediately, so keep the import here.
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("pip install kaggle") from exc

    api = KaggleApi()
    try:
        api.authenticate()
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(
            "Kaggle authentication failed. Run `kaggle auth login` (or set KAGGLE_API_TOKEN, "
            "or place kaggle.json in ~/.kaggle) and accept the competition rules first."
        ) from exc

    for name in REQUIRED:
        target = paths.raw / name
        if target.exists() and not force:
            log.info("already present: %s", name)
            continue
        log.info("downloading %s ...", name)
        api.competition_download_file(cfg.data.competition, name, path=str(paths.raw),
                                      force=force, quiet=False)
        _unzip_if_needed(target)
    verify(cfg)


def verify(cfg: Config) -> dict:
    """Check that the raw files exist, parse, and agree with each other."""
    paths = Paths(cfg)
    report = {}
    for p in (paths.train_meta, paths.test_meta, paths.train_hdf5, paths.test_hdf5):
        if not p.exists():
            raise FileNotFoundError(f"missing {p} - run `python -m isic download` "
                                    f"(or `python -m isic synthetic` for a dry run)")
    train = pd.read_csv(paths.train_meta, low_memory=False)
    test = pd.read_csv(paths.test_meta, low_memory=False)
    missing_cols = sorted(set(schema.TEST_COLUMNS) - set(train.columns))
    if missing_cols:
        raise ValueError(f"train metadata lacks expected columns: {missing_cols}")
    for name, meta, h5 in (("train", train, paths.train_hdf5), ("test", test, paths.test_hdf5)):
        with h5py.File(h5, "r") as f:
            keys = set(f.keys())
        ids = set(meta[schema.ID])
        report[name] = {"rows": len(meta), "images": len(keys),
                        "rows_without_image": len(ids - keys),
                        "images_without_row": len(keys - ids)}
        if ids - keys:
            log.warning("%s: %d metadata rows have no image", name, len(ids - keys))
    log.info("raw data verified: %s", report)
    return report
