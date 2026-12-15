import isic  # noqa: F401  (must precede torch: native DLL load order, see isic/__init__.py)
import pandas as pd
import pytest

from isic.config import REPO_ROOT, Paths, load_config
from isic.data.preprocess import clean_metadata
from isic.data.synthetic import make_synthetic


@pytest.fixture(scope="session")
def smoke_cfg(tmp_path_factory):
    base = tmp_path_factory.mktemp("isic")
    cfg = load_config(REPO_ROOT / "configs" / "smoke.yaml", [f"paths.base={base.as_posix()}"])
    make_synthetic(cfg, n_patients=36, n_test_patients=3, pos_rate=0.05, seed=1)
    return cfg


@pytest.fixture(scope="session")
def raw_train(smoke_cfg):
    return pd.read_csv(Paths(smoke_cfg).train_meta, low_memory=False)


@pytest.fixture(scope="session")
def clean_train(raw_train):
    return clean_metadata(raw_train)
