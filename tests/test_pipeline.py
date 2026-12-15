"""End-to-end run of every stage on synthetic data (slow: pytest -m slow)."""
import pandas as pd
import pytest

from isic.cli import main
from isic.config import Paths


@pytest.mark.slow
def test_full_pipeline(smoke_cfg):
    base = smoke_cfg.paths.base
    common = ["--config", "configs/smoke.yaml", "--set", f"paths.base={base}",
              "--set", "image.epochs=1", "--set", "tabular.models=[lgbm,xgb]"]
    for stage in ["validate", "prepare", "train-tabular", "train-image", "train-fusion", "stack",
                  "evaluate", "explain", "submit"]:
        main([stage, *common])
    paths = Paths(smoke_cfg)
    lb = pd.read_csv(paths.reports / "leaderboard.csv")
    assert {"lgbm", "xgb", "gbdt", "image", "fusion", "stack_lgbm", "blend"} <= set(lb["model"])
    assert lb["pAUC@80TPR"].between(0, 0.2).all()
    sub = pd.read_csv(paths.outputs / "submission.csv")
    test = pd.read_csv(paths.test_meta)
    assert list(sub.columns) == ["isic_id", "target"] and len(sub) == len(test)
    assert sub["target"].notna().all()
    assert (paths.xai / "fusion" / "global_summary.png").exists()
    assert (paths.xai / "tabular_shap" / "beeswarm.png").exists()
