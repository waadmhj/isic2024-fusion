"""Command-line entry point:  python -m isic <stage> [--config FILE] [--set key=value ...]

Stages, in pipeline order:
  download      fetch competition files from Kaggle (needs credentials)
  synthetic     write a small synthetic dataset with the same layout (dry runs / tests)
  validate      data-quality audit
  prepare       clean, engineer features, assign patient-grouped folds
  eda           exploratory figures
  train-tabular LightGBM / XGBoost / CatBoost
  train-image   image-only CNN
  train-fusion  image + tabular fusion network
  stack         late fusion: GBDT with the CNN score as a feature, then a rank blend
  evaluate      leaderboard, curves, subgroup analysis
  explain       SHAP (GBDT), Grad-CAM + integrated gradients + modality ablation (fusion)
  submit        write submission CSVs
  all           everything from validate to submit
"""
from __future__ import annotations

import argparse
import sys

from isic.config import load_config

STAGES = ["download", "synthetic", "validate", "prepare", "eda", "train-tabular", "train-image",
          "train-fusion", "stack", "evaluate", "explain", "submit", "all"]


def run_stage(stage: str, cfg, args) -> None:
    if stage == "download":
        from isic.data.download import download

        download(cfg, force=args.force)
    elif stage == "synthetic":
        from isic.data.synthetic import make_synthetic

        make_synthetic(cfg, n_patients=args.patients, seed=cfg.seed)
    elif stage == "validate":
        from isic.data.download import verify
        from isic.data.validate import audit

        verify(cfg)
        audit(cfg)
    elif stage == "prepare":
        from isic.features.build import prepare

        prepare(cfg)
    elif stage == "eda":
        from isic.data.eda import run_eda

        run_eda(cfg)
    elif stage == "train-tabular":
        from isic.training.tabular import run_gbdt

        run_gbdt(cfg)
    elif stage in ("train-image", "train-fusion"):
        from isic.training.neural import run_neural

        run_neural(cfg, stage.split("-")[1], folds=args.folds)
    elif stage == "stack":
        from isic.training.stack import run_blend, run_stack

        run_stack(cfg)
        run_blend(cfg)
    elif stage == "evaluate":
        from isic.evaluation.report import evaluate

        evaluate(cfg)
    elif stage == "explain":
        from isic.config import Paths

        paths = Paths(cfg)
        if (paths.models / "lgbm").exists():
            from isic.xai.shap_tabular import explain_gbdt

            explain_gbdt(cfg, "lgbm")
        if (paths.oof / "fusion.parquet").exists():
            from isic.xai.neural_explain import explain_fusion

            explain_fusion(cfg)
    elif stage == "submit":
        from isic.submit import write_submissions

        write_submissions(cfg)
    elif stage == "all":
        for s in ["validate", "prepare", "eda", "train-tabular", "train-image", "train-fusion", "stack",
                  "evaluate", "explain", "submit"]:
            run_stage(s, cfg, args)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="isic", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--config", "-c", default="configs/default.yaml")
    parser.add_argument("--set", "-s", action="append", default=[], metavar="KEY=VALUE",
                        help="override a config value, e.g. --set image.epochs=3 (repeatable)")
    parser.add_argument("--folds", type=int, nargs="*", default=None, help="train only these folds")
    parser.add_argument("--force", action="store_true", help="download: re-download existing files")
    parser.add_argument("--patients", type=int, default=80, help="synthetic: number of patients")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    from isic.utils import log, seed_everything

    seed_everything(cfg.seed)
    log.info("stage=%s config=%s overrides=%s", args.stage, cfg.config_file, args.set)
    run_stage(args.stage, cfg, args)


if __name__ == "__main__":
    main(sys.argv[1:])
