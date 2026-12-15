# ISIC 2024: multimodal skin-cancer detection (image + tabular fusion, with XAI)

End-to-end, reproducible pipeline for the Kaggle competition
[ISIC 2024 – Skin Cancer Detection with 3D-TBP](https://www.kaggle.com/competitions/isic-2024-challenge):
data acquisition → data-quality audit → cleaning → feature engineering → patient-grouped CV →
tabular, image and **fusion** models → late-fusion stacking → evaluation → explainability → submission.

The task: given a 3D total-body-photography lesion tile (~130 px JPEG) and its metadata
(colour, shape, size, location, patient), estimate the probability that the lesion is
histologically malignant. 401,059 training lesions from 1,042 patients, **393 malignant (0.098%)**.

```mermaid
flowchart LR
    K[Kaggle API] --> R[raw CSV + HDF5]
    R --> V[validate<br/>data-quality audit]
    R --> P[prepare<br/>clean · features · folds]
    P --> T[GBDT<br/>LightGBM · XGBoost · CatBoost]
    P --> I[CNN<br/>image only]
    P --> F[FusionNet<br/>image + tabular]
    I -- OOF score --> S[stack<br/>GBDT + img_pred]
    T --> B[rank blend]
    F --> B
    S --> B
    T & I & F & S & B --> E[evaluate<br/>leaderboard · subgroups]
    T --> X1[TreeSHAP]
    F --> X2[Grad-CAM · IG · modality ablation]
    B --> SUB[submission.csv]
```

## Quick start

```powershell
# 1. environment (Python 3.10+)
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -e .[dev]             # or: pip install -r requirements.txt; pip install -e .

# 2. check the whole pipeline in ~3 minutes on synthetic data (no Kaggle needed)
python -m isic synthetic -c configs/smoke.yaml
python -m isic all       -c configs/smoke.yaml
pytest                   # unit tests;  pytest -m slow  = end-to-end test

# 3. real data
kaggle auth login                 # or set KAGGLE_API_TOKEN / put kaggle.json in ~/.kaggle
#    accept the rules at https://www.kaggle.com/competitions/isic-2024-challenge/rules
python -m isic download
python -m isic all -c configs/cpu_fast.yaml     # laptop/CPU: roughly 2-4 h
python -m isic all -c configs/default.yaml      # CUDA GPU: full quality
```

Each stage can also be run on its own, and any config value can be overridden:

```powershell
python -m isic train-fusion -c configs/default.yaml --set fusion.type=film --set image.epochs=6
python -m isic train-image --folds 0 1          # only some folds
```

| stage | what it does | main outputs |
|---|---|---|
| `download` | fetches only the 5 needed files (skips the 401k loose JPEGs) and verifies them | `data/raw/` |
| `validate` | data-quality audit | `outputs/reports/data_quality.md` |
| `prepare` | cleaning, feature engineering, fold assignment | `data/processed/*.parquet`, `feature_spec.json` |
| `eda` | exploratory figures | `outputs/figures/eda/` |
| `train-tabular` | LightGBM, XGBoost, CatBoost (+ their mean, `gbdt`) | `outputs/oof/`, `outputs/models/` |
| `train-image` | image-only CNN | " |
| `train-fusion` | image + tabular fusion network | " |
| `stack` | late fusion (GBDT + CNN score) and rank blend | " |
| `evaluate` | leaderboard, ROC/PR/calibration, subgroup pAUC, modality use | `outputs/reports/leaderboard.md`, `outputs/figures/` |
| `explain` | SHAP, Grad-CAM, integrated gradients, modality ablation | `outputs/xai/` |
| `submit` | Kaggle submission files | `outputs/submission.csv` |

### Running on a Kaggle / Colab GPU

The code is device-agnostic (CUDA → XPU → MPS → CPU, `device: auto`). On Kaggle, attach the
competition data and point the raw path at it:

```bash
pip install -e .
python -m isic all -c configs/default.yaml --set paths.raw=/kaggle/input/isic-2024-challenge
```

If the notebook has no internet, pretrained timm weights cannot download; the code then falls
back to random initialisation with a warning. Attach the weights as a dataset in that case.

## Data issues and how they are handled

`validate` measures each of these on the actual files (`outputs/reports/data_quality.md`).

| issue | handling |
|---|---|
| **Extreme imbalance** (≈1:1000) | Negatives down-sampled: per seed for GBDTs (`tabular.neg_ratio`), freshly per epoch for neural nets (`image.neg_ratio_train`), so the CNN sees many different benign lesions over training. Metric is pAUC above 80% TPR, never accuracy. |
| **Label leakage** | `lesion_id`, `iddx_*`, `mel_mitotic_index`, `mel_thick_mm` exist only in train (they come from histopathology). They are never used as features; a test asserts this. |
| **Patient clustering** (~385 lesions per patient) | `StratifiedGroupKFold` on `patient_id`: no patient is in both train and validation. One fold assignment for all models, which also makes OOF stacking valid. |
| **Missing values** (`age_approx`, `sex`, `anatom_site_general`) | GBDTs: native NaN handling. Neural net: training-fold median + missing-indicator columns. Categoricals: explicit `missing` level. Unseen test levels → `missing` / index 0. |
| **Constant / non-informative columns** (`image_type`, `copyright_license`) | dropped |
| **Heavy-tailed, differently scaled numerics** | NN branch: quantile clipping (0.5%/99.5%) + standardisation, all fitted on the training fold only. |
| **Label noise** (indeterminate lesions labelled 0) | kept as defined by the competition, counted in the audit |
| **Variable image size, hair, lighting** | fixed-size resize; optional DullRazor hair removal (`image.hair_removal`); colour jitter, flips, rotations. |
| **Duplicates / rows without images** | deduplicated on `isic_id`; rows without a decodable image are excluded from image/fusion training. |

## Features (`src/isic/features/tabular.py`)

* **Raw TBP measurements**: 35 numeric (LAB/LCH colour of lesion and surrounding skin, area,
  perimeter, border, symmetry, eccentricity, 3D position, the TBP device's nevus and lesion confidence)
  plus 6 categorical.
* **Domain features** (31) following the dermatology ABCD rule (Asymmetry, Border, Colour,
  Diameter), e.g. lesion/skin colour contrast, border-colour interaction, circularity,
  colour variegation, and size relative to age.
* **Patient context, the "ugly duckling" sign** (78): every numeric feature z-scored within
  its patient, within-patient percentile ranks for key features, and lesion counts per patient,
  site and tile type. These use only features, never labels, and are computable at test time.

## Models

| name | type | idea |
|---|---|---|
| `lgbm`, `xgb`, `cat` | tabular GBDT | seed-bagged, negatives re-sampled per seed |
| `gbdt` | tabular ensemble | mean of the three |
| `image` | CNN (timm, default EfficientNet-B0) | image only |
| **`fusion`** | **intermediate fusion network** | see below |
| `fusion_img_head`, `fusion_tab_head` | auxiliary heads of `fusion` | single-modality views of the same network |
| `stack_lgbm` | late fusion | LightGBM with the CNN's out-of-fold probability as an extra feature |
| `blend` | ensemble | weighted percentile-rank average of `gbdt`, `fusion`, `stack_lgbm` |

**FusionNet** (`src/isic/models/networks.py`):

```
image  ─► CNN backbone ─► projection ─► z_img ─┐
                                               ├─► fusion block ─► MLP ─► malignancy logit
tabular ─► [numeric ‖ categorical embeddings] ─► MLP ─► z_tab ─┘
              auxiliary heads: z_img ─► logit_img     z_tab ─► logit_tab
```

* `fusion.type`: `gated` (default), a learned per-sample, per-dimension gate
  `g·z_img + (1−g)·z_tab` plus the interaction `z_img ⊙ z_tab`. `concat` is plain concatenation.
  `film` lets the metadata predict a scale and shift of the CNN features.
* **Deep supervision**: the loss is `BCE(fused) + aux_weight·(BCE(img head) + BCE(tab head))`, which keeps
  both branches informative.
* **Modality dropout**: one branch is blanked for a random 15% of training samples. This stops the
  network from leaning entirely on the (very strong) tabular data, and it makes "remove a modality"
  an in-distribution input, which the XAI uses.
* Discriminative learning rates (backbone `lr`, heads `lr × head_lr_mult`), cosine schedule
  with warm-up, early stopping on validation pAUC, mixed precision on CUDA, flip TTA.

## Evaluation

* **Primary**: pAUC above 80% TPR, the official competition metric (range 0 to 0.2; random = 0.02).
* ROC-AUC, PR-AUC, specificity at 90%/95% sensitivity, sensitivity at 90% specificity, Brier score,
  and the per-patient **top-15 retrieval sensitivity** (the competition's secondary metric).
* All models are compared on **the same held-out rows**, with **patient-level bootstrap** 95% CIs.
* Subgroup pAUC by sex, anatomical site, age band, tile type and centre (fairness / robustness).
* Calibration curves. GBDT probabilities reflect the down-sampled training prior, so the ranking is
  what matters. Recalibrate before using the probabilities as risks.

## Explainability (`outputs/xai/`)

| model | method | output |
|---|---|---|
| LightGBM | exact TreeSHAP (`pred_contrib`), each fold model on its own held-out rows | beeswarm, top-20 and feature-group importance, dependence plots, waterfalls of malignant cases |
| FusionNet | **Grad-CAM** of the fused logit (where the image evidence is) | case cards |
| FusionNet | **Integrated gradients** on the tabular inputs through the whole network, with a completeness check | top tabular evidence per case; global mean \|IG\| per feature and group |
| FusionNet | **Modality ablation**: logit change when the image or tabular branch is removed, plus the gate value | per case, and distributions for malignant vs benign |
| CNN | Grad-CAM of the image-only model next to the fusion map | case cards |

Case cards are produced for confident true positives, missed malignancies (false negatives)
and false alarms. The explanation always comes from the fold model that never saw that lesion.

## Project layout

```
configs/            default.yaml (GPU), cpu_fast.yaml (laptop), smoke.yaml (synthetic test)
src/isic/
  cli.py            python -m isic <stage>
  config.py         YAML + inheritance + --set overrides, all paths
  data/             schema, download, synthetic, validate (audit), eda, preprocess, images, splits
  features/         tabular feature engineering, prepare stage
  models/           gbdt.py, networks.py (ImageClassifier, FusionNet)
  training/         tabular.py, neural.py, stack.py (stacking + blend), common.py
  evaluation/       metrics.py (pAUC, bootstrap, top-k), report.py (leaderboard, plots)
  xai/              shap_tabular.py, attribution.py (Grad-CAM, IG), neural_explain.py
  submit.py
tests/              unit tests + slow end-to-end test on synthetic data
data/  outputs/     created at run time (git-ignored)
```

## Notes

* **Windows**: `import isic` before `import torch` in notebooks. On some setups, loading torch
  before pyarrow breaks later native DLL loads (scikit-learn, LightGBM, OpenCV). The package
  fixes the order for every CLI entry point.
* `configs/cpu_fast.yaml` scores the neural models on a uniformly sub-sampled validation set
  (1:100). pAUC stays unbiased but gets noisier; use `default.yaml` on a GPU for final numbers.
* The blend's weights are tuned on the OOF predictions, so its OOF score is mildly optimistic.
  `outputs/reports/blend_weights.json` also gives the equal-weight score for comparison.
* Data licence: the ISIC 2024 data is CC-BY-NC. It is never committed (`.gitignore`).
