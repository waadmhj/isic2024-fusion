import numpy as np

from isic.data import schema
from isic.data.images import build_transforms, decode_image, remove_hair
from isic.data.preprocess import MISSING, TabularTransformer
from isic.data.splits import assign_folds, downsample_negatives
from isic.features.tabular import engineer_features


def test_schema_has_no_leaky_inputs():
    inputs = set(schema.NUMERIC_RAW) | set(schema.CATEGORICAL_RAW)
    assert not inputs & set(schema.TRAIN_ONLY)


def test_clean_metadata(clean_train):
    assert not set(schema.NON_INFORMATIVE) & set(clean_train.columns)
    for c in schema.CATEGORICAL_RAW:
        assert clean_train[c].isna().sum() == 0
    assert set(clean_train["sex"]) <= {"male", "female", MISSING}


def test_engineered_features_are_leak_free(clean_train):
    x = clean_train.drop(columns=[c for c in schema.TRAIN_ONLY if c in clean_train])
    feats, spec = engineer_features(x)
    used = set(spec["numeric"]) | set(spec["categorical"])
    assert not used & set(schema.TRAIN_ONLY)
    assert all(c in feats for c in used)
    assert len(spec["numeric"]) > 2 * len(schema.NUMERIC_RAW)
    assert not np.isinf(feats[spec["numeric"]].to_numpy(dtype=float)).any()


def test_patient_features_use_only_own_patient(clean_train):
    x = clean_train.drop(columns=[c for c in schema.TRAIN_ONLY if c in clean_train])
    feats, _ = engineer_features(x)
    one = x[x[schema.PATIENT] == x[schema.PATIENT].iloc[0]]
    feats_one, _ = engineer_features(one)
    col = "tbp_lv_L_pnorm"
    np.testing.assert_allclose(feats.loc[one.index, col].to_numpy(), feats_one[col].to_numpy(), rtol=1e-6)


def test_folds_are_patient_disjoint(clean_train):
    folds = assign_folds(clean_train, 3, seed=0)
    per_patient = clean_train.assign(fold=folds).groupby(schema.PATIENT)["fold"].nunique()
    assert (per_patient == 1).all()
    pos_per_fold = clean_train.assign(fold=folds).groupby("fold")[schema.TARGET].sum()
    assert (pos_per_fold > 0).all()


def test_downsample_keeps_all_positives(clean_train):
    d = downsample_negatives(clean_train, 2, seed=0)
    n_pos = clean_train[schema.TARGET].sum()
    assert d[schema.TARGET].sum() == n_pos
    assert (d[schema.TARGET] == 0).sum() == min(2 * n_pos, (clean_train[schema.TARGET] == 0).sum())
    assert downsample_negatives(clean_train, None, 0) is clean_train


def test_tabular_transformer(clean_train):
    x = clean_train.drop(columns=[c for c in schema.TRAIN_ONLY if c in clean_train])
    feats, spec = engineer_features(x)
    tr, va = feats.iloc[:500], feats.iloc[500:].copy()
    va.loc[va.index[0], "anatom_site_general"] = "never-seen-site"
    tt = TabularTransformer(spec["numeric"], spec["categorical"]).fit(tr)
    x_num, x_cat = tt.transform(va)
    assert x_num.shape == (len(va), len(tt.num_feature_names))
    assert np.isfinite(x_num).all()
    assert x_cat.shape == (len(va), len(spec["categorical"]))
    assert x_cat[0, spec["categorical"].index("anatom_site_general")] == 0  # unseen -> 0
    assert (x_cat < np.array(tt.cardinalities)).all()


def test_image_decode_and_transforms(smoke_cfg):
    import h5py
    import torch

    from isic.config import Paths

    with h5py.File(Paths(smoke_cfg).train_hdf5, "r") as f:
        img = decode_image(f[next(iter(f.keys()))][()])
    assert img.ndim == 3 and img.shape[2] == 3 and img.dtype == np.uint8
    assert remove_hair(img).shape == img.shape
    t = torch.from_numpy(img).permute(2, 0, 1)
    for train in (True, False):
        out = build_transforms(64, train)(t)
        assert out.shape == (3, 64, 64) and out.dtype == torch.float32
