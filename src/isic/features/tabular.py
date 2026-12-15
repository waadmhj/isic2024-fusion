"""Tabular feature engineering.

Three groups:
1. Raw TBP measurements (colour in LAB/LCH space, size, shape, border, 3D position).
2. Domain features that encode the dermatology ABCD rule: Asymmetry, Border irregularity,
   Colour variegation, Diameter, plus lesion/surrounding-skin contrast.
3. Patient context ("ugly duckling" sign): a lesion that differs from the same patient's
   other lesions is suspicious, so every numeric feature is also z-scored within patient.
   This uses features only (never the label) and is computable at test time, because the
   test set contains all lesions of each test patient.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from isic.data import schema

EPS = 1e-6


def add_domain_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    g = df.get
    L, Lext = g("tbp_lv_L"), g("tbp_lv_Lext")
    A, Aext, B, Bext = g("tbp_lv_A"), g("tbp_lv_Aext"), g("tbp_lv_B"), g("tbp_lv_Bext")
    H, Hext = g("tbp_lv_H"), g("tbp_lv_Hext")
    dA, dB, dL = g("tbp_lv_deltaA"), g("tbp_lv_deltaB"), g("tbp_lv_deltaL")
    area, perim = g("tbp_lv_areaMM2"), g("tbp_lv_perimeterMM")
    diam, minor = g("clin_size_long_diam_mm"), g("tbp_lv_minorAxisMM")
    border, color = g("tbp_lv_norm_border"), g("tbp_lv_norm_color")
    symm, ecc = g("tbp_lv_symm_2axis"), g("tbp_lv_eccentricity")
    cstd, rcstd = g("tbp_lv_color_std_mean"), g("tbp_lv_radial_color_std_max")
    age = g("age_approx")
    dist3d = np.sqrt(g("tbp_lv_x") ** 2 + g("tbp_lv_y") ** 2 + g("tbp_lv_z") ** 2)

    f = {
        # Diameter / shape
        "lesion_size_ratio": minor / (diam + EPS),
        "lesion_shape_index": area / (perim ** 2 + EPS),
        "perimeter_to_area_ratio": perim / (area + EPS),
        "border_length_ratio": perim / (2 * np.pi * np.sqrt(area / np.pi) + EPS),  # 1 = circle
        "log_lesion_area": np.log1p(area),
        "normalized_lesion_size": diam / (age + EPS),
        "size_age_interaction": diam * age,
        # Asymmetry / Border
        "border_complexity": border + symm,
        "symmetry_border_consistency": symm * border,
        "consistency_symmetry_border": symm * border / (symm + border + EPS),
        "lesion_severity_index": (border + color + ecc) / 3,
        "shape_complexity_index": border + symm + area / (perim ** 2 + EPS),
        "age_size_symmetry_index": age * diam * symm,
        # Colour variegation and contrast with surrounding skin
        "hue_contrast": (H - Hext).abs(),
        "luminance_contrast": (L - Lext).abs(),
        "lesion_color_difference": np.sqrt(dA ** 2 + dB ** 2 + dL ** 2),
        "std_dev_contrast": np.sqrt((dA ** 2 + dB ** 2 + dL ** 2) / 3),
        "color_range": (L - Lext).abs() + (A - Aext).abs() + (B - Bext).abs(),
        "color_uniformity": cstd / (rcstd + EPS),
        "color_consistency": g("tbp_lv_stdL") / (Lext + EPS),
        "color_contrast_index": dA + dB + dL + g("tbp_lv_deltaLBnorm"),
        "lesion_visibility_score": g("tbp_lv_deltaLBnorm") + color,
        "border_color_interaction": border * color,
        "color_asymmetry_index": rcstd * symm,
        "shape_color_consistency": ecc * cstd,
        "hue_color_std_interaction": H * cstd,
        "color_shape_composite_index": (cstd + g("tbp_lv_area_perim_ratio") + symm) / 3,
        "size_color_contrast_ratio": diam / (g("tbp_lv_deltaLBnorm") + EPS),
        # Model-derived confidence and position
        "age_normalized_nevi_confidence": g("tbp_lv_nevi_confidence") / (age + EPS),
        "position_distance_3d": dist3d,
        "volume_approximation_3d": area * dist3d,
    }
    out = pd.DataFrame(f, index=df.index).replace([np.inf, -np.inf], np.nan)
    return pd.concat([df, out], axis=1), list(f)


def add_patient_features(df: pd.DataFrame, cols: list[str],
                         rank_cols: list[str]) -> tuple[pd.DataFrame, list[str]]:
    grp = df.groupby(schema.PATIENT)[cols]
    mean, std = grp.transform("mean"), grp.transform("std")
    z = ((df[cols] - mean) / (std + EPS)).add_suffix("_pnorm")
    rank = df.groupby(schema.PATIENT)[rank_cols].rank(pct=True).add_suffix("_prank")
    extra = pd.DataFrame(index=df.index)
    extra["patient_lesion_count"] = df.groupby(schema.PATIENT)[schema.ID].transform("count")
    if "anatom_site_general" in df:
        extra["patient_site_lesion_count"] = df.groupby(
            [schema.PATIENT, "anatom_site_general"])[schema.ID].transform("count")
    if "tbp_tile_type" in df:
        extra["patient_tile_lesion_count"] = df.groupby(
            [schema.PATIENT, "tbp_tile_type"])[schema.ID].transform("count")
    # how many of the patient's lesions are larger than this one
    extra["patient_size_rank"] = df.groupby(schema.PATIENT)["clin_size_long_diam_mm"].rank(pct=True)
    new = pd.concat([z, rank, extra], axis=1).replace([np.inf, -np.inf], np.nan)
    return pd.concat([df, new], axis=1), list(new.columns)


# Within-patient percentile ranks are only added for the most informative features.
RANK_FEATURES = ["clin_size_long_diam_mm", "tbp_lv_norm_border", "tbp_lv_norm_color",
                 "tbp_lv_deltaLBnorm", "tbp_lv_nevi_confidence", "tbp_lv_color_std_mean",
                 "lesion_color_difference", "border_complexity"]


def engineer_features(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return the feature frame and a spec {numeric: [...], categorical: [...]}."""
    df, domain = add_domain_features(df)
    base_num = [c for c in schema.NUMERIC_RAW if c in df] + domain
    df, _ = add_patient_features(df, base_num, [c for c in RANK_FEATURES if c in df])
    patient_cols = [c for c in df.columns if c.endswith("_pnorm")]
    rank_cols = [c for c in df.columns if c.endswith("_prank")]
    count_cols = [c for c in ("patient_lesion_count", "patient_site_lesion_count",
                              "patient_tile_lesion_count", "patient_size_rank") if c in df]
    spec = {
        "numeric": base_num + patient_cols + rank_cols + count_cols,
        "categorical": [c for c in schema.CATEGORICAL_RAW if c in df],
        "groups": {"raw": [c for c in schema.NUMERIC_RAW if c in df], "domain": domain,
                   "patient": patient_cols + rank_cols + count_cols},
    }
    return df, spec
