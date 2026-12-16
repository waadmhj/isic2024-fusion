"""Column groups of the ISIC 2024 (SLICE-3D) metadata.

The split matters for leakage: everything in TRAIN_ONLY is missing from the hidden test
set and is either the label itself or derived from histopathology after the fact.
"""

ID = "isic_id"
PATIENT = "patient_id"
TARGET = "target"

# Present in the test metadata (and therefore safe to use as model inputs).
NUMERIC_RAW = [
    "age_approx", "clin_size_long_diam_mm",
    "tbp_lv_A", "tbp_lv_Aext", "tbp_lv_B", "tbp_lv_Bext", "tbp_lv_C", "tbp_lv_Cext",
    "tbp_lv_H", "tbp_lv_Hext", "tbp_lv_L", "tbp_lv_Lext",
    "tbp_lv_areaMM2", "tbp_lv_area_perim_ratio", "tbp_lv_color_std_mean",
    "tbp_lv_deltaA", "tbp_lv_deltaB", "tbp_lv_deltaL", "tbp_lv_deltaLB", "tbp_lv_deltaLBnorm",
    "tbp_lv_eccentricity", "tbp_lv_minorAxisMM", "tbp_lv_nevi_confidence",
    "tbp_lv_norm_border", "tbp_lv_norm_color", "tbp_lv_perimeterMM",
    "tbp_lv_radial_color_std_max", "tbp_lv_stdL", "tbp_lv_stdLExt",
    "tbp_lv_symm_2axis", "tbp_lv_symm_2axis_angle",
    "tbp_lv_x", "tbp_lv_y", "tbp_lv_z",
]

CATEGORICAL_RAW = [
    "sex", "anatom_site_general", "tbp_tile_type",
    "tbp_lv_location", "tbp_lv_location_simple", "attribution",
]

# Present in test but carry no signal (constant / licence text).
NON_INFORMATIVE = ["image_type", "copyright_license"]

# Present only in the training metadata -> must never be used as features.
TRAIN_ONLY = [
    TARGET, "lesion_id", "iddx_full", "iddx_1", "iddx_2", "iddx_3", "iddx_4", "iddx_5",
    "mel_mitotic_index", "mel_thick_mm",
    "tbp_lv_dnn_lesion_confidence",  # in train-metadata.csv but absent from test-metadata.csv
]

TEST_COLUMNS = [ID, PATIENT] + NUMERIC_RAW + CATEGORICAL_RAW + NON_INFORMATIVE
TRAIN_COLUMNS = TEST_COLUMNS + TRAIN_ONLY
