"""Synthetic stand-in for the competition files (same file names, columns and HDF5 layout).

It lets the whole pipeline (and the tests) run without Kaggle access. Malignant lesions
are drawn larger, darker, more irregular and multi-coloured, and their tabular features
are shifted the same way, so both modalities carry some signal. Scores obtained on it
say nothing about the real task.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd

from isic.config import Config, Paths
from isic.data import schema
from isic.utils import log

SITES = ["anterior torso", "posterior torso", "lower extremity", "upper extremity", "head/neck"]
LOCATIONS = {
    "anterior torso": ("Torso Front", ["Torso Front Top Half", "Torso Front Bottom Half"]),
    "posterior torso": ("Torso Back", ["Torso Back Top Third", "Torso Back Middle Third"]),
    "lower extremity": ("Left Leg", ["Left Leg - Upper", "Left Leg - Lower"]),
    "upper extremity": ("Right Arm", ["Right Arm - Upper", "Right Arm - Lower"]),
    "head/neck": ("Head & Neck", ["Head & Neck"]),
}
CENTERS = ["Synthetic Center A", "Synthetic Center B", "Synthetic Center C"]


def _draw_lesion(rng: np.random.Generator, size: int, radius: float, darkness: float,
                 irregularity: float, multicolor: bool) -> bytes:
    skin = np.array([rng.uniform(170, 220), rng.uniform(130, 175), rng.uniform(110, 150)])
    img = np.clip(skin + rng.normal(0, 6, (size, size, 3)), 0, 255).astype(np.uint8)
    c = size / 2 + rng.normal(0, size * 0.04, 2)
    angles = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    radii = radius * (1 + irregularity * rng.normal(0, 1, 48))
    radii = cv2.GaussianBlur(radii.reshape(1, -1).astype(np.float32), (1, 5), 0).ravel()
    pts = np.stack([c[0] + radii * np.cos(angles), c[1] + radii * np.sin(angles)], 1).astype(np.int32)
    base = (skin * (1 - darkness)).clip(20, 255)
    cv2.fillPoly(img, [pts], tuple(int(v) for v in base[::-1]))
    if multicolor:
        for _ in range(rng.integers(2, 5)):
            p = (c + rng.normal(0, radius * 0.4, 2)).astype(int)
            col = tuple(int(v) for v in rng.uniform([20, 20, 40], [90, 70, 120]))
            cv2.circle(img, tuple(p), int(radius * rng.uniform(0.15, 0.35)), col, -1)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    for _ in range(rng.integers(0, 4)):  # hairs
        p1, p2 = rng.integers(0, size, 2), rng.integers(0, size, 2)
        cv2.line(img, tuple(int(v) for v in p1), tuple(int(v) for v in p2), (30, 25, 20), 1)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    assert ok
    return buf.tobytes()


def _make_split(rng, n_patients: int, prefix: str, pos_rate: float, start_id: int):
    rows, images = [], {}
    idx = start_id
    for p in range(n_patients):
        pid = f"IP_{prefix}{p:05d}"
        age = float(rng.choice(np.arange(30, 90, 5)))
        sex = rng.choice(["male", "female"])
        n_les = int(rng.integers(8, 60))
        for _ in range(n_les):
            y = int(rng.random() < pos_rate)
            site = rng.choice(SITES)
            simple, detailed = LOCATIONS[site]
            size_mm = float(np.exp(rng.normal(1.2 + 0.6 * y, 0.35)))
            L = rng.normal(45 - 7 * y, 6)
            Lext = rng.normal(60, 5)
            border = float(np.clip(rng.normal(4 + 2.5 * y, 1.5), 0, 10))
            color = float(np.clip(rng.normal(3 + 2.5 * y, 1.5), 0, 10))
            area = np.pi * (size_mm / 2) ** 2 * rng.uniform(0.6, 0.9)
            perim = np.pi * size_mm * (1 + 0.05 * border)
            A, Aext, B, Bext = rng.normal(20, 3), rng.normal(16, 2), rng.normal(28, 3), rng.normal(26, 2)
            row = {
                schema.ID: f"ISIC_{idx:07d}", schema.PATIENT: pid,
                "age_approx": age, "sex": sex, "anatom_site_general": site,
                "clin_size_long_diam_mm": round(size_mm, 2),
                "image_type": "TBP tile: close-up",
                "tbp_tile_type": rng.choice(["3D: white", "3D: XP"]),
                "tbp_lv_A": A, "tbp_lv_Aext": Aext, "tbp_lv_B": B, "tbp_lv_Bext": Bext,
                "tbp_lv_C": np.hypot(A, B), "tbp_lv_Cext": np.hypot(Aext, Bext),
                "tbp_lv_H": np.degrees(np.arctan2(B, A)), "tbp_lv_Hext": np.degrees(np.arctan2(Bext, Aext)),
                "tbp_lv_L": L, "tbp_lv_Lext": Lext,
                "tbp_lv_areaMM2": area, "tbp_lv_area_perim_ratio": perim ** 2 / area,
                "tbp_lv_color_std_mean": abs(rng.normal(1 + 1.2 * y, 0.6)),
                "tbp_lv_deltaA": A - Aext, "tbp_lv_deltaB": B - Bext, "tbp_lv_deltaL": L - Lext,
                "tbp_lv_deltaLB": np.hypot(L - Lext, B - Bext),
                "tbp_lv_deltaLBnorm": abs(rng.normal(7 + 3 * y, 2)),
                "tbp_lv_eccentricity": float(np.clip(rng.normal(0.6 + 0.15 * y, 0.15), 0, 1)),
                "tbp_lv_location": rng.choice(detailed), "tbp_lv_location_simple": simple,
                "tbp_lv_minorAxisMM": size_mm * rng.uniform(0.5, 0.95),
                "tbp_lv_nevi_confidence": float(np.clip(rng.normal(70 - 40 * y, 25), 0, 100)),
                "tbp_lv_norm_border": border, "tbp_lv_norm_color": color,
                "tbp_lv_perimeterMM": perim,
                "tbp_lv_radial_color_std_max": abs(rng.normal(1 + 1.5 * y, 0.8)),
                "tbp_lv_stdL": abs(rng.normal(2 + 1.5 * y, 0.8)), "tbp_lv_stdLExt": abs(rng.normal(2, 0.5)),
                "tbp_lv_symm_2axis": float(np.clip(rng.normal(0.3 + 0.15 * y, 0.1), 0, 1)),
                "tbp_lv_symm_2axis_angle": float(rng.integers(0, 180)),
                "tbp_lv_x": rng.normal(0, 150), "tbp_lv_y": rng.normal(1000, 400), "tbp_lv_z": rng.normal(0, 80),
                "tbp_lv_dnn_lesion_confidence": float(np.clip(rng.normal(95, 8), 0, 100)),
                "attribution": rng.choice(CENTERS), "copyright_license": "CC-BY",
                schema.TARGET: y,
                "lesion_id": f"IL_{idx:07d}" if (y or rng.random() < 0.05) else None,
                "iddx_full": "Malignant::Basal cell carcinoma" if y else "Benign",
                "iddx_1": "Malignant" if y else "Benign",
                "iddx_2": "Malignant epidermal proliferations" if y else None,
                "iddx_3": "Basal cell carcinoma" if y else None, "iddx_4": None, "iddx_5": None,
                "mel_mitotic_index": None, "mel_thick_mm": None,
            }
            # realistic missingness
            for col, rate in (("age_approx", 0.01), ("sex", 0.03), ("anatom_site_general", 0.015)):
                if rng.random() < rate:
                    row[col] = None
            rows.append(row)
            images[row[schema.ID]] = _draw_lesion(
                rng, int(rng.integers(115, 145)), radius=8 + 3.5 * size_mm,
                darkness=float(np.clip(0.45 + 0.012 * (Lext - L), 0.2, 0.85)),
                irregularity=0.04 + 0.025 * border, multicolor=bool(y and rng.random() < 0.7))
            idx += 1
    return pd.DataFrame(rows), images


def _write_hdf5(path: Path, images: dict) -> None:
    with h5py.File(path, "w") as f:
        for key, blob in images.items():
            f.create_dataset(key, data=np.void(blob))


def make_synthetic(cfg: Config, n_patients: int = 80, n_test_patients: int = 5,
                   pos_rate: float = 0.03, seed: int = 0) -> None:
    paths = Paths(cfg).ensure()
    rng = np.random.default_rng(seed)
    train, train_imgs = _make_split(rng, n_patients, "TR", pos_rate, 0)
    test, test_imgs = _make_split(rng, n_test_patients, "TE", pos_rate, 9_000_000)
    train = train[schema.TRAIN_COLUMNS]
    test = test[schema.TEST_COLUMNS]
    train.to_csv(paths.train_meta, index=False)
    test.to_csv(paths.test_meta, index=False)
    pd.DataFrame({schema.ID: test[schema.ID], schema.TARGET: 0.3}).to_csv(paths.sample_submission, index=False)
    _write_hdf5(paths.train_hdf5, train_imgs)
    _write_hdf5(paths.test_hdf5, test_imgs)
    log.info("synthetic data written to %s: %d train rows (%d positive), %d test rows",
             paths.raw, len(train), int(train[schema.TARGET].sum()), len(test))
