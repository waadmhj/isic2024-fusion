"""ISIC 2024 multimodal skin-lesion classification (image + tabular fusion, with XAI)."""

# Windows DLL workaround: if torch is loaded before pyarrow, native libraries loaded
# afterwards (scikit-learn, LightGBM, XGBoost, CatBoost, OpenCV) can fail with
# "DLL initialization routine failed". Loading them here, before anything imports torch,
# fixes the order for every entry point. In notebooks, `import isic` before `import torch`.
import pyarrow  # noqa: F401,E402
import sklearn  # noqa: F401,E402

try:
    import cv2  # noqa: F401,E402
except ImportError:  # optional at import time; needed for images
    pass

__version__ = "0.1.0"
