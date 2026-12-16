"""Image decoding, preprocessing (hair removal), augmentation and the torch Dataset."""
from __future__ import annotations

from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _to_bytes(raw) -> bytes:
    if isinstance(raw, (bytes, bytearray)):
        return bytes(raw)
    if isinstance(raw, np.ndarray) and raw.dtype == np.uint8:
        return raw.tobytes()
    if hasattr(raw, "tobytes"):  # np.void / np.bytes_
        return raw.tobytes()
    return bytes(raw)


def decode_image(raw) -> np.ndarray:
    """JPEG bytes from the HDF5 file -> RGB uint8 array (H, W, 3)."""
    arr = np.frombuffer(_to_bytes(raw), dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("undecodable image")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def remove_hair(img: np.ndarray, kernel: int = 7, threshold: int = 10) -> np.ndarray:
    """DullRazor-style hair removal: black-hat filter finds thin dark strands, then inpaint."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    k = cv2.getStructuringElement(cv2.MORPH_CROSS, (kernel, kernel))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k)
    _, mask = cv2.threshold(blackhat, threshold, 255, cv2.THRESH_BINARY)
    return cv2.inpaint(img, mask, 1, cv2.INPAINT_TELEA)


def build_transforms(img_size: int, train: bool) -> T.Compose:
    common_tail = [T.ToDtype(torch.float32, scale=True), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if not train:
        return T.Compose([T.Resize((img_size, img_size), antialias=True), *common_tail])
    return T.Compose([
        T.RandomResizedCrop(img_size, scale=(0.75, 1.0), ratio=(0.85, 1.15), antialias=True),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomApply([T.RandomAffine(degrees=180, translate=(0.05, 0.05), scale=(0.9, 1.1))], p=0.7),
        T.RandomApply([T.ColorJitter(0.2, 0.2, 0.15, 0.02)], p=0.7),
        T.RandomApply([T.GaussianBlur(3, sigma=(0.1, 1.0))], p=0.2),
        *common_tail,
    ])


def denormalize(t: torch.Tensor) -> np.ndarray:
    """Normalised CHW tensor -> displayable HWC float array in [0, 1]."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (t.detach().cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


class LesionDataset(Dataset):
    """Reads lesion tiles lazily from the competition HDF5 file.

    The file handle is opened inside each worker (h5py handles cannot be pickled).
    `x_num` / `x_cat` are optional tabular arrays aligned with `ids` (fusion model).
    """

    def __init__(self, ids, hdf5_path: str | Path, targets=None, transform=None,
                 x_num: np.ndarray | None = None, x_cat: np.ndarray | None = None,
                 hair_removal: bool = False):
        self.ids = list(ids)
        self.hdf5_path = str(hdf5_path)
        self.targets = None if targets is None else np.asarray(targets, dtype=np.float32)
        self.transform = transform
        self.x_num, self.x_cat = x_num, x_cat
        self.hair_removal = hair_removal
        self._h5 = None

    def __len__(self) -> int:
        return len(self.ids)

    def load_rgb(self, i: int) -> np.ndarray:
        if self._h5 is None:
            self._h5 = h5py.File(self.hdf5_path, "r")
        img = decode_image(self._h5[self.ids[i]][()])
        return remove_hair(img) if self.hair_removal else img

    def __getitem__(self, i: int) -> dict:
        img = torch.from_numpy(self.load_rgb(i)).permute(2, 0, 1).contiguous()
        if self.transform is not None:
            img = self.transform(img)
        item = {"image": img, "index": i}
        if self.targets is not None:
            item["target"] = torch.tensor(self.targets[i])
        if self.x_num is not None:
            item["x_num"] = torch.from_numpy(self.x_num[i])
            item["x_cat"] = torch.from_numpy(self.x_cat[i])
        return item

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_h5"] = None
        return state
