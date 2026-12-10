"""Dataset loading: MNIST, EMNIST (digits/letters/balanced/byclass) and an offline fallback."""
from __future__ import annotations
import numpy as np
import torch
from torch.utils.data import Dataset, TensorDataset
from torchvision import datasets, transforms
from PIL import Image

DIGITS = "0123456789"
UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
LOWER = "abcdefghijklmnopqrstuvwxyz"

CLASSES = {
    "mnist": DIGITS,
    "emnist_digits": DIGITS,
    "emnist_letters": UPPER,                                   # 26 classes (case merged)
    "emnist_balanced": DIGITS + UPPER + "abdefghnqrt",         # 47 classes
    "emnist_byclass": DIGITS + UPPER + LOWER,                  # 62 classes
    "offline_digits": DIGITS,                                  # sklearn 8x8 digits, no download
}


# --- module-level callables (picklable on Windows when num_workers > 0) -----------------
class TransposePIL:
    """EMNIST images are stored transposed; fix orientation."""
    def __call__(self, img):
        return img.transpose(Image.Transpose.TRANSPOSE)


class ShiftLabel:
    def __init__(self, k): self.k = k
    def __call__(self, y): return int(y) - self.k


def _tfms(name: str, train: bool, augment: bool):
    ops = []
    if name.startswith("emnist"):
        ops.append(TransposePIL())
    if train and augment:
        ops.append(transforms.RandomAffine(degrees=12, translate=(0.1, 0.1),
                                           scale=(0.85, 1.15), shear=8))
    ops.append(transforms.ToTensor())
    return transforms.Compose(ops)


def _offline_digits():
    import cv2
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    d = load_digits()
    imgs = np.zeros((len(d.images), 28, 28), np.float32)
    for i, im in enumerate(d.images):
        up = cv2.resize((im / 16.0).astype(np.float32), (20, 20), interpolation=cv2.INTER_CUBIC)
        imgs[i, 4:24, 4:24] = np.clip(up, 0, 1)
    xtr, xte, ytr, yte = train_test_split(imgs, d.target, test_size=0.2, random_state=0, stratify=d.target)
    return xtr, ytr, xte, yte


def get_datasets(name: str, root: str = "data", augment: bool = True):
    """Return (train_aug, train_plain, test, classes). train_plain has no augmentation."""
    if name not in CLASSES:
        raise ValueError(f"Unknown dataset '{name}'. Choose from {list(CLASSES)}")
    classes = CLASSES[name]
    if name == "offline_digits":
        xtr, ytr, xte, yte = _offline_digits()
        mk = lambda x, y: TensorDataset(torch.from_numpy(x).unsqueeze(1), torch.from_numpy(y).long())
        tr = mk(xtr, ytr)
        return tr, tr, mk(xte, yte), classes

    if name == "mnist":
        cls, kw, tt = datasets.MNIST, {}, None
    else:
        split = name.split("_", 1)[1]
        cls, kw = datasets.EMNIST, {"split": split}
        tt = ShiftLabel(1) if split == "letters" else None
    tr_aug = cls(root, train=True, download=True, transform=_tfms(name, True, augment),
                 target_transform=tt, **kw)
    tr_plain = cls(root, train=True, download=True, transform=_tfms(name, True, False),
                   target_transform=tt, **kw)
    te = cls(root, train=False, download=True, transform=_tfms(name, False, False),
             target_transform=tt, **kw)
    return tr_aug, tr_plain, te, classes


def load_test_arrays(name: str, root: str = "data"):
    """Raw test images as uint8 (N,28,28) ink=255 plus integer labels, for demos/tests."""
    classes = CLASSES[name]
    if name == "offline_digits":
        _, _, xte, yte = _offline_digits()
        return (xte * 255).astype(np.uint8), yte, classes
    if name == "mnist":
        ds = datasets.MNIST(root, train=False, download=True)
        return ds.data.numpy(), ds.targets.numpy(), classes
    split = name.split("_", 1)[1]
    ds = datasets.EMNIST(root, split=split, train=False, download=True)
    data = ds.data.numpy().transpose(0, 2, 1)
    y = ds.targets.numpy() - (1 if split == "letters" else 0)
    return data, y, classes
