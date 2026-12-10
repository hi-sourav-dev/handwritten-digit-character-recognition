"""Small helpers (Windows/unicode-safe image IO)."""
from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np


def imread(path) -> np.ndarray:
    """Read an image (colour/gray) from disk. Works with unicode paths on Windows."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def imwrite(path, img: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise IOError(f"Could not encode image for {path}")
    buf.tofile(str(path))


def pick_device(name: str | None = None):
    import torch
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
