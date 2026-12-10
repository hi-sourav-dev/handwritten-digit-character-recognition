"""Stage 1 - Image pre-processing: noise removal + binarization.

Convention used everywhere in this project:
    binary images are INK = 255 (white) on BACKGROUND = 0 (black), like MNIST.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import cv2
import numpy as np
from skimage.filters import threshold_sauvola


@dataclass
class PreprocessConfig:
    denoise: str = "median"          # none | gaussian | median | bilateral | nlm
    denoise_ksize: int = 3           # odd kernel size (gaussian/median)
    normalize_background: bool = True  # removes shadows / uneven lighting
    binarize: str = "otsu"           # otsu | adaptive | sauvola
    block_size: int = 31             # adaptive threshold window (odd)
    adaptive_c: int = 10             # adaptive threshold constant
    sauvola_window: int = 25         # sauvola window (odd)
    deskew: bool = False             # correct small page rotation (best for full pages)
    min_noise_area: int = 12         # remove blobs smaller than this many pixels
    morph_close: int = 0             # >0: close small gaps in strokes (kernel size)
    remove_lines: bool = False       # remove long form lines that span the whole image


@dataclass
class PreprocessResult:
    gray: np.ndarray                 # grayscale, dark ink on light paper
    denoised: np.ndarray
    normalized: np.ndarray
    binary: np.ndarray               # ink = 255
    skew_angle: float = 0.0
    stages: dict = field(default_factory=dict)


def to_gray(img: np.ndarray) -> np.ndarray:
    if img is None:
        raise ValueError("Image is None")
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:  # drop alpha, composite on white
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        rgb = img[:, :, :3].astype(np.float32) * alpha + 255.0 * (1 - alpha)
        img = rgb.astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def ensure_dark_ink(gray: np.ndarray) -> np.ndarray:
    """If the page is mostly dark (white ink on black), invert it."""
    return 255 - gray if np.median(gray) < 110 else gray


def denoise(gray: np.ndarray, method: str = "median", ksize: int = 3) -> np.ndarray:
    ksize = max(1, ksize | 1)
    if method == "none":
        return gray
    if method == "gaussian":
        return cv2.GaussianBlur(gray, (ksize, ksize), 0)
    if method == "median":
        return cv2.medianBlur(gray, ksize)
    if method == "bilateral":
        return cv2.bilateralFilter(gray, 7, 50, 50)
    if method == "nlm":
        return cv2.fastNlMeansDenoising(gray, None, h=12, templateWindowSize=7, searchWindowSize=21)
    raise ValueError(f"Unknown denoise method: {method}")


def normalize_background(gray: np.ndarray) -> np.ndarray:
    """Estimate the paper background with a large morphological closing and divide it out."""
    k = max(25, (min(gray.shape[:2]) // 8) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    bg = cv2.GaussianBlur(bg, (0, 0), k / 3)
    norm = cv2.divide(gray, np.maximum(bg, 1), scale=255)
    return cv2.normalize(norm, None, 0, 255, cv2.NORM_MINMAX)


def binarize(gray: np.ndarray, method: str = "otsu", block_size: int = 31, c: int = 10,
             sauvola_window: int = 25) -> np.ndarray:
    """Return ink=255 binary image."""
    if method == "otsu":
        _, b = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    elif method == "adaptive":
        b = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY_INV, block_size | 1, c)
    elif method == "sauvola":
        t = threshold_sauvola(gray, window_size=sauvola_window | 1)
        b = (gray < t).astype(np.uint8) * 255
    else:
        raise ValueError(f"Unknown binarization method: {method}")
    # Safety: ink should be the minority class.
    if b.mean() > 127:
        b = 255 - b
    return b


def remove_small_components(binary: np.ndarray, min_area: int) -> np.ndarray:
    if min_area <= 0:
        return binary
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False
    return (keep[labels] * 255).astype(np.uint8)


def remove_form_lines(binary: np.ndarray, span: float = 0.9) -> np.ndarray:
    """Delete horizontal/vertical lines that span >= `span` of the image (form borders)."""
    h, w = binary.shape
    out = binary.copy()
    lw = max(10, int(w * span))
    lh = max(10, int(h * span))
    horiz = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (lw, 1)))
    vert = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, lh)))
    lines = cv2.dilate(cv2.bitwise_or(horiz, vert), np.ones((3, 3), np.uint8))
    out[lines > 0] = 0
    return out


def estimate_skew(gray: np.ndarray) -> float:
    """Estimate rotation angle (degrees) from ink pixels; limited to +-15 degrees."""
    _, b = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    pts = cv2.findNonZero(b)
    if pts is None or len(pts) < 50:
        return 0.0
    angle = cv2.minAreaRect(pts)[-1]
    if angle > 45:
        angle -= 90
    elif angle < -45:
        angle += 90
    return float(angle) if abs(angle) <= 15 else 0.0


def rotate(gray: np.ndarray, angle: float, border: int = 255) -> np.ndarray:
    h, w = gray.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def preprocess(img: np.ndarray, cfg: PreprocessConfig | None = None) -> PreprocessResult:
    cfg = cfg or PreprocessConfig()
    gray = ensure_dark_ink(to_gray(img))

    angle = 0.0
    if cfg.deskew:
        angle = estimate_skew(gray)
        if abs(angle) > 0.2:
            gray = rotate(gray, angle)

    den = denoise(gray, cfg.denoise, cfg.denoise_ksize)
    norm = normalize_background(den) if cfg.normalize_background else den
    binary = binarize(norm, cfg.binarize, cfg.block_size, cfg.adaptive_c, cfg.sauvola_window)

    if cfg.remove_lines:
        binary = remove_form_lines(binary)
    if cfg.morph_close > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.morph_close, cfg.morph_close))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k)
    binary = remove_small_components(binary, cfg.min_noise_area)

    return PreprocessResult(gray=gray, denoised=den, normalized=norm, binary=binary,
                            skew_angle=angle,
                            stages={"1_gray": gray, "2_denoised": den,
                                    "3_normalized": norm, "4_binary": binary})
