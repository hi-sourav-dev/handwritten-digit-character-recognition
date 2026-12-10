"""Run with:  pytest -q      (uses the offline digits dataset: no internet needed)"""
import sys
from pathlib import Path
import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hwr.preprocessing import PreprocessConfig, preprocess, binarize, remove_small_components
from hwr.segmentation import segment, SegmentationConfig, normalize_char
from hwr.dataset import load_test_arrays
from hwr.train import main as train_main
from hwr.pipeline import HandwritingPipeline


def _line_image(digits, noise=True, seed=0):
    imgs, labels, _ = load_test_arrays("offline_digits")
    rng = np.random.RandomState(seed)
    canvas = np.full((120, 100 * len(digits) + 40), 255, np.uint8)
    for k, d in enumerate(digits):
        g = cv2.resize(imgs[rng.choice(np.where(labels == d)[0])].astype(np.float32), (84, 84))
        canvas[18:102, 20 + k * 100:20 + k * 100 + 84] = np.clip(255 - g, 0, 255).astype(np.uint8)
    if noise:
        canvas = np.clip(canvas + rng.normal(0, 12, canvas.shape), 0, 255).astype(np.uint8)
        sp = rng.rand(*canvas.shape); canvas[sp < 0.003] = 0
    return canvas


def test_binarization_ink_is_minority_and_noise_removed():
    res = preprocess(_line_image([1, 2, 3]))
    assert res.binary.dtype == np.uint8 and set(np.unique(res.binary)) <= {0, 255}
    assert res.binary.mean() < 127
    # isolated salt-and-pepper specks must be gone
    n, _, stats, _ = cv2.connectedComponentsWithStats(res.binary)
    assert stats[1:, cv2.CC_STAT_AREA].min() >= 12


@pytest.mark.parametrize("method", ["otsu", "adaptive", "sauvola"])
def test_all_binarizers_run(method):
    res = preprocess(_line_image([4, 5]), PreprocessConfig(binarize=method))
    assert res.binary.sum() > 0


def test_inverted_input_is_handled():
    res = preprocess(255 - _line_image([7, 8]))
    assert res.binary.mean() < 127


def test_segmentation_counts_and_order():
    res = preprocess(_line_image([3, 1, 4, 1, 5]))
    boxes = segment(res.binary, SegmentationConfig())
    assert len(boxes) == 5
    xs = [b.x for b in boxes]
    assert xs == sorted(xs)
    assert boxes[0].image.shape == (28, 28) and 0 <= boxes[0].image.max() <= 1


def test_normalize_char_centered():
    crop = np.full((50, 20), 255, np.uint8)
    img = normalize_char(crop)
    ys, xs = np.where(img > 0.5)
    assert abs(xs.mean() - 14) < 1.5 and abs(ys.mean() - 14) < 1.5


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    p = tmp_path_factory.mktemp("m") / "m.pt"
    train_main(["--dataset", "offline_digits", "--epochs", "6", "--out", str(p)])
    return str(p)


def test_end_to_end(model_path):
    pipe = HandwritingPipeline(model_path)
    img = _line_image([2, 0, 2, 6], noise=True)
    out = pipe.run(img, allowed="0123456789")
    assert len(out.chars) == 4
    assert out.text.replace(" ", "") == "2026"
    assert out.annotated.ndim == 3
