"""Stage 2 - Segmentation: split a binary image into individual characters.

Method: connected components -> merge fragments (i-dots, '=' ...) -> optionally split
touching characters via projection valleys -> group into text lines -> sort left-to-right
-> normalise every character to a 28x28 MNIST-style image.
"""
from __future__ import annotations
from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class SegmentationConfig:
    min_area: int = 20              # ignore components smaller than this
    min_height: int = 6             # ignore components shorter than this (px)
    merge_fragments: bool = True    # merge i-dots, split strokes
    merge_overlap: float = 0.4      # horizontal overlap ratio required to merge
    split_touching: bool = False    # try to split touching characters
    max_aspect: float = 1.35        # width/height above which a box is a split candidate
    space_factor: float = 0.9       # gap > factor*median_height => word space (inf to disable)
    char_size: int = 28
    inner_size: int = 20            # glyph size inside the 28x28 canvas (MNIST uses 20)


@dataclass
class CharBox:
    x: int
    y: int
    w: int
    h: int
    line: int = 0
    index: int = 0
    space_before: bool = False
    image: np.ndarray | None = None   # 28x28 float32 in [0,1]

    @property
    def cx(self): return self.x + self.w / 2
    @property
    def cy(self): return self.y + self.h / 2


def _boxes_from_components(binary: np.ndarray, cfg: SegmentationConfig) -> list[list[int]]:
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    boxes = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a < cfg.min_area or h < cfg.min_height and w < cfg.min_height:
            continue
        boxes.append([int(x), int(y), int(w), int(h)])
    return boxes


def _merge(boxes: list[list[int]], cfg: SegmentationConfig) -> list[list[int]]:
    if len(boxes) < 2:
        return boxes
    med_h = float(np.median([b[3] for b in boxes]))
    changed = True
    while changed:
        changed = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                ov = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
                if ov <= 0 or ov < cfg.merge_overlap * min(a[2], b[2]):
                    continue
                gap = max(a[1], b[1]) - min(a[1] + a[3], b[1] + b[3])   # <0 means vertical overlap
                if gap > 0.35 * max(a[3], b[3]):
                    continue
                x0, y0 = min(a[0], b[0]), min(a[1], b[1])
                x1, y1 = max(a[0] + a[2], b[0] + b[2]), max(a[1] + a[3], b[1] + b[3])
                if (y1 - y0) > 2.0 * med_h:      # would create an unrealistically tall glyph
                    continue
                boxes[i] = [x0, y0, x1 - x0, y1 - y0]
                boxes.pop(j)
                changed = True
                break
            if changed:
                break
    return boxes


def _split_touching(binary: np.ndarray, box: list[int], cfg: SegmentationConfig, depth: int = 0):
    x, y, w, h = box
    if depth >= 3 or w < cfg.max_aspect * h:
        return [box]
    proj = (binary[y:y + h, x:x + w] > 0).sum(axis=0).astype(np.float32)
    lo, hi = int(0.25 * w), int(0.75 * w)
    if hi <= lo:
        return [box]
    cut = lo + int(np.argmin(proj[lo:hi]))
    if proj[cut] > 0.5 * proj.max():       # no clear valley -> do not split
        return [box]
    left, right = [x, y, cut, h], [x + cut, y, w - cut, h]
    out = []
    for b in (left, right):
        sub = binary[b[1]:b[1] + b[3], b[0]:b[0] + b[2]]
        ys, xs = np.where(sub > 0)
        if len(xs) < cfg.min_area:
            continue
        tight = [b[0] + int(xs.min()), b[1] + int(ys.min()),
                 int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]
        out.extend(_split_touching(binary, tight, cfg, depth + 1))
    return out or [box]


def group_lines(boxes: list[list[int]]) -> list[list[list[int]]]:
    """Cluster boxes into text lines by vertical centre, then sort each line left->right."""
    if not boxes:
        return []
    order = sorted(boxes, key=lambda b: b[1] + b[3] / 2)
    lines: list[list[list[int]]] = []
    for b in order:
        cy = b[1] + b[3] / 2
        placed = False
        for ln in lines:
            lcy = np.mean([q[1] + q[3] / 2 for q in ln])
            lh = np.median([q[3] for q in ln])
            if abs(cy - lcy) < 0.6 * max(lh, b[3]):
                ln.append(b)
                placed = True
                break
        if not placed:
            lines.append([b])
    lines.sort(key=lambda ln: np.mean([q[1] + q[3] / 2 for q in ln]))
    return [sorted(ln, key=lambda q: q[0]) for ln in lines]


def normalize_char(crop: np.ndarray, size: int = 28, inner: int = 20) -> np.ndarray:
    """Resize glyph to `inner` px (keep aspect), centre by centre-of-mass in size x size (MNIST style)."""
    h, w = crop.shape
    scale = inner / max(h, w)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    glyph = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((size, size), np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = glyph
    m = cv2.moments(canvas, binaryImage=False)
    if m["m00"] > 0:
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
        shift = np.float32([[1, 0, size / 2 - cx], [0, 1, size / 2 - cy]])
        canvas = cv2.warpAffine(canvas, shift, (size, size), flags=cv2.INTER_LINEAR)
    canvas = cv2.GaussianBlur(canvas, (3, 3), 0.6)   # soften like anti-aliased MNIST strokes
    return canvas.astype(np.float32) / 255.0


def segment(binary: np.ndarray, cfg: SegmentationConfig | None = None) -> list[CharBox]:
    """Return characters in reading order (line by line, left to right)."""
    cfg = cfg or SegmentationConfig()
    boxes = _boxes_from_components(binary, cfg)
    if cfg.merge_fragments:
        boxes = _merge(boxes, cfg)
    if cfg.split_touching:
        split = []
        for b in boxes:
            split.extend(_split_touching(binary, b, cfg))
        boxes = split

    result: list[CharBox] = []
    idx = 0
    for li, line in enumerate(group_lines(boxes)):
        med_h = float(np.median([b[3] for b in line]))
        prev_right = None
        for b in line:
            x, y, w, h = b
            space = prev_right is not None and (x - prev_right) > cfg.space_factor * med_h
            crop = binary[y:y + h, x:x + w]
            cb = CharBox(x, y, w, h, line=li, index=idx, space_before=bool(space),
                         image=normalize_char(crop, cfg.char_size, cfg.inner_size))
            result.append(cb)
            prev_right = x + w
            idx += 1
    return result
