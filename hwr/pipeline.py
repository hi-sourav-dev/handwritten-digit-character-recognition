"""End-to-end pipeline: image -> preprocess -> segment -> classify -> text."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
import cv2
import numpy as np

from .preprocessing import PreprocessConfig, preprocess
from .segmentation import SegmentationConfig, segment
from .recognizer import Recognizer


@dataclass
class RecognizedChar:
    char: str
    confidence: float
    x: int
    y: int
    w: int
    h: int
    line: int
    needs_review: bool
    top_k: list = field(default_factory=list)


@dataclass
class PipelineResult:
    text: str
    lines: list
    chars: list
    mean_confidence: float
    annotated: np.ndarray
    stages: dict
    skew_angle: float = 0.0

    def to_dict(self):
        return {"text": self.text, "lines": self.lines, "mean_confidence": self.mean_confidence,
                "skew_angle": self.skew_angle, "chars": [asdict(c) for c in self.chars]}


class HandwritingPipeline:
    def __init__(self, model_path: str, pre_cfg: PreprocessConfig | None = None,
                 seg_cfg: SegmentationConfig | None = None, device: str | None = None,
                 review_threshold: float = 0.80):
        self.recognizer = Recognizer(model_path, device)
        self.pre_cfg = pre_cfg or PreprocessConfig()
        self.seg_cfg = seg_cfg or SegmentationConfig()
        self.review_threshold = review_threshold

    def run(self, image: np.ndarray, allowed: str | None = None) -> PipelineResult:
        pre = preprocess(image, self.pre_cfg)
        boxes = segment(pre.binary, self.seg_cfg)
        preds = self.recognizer.predict(np.stack([b.image for b in boxes]) if boxes else np.zeros((0, 28, 28)),
                                        allowed=allowed)

        chars, lines, cur, cur_line = [], [], "", 0
        for b, p in zip(boxes, preds):
            if b.line != cur_line:
                lines.append(cur); cur, cur_line = "", b.line
            if b.space_before:
                cur += " "
            cur += p["char"]
            chars.append(RecognizedChar(p["char"], p["confidence"], b.x, b.y, b.w, b.h, b.line,
                                        p["confidence"] < self.review_threshold, p["top_k"]))
        if boxes:
            lines.append(cur)

        annotated = self._annotate(pre.gray, chars)
        stages = dict(pre.stages)
        stages["5_segmented"] = annotated
        mean_conf = float(np.mean([c.confidence for c in chars])) if chars else 0.0
        return PipelineResult("\n".join(lines), lines, chars, mean_conf, annotated, stages, pre.skew_angle)

    @staticmethod
    def _annotate(gray: np.ndarray, chars) -> np.ndarray:
        vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        scale = max(0.5, min(vis.shape[:2]) / 400)
        for c in chars:
            color = (0, 0, 220) if c.needs_review else (0, 160, 0)
            cv2.rectangle(vis, (c.x, c.y), (c.x + c.w, c.y + c.h), color, 2)
            cv2.putText(vis, c.char, (c.x, max(12, c.y - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6 * scale, color, max(1, int(scale * 1.5)), cv2.LINE_AA)
        return vis
