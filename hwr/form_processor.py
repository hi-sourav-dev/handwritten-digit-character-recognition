"""Automated form processing: read hand-filled fields defined in a JSON template.

Template format (coordinates are RELATIVE to image size, so any scan resolution works):
{
  "form_name": "Demo",
  "fields": [
     {"name": "customer_id", "bbox": [x, y, w, h], "type": "digits"},   # digits | letters | alphanumeric | custom
     {"name": "code", "bbox": [...], "type": "custom", "charset": "ABC123"}
  ]
}
CLI:  python -m hwr.form_processor --image samples/demo_form.png --template samples/demo_form_template.json --model models/mnist_cnn.pt
"""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import cv2
import numpy as np

from .dataset import DIGITS, UPPER, LOWER
from .pipeline import HandwritingPipeline
from .preprocessing import PreprocessConfig
from .segmentation import SegmentationConfig
from .utils import imread, imwrite

CHARSETS = {"digits": DIGITS, "letters": UPPER + LOWER, "alphanumeric": None}


def process_form(image: np.ndarray, template: dict, pipe: HandwritingPipeline, margin: float = 0.03):
    """Returns (records, annotated_image). Each record: name, value, confidence, needs_review."""
    H, W = image.shape[:2]
    vis = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image[:, :, :3].copy()
    records = []
    for f in template["fields"]:
        bx, by, bw, bh = f["bbox"]
        x0, y0 = int(bx * W), int(by * H)
        x1, y1 = int((bx + bw) * W), int((by + bh) * H)
        mx, my = int((x1 - x0) * margin), int((y1 - y0) * margin * 2)
        crop = image[y0 + my:y1 - my, x0 + mx:x1 - mx]

        ftype = f.get("type", "alphanumeric")
        allowed = f.get("charset") if ftype == "custom" else CHARSETS.get(ftype)
        res = pipe.run(crop, allowed=allowed)
        value = "".join(c.char for c in res.chars)
        if f.get("max_len"):
            value = value[: f["max_len"]]
        review = (not value) or any(c.needs_review for c in res.chars) or \
                 (f.get("max_len") and len(res.chars) != f["max_len"])
        records.append({"field": f["name"], "value": value, "confidence": round(res.mean_confidence, 4),
                        "chars_found": len(res.chars), "needs_review": bool(review)})

        color = (0, 0, 220) if review else (0, 160, 0)
        cv2.rectangle(vis, (x0, y0), (x1, y1), color, 2)
        cv2.putText(vis, f"{f['name']}: {value}", (x0, max(15, y0 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, color, 2, cv2.LINE_AA)
    return records, vis


def main(argv=None):
    from .predict import add_args
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image", required=True)
    p.add_argument("--template", required=True)
    p.add_argument("--out-dir", default="outputs")
    add_args(p)
    a = p.parse_args(argv)
    a.no_spaces = True
    a.min_noise_area = max(a.min_noise_area, 20)

    from .predict import build_pipeline
    pipe = build_pipeline(a)
    pipe.pre_cfg.remove_lines = True           # strip the printed field borders
    template = json.loads(Path(a.template).read_text())
    image = imread(a.image)
    records, vis = process_form(image, template, pipe)

    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    stem = Path(a.image).stem
    imwrite(out / f"{stem}_form_annotated.png", vis)
    (out / f"{stem}_form_result.json").write_text(json.dumps(records, indent=2))
    with open(out / f"{stem}_form_result.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(records[0].keys())); w.writeheader(); w.writerows(records)

    print(f"{'FIELD':<16}{'VALUE':<14}{'CONF':<8}REVIEW")
    for r in records:
        print(f"{r['field']:<16}{r['value']:<14}{r['confidence']:<8.3f}{'YES' if r['needs_review'] else 'no'}")
    print(f"\nSaved -> {out}/{stem}_form_result.json / .csv / _form_annotated.png")
    return records


if __name__ == "__main__":
    main()
