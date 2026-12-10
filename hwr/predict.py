"""Recognise text in one image.
   python -m hwr.predict --image samples/demo_form.png --model models/mnist_cnn.pt --allowed 0123456789
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

from .pipeline import HandwritingPipeline
from .preprocessing import PreprocessConfig
from .segmentation import SegmentationConfig
from .utils import imread, imwrite


def build_pipeline(a) -> HandwritingPipeline:
    pre = PreprocessConfig(denoise=a.denoise, binarize=a.binarize, deskew=a.deskew,
                           normalize_background=not a.no_bg_norm, min_noise_area=a.min_noise_area)
    seg = SegmentationConfig(split_touching=a.split_touching,
                             space_factor=float("inf") if a.no_spaces else 0.9)
    return HandwritingPipeline(a.model, pre, seg, device=a.device)


def add_args(p):
    p.add_argument("--model", required=True)
    p.add_argument("--denoise", default="median", choices=["none", "gaussian", "median", "bilateral", "nlm"])
    p.add_argument("--binarize", default="otsu", choices=["otsu", "adaptive", "sauvola"])
    p.add_argument("--deskew", action="store_true")
    p.add_argument("--no-bg-norm", action="store_true")
    p.add_argument("--min-noise-area", type=int, default=12)
    p.add_argument("--split-touching", action="store_true")
    p.add_argument("--no-spaces", action="store_true")
    p.add_argument("--device", default=None)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", required=True)
    p.add_argument("--allowed", default=None, help="restrict output charset, e.g. 0123456789")
    p.add_argument("--out-dir", default="outputs")
    p.add_argument("--save-stages", action="store_true", help="save every preprocessing stage")
    add_args(p)
    a = p.parse_args(argv)

    pipe = build_pipeline(a)
    res = pipe.run(imread(a.image), allowed=a.allowed)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    stem = Path(a.image).stem
    imwrite(out / f"{stem}_annotated.png", res.annotated)
    (out / f"{stem}_result.json").write_text(json.dumps(res.to_dict(), indent=2))
    if a.save_stages:
        for k, v in res.stages.items():
            imwrite(out / f"{stem}_{k}.png", v)
    print("Recognised text:\n" + (res.text or "(nothing found)"))
    print(f"\nMean confidence: {res.mean_confidence:.3f} | characters: {len(res.chars)}")
    print(f"Saved results in {out}/")
    return res


if __name__ == "__main__":
    main()
