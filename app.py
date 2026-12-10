"""Web UI.   streamlit run app.py"""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from hwr.form_processor import process_form
from hwr.pipeline import HandwritingPipeline
from hwr.preprocessing import PreprocessConfig
from hwr.segmentation import SegmentationConfig

st.set_page_config(page_title="Handwriting Recognition", layout="wide")
st.title("Handwritten Digit & Character Recognition")

models = sorted(Path("models").glob("*.pt"))
if not models:
    st.error("No trained model found in ./models. Run:  python -m hwr.train --dataset mnist")
    st.stop()

with st.sidebar:
    st.header("Settings")
    model_path = st.selectbox("Model", models, format_func=lambda p: p.name)
    mode = st.radio("Mode", ["Free text / digits", "Form with template"])
    st.subheader("Pre-processing")
    denoise = st.selectbox("Noise removal", ["median", "gaussian", "bilateral", "nlm", "none"])
    binar = st.selectbox("Binarization", ["otsu", "adaptive", "sauvola"])
    bg = st.checkbox("Normalise background / shadows", True)
    deskew = st.checkbox("Deskew page", False)
    min_noise = st.slider("Remove specks smaller than (px)", 0, 100, 12)
    st.subheader("Segmentation")
    split = st.checkbox("Split touching characters", False)
    no_spaces = st.checkbox("Never insert spaces", False)
    st.subheader("Recognition")
    allowed = st.text_input("Allowed characters (blank = all)", "")
    thr = st.slider("Review threshold (confidence)", 0.0, 1.0, 0.8)


@st.cache_resource
def load(path, pre_kw, seg_kw, thr):
    return HandwritingPipeline(str(path), PreprocessConfig(**pre_kw),
                               SegmentationConfig(**seg_kw), review_threshold=thr)


pre_kw = dict(denoise=denoise, binarize=binar, normalize_background=bg, deskew=deskew,
              min_noise_area=min_noise, remove_lines=(mode != "Free text / digits"))
seg_kw = dict(split_touching=split, space_factor=float("inf") if no_spaces else 0.9)
pipe = load(model_path, pre_kw, seg_kw, thr)
st.caption(f"Model classes: `{pipe.recognizer.classes}`  |  trained on: {pipe.recognizer.meta.get('dataset')}")

up = st.file_uploader("Upload a scanned image", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
if up is None:
    st.info("Upload an image to begin. Tip: run `python scripts/make_demo_form.py` to create samples/demo_form.png.")
    st.stop()

img = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_UNCHANGED)

if mode == "Free text / digits":
    res = pipe.run(img, allowed=allowed or None)
    st.subheader("Recognised text")
    st.code(res.text or "(nothing found)")
    st.metric("Mean confidence", f"{res.mean_confidence:.1%}")
    cols = st.columns(3)
    for col, (name, im) in zip(cols * 2, res.stages.items()):
        col.image(im, caption=name, channels="BGR" if im.ndim == 3 else "GRAY", use_container_width=True)
    df = pd.DataFrame([{"char": c.char, "confidence": round(c.confidence, 3), "line": c.line,
                        "needs_review": c.needs_review, "alternatives": ", ".join(f"{a}:{p:.2f}" for a, p in c.top_k)}
                       for c in res.chars])
    st.dataframe(df, use_container_width=True)
else:
    tpl = st.file_uploader("Upload form template (JSON)", type=["json"])
    if tpl is None and Path("samples/demo_form_template.json").exists():
        st.caption("Using samples/demo_form_template.json")
        template = json.loads(Path("samples/demo_form_template.json").read_text())
    elif tpl is not None:
        template = json.load(tpl)
    else:
        st.warning("Upload a template JSON."); st.stop()
    pipe.seg_cfg.space_factor = float("inf")
    records, vis = process_form(img, template, pipe)
    st.image(vis, channels="BGR", use_container_width=True)
    df = pd.DataFrame(records)
    st.dataframe(df, use_container_width=True)
    st.download_button("Download CSV", df.to_csv(index=False), "form_result.csv", "text/csv")
