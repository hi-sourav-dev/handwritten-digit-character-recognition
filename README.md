# Handwritten Digit & Character Recognition System
Automated form processing: **scan → noise removal → binarization → segmentation → CNN classification → structured output (JSON/CSV)**.

## 1. What is inside
```
hwr_project/
├── hwr/
│   ├── preprocessing.py   Stage 1: grayscale, denoise, shadow removal, binarize (Otsu/Adaptive/Sauvola), deskew, speck + form-line removal
│   ├── segmentation.py    Stage 2: connected components, merge i-dots, split touching chars, line grouping, MNIST-style 28x28 normalisation
│   ├── model.py           Stage 3: CNN (3 conv blocks + BatchNorm + Dropout)
│   ├── dataset.py         MNIST / EMNIST (digits, letters, balanced, byclass) loaders + offline fallback
│   ├── train.py           Training (augmentation, validation split, OneCycle LR, saves best model + curves)
│   ├── evaluate.py        Test accuracy, per-class report, confusion matrix PNG
│   ├── recognizer.py      Loads a checkpoint, predicts with confidence, optional charset restriction
│   ├── pipeline.py        Whole pipeline: image -> text + boxes + confidences + annotated image
│   ├── predict.py         CLI for one image
│   └── form_processor.py  CLI/API for forms: reads named fields from a JSON template
├── scripts/make_demo_form.py   Builds a noisy synthetic scanned form to try the system
├── app.py                      Streamlit web UI
├── run_demo.py                 One command: train -> evaluate -> demo form -> read it
├── tests/test_pipeline.py      Automated tests (no internet needed)
└── requirements.txt
```

## 2. Setup (once)
Requires **Python 3.9 – 3.12**.
```bash
cd hwr_project
python -m venv venv
# Windows:      venv\Scripts\activate
# Mac / Linux:  source venv/bin/activate
pip install -r requirements.txt
```
(GPU is optional. It is used automatically if available; CPU training on MNIST takes a few minutes.)

## 3. Run it – the quick way
```bash
python run_demo.py                 # downloads MNIST, trains 5 epochs, evaluates, builds + reads a demo form
```
Results appear in `outputs/` (open `demo_form_form_annotated.png`). No internet? Smoke-test with
`python run_demo.py --dataset offline_digits --epochs 12`.

## 4. Run it – step by step
| Step | Command | Result |
|---|---|---|
| 1. Train | `python -m hwr.train --dataset mnist --epochs 8` | `models/mnist_cnn.pt` (~99.5% test acc) + curves PNG |
| 2. Evaluate | `python -m hwr.evaluate --model models/mnist_cnn.pt` | report + `outputs/confusion_matrix_*.png` |
| 3. Make demo form | `python scripts/make_demo_form.py --dataset mnist` | `samples/demo_form.png`, `_template.json`, `_truth.json` |
| 4. Read the form | `python -m hwr.form_processor --image samples/demo_form.png --template samples/demo_form_template.json --model models/mnist_cnn.pt` | table + JSON + CSV + annotated image |
| 5. Web UI | `streamlit run app.py` | browser app at http://localhost:8501 |
| 6. Tests | `pytest -q` | 8 tests pass |

### Reading a single image of digits/characters (no template)
```bash
python -m hwr.predict --image my_scan.png --model models/mnist_cnn.pt --allowed 0123456789 --save-stages
```
`--save-stages` stores every pre-processing step (gray, denoised, normalised, binary, segmented) in `outputs/` – useful for the project report.

## 5. Digits AND letters (EMNIST)
```bash
python -m hwr.train --dataset emnist_balanced --epochs 10      # 47 classes (digits + letters)
python -m hwr.train --dataset emnist_letters  --epochs 10      # 26 letters (A-Z)
python -m hwr.train --dataset emnist_byclass  --epochs 10      # 62 classes (0-9, A-Z, a-z)
```
EMNIST is ~560 MB and downloads automatically the first time. Letters/digits look alike (O/0, I/l/1, S/5) – so
**restrict the allowed charset per field** (`"type": "digits"` / `"letters"` in the template or `--allowed`).

## 6. Using your own forms (templates)
Create `my_form_template.json`; bounding boxes are `[x, y, width, height]` as **fractions (0–1) of the image**, so any scan resolution works:
```json
{ "form_name": "My form",
  "fields": [
    {"name": "account_no", "bbox": [0.30, 0.18, 0.55, 0.10], "type": "digits", "max_len": 10},
    {"name": "surname",    "bbox": [0.30, 0.32, 0.55, 0.10], "type": "letters"},
    {"name": "grade",      "bbox": [0.30, 0.46, 0.20, 0.10], "type": "custom", "charset": "ABCD"}
  ] }
```
Tips for good results: scan at 200–300 DPI, keep the page straight, write one character per cell/with gaps, dark pen.
Field values with low confidence or a wrong character count are flagged `needs_review = YES` (human-in-the-loop).

## 7. Tunable options
`--binarize otsu|adaptive|sauvola` (use *adaptive*/*sauvola* for uneven lighting) · `--denoise median|gaussian|bilateral|nlm|none` ·
`--deskew` (rotated full pages) · `--split-touching` (touching characters) · `--min-noise-area N` · `--no-spaces`.

## 8. Dataset notes
* **MNIST** – 70,000 digits, 10 classes (default).
* **EMNIST** – 800k+ digits and letters; this project fixes its transposed orientation and label offsets automatically.
* **IAM** – contains full words/lines (not single labelled characters). Use it to *test segmentation* on realistic handwriting
  (`python -m hwr.predict --image iam_line.png ...`). Training a character classifier from it needs character-level labels,
  so MNIST/EMNIST remain the training sets.

## 9. Troubleshooting
| Problem | Fix |
|---|---|
| `No module named hwr` | Run commands from inside the `hwr_project` folder |
| Dataset download fails | Check internet/proxy; or use `--dataset offline_digits` to test |
| Whole-page scans give junk | Free-text mode reads *everything* incl. printed text. Use form mode with a template |
| Characters merged / split wrongly | Add `--split-touching`; adjust `--min-noise-area` |
| Dark/uneven scan | `--binarize sauvola` or `adaptive` |
| `torch` install is slow/large | Install CPU build: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` |
| Windows: DataLoader hangs | keep `--workers 0` (default) |

## 10. How it works (for your report)
1. **Pre-processing** – grayscale → ensure dark-ink polarity → denoise (median) → background/shadow normalisation (morphological closing + division) → binarization → small-speck removal → (optional) line removal & deskew.
2. **Segmentation** – 8-connected components; fragments merged by horizontal overlap; optional projection-valley splitting; lines clustered by vertical centre; reading-order sort; each glyph scaled to 20 px and centred by centre-of-mass inside 28×28 (identical to MNIST preparation, which is what makes the classifier work on real scans).
3. **Classification** – CNN (Conv-BN-ReLU ×6, 3 max-pools, FC-256, dropout) trained with random affine augmentation, label smoothing, AdamW + OneCycle schedule.
4. **Post-processing** – softmax confidence, charset restriction, expected-length checks, review flags, JSON/CSV export.
