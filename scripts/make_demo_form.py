"""Create a synthetic scanned form (noisy, slightly rotated, uneven lighting) filled with
handwritten digits taken from the chosen dataset, plus its JSON template and ground truth.

   python scripts/make_demo_form.py                  # digit form (MNIST)
   python scripts/make_demo_form.py --kind letters   # A-Z form (EMNIST letters)
"""
import argparse, json, sys
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hwr.dataset import load_test_arrays   # noqa: E402
from hwr.utils import imwrite              # noqa: E402

W, H = 1100, 620
FIELDS_DIGITS = [("customer_id", "Customer ID", 6), ("phone", "Phone", 10),
                 ("dob", "Date of birth (DDMMYYYY)", 8), ("amount", "Amount", 5)]
FIELDS_LETTERS = [("first_name", "First name (CAPITALS)", 6), ("surname", "Surname (CAPITALS)", 8),
                  ("city", "City (CAPITALS)", 7), ("code", "Code", 4)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kind", default="digits", choices=["digits", "letters"],
                   help="digits -> digit form (MNIST) | letters -> A-Z form (EMNIST letters)")
    p.add_argument("--dataset", default=None, help="default: mnist for digits, emnist_letters for letters")
    p.add_argument("--data-root", default="data")
    p.add_argument("--out-dir", default="samples")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--noise", type=float, default=1.0, help="noise level multiplier (0 = clean)")
    a = p.parse_args()

    rng = np.random.RandomState(a.seed)
    dataset = a.dataset or ("mnist" if a.kind == "digits" else "emnist_letters")
    FIELDS = FIELDS_DIGITS if a.kind == "digits" else FIELDS_LETTERS
    ftype = "digits" if a.kind == "digits" else "letters"
    prefix = "demo_form" if a.kind == "digits" else "demo_letters_form"
    imgs, labels, classes = load_test_arrays(dataset, a.data_root)
    by_class = {c: np.where(labels == c)[0] for c in range(len(classes))}
    n_classes = 10 if a.kind == "digits" else 26

    page = np.full((H, W), 255, np.uint8)
    cv2.putText(page, "APPLICATION FORM" if a.kind == "digits" else "NAME FORM", (30, 55), cv2.FONT_HERSHEY_DUPLEX, 1.3, 0, 2, cv2.LINE_AA)
    cell, box_h = 62, 84
    template, truth = {"form_name": "Demo application form", "fields": []}, {}
    y = 110
    for name, label, n in FIELDS:
        cv2.putText(page, label, (30, y + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 60, 1, cv2.LINE_AA)
        x0, bw = 400, cell * n + 16
        cv2.rectangle(page, (x0, y), (x0 + bw, y + box_h), 0, 2)
        digits = [int(d) for d in rng.randint(0, n_classes, n)]
        for k, d in enumerate(digits):
            g = imgs[rng.choice(by_class[d])].astype(np.float32)
            g = cv2.resize(g, (int(28 * 2.2),) * 2, interpolation=cv2.INTER_CUBIC)
            ang = rng.uniform(-6, 6) * a.noise
            M = cv2.getRotationMatrix2D((g.shape[1] / 2, g.shape[0] / 2), ang, 1)
            g = cv2.warpAffine(g, M, g.shape[::-1])
            gh, gw = g.shape
            cx = x0 + 8 + k * cell + cell // 2 + int(rng.randint(-3, 4) * a.noise)
            cy = y + box_h // 2 + int(rng.randint(-3, 4) * a.noise)
            ys, xs = cy - gh // 2, cx - gw // 2
            region = page[ys:ys + gh, xs:xs + gw].astype(np.float32)
            page[ys:ys + gh, xs:xs + gw] = np.clip(region - g, 0, 255).astype(np.uint8)
        truth[name] = "".join(classes[d] for d in digits)
        template["fields"].append({"name": name, "type": ftype, "max_len": n,
                                   "bbox": [round((x0 + 2) / W, 5), round((y + 2) / H, 5),
                                            round((bw - 4) / W, 5), round((box_h - 4) / H, 5)]})
        y += box_h + 45

    # --- scanner-like degradation ---
    img = page.astype(np.float32)
    if a.noise > 0:
        yy, xx = np.mgrid[0:H, 0:W]
        img *= (0.78 + 0.22 * (xx / W * 0.6 + yy / H * 0.4))[...]          # uneven lighting / shadow
        img += rng.normal(0, 9 * a.noise, img.shape)                      # gaussian sensor noise
        sp = rng.rand(H, W)
        img[sp < 0.004 * a.noise] = 0; img[sp > 1 - 0.004 * a.noise] = 255  # salt & pepper
        img = cv2.GaussianBlur(img, (3, 3), 0.8)
        M = cv2.getRotationMatrix2D((W / 2, H / 2), 0.0, 1.0)
        img = cv2.warpAffine(img, M, (W, H), borderValue=235)
    img = np.clip(img, 0, 255).astype(np.uint8)

    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    imwrite(out / f"{prefix}.png", img)
    (out / f"{prefix}_template.json").write_text(json.dumps(template, indent=2))
    (out / f"{prefix}_truth.json").write_text(json.dumps(truth, indent=2))
    print(f"Created {out/(prefix + '.png')} (+ template & ground truth)")


if __name__ == "__main__":
    main()
