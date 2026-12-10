"""Evaluate a trained model on the test split.  python -m hwr.evaluate --model models/mnist_cnn.pt"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix

from .dataset import get_datasets
from .model import HandwritingCNN
from .utils import pick_device


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--data-root", default="data")
    p.add_argument("--out-dir", default="outputs")
    p.add_argument("--device", default=None)
    a = p.parse_args(argv)

    device = pick_device(a.device)
    ckpt = torch.load(a.model, map_location=device)
    classes = ckpt["classes"]
    model = HandwritingCNN(len(classes)).to(device)
    model.load_state_dict(ckpt["state_dict"]); model.eval()
    _, _, test, _ = get_datasets(ckpt["dataset"], a.data_root, augment=False)

    ys, ps = [], []
    with torch.no_grad():
        for x, y in DataLoader(test, batch_size=512):
            ps.append(model(x.to(device)).argmax(1).cpu().numpy()); ys.append(y.numpy())
    y, pr = np.concatenate(ys), np.concatenate(ps)
    acc = float((y == pr).mean())
    print(f"Test accuracy: {acc:.4f}\n")
    labels = list(range(len(classes)))
    print(classification_report(y, pr, labels=labels, target_names=list(classes), digits=4, zero_division=0))

    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y, pr, labels=labels)
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    size = 6 if len(classes) <= 12 else 12
    fig, ax = plt.subplots(figsize=(size, size))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(labels); ax.set_yticks(labels)
    ax.set_xticklabels(list(classes), fontsize=8 if len(classes) < 30 else 6)
    ax.set_yticklabels(list(classes), fontsize=8 if len(classes) < 30 else 6)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"Confusion matrix (acc={acc:.3f})")
    if len(classes) <= 12:
        for i in labels:
            for j in labels:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    path = out / f"confusion_matrix_{Path(a.model).stem}.png"
    fig.savefig(path, dpi=130)
    print(f"Saved confusion matrix -> {path}")


if __name__ == "__main__":
    main()
