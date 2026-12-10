"""Train the CNN.   python -m hwr.train --dataset mnist --epochs 8"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from .dataset import get_datasets
from .model import HandwritingCNN
from .utils import pick_device


def run_epoch(model, loader, device, optimizer=None, scheduler=None):
    train = optimizer is not None
    model.train(train)
    loss_sum, correct, total = 0.0, 0, 0
    crit = nn.CrossEntropyLoss(label_smoothing=0.05 if train else 0.0)
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = crit(out, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            total += len(y)
    return loss_sum / total, correct / total


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="mnist",
                   help="mnist | emnist_digits | emnist_letters | emnist_balanced | emnist_byclass | offline_digits")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--data-root", default="data")
    p.add_argument("--out", default=None, help="checkpoint path (default models/<dataset>_cnn.pt)")
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args(argv)

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = pick_device(a.device)
    out = Path(a.out or f"models/{a.dataset}_cnn.pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device} | Dataset: {a.dataset}")

    tr_aug, tr_plain, test, classes = get_datasets(a.dataset, a.data_root, augment=not a.no_augment)
    n = len(tr_aug)
    perm = np.random.RandomState(a.seed).permutation(n)
    n_val = max(1, int(0.1 * n))
    val_idx, tr_idx = perm[:n_val].tolist(), perm[n_val:].tolist()
    mk = lambda ds, shuffle: DataLoader(ds, batch_size=a.batch_size, shuffle=shuffle,
                                        num_workers=a.workers, pin_memory=device.type == "cuda")
    train_loader = mk(Subset(tr_aug, tr_idx), True)
    val_loader = mk(Subset(tr_plain, val_idx), False)
    test_loader = mk(test, False)
    print(f"train={len(tr_idx)} val={len(val_idx)} test={len(test)} classes={len(classes)}")

    model = HandwritingCNN(len(classes)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, epochs=a.epochs,
                                                steps_per_epoch=len(train_loader))
    history, best = [], 0.0
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        tl, ta = run_epoch(model, train_loader, device, opt, sched)
        vl, va = run_epoch(model, val_loader, device)
        history.append(dict(epoch=ep, train_loss=tl, train_acc=ta, val_loss=vl, val_acc=va))
        print(f"epoch {ep:02d}/{a.epochs} train_loss={tl:.4f} train_acc={ta:.4f} "
              f"val_loss={vl:.4f} val_acc={va:.4f} ({time.time()-t0:.0f}s)")
        if va >= best:
            best = va
            torch.save({"state_dict": model.state_dict(), "classes": classes, "dataset": a.dataset,
                        "arch": "HandwritingCNN", "val_acc": va}, out)

    ckpt = torch.load(out, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    _, test_acc = run_epoch(model, test_loader, device)
    ckpt["test_acc"] = test_acc
    torch.save(ckpt, out)
    print(f"\nBest val acc: {best:.4f} | TEST accuracy: {test_acc:.4f}\nSaved model -> {out}")

    (out.parent / f"{out.stem}_history.json").write_text(json.dumps(history, indent=2))
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        ep = [h["epoch"] for h in history]
        ax[0].plot(ep, [h["train_loss"] for h in history], label="train"); ax[0].plot(ep, [h["val_loss"] for h in history], label="val")
        ax[0].set_title("Loss"); ax[0].legend()
        ax[1].plot(ep, [h["train_acc"] for h in history], label="train"); ax[1].plot(ep, [h["val_acc"] for h in history], label="val")
        ax[1].set_title("Accuracy"); ax[1].legend()
        fig.tight_layout(); fig.savefig(out.parent / f"{out.stem}_curves.png", dpi=120)
    except Exception as e:  # plotting must never break training
        print("Could not save curves:", e)
    return test_acc


if __name__ == "__main__":
    main()
