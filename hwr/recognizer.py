"""Stage 3 - Classification: wraps a trained checkpoint."""
from __future__ import annotations
import numpy as np
import torch
from .model import HandwritingCNN
from .utils import pick_device


class Recognizer:
    def __init__(self, ckpt_path: str, device: str | None = None):
        self.device = pick_device(device)
        ckpt = torch.load(ckpt_path, map_location=self.device)
        self.classes: str = ckpt["classes"]
        self.meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
        self.model = HandwritingCNN(len(self.classes)).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

    @torch.no_grad()
    def predict(self, images: np.ndarray, allowed: str | None = None, top_k: int = 3):
        """images: (N,28,28) float in [0,1] (ink bright). Returns list of dicts."""
        if len(images) == 0:
            return []
        x = torch.from_numpy(np.asarray(images, np.float32)).unsqueeze(1).to(self.device)
        logits = self.model(x)
        if allowed:
            mask = torch.tensor([c in allowed for c in self.classes], device=self.device)
            if not mask.any():
                raise ValueError("None of the allowed characters exist in this model's classes.")
            logits = logits.masked_fill(~mask, float("-inf"))
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        out = []
        for p in probs:
            idx = np.argsort(-p)[:top_k]
            out.append({"char": self.classes[idx[0]], "confidence": float(p[idx[0]]),
                        "top_k": [(self.classes[i], float(p[i])) for i in idx if p[i] > 0]})
        return out
