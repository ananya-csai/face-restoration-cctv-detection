"""E3 learned restore-or-not gate (DECISIONS 10.9 F; implementation details in 10.9 F1).

For one detector, a candidate is a P1-image detection with score >= 0.05 (at most 100 per image,
exactly the P3 candidates). The gate looks at
  - the RGB crop of the candidate box enlarged 1.5 times around its centre, resized to 32 x 32, and
  - the three H7 inputs: log box height (P1 pixels), the P1 score s_U, the blur measure,
and outputs the probability that the candidate is a true face. Label: true face = 1 (IoU >= 0.5 to
a scored face), background = 0 (IoU < 0.3 to every face, ignored ones included), others left out
(`analysis.candidate_kind`).

Network: 3 conv blocks (16/32/64 channels; 3x3 conv, batch norm, ReLU, 2x2 max pooling), global
average pooling, joined with the 3 standardised inputs, then 67 -> 32 -> 1 (ReLU between).
Training: class-balanced binary cross-entropy (positive weight = n_bg / n_face), Adam lr 1e-3,
batch 512, 10 epochs, seed 0, no augmentation, the last epoch is kept.
Threshold: on WIDER val candidates (non-LL, 14 conditions), the highest t such that at least 90%
of true-face candidates have p >= t.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from .analysis import candidate_kind
from .pipeline import candidate_blur, merge_candidates

CROP = 32
EXPAND = 1.5
CAND_THR, MAX_CANDS = 0.05, 100
SELECT_SHARE = 0.90
FEATURES = ("log_h", "s_u", "blur")


# ------------------------------------------------------------------ candidates and inputs
def candidates(det, p1: np.ndarray, score_thr: float = 0.02):
    """P3 candidates of one detector on a P1 image, in P1 pixels: (N,5) boxes+scores, (N,5,2) landmarks.
    Same steps as `pipeline.run_image` (detect at 0.02, keep >= 0.05, at most 100, highest first)."""
    d, k = det.detect(p1, score_thr)
    d = np.asarray(d, float).reshape(-1, 5)
    k = np.asarray(k, float).reshape(-1, 5, 2) if k is not None and len(k) else np.zeros((len(d), 5, 2))
    return merge_candidates([(d, k)], CAND_THR, MAX_CANDS)


def crops(img: np.ndarray, boxes: np.ndarray, size: int = CROP, expand: float = EXPAND) -> np.ndarray:
    """(N, size, size, 3) uint8 RGB crops of the boxes enlarged `expand` times around their centre;
    parts outside the image are black."""
    b = np.asarray(boxes, float).reshape(-1, 5)[:, :4] if len(boxes) else np.zeros((0, 4))
    out = np.zeros((len(b), size, size, 3), np.uint8)
    H, W = img.shape[:2]
    for i, (x1, y1, x2, y2) in enumerate(b):
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        w, h = max(x2 - x1, 1.0) * expand, max(y2 - y1, 1.0) * expand
        X1, Y1 = int(math.floor(cx - w / 2)), int(math.floor(cy - h / 2))
        X2, Y2 = max(int(math.ceil(cx + w / 2)), X1 + 1), max(int(math.ceil(cy + h / 2)), Y1 + 1)
        patch = np.zeros((Y2 - Y1, X2 - X1, 3), np.uint8)
        sx1, sy1, sx2, sy2 = max(X1, 0), max(Y1, 0), min(X2, W), min(Y2, H)
        if sx2 > sx1 and sy2 > sy1:
            patch[sy1 - Y1:sy2 - Y1, sx1 - X1:sx2 - X1] = img[sy1:sy2, sx1:sx2]
        out[i] = cv2.resize(patch, (size, size), interpolation=cv2.INTER_AREA)[..., ::-1]
    return out


def features(cands: np.ndarray, blur) -> np.ndarray:
    """(N, 3) H7 inputs: log height (P1 pixels), P1 score, blur."""
    c = np.asarray(cands, float).reshape(-1, 5)
    h = np.log(np.maximum(c[:, 3] - c[:, 1], 1e-3))
    return np.stack([h, c[:, 4], np.asarray(blur, float).reshape(-1)], 1) if len(c) else np.zeros((0, 3))


def labels(cands_p1: np.ndarray, gt_boxes_p1, gt_ignore) -> np.ndarray:
    """1 = true face, 0 = background, -1 = left out (both in the same pixel frame)."""
    k = candidate_kind(np.asarray(cands_p1, float).reshape(-1, 5), gt_boxes_p1, gt_ignore)
    return np.array([1 if x == "face" else 0 if x == "bg" else -1 for x in k], np.int8)


def image_inputs(det, p1: np.ndarray):
    """Candidates, crops and H7 inputs of one detector on one P1 image."""
    cd, _ = candidates(det, p1)
    return cd, crops(p1, cd), features(cd, candidate_blur(p1, cd))


# ------------------------------------------------------------------ network
def make_net():
    import torch.nn as nn

    class GateNet(nn.Module):
        def __init__(self):
            super().__init__()
            blocks, c_in = [], 3
            for c in (16, 32, 64):
                blocks += [nn.Conv2d(c_in, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                           nn.MaxPool2d(2)]
                c_in = c
            self.cnn = nn.Sequential(*blocks, nn.AdaptiveAvgPool2d(1), nn.Flatten())
            self.head = nn.Sequential(nn.Linear(64 + len(FEATURES), 32), nn.ReLU(inplace=True), nn.Linear(32, 1))

        def forward(self, x, f):
            import torch
            return self.head(torch.cat([self.cnn(x), f], 1)).squeeze(1)

    return GateNet()


def _to_input(crops_u8, feats, mean, std, device):
    import torch
    x = torch.as_tensor(np.ascontiguousarray(crops_u8), device=device).permute(0, 3, 1, 2).float() / 255.0 - 0.5
    f = torch.as_tensor((np.asarray(feats, np.float32) - mean) / std, device=device)
    return x, f


def train(crops_u8: np.ndarray, feats: np.ndarray, y: np.ndarray, epochs: int = 10, batch: int = 512,
          lr: float = 1e-3, seed: int = 0, device: str = "cpu", log=print) -> dict:
    """Train one gate. Returns {'state_dict', 'mean', 'std', 'n', 'n_face', 'pos_weight', 'loss'}."""
    import torch

    y = np.asarray(y).reshape(-1)
    assert set(np.unique(y)) <= {0, 1}, "labels must be 0/1 (left-out candidates removed)"
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    feats = np.asarray(feats, np.float32)
    mean, std = feats.mean(0), feats.std(0)
    std[std == 0] = 1.0
    n_face = int(y.sum())
    pos_weight = (len(y) - n_face) / max(n_face, 1)
    net = make_net().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    g = torch.Generator().manual_seed(seed)
    yt = torch.as_tensor(y, dtype=torch.float32)
    hist = []
    for ep in range(epochs):
        net.train()
        order = torch.randperm(len(y), generator=g).numpy()
        tot = 0.0
        for s in range(0, len(order), batch):
            idx = np.sort(order[s:s + batch])
            x, f = _to_input(crops_u8[idx], feats[idx], mean, std, device)
            loss = lossf(net(x, f), yt[idx].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(idx)
        hist.append(tot / len(y))
        log(f"   epoch {ep + 1}/{epochs}: loss {hist[-1]:.4f}")
    return {"state_dict": {k: v.detach().cpu() for k, v in net.state_dict().items()},
            "mean": mean.tolist(), "std": std.tolist(), "n": int(len(y)), "n_face": n_face,
            "pos_weight": float(pos_weight), "loss": hist, "epochs": epochs, "seed": seed}


class Gate:
    """A trained gate: p = gate.prob(crops, feats); restore if p >= threshold."""

    def __init__(self, ckpt: dict, threshold: float | None = None, device: str = "cpu"):
        self.net = make_net()
        self.net.load_state_dict(ckpt["state_dict"])
        self.net.eval().to(device)
        self.mean = np.asarray(ckpt["mean"], np.float32)
        self.std = np.asarray(ckpt["std"], np.float32)
        self.threshold = threshold
        self.device = device

    def prob(self, crops_u8: np.ndarray, feats: np.ndarray, batch: int = 4096) -> np.ndarray:
        import torch
        if not len(crops_u8):
            return np.zeros(0)
        out = []
        with torch.no_grad():
            for s in range(0, len(crops_u8), batch):
                x, f = _to_input(crops_u8[s:s + batch], feats[s:s + batch], self.mean, self.std, self.device)
                out.append(torch.sigmoid(self.net(x, f)).cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    def select(self, crops_u8, feats) -> np.ndarray:
        if self.threshold is None:
            raise ValueError("gate threshold not set")
        return self.prob(crops_u8, feats) >= self.threshold


def threshold_for_share(p_face: np.ndarray, share: float = SELECT_SHARE) -> float:
    """Highest t such that at least `share` of the true-face candidates have p >= t."""
    p = np.sort(np.asarray(p_face, float))[::-1]
    if not len(p):
        raise ValueError("no true-face candidates")
    return float(p[int(math.ceil(share * len(p))) - 1])


def auc(p: np.ndarray, y: np.ndarray) -> float:
    """Area under the ROC curve (ties count half)."""
    from scipy.stats import rankdata
    p, y = np.asarray(p, float), np.asarray(y).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if not n1 or not n0:
        return float("nan")
    r = rankdata(p)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
