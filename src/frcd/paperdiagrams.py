"""Flowcharts, network diagram, equations, algorithm and set-up tables for the paper (notebook 17a).

No result is used here. Every constant is read from the code or the frozen files where that is possible
(degradation ranges, thresholds, network layers), so the diagrams cannot drift away from what was run."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import degrade, gate
from .paperfigs import C_ALL, C_GRV, C_ORA, COL1, COL2, DET, DETS, GREY, INK, NOTE

SOFT = {C_GRV: "#eaf2fc", C_ALL: "#fdeee7", C_ORA: "#e6f4f1", "#8a8a8a": "#f6f6f6"}
LINE = "#8a8a8a"


# ------------------------------------------------------------------ drawing helpers
def _canvas(w: float, h: float):
    """Axes in units of 0.01 x the width; returns (fig, ax, height in the same units)."""
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes((0.004, 0.006, 0.992, 0.988))
    H = 100 * h / w
    ax.set_xlim(0, 100); ax.set_ylim(0, H); ax.axis("off")
    return fig, ax, H


def _U(ax) -> float:
    """Axis units per typographic point."""
    return 100 / (72 * ax.figure.get_figwidth())


def _box(ax, x, y, w, h, title="", body="", col=LINE, fs=8.0, bfs=7.0, r=0.8, lw=None, tcol=None, dash=False):
    """Rounded box with its lower left corner at (x, y); bold title and text below it, centred as one block."""
    from matplotlib.patches import FancyBboxPatch
    strong = col != LINE
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", lw=lw or (1.2 if strong else 0.8), ec=col,
                                fc=SOFT.get(col, "white"), ls=(0, (3, 1.6)) if dash else "-", zorder=3))
    c, u = tcol or (col if strong else INK), _U(ax)
    if body and title:
        ht, hb = (title.count("\n") + 1) * fs * 1.2 * u, (body.count("\n") + 1) * bfs * 1.32 * u
        top = y + h / 2 + (ht + 1.5 * u + hb) / 2
        ax.text(x + w / 2, top - ht / 2, title, ha="center", va="center", fontsize=fs, weight="bold", color=c, zorder=4, linespacing=1.15)
        ax.text(x + w / 2, top - ht - 1.5 * u - hb / 2, body, ha="center", va="center", fontsize=bfs, linespacing=1.2, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title or body, ha="center", va="center", fontsize=fs if title else bfs, weight="bold" if title else "normal",
                color=c if title else INK, linespacing=1.2, zorder=4)


def _arrow(ax, p, q, text="", dx=0.0, dy=0.0, col=INK, lw=0.9, ha="center"):
    from matplotlib.patches import FancyArrowPatch
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=lw, color=col, shrinkA=0, shrinkB=0, zorder=2))
    if text:
        ax.text((p[0] + q[0]) / 2 + dx, (p[1] + q[1]) / 2 + dy, text, fontsize=6.9, ha=ha, va="center", style="italic", color=GREY, zorder=5)


def _line(ax, pts, col=INK, lw=0.9, ls="-"):
    x, y = zip(*pts)
    ax.plot(x, y, color=col, lw=lw, ls=ls, zorder=2, solid_capstyle="round")


# ------------------------------------------------------------------ flowcharts
def fig_study(n: dict):
    """The whole study in one flowchart. n: image counts (testA, testB, dark, choke)."""
    fig, ax, H = _canvas(COL2, 3.2)
    X, Wd = (0.4, 20.0, 40.6, 64.6, 81.0), (16.6, 17.6, 21.0, 13.4, 18.6)
    for x, w, t in zip(X, Wd, ("Images", "Damage", "Before detection", "Detector", "Measured")):
        ax.text(x + w / 2, H - 0.2, t, ha="center", va="top", fontsize=8.6, weight="bold")
    h, g = 4.4, 0.85
    top, bot = H - 3.6, H - 3.6 - 7 * h - 6 * g
    hh = 8.8
    yc = [top - hh / 2, (top + bot) / 2, bot + hh / 2]
    for y, t, b in zip(yc, ("WIDER FACE", "DARK FACE", "ChokePoint"), (f"test-A: {n['testA']} images\ntest-B: {n['testB']} new images", f"{n['dark']} real night\nstreet images", f"{n['choke']} real CCTV\nframes, 2 cameras")):
        _box(ax, X[0], y - hh / 2, Wd[0], hh, t, b)
        _arrow(ax, (X[0] + Wd[0], y), (X[1], y))
    for y, t, b in zip(yc, ("Synthetic", "None added", "None, 4$\\times$, 8$\\times$"), ("2$\\times$ or 4$\\times$ smaller with\n7 damage settings each", "real darkness\nand sensor noise", "original frame, or\nonly made smaller")):
        _box(ax, X[1], y - hh / 2, Wd[1], hh, t, b)
    ax.text(X[1] + Wd[1] / 2, bot - 0.9, "dark images also after\nbrightening (Zero-DCE)", fontsize=7, ha="center", va="top", color=GREY, linespacing=1.15)
    m2, mid = X[1] + Wd[1] + 1.55, yc[1]
    for y in yc:
        _line(ax, [(X[1] + Wd[1], y), (m2, y)])
    _line(ax, [(m2, yc[0]), (m2, yc[2])])
    _arrow(ax, (m2, mid), (X[2] - 0.6, mid))
    y = top
    for t, c in (("No upscaling", LINE), ("Bicubic upscaling", LINE), ("Real-ESRGAN", LINE), ("Official restoration tools", LINE), ("Restore every candidate", C_ALL), ("Restore true faces (oracle)", C_ORA), ("GRV (ours)", C_GRV)):
        y -= h
        _box(ax, X[2], y, Wd[2], h, t, col=c, fs=7.6)
        y -= g
    ax.text(X[2] + Wd[2] / 2, bot - 0.9, "restorers: GFPGAN, CodeFormer\n(DifFace on 150 images)", fontsize=7, ha="center", va="top", color=GREY, linespacing=1.15)
    y1, y2 = mid + 6.2, mid - 9.6
    _box(ax, X[3], y1 - 6.4, Wd[3], 12.8, "Pretrained", "RetinaFace\nSCRFD\nYOLO5Face")
    _box(ax, X[3], y2 - 5.0, Wd[3], 10.0, "Fine-tuned", "RetinaFace\nYOLO5Face")
    ax.text(X[3] + Wd[3] / 2, y2 - 5.9, "bicubic or GRV input", fontsize=7, ha="center", va="top", color=GREY)
    m3 = X[2] + Wd[2] + 1.5
    _line(ax, [(X[2] + Wd[2] + 0.6, mid), (m3, mid)]); _line(ax, [(m3, y1), (m3, y2)])
    _arrow(ax, (m3, y1), (X[3], y1)); _arrow(ax, (m3, y2), (X[3], y2))
    m4 = X[3] + Wd[3] + 1.4
    _line(ax, [(X[3] + Wd[3], y1), (m4, y1)]); _line(ax, [(X[3] + Wd[3], y2), (m4, y2)]); _line(ax, [(m4, y1), (m4, y2)])
    _arrow(ax, (m4, mid), (X[4] - 0.4, mid))
    M = (("AP$_{50}$, AP$_{75}$, by face size", 4.2), ("Recall and false alarms\nat one fixed threshold", 6.6), ("Invented-face rate $H$", 4.2), ("Face quality:\nPSNR, SSIM, LPIPS", 6.6), ("Time per image", 4.2))
    gg = (top - bot - sum(v for _, v in M)) / 4
    y = top
    for t, v in M:
        y -= v
        _box(ax, X[4], y, Wd[4], v, body=t, bfs=7.2)
        y -= gg
    ax.text(X[4] + Wd[4] / 2, bot - 0.9, "paired bootstrap,\n95% intervals, Holm", fontsize=7, ha="center", va="top", color=GREY, linespacing=1.15)
    return fig


def fig_pipelines():
    """What each pipeline does, step by step."""
    fig, ax, H = _canvas(COL2, 3.66)
    cols = (("Enlarge", 23.0, 11.8), ("Detect", 36.8, 9.4), ("Choose faces", 48.2, 14.4), ("Restore", 64.6, 11.4), ("Detect again", 78.0, 8.2), ("Re-score", 88.2, 9.2))
    for t, x, w in cols:
        ax.text(x + w / 2, H - 0.2, t, fontsize=8, weight="bold", ha="center", va="top")
    D = "detector"
    R = [("No upscaling", LINE, (None, D)), ("Bicubic upscaling", LINE, ("bicubic", D)), ("Real-ESRGAN", LINE, ("Real-ESRGAN", D)),
         ("Official tools", LINE, ("Real-ESRGAN\n(background)", "its own\nface finder", "all it finds", "GFPGAN or\nCodeFormer", D)),
         ("Restore every candidate", C_ALL, ("bicubic", D, "all with\nscore $\\geq$ 0.05", "GFPGAN or\nCodeFormer", D)),
         ("Oracle (upper bound)", C_ORA, ("bicubic", D, "true faces only\n(from the labels)", "GFPGAN or\nCodeFormer", D)),
         ("GRV (ours)", C_GRV, ("bicubic", D, "gate network", "GFPGAN or\nCodeFormer", D, "verify step")),
         ("Gate + verify only", LINE, ("bicubic", D, "gate network", None, None, "verify step")),
         ("Fine-tuned detector", LINE, ("bicubic", "fine-tuned\ndetector"))]
    h, g = 4.55, 0.85
    y = H - 3.2
    for name, c, st in R:
        y -= h
        ax.text(0.4, y + h / 2, name, fontsize=7.9, va="center", ha="left", weight="bold" if c != LINE else "normal", color=c if c != LINE else INK)
        last = None
        for (t, x, w), s in zip(cols, st):
            if s is None:
                continue
            _box(ax, x, y, w, h, body=s, col=c if (c == C_GRV and t in ("Choose faces", "Re-score")) or (c in (C_ALL, C_ORA) and t == "Choose faces") else LINE, r=0.6)
            if last is not None:
                _arrow(ax, (last, y + h / 2), (x, y + h / 2))
            last = x + w
        _arrow(ax, (last, y + h / 2), (last + 1.9, y + h / 2), col=GREY)
        y -= g
    return fig


def fig_protocol(n: dict):
    """Which data was used for what, and what was frozen before which test."""
    fig, ax, H = _canvas(COL2, 2.3)
    for x, t in ((18.9, "Learn and tune"), (47.7, "Freeze"), (79.6, "Test (scored only)")):
        ax.text(x, H - 0.2, t, fontsize=8.6, weight="bold", va="top", ha="center")
    a, b = H - 8.4, H - 23.6                                    # centre lines of the two rows
    _box(ax, 0.4, a - 4.6, 14.4, 9.2, "WIDER val", f"{n['val']} images $\\times$\n14 conditions")
    _box(ax, 0.4, b - 4.6, 14.4, 9.2, "WIDER train", f"{n['train']:,} images,\nsame damage")
    _box(ax, 19.0, a - 4.6, 18.4, 9.2, "Study", "one score threshold\nper detector")
    _box(ax, 19.0, b - 1.8, 18.4, 8.8, "GRV", "gate network (train);\ngate cut, verify (val)", col=C_GRV)
    _box(ax, 19.0, b - 8.4, 18.4, 5.6, "Fine-tuning", "2 detectors (cuts on val)")
    _arrow(ax, (14.8, a), (19.0, a))
    _line(ax, [(16.9, a), (16.9, b + 4.6)]); _arrow(ax, (16.9, b + 4.6), (19.0, b + 4.6))
    _line(ax, [(14.8, b), (16.9, b)]); _line(ax, [(16.9, b + 1.4), (16.9, b - 5.6)])
    _arrow(ax, (16.9, b + 1.4), (19.0, b + 1.4)); _arrow(ax, (16.9, b - 5.6), (19.0, b - 5.6))
    _box(ax, 41.4, a - 4.6, 12.6, 9.2, "Protocol v1", "rules, H1\u2013H7,\nthresholds", lw=1.2)
    _box(ax, 41.4, b - 6.8, 12.6, 11.8, "Protocol v2", "G1\u2013G5, gate,\nverify weights,\nnew test set", lw=1.2, col=C_GRV)
    _arrow(ax, (37.4, a), (41.4, a)); _arrow(ax, (37.4, b + 2.6), (41.4, b + 2.6)); _arrow(ax, (37.4, b - 5.6), (41.4, b - 5.6))
    c = b - 0.9
    _box(ax, 60.0, a - 4.6, 12.6, 9.2, "Test-A", f"{n['testA']} images")
    _box(ax, 60.0, c - 4.6, 12.6, 9.2, "Test-B", f"{n['testB']} images,\nnever used before", col=C_GRV)
    _box(ax, 77.6, a - 4.6, 21.8, 9.2, "Real images", f"DARK FACE {n['dark']},\nChokePoint {n['choke']}")
    _arrow(ax, (54.0, a), (60.0, a)); _arrow(ax, (72.6, a), (77.6, a)); _arrow(ax, (54.0, c), (60.0, c), col=C_GRV)
    ym = (a - 4.6 + c + 4.6) / 2
    _line(ax, [(57.0, c), (57.0, ym), (88.5, ym)], col=C_GRV); _arrow(ax, (66.3, ym), (66.3, a - 4.6), col=C_GRV); _arrow(ax, (88.5, ym), (88.5, a - 4.6), col=C_GRV)
    _box(ax, 77.6, c - 4.6, 21.8, 9.2, "Confirmed only if", "it holds on test-A\nand on test-B", col=C_GRV, dash=True)
    _arrow(ax, (72.6, c), (77.6, c), col=C_GRV)
    return fig


def fig_damage():
    """The synthetic damage chain in capture order, with the parameter ranges read from the code."""
    r = degrade.RANGES

    def f(k):
        a, b = r[k]
        return f"{a:g}\u2013{b:g}"
    fig, ax, H = _canvas(COL2, 1.3)
    S = [("Clean image", "", ""), ("Smaller", "area average", "$s$ = 2 or 4\n(2 or 4)"), ("Optical blur", "Gaussian", f"$\\sigma$ = {f('blur_sigma')} px\n({f('c_blur_sigma')})"),
         ("Motion blur", "line, any\nangle", f"{f('motion_len')} px\n({f('c_motion_len')})"), ("Low light", "exposure in\nlinear light", f"$e$ = {f('lowlight_exp')}\n({f('c_lowlight_exp')})"),
         ("Noise", "shot + read,\nlinear light", f"$a$ = {f('noise_shot')}\n({f('c_noise_shot')})\n$b$ = {f('noise_read')}\n({f('c_noise_read')})"),
         ("H.264", "one frame,\nyuv420p", f"CRF {f('h264_crf')}\n({f('c_h264_crf')})"), ("Damaged\nimage", "", "")]
    w, g = 10.6, 1.98
    x, h = 0.4, 7.8
    y = H - h - 0.4
    for i, (t, b, p) in enumerate(S):
        _box(ax, x, y, w, h, t, b, fs=7.6)
        if p:
            ax.text(x + w / 2, y - 0.8, p, fontsize=7, ha="center", va="top", linespacing=1.2, color=INK)
        if i < len(S) - 1:
            _arrow(ax, (x + w, y + h / 2), (x + w + g, y + h / 2))
        x += w + g
    ax.text(0.4 + w / 2, y - 0.8, "used alone\n(in \u201ccombined\u201d)", fontsize=7, color=GREY, va="top", ha="center", linespacing=1.2)
    return fig


def fig_invented_rule():
    """How an invented face is counted (DECISIONS 10.5), as a decision flow."""
    fig, ax, H = _canvas(COL1, 2.62)
    fs, w, h = 7.3, 58.0, 11.0
    ys = [H - 11.6 - 17.6 * i for i in range(4)]
    T = ["Candidate box on the bicubic image\n(detector score $\\geq$ 0.05)", "Does it overlap a labelled face\n(IoU $\\geq$ 0.3)?", "Does the detector already report\nit as a face (score $\\geq$ $\\tau$)?", "After restoration: is a face reported\nat this place (IoU $\\geq$ 0.5)?"]
    for i, (y, t) in enumerate(zip(ys, T)):
        _box(ax, 1.0, y, w, h, body=t, bfs=fs, r=1.4)
        if i < 3:
            _arrow(ax, (30.0, y), (30.0, ys[i + 1] + h), "no" if i else "", dx=3.4)
    ax.text(36.0, (ys[2] + ys[3] + h) / 2, "counts as a background spot", fontsize=7, color=INK, va="center")
    for i, t in ((1, "not background"), (2, "already a\nfalse alarm")):
        _box(ax, 72.0, ys[i] + 0.8, 27.0, 9.4, body=t, bfs=7, r=1.4)
        _arrow(ax, (59.0, ys[i] + 5.5), (72.0, ys[i] + 5.5), "yes", dy=2.2)
    _box(ax, 72.0, ys[3] + 0.8, 27.0, 9.4, "invented face", col=C_ALL, fs=fs, r=1.4)
    _arrow(ax, (59.0, ys[3] + 5.5), (72.0, ys[3] + 5.5), "yes", dy=2.2)
    ax.text(50.0, 2.8, "$H$ = invented faces / background spots", fontsize=8.2, ha="center", va="center", weight="bold")
    return fig


def fig_networks():
    """(a) the gate network, (b) the verify step."""
    from matplotlib.patches import Polygon, Rectangle
    fig, ax, H = _canvas(COL2, 2.0)
    ax.text(0.4, H - 0.2, "(a) Gate: is this candidate a real face?", fontsize=8.6, weight="bold", va="top")
    ym, yl = H - 11.8, H - 20.2

    def vol(x, size, depth, lab, col):
        """A feature volume drawn as an oblique block, `size` high and `depth` wide."""
        d = 0.34 * size
        y = ym - size / 2
        ax.add_patch(Rectangle((x, y), depth, size, fc=col, ec=INK, lw=0.6, zorder=3))
        ax.add_patch(Polygon([(x, y + size), (x + d, y + size + d * 0.6), (x + depth + d, y + size + d * 0.6), (x + depth, y + size)], fc=col, ec=INK, lw=0.6, alpha=0.75, zorder=3))
        ax.add_patch(Polygon([(x + depth, y), (x + depth + d, y + d * 0.6), (x + depth + d, y + size + d * 0.6), (x + depth, y + size)], fc=col, ec=INK, lw=0.6, alpha=0.55, zorder=3))
        ax.text(x + depth / 2 + d / 2, yl, lab, fontsize=7, ha="center", va="top", linespacing=1.15)
        return x + depth + d
    ch = [m.out_channels for m in gate.make_net().cnn if hasattr(m, "out_channels")]
    size = gate.CROP
    e = vol(1.6, 9.6, 1.0, f"crop\n{size}$\\times${size}$\\times$3", "#dfe8f3")
    x, b0 = e + 4.6, e
    for k, c in enumerate(ch):
        size //= 2
        _arrow(ax, (e + 0.4, ym), (x - 0.4, ym))
        e = vol(x, (7.4, 5.4, 3.7)[k], (1.5, 2.2, 3.2)[k], f"block {k + 1}\n{size}$\\times${size}$\\times${c}", "#bcd4ee")
        x = e + 4.6
    _arrow(ax, (e + 0.4, ym), (x + 0.6, ym), "average", dx=0.0, dy=1.5)
    x += 0.8
    ax.add_patch(Rectangle((x, ym - 5.0), 1.4, 7.6, fc="#bcd4ee", ec=INK, lw=0.6, zorder=3)); ax.text(x + 0.7, ym + 3.1, "64", fontsize=7, ha="center", va="bottom")
    ax.add_patch(Rectangle((x, ym - 7.0), 1.4, 2.0, fc="#f3d9c9", ec=INK, lw=0.6, zorder=3))
    ax.text(x + 0.7, yl, "+3: size,\nscore, blur", fontsize=7, ha="center", va="top", linespacing=1.15)
    x2 = x + 5.4
    _arrow(ax, (x + 1.4, ym - 2.0), (x2, ym - 2.0))
    ax.add_patch(Rectangle((x2, ym - 5.2), 1.4, 6.4, fc="#bcd4ee", ec=INK, lw=0.6, zorder=3)); ax.text(x2 + 0.7, ym + 1.7, "32", fontsize=7, ha="center", va="bottom")
    x3 = x2 + 5.0
    _arrow(ax, (x2 + 1.4, ym - 2.0), (x3, ym - 2.0))
    _box(ax, x3, ym - 4.8, 7.2, 5.6, body="$p$ (face)", bfs=7.4, col=C_GRV)
    npar = sum(int(p.numel()) for p in gate.make_net().parameters())
    ax.text(0.4, 0.5, f"Crop: candidate box $\\times$ {gate.EXPAND:g}. Block: 3$\\times$3 convolution, batch norm, ReLU, 2$\\times$2 max pooling. {npar:,} weights.", fontsize=7, color=GREY, va="bottom")
    # (b)
    X = 68.4
    _line(ax, [(X - 1.6, 0.6), (X - 1.6, H - 0.6)], col="#c9c9c9", lw=0.7)
    ax.text(X, H - 0.2, "(b) Verify: new score per detection", fontsize=8.6, weight="bold", va="top")
    y, ym2 = H - 3.4, []
    for t in ("its own score", "best score at this\nplace before restoring", "gate probability", "face height"):
        hh = 5.4 if "\n" in t else 4.0
        y -= hh
        _box(ax, X, y, 15.6, hh, body=t, r=0.6)
        ym2.append(y + hh / 2)
        y -= 0.8
    yc = float(np.mean(ym2))
    for v in ym2:
        _arrow(ax, (X + 15.6, v), (X + 18.6, yc + (v - yc) * 0.25))
    _box(ax, X + 18.6, yc - 3.7, 7.2, 7.4, body="logistic\nregression", col=C_GRV)
    _arrow(ax, (X + 25.8, yc), (X + 27.6, yc)); ax.text(X + 27.9, yc, "new\nscore", fontsize=7, va="center", ha="left", linespacing=1.1)
    ax.text(X, 0.5, "Fitted on WIDER val. Boxes stay the same.", fontsize=7, color=GREY, va="bottom")
    return fig


# ------------------------------------------------------------------ equations and algorithm
def equations() -> str:
    """Numbered equations with the constants used in the code, set for one IEEE column. Copy each into its section."""
    return NOTE + r"""% Needs amsmath, amssymb. Symbols: y clean image, x low-resolution image, u enlarged image, D detector, R restorer.
% --- Degradation (code: frcd.degrade). A step that a condition does not use is left out.
\begin{equation}
v = m_{\ell,\theta} * g_{\sigma} * (y\!\downarrow_{s}), \qquad z = e\,v^{2.2},
\label{eq:damage}
\end{equation}
\begin{equation}
x = \mathcal{C}_{q}\big([z + n]_0^1{}^{\,1/2.2}\big), \quad n \sim \mathcal{N}\big(0,\; a\,[z]_0^1 + b^{2}\big),
\label{eq:noise}
\end{equation}
% y v s: area-average shrinking by s in {2,4}; g: Gaussian blur; m: motion kernel (length l, angle theta); e: exposure;
% a, b: shot and read noise; [.]_0^1: clipping to [0,1]; C_q: H.264 with quality factor q.
% --- Candidates and gate (code: frcd.pipeline, frcd.gate)
\begin{equation}
\begin{aligned}
u &= \mathrm{bicubic}_{s}(x),\\
\mathcal{C} &= \mathrm{top}_{100}\{(b_i, s_i, l_i) \in D(u) : s_i \ge 0.05\},
\end{aligned}
\label{eq:cands}
\end{equation}
\begin{equation}
\begin{aligned}
p_i &= \operatorname{sigmoid} f_{\theta}\big(u[1.5\,b_i],\, \bar z_i\big),\\
z_i &= \big(\log h_i,\; s_i,\; \log(1+\operatorname{Var}\nabla^{2} u[b_i])\big),
\end{aligned}
\label{eq:gate}
\end{equation}
% b_i box, s_i score, l_i five landmarks, h_i box height; u[.] crop; \bar z_i: z_i standardised with the training mean and deviation.
\begin{equation}
\mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N}\Big[\tfrac{N_{\mathrm{bg}}}{N_{\mathrm{face}}}\, y_i \log p_i + (1-y_i)\log(1-p_i)\Big],
\label{eq:gateloss}
\end{equation}
\begin{equation}
\mathcal{G} = \{ i : p_i \ge t \}, \quad
t = \max\{ t' : \Pr_{i \in \mathcal{F}_{\mathrm{val}}}(p_i \ge t') \ge 0.9 \},
\label{eq:select}
\end{equation}
% y_i = 1 for a true face; F_val: candidates on WIDER val that are true faces (IoU >= 0.5).
% --- Restore (code: frcd.restore)
\begin{equation}
\hat u \leftarrow (1-M_i)\odot \hat u + M_i \odot A_i^{-1}\big(R(A_i(u))\big) \quad \forall i \in \mathcal{G},
\label{eq:restore}
\end{equation}
% start: \hat u = u. A_i: alignment of face i to 512 x 512 from its landmarks l_i; M_i: soft paste mask.
% Restore-all uses G = C, the oracle uses G = true faces.
% --- Verify (code: frcd.grv)
\begin{equation}
\phi_j = \big(\operatorname{logit} q_j,\; \operatorname{logit} \max_{k \in \mathcal{M}_j} s^{u}_{k},\; p_{i(j)},\; \log h_j\big),
\label{eq:features}
\end{equation}
\begin{equation}
q'_j = \operatorname{sigmoid}\big(w^{\top}(\phi_j-\mu)/\nu + w_0\big),
\label{eq:verify}
\end{equation}
% (d_j, q_j): detections on \hat u; M_j: detections on u with IoU >= 0.5 to d_j, s^u_k their scores (0.02 if there is none); i(j): candidate
% with the highest IoU to d_j (p = 0 if that IoU is below 0.5); h_j: height of d_j; scores are clipped to [0.02, 0.999]; mu, nu: mean and deviation on WIDER val.
% --- Evaluation (code: frcd.evaluate, frcd.analysis, frcd.stats)
\begin{equation}
\mathrm{AP}_{50} = \sum_{k}(r_k - r_{k-1})\max_{k'\ge k} \pi_{k'},
\label{eq:ap}
\end{equation}
\begin{equation}
\tau = \min\{t : \mathrm{FP}_{\mathrm{val}}(t) \le N_{\mathrm{val}}\},
\label{eq:tau}
\end{equation}
\begin{equation}
\begin{aligned}
\mathcal{B} &= \{c\in\mathcal{C} : \max_{g}\mathrm{IoU}(c,g) < 0.3,\; s_c < \tau_D\},\\
H &= |\{c\in\mathcal{B} : \rho(c) \ge \tau\}| \,/\, |\mathcal{B}|,
\end{aligned}
\label{eq:invented}
\end{equation}
% r_k, pi_k: recall and precision after the k-th highest score; FP_val(t): false positives with score >= t over all N_val image-conditions;
% g: labelled faces, ignored ones included; tau_D: threshold of the unchanged detector on u; tau: threshold of the pipeline;
% rho(c): highest score of a detection after restoration with IoU >= 0.5 to c.
\begin{equation}
\begin{aligned}
\Delta &= \mathrm{AP}_{50}(P) - \mathrm{AP}_{50}(Q),\\
P \text{ is } &\begin{cases}\text{better} & \text{if } \Delta^{*}_{2.5\%} > 0.01,\\ \text{worse} & \text{if } \Delta^{*}_{97.5\%} < -0.01,\\ \text{practically equal} & \text{otherwise,}\end{cases}
\end{aligned}
\label{eq:verdict}
\end{equation}
\begin{equation}
p = \min\big\{1,\; 2\min(\Pr[\Delta^{*} \le 0],\, \Pr[\Delta^{*} \ge 0])\big\},
\label{eq:p}
\end{equation}
% p-values of one family are corrected with Holm's method. Delta*: percentiles over 1,000 paired bootstrap resamples of the images (ChokePoint: of the person walks).
"""


def algorithm() -> str:
    return NOTE + r"""% Needs: \usepackage{algorithm}, \usepackage{algpseudocode}
\begin{algorithm}[t]
\caption{Gate--Restore--Verify (GRV) for one frame}
\label{alg:grv}
\begin{algorithmic}[1]
\Require low-resolution frame $x$, scale $s$, detector $D$, restorer $R$, gate $f_{\theta}$ with cut $t$, verify weights $(w, w_0, \mu, \nu)$, threshold $\tau$
\State $u \gets \mathrm{bicubic}_s(x)$
\State $U \gets D(u)$ \Comment{boxes, scores, landmarks}
\State $\mathcal{C} \gets$ top 100 detections in $U$ with score $\ge 0.05$
\State $\hat u \gets u$
\ForAll{candidates $c_i = (b_i, s_i, l_i) \in \mathcal{C}$}
  \State $p_i \gets \operatorname{sigmoid}(f_{\theta}(u[1.5\,b_i], \bar z_i))$ \Comment{\textbf{gate}}
  \If{$p_i \ge t$}
    \State paste $R(\text{aligned } c_i)$ into $\hat u$ \Comment{\textbf{restore}}
  \EndIf
\EndFor
\State $V \gets D(\hat u)$ \Comment{same detector, whole image}
\ForAll{detections $(d_j, q_j) \in V$}
  \State build $\phi_j$ from $q_j, U, \{p_i\}, d_j$ \Comment{Eq.~(\ref{eq:features})}
  \State $q'_j \gets \operatorname{sigmoid}(w^{\top}(\phi_j-\mu)/\nu + w_0)$ \Comment{\textbf{verify}}
\EndFor
\State \Return $\{(d_j, q'_j) : q'_j \ge \tau\}$
\end{algorithmic}
\end{algorithm}
"""


# ------------------------------------------------------------------ set-up tables
def data_rows(outputs: str | Path) -> pd.DataFrame:
    """Images, scored faces and median face height per set, from the manifests and the ChokePoint label table."""
    m = Path(outputs) / "manifests"
    w, b, d = (pd.read_csv(m / f) for f in ("wider_subset_v2.csv", "wider_testB_v1_n400.csv", "darkface_subset_v1.csv"))
    c = pd.read_csv(Path(outputs) / "chokepoint_annot" / "final_v1" / "gt_final_v1.csv")
    R = []

    def add(name, use, images, faces, med, real):
        R.append({"set": name, "use": use, "images": int(images), "faces": int(faces), "median_h": float(med), "damage": real})
    for s, u in (("val", "thresholds, gate cut, verify"), ("test", "test-A")):
        x = w[w.split == s]
        add("WIDER FACE val", u, len(x), x.n_faces.sum(), x.median_h.median(), "synthetic")
    add("WIDER FACE val", "test-B", len(b), b.n_faces.sum(), b.median_h.median(), "synthetic")
    x = d[d.split == "test"]
    add("DARK FACE", "real test", len(x), x.n_faces.sum(), x.median_h.median(), "real night")
    x = c[c.split == "test"]
    add("ChokePoint", "real test", len(x), x.n_face.sum(), x.min_face_h.median(), "real CCTV")
    return pd.DataFrame(R)


def tab_data(t: pd.DataFrame, n_train: int = 12876, faces_train: int = 156991) -> str:
    out = [NOTE + "\\begin{tabular}{@{}llrrr@{}}", "\\toprule", "Set & Used for & Images & Faces & Height \\\\", "\\midrule",
           f"WIDER FACE train & gate, fine-tuning & {n_train:,} & {faces_train:,} & -- \\\\"]
    for r in t.itertuples():
        out.append(f"{r.set} & {r.use} & {r.images:,} & {r.faces:,} & {r.median_h:.0f} \\\\")
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def tab_damage() -> str:
    r, L = degrade.RANGES, degrade.LOWLIGHT_NOISE

    def f(k):
        return f"{r[k][0]:g}--{r[k][1]:g}"
    rows = [("Optical blur", "Gaussian $\\sigma$ (px)", f("blur_sigma"), f("c_blur_sigma")), ("Motion blur", "length (px), any angle", f("motion_len"), f("c_motion_len")),
            ("Low light", "exposure $e$ (linear light)", f("lowlight_exp"), f("c_lowlight_exp")), ("Sensor noise", "shot $a$", f("noise_shot"), f("c_noise_shot")),
            ("", "read $b$", f("noise_read"), f("c_noise_read")), ("H.264", "CRF (x264)", f("h264_crf"), f("c_h264_crf"))]
    out = [NOTE + "\\begin{tabular}{@{}llcc@{}}", "\\toprule", "Damage & Parameter & Alone & Combined \\\\", "\\midrule"]
    out += [" & ".join(x) + " \\\\" for x in rows]
    return "\n".join(out + ["\\bottomrule", f"\\multicolumn{{4}}{{@{{}}l}}{{Low light also has fixed noise: $a$ = {L['shot']:g}, $b$ = {L['read']:g}.}}", "\\end{tabular}"]) + "\n"


def tab_models() -> str:
    """Models and versions (DECISIONS 2, 3, 10.4; sources and weight hashes are in the code)."""
    rows = [("Detector", "RetinaFace", "ResNet-50, facexlib 0.3.0 weights"), ("", "SCRFD", "SCRFD-10GF, InsightFace buffalo\\_l"), ("", "YOLO5Face", "YOLOv5m-Face"),
            ("Upscaling", "Real-ESRGAN", "x2plus and x4plus"), ("Face restoration", "GFPGAN", "v1.4, fixed noise maps"), ("", "CodeFormer", "$w$ = 0.5 (also 0.2, 0.8)"), ("", "DifFace", "V1.0, 150 images only"),
            ("Brightening", "Zero-DCE", "released weights")]
    out = [NOTE + "\\begin{tabular}{@{}lll@{}}", "\\toprule", "Role & Model & Version \\\\", "\\midrule"]
    out += [" & ".join(x) + " \\\\" for x in rows]
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def tab_training(frozen: str | Path) -> str:
    """What was trained by us, on which data, with which settings (DECISIONS 10.9 E2, F1; 10.10; 10.11)."""
    e = json.loads((Path(frozen) / "e3_gate_v1.json").read_text())["gates"]
    n = " / ".join(f"{e[d]['n_train'] / 1000:.0f}k" for d in DETS)
    rows = [("Gate (3 networks)", f"WIDER train, {n} candidates", "Adam, rate $10^{-3}$, batch 512, 10 epochs"),
            ("Verify (per detector, restorer)", "WIDER val, all detections", "logistic regression, L2, $C$ = 1"),
            ("RetinaFace, fine-tuned", "WIDER train, 12,876 images", "SGD, rate $10^{-4}$, batch 8, 840 px, 12 epochs"),
            ("YOLO5Face, fine-tuned (2 runs)", "WIDER train, 12,876 images", "repo fine-tuning settings, batch 16, 800 px, 9 epochs")]
    out = [NOTE + "\\begin{tabular}{@{}lll@{}}", "\\toprule", "Trained part & Data & Settings \\\\", "\\midrule"]
    out += [" & ".join(x) + " \\\\" for x in rows]
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def tab_thresholds(frozen: str | Path) -> str:
    """The frozen cut-offs."""
    f = Path(frozen)
    t = json.loads((f / "operating_thresholds_v1.json").read_text())["taus"]
    t2 = json.loads((f / "operating_thresholds_e2_v1.json").read_text())["taus"]
    g = json.loads((f / "e3_gate_v1.json").read_text())["gates"]
    m = json.loads((f / "grv_v1.json").read_text())["models"]
    out = [NOTE + "\\begin{tabular}{@{}lccccc@{}}", "\\toprule", " & \\multicolumn{2}{c}{Detector $\\tau_D$} & Gate & \\multicolumn{2}{c}{GRV $\\tau$} \\\\", "\\cmidrule(lr){2-3}\\cmidrule(l){5-6}",
           "Detector & pretrained & fine-tuned & $t$ & GFPGAN & CodeFormer \\\\", "\\midrule"]
    for d in DETS:
        ft = t2.get(f"{d}_e2")
        out.append(f"{DET[d]} & {t[d]:.3f} & {'--' if ft is None else f'{ft:.3f}'} & {g[d]['threshold']:.3f} & {m[f'GRV|gfpgan|{d}']['tau']:.3f} & {m[f'GRV|codeformer_0.5|{d}']['tau']:.3f} \\\\")
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}"]) + "\n"
