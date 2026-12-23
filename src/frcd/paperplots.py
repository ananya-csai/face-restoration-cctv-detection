"""More result plots and tables for the paper (notebook 17a), next to `paperfigs`.

Inputs: result tables that `paperfigs.load` does not need (`more`), and the values that `paperlogs` takes from the saved
bootstrap values and logs. Every plot that shows a published number checks it against the table that holds it."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .paperfigs import (C_ALL, C_GRV, C_ORA, COL1, COL2, CONDS, DET, DETS, GREY, GRID, INK, KINDS, NOTE, RES, _ci, _label, _p,
                        _rows_by_scale, _sgn, mean_ap, one)

C_TOOL = "#8b4fb8"                                  # the official restoration tools
DSTY = {"retinaface_r50": ("o", "-"), "scrfd_10g": ("s", "--"), "yolo5face_m": ("^", (0, (1, 1.2)))}   # marker, line per detector
DCOL = {"retinaface_r50": "#191919", "scrfd_10g": "#767676", "yolo5face_m": "#a8651c"}

NAMES = {"P0": "No upscaling", "P1": "Bicubic", "P2": "Real-ESRGAN", "P4_gfpgan": "GFPGAN tool", "P4_codeformer": "CodeFormer tool",
         "P3_gfpgan": "Restore all, GFPGAN", "P3_codeformer_0.5": "Restore all, CodeFormer", "GRV_gfpgan": "GRV, GFPGAN",
         "GRV_codeformer_0.5": "GRV, CodeFormer", "VP1": "Gate + verify only", "P3o_gfpgan": "Oracle, GFPGAN",
         "P3o_codeformer_0.5": "Oracle, CodeFormer", "E2": "Fine-tuned detector", "P3e_gfpgan": "Gate only, GFPGAN", "P3e_codeformer_0.5": "Gate only, CodeFormer"}


def colour(arm: str) -> str:
    return C_TOOL if arm.startswith("P4") else C_ALL if arm.startswith("P3_") else C_GRV if arm.startswith("GRV") else C_ORA if arm.startswith("P3o") else INK


def marker(arm: str) -> str:
    return "D" if arm.startswith("P4") else "s" if arm.startswith("P3_") else "o" if arm.startswith("GRV") else "v" if arm.startswith("P3o") else "P" if arm.startswith("E2") else "^"


# ------------------------------------------------------------------ input
def more(outputs: str | Path, frozen: str | Path) -> tuple[dict, pd.DataFrame]:
    """The extra tables, by name, with their SHA-256. Stops with the names of all missing files."""
    o, f = Path(outputs), Path(frozen)
    files = {"quality_rows": o / "analysis_v1/quality/quality_wider_rows.csv", "realism": o / "analysis_v1/quality/lowlight_realism.csv",
             "wsweep": o / "analysis_v1/test/wsweep_metrics.csv", "wtrend": o / "analysis_v1/test/h5_wsweep_trend.csv",
             "h1": o / "analysis_v1/test/h1.csv", "h2": o / "analysis_v1/test/h2.csv", "h4": o / "analysis_v1/test/h4.csv", "h7": o / "analysis_v1/test/h7.csv",
             "h16b": o / "analysis_v1/test/wider_test_comparisons.csv", "gate_val": o / "e3_v1/val_candidates.csv.gz", "gate": f / "e3_gate_v1.json", "grv": f / "grv_v1.json",
             "ft_retina": o / "e2_v1/run_retinaface/retinaface/train_log.csv", "ft_yolo2": o / "e2_v1/run_yolo5face/yolo5face/train/results.txt",
             "ft_yolo3": o / "e2_v1/seed3/run_yolo5face/yolo5face/train/results.txt"}
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        raise FileNotFoundError("files missing on Drive: " + ", ".join(missing))
    X, src = {}, []
    for n, p in files.items():
        X[n] = (json.loads(p.read_text()) if p.suffix == ".json" else p.read_text() if p.suffix == ".txt" else pd.read_csv(p))
        src.append({"table": n, "file": f"{p.parent.name}/{p.name}", "rows": len(X[n]) if hasattr(X[n], "columns") else 1, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    return X, pd.DataFrame(src)


def _panels(h: float, n: int = 3, w: float = COL2, **kw):
    import matplotlib.pyplot as plt
    return plt.subplots(1, n, figsize=(w, h), **kw)


# ------------------------------------------------------------------ overview of all pipelines
def fig_overview(t: pd.DataFrame):
    """Mean change of AP50 against bicubic, every pipeline, test-A. t: `paperlogs.mean_changes`."""
    fig, axs = _panels(3.0, sharey=True, sharex=True)
    arms = list(dict.fromkeys(t.arm))
    pos, y, last = {}, 0.0, None
    for a in arms:
        g = a.split("_")[0]
        y += 0.45 if last is not None and g != last and not (last == "P0" and g == "P2") else 0
        pos[a], last = y, g
        y += 1
    for ax, d in zip(axs, DETS):
        ax.axvline(0, color=INK, lw=0.8, zorder=2); ax.grid(axis="x", color=GRID, lw=0.6)
        for r in t[t.det == d].itertuples():
            full, c = r.conditions == "all", colour(r.arm)
            yy = pos[r.arm] + (-0.17 if full else 0.2)
            ax.hlines(yy, 100 * r.lo, 100 * r.hi, color=c, lw=1.2 if full else 0.8, zorder=3)
            ax.plot(100 * r.diff, yy, marker(r.arm), color=c, mfc=c if full else "white", mec="white" if full else c, mew=0.3 if full else 0.8, ms=4.4 if full else 3.4, zorder=4)
        if d == "scrfd_10g":
            ax.text(0.98, pos["E2"], "not fine-tuned", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7, color=GREY)
        ax.set_title(DET[d], pad=3); ax.set_xlabel(r"Mean change in AP$_{50}$ (points)")
    axs[0].set_yticks([pos[a] for a in arms], [NAMES[a] for a in arms]); axs[0].tick_params(axis="y", length=0)
    axs[1].tick_params(axis="y", length=0); axs[2].tick_params(axis="y", length=0)
    axs[0].set_ylim(y - 0.4, -0.7); axs[0].set_xlim(-29, 15); axs[0].set_xticks([-20, -10, 0, 10])
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], marker="o", ls="", color=INK, ms=4.6), Line2D([], [], marker="o", ls="", mfc="white", mec=INK, ms=3.8)],
               ["all 14 conditions", "12 conditions without low light"], loc="upper center", ncol=2, bbox_to_anchor=(0.57, 1.005), handletextpad=0.2)
    fig.tight_layout(rect=(0, 0, 1, 0.945), w_pad=0.7)
    return fig


def fig_tools(t: pd.DataFrame, r: str = "gfpgan"):
    """GRV minus the official tool, and minus Real-ESRGAN, per condition. t: `paperlogs.against_tools`."""
    fig, axs = _panels(3.05, sharex=True, sharey=True)
    tool = "P4_gfpgan" if r == "gfpgan" else "P4_codeformer"
    for ax, d in zip(axs, DETS):
        pos = _rows_by_scale(ax)
        ax.axvline(0, color=INK, lw=0.8, zorder=2); ax.grid(axis="x", color=GRID, lw=0.6)
        for ref, c, mk, dy, lab in ((tool, C_TOOL, "D", -0.17, f"GRV minus {RES[r]} tool"), ("P2", INK, "^", 0.17, "GRV minus Real-ESRGAN")):
            q = t[(t.ref == ref) & (t.restorer == r) & (t.det == d)].set_index("cond").loc[list(CONDS)]
            yy = np.array([pos[k] for k in CONDS]) + dy
            ax.hlines(yy, 100 * q.lo, 100 * q.hi, color=c, lw=1.1, zorder=3)
            ax.plot(100 * q["diff"], yy, mk, color=c, ms=3.9, mec="white", mew=0.5, zorder=4, label=lab)
        ax.set_title(DET[d], pad=3); ax.set_xlabel(r"Change in AP$_{50}$ (points)")
        if ax is axs[0]:
            for s in (2, 4):
                ax.text(0.015, pos[f"s{s}_none"] - 0.8, f"{s}$\\times$ lower resolution", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7,
                        color=GREY, style="italic", bbox=dict(fc="white", ec="none", pad=0.4), zorder=1.5)
    axs[0].set_yticks([pos[k] for k in CONDS], [_label(k) for k in CONDS])
    axs[0].set_xlim(-44, 14); axs[0].set_xticks([-40, -30, -20, -10, 0, 10])
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.54, 1.005), handletextpad=0.3, columnspacing=2.0)
    fig.tight_layout(rect=(0, 0, 1, 0.945), w_pad=0.8)
    return fig


def fig_heatmap(D: dict):
    """AP50 change against bicubic: 11 pipelines x 14 conditions x 3 detectors (test-A)."""
    import matplotlib.pyplot as plt
    ap = D["testA_metrics"].set_index(["cond", "arm", "det"]).ap50
    arms = ("P0", "P2", "P4_gfpgan", "P4_codeformer", "P3_gfpgan", "P3_codeformer_0.5", "GRV_gfpgan", "GRV_codeformer_0.5", "VP1", "P3o_gfpgan", "P3o_codeformer_0.5", "E2")
    fig, axs = plt.subplots(1, 3, figsize=(COL2, 3.7), sharey=True)
    cm = plt.get_cmap("RdBu").copy(); cm.set_bad("#e9e9e9")
    for ax, d in zip(axs, DETS):
        M = np.array([[100 * (ap.get((c, a, d), np.nan) - ap[c, "P1", d]) for a in arms] for c in CONDS])
        im = ax.imshow(np.ma.masked_invalid(M), cmap=cm, vmin=-40, vmax=40, aspect="auto")
        ax.axhline(6.5, color="white", lw=2.5)
        ax.set_xticks(range(len(arms)), [NAMES[a] for a in arms], rotation=90); ax.set_title(DET[d], pad=3)
        ax.tick_params(length=0); ax.spines[:].set_visible(False)
    axs[0].set_yticks(range(14), [f"{c[1]}$\\times$ {_label(c)}" for c in CONDS])
    fig.tight_layout(rect=(0, 0, 0.915, 1), w_pad=0.6)
    b = axs[-1].get_position()
    cax = fig.add_axes((0.925, b.y0, 0.012, b.height)); cb = fig.colorbar(im, cax=cax, ticks=[-40, -20, 0, 20, 40]); cb.outline.set_visible(False)
    cb.set_label(r"Change in AP$_{50}$ (points)", labelpad=1)
    return fig


# ------------------------------------------------------------------ precision-recall
ARMC = {"P1": (INK, "-", "Bicubic"), "P3_gfpgan": (C_ALL, "--", "Restore all, GFPGAN"), "GRV_gfpgan": (C_GRV, "-", "GRV, GFPGAN"), "P3o_gfpgan": (C_ORA, (0, (1, 1)), "Oracle, GFPGAN")}


def fig_pr(sets: dict):
    """Precision-recall curves. sets: {row title: `paperlogs.curves` result}. The dot is the operating point."""
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(len(sets), 3, figsize=(COL2, 0.55 + 1.75 * len(sets)), sharex=True, sharey=True, squeeze=False)
    for row, (name, cur) in zip(axs, sets.items()):
        for ax, d in zip(row, DETS):
            ax.grid(color=GRID, lw=0.6)
            for a, (c, ls, lab) in ARMC.items():
                q = cur[(a, d)]
                ax.plot(100 * q["recall"], 100 * q["precision"], color=c, ls=ls, lw=1.3, zorder=3, label=lab)
                ax.plot(100 * q["op"][0], 100 * q["op"][1], "o", color=c, ms=4.4, mec="white", mew=0.6, zorder=5)
            ax.set_xlim(0, 100); ax.set_ylim(0, 103)
        row[0].set_ylabel(f"{name}\nPrecision (%)")
    for ax, d in zip(axs[0], DETS):
        ax.set_title(DET[d], pad=3)
    for ax in axs[-1]:
        ax.set_xlabel("Recall (%)")
    h, l = axs[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.53, 1.005), columnspacing=1.6, handlelength=2.4)
    fig.tight_layout(rect=(0, 0, 1, 0.945), w_pad=0.8, h_pad=0.8)
    return fig


# ------------------------------------------------------------------ gate and verify
def _auc_ranks(p, y):
    from scipy.stats import rankdata
    r = rankdata(p); n1 = int(y.sum()); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def gate_rows(X: dict) -> dict:
    """{det: (false share, kept share, AUC, point)} on WIDER val; AUC and point must equal the frozen gate file."""
    v, out = X["gate_val"], {}
    for d in DETS:
        g = X["gate"]["gates"][d]
        q = v[(v.det == d) & (v.label >= 0)]
        p, y = q.p_gate.to_numpy(), q.label.to_numpy()
        o = np.argsort(-p, kind="stable"); tp, fp = np.cumsum(y[o] == 1), np.cumsum(y[o] == 0)
        auc = _auc_ranks(p, y)
        keep, passed = float((p[y == 1] >= g["threshold"]).mean()), float((p[y == 0] >= g["threshold"]).mean())
        # the saved table is rounded, so a candidate exactly at the cut may move: allow two of them
        if abs(auc - g["val_auc"]) > 1e-6 or abs(keep - g["val_face_selected"]) > 2 / (y == 1).sum() or abs(passed - g["val_bg_selected"]) > 2 / (y == 0).sum():
            raise AssertionError(f"gate numbers of {d} differ from the frozen file: {auc}, {keep}, {passed}")
        out[d] = (np.r_[0, fp / fp[-1]], np.r_[0, tp / tp[-1]], auc, (passed, keep))
    return out


def fig_gate(X: dict):
    """(a) ROC of the gate on WIDER val; (b) background let through, per condition."""
    fig, axs = _panels(2.55, 2, COL2, gridspec_kw=dict(width_ratios=(1, 1.65)))
    ax, R = axs[0], gate_rows(X)
    ax.grid(color=GRID, lw=0.6)
    for d in DETS:
        f, t, auc, (px, py) = R[d]
        s = max(1, len(f) // 3000)
        ax.plot(100 * f[::s], 100 * t[::s], color=DCOL[d], ls=DSTY[d][1], lw=1.4, label=f"{DET[d]}, AUC {auc:.3f}")
        ax.plot(100 * px, 100 * py, DSTY[d][0], color=DCOL[d], ms=5, mec="white", mew=0.6, zorder=5)
    ax.set_xlabel("Background let through (%)"); ax.set_ylabel("True faces kept (%)"); ax.set_xlim(-1, 100); ax.set_ylim(40, 101)
    ax.legend(loc="lower right", handlelength=2.2)
    ax.set_title("(a) Gate on WIDER val", loc="left", pad=3)
    ax = axs[1]
    v = X["gate_val"]; v = v[v.label >= 0]
    ax.grid(axis="y", color=GRID, lw=0.6)
    for j, d in enumerate(DETS):
        th = X["gate"]["gates"][d]["threshold"]
        q = v[(v.det == d) & (v.label == 0)].assign(ok=lambda z: z.p_gate >= th).groupby("cond").ok.mean().reindex(CONDS)
        x = np.r_[np.arange(7), np.arange(7) + 7.8] + (j - 1) * 0.2
        ax.vlines(x, 0, 100 * q, color=DCOL[d], lw=0.8)
        ax.plot(x, 100 * q, DSTY[d][0], color=DCOL[d], ms=4.6, mec="white", mew=0.5, label=DET[d], clip_on=False, zorder=5)
    ax.set_xticks(np.r_[np.arange(7), np.arange(7) + 7.8], [KIND2[k] for k in KINDS] * 2, rotation=55, ha="right", rotation_mode="anchor")
    ax.set_ylim(0, None); ax.set_ylabel("Background let through (%)")
    for x0, s in ((3, 2), (10.8, 4)):
        ax.text(x0, 1.0, f"{s}$\\times$ lower resolution", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7.5, color=GREY, style="italic")
    ax.set_title("(b)", loc="left", pad=3)
    ax.legend(loc="upper left", ncol=3, handletextpad=0.1, columnspacing=1.0, bbox_to_anchor=(0.0, 1.0))
    ax.set_ylim(0, 1.18 * ax.get_ylim()[1])
    fig.tight_layout(pad=0.4, w_pad=1.4)
    return fig


KIND2 = {"none": "none", "blur": "blur", "motion": "motion", "noise": "noise", "h264": "H.264", "lowlight": "low light", "compound": "combined"}
FEAT = {"s": "own score", "s_u": "score before restoring", "p": "gate probability", "log_h": "face height"}


def fig_verify(X: dict):
    """Weights of the verify step per detector and restorer (inputs standardised)."""
    fig, axs = _panels(1.7, 3, COL2, sharex=True, sharey=True)
    for ax, d in zip(axs, DETS):
        ax.axvline(0, color=INK, lw=0.8); ax.grid(axis="x", color=GRID, lw=0.6)
        for r, dy, mfc in (("gfpgan", -0.14, C_GRV), ("codeformer_0.5", 0.14, "white")):
            m = X["grv"]["models"][f"GRV|{r}|{d}"]
            w = np.asarray(m["coef"], float).ravel()
            if len(w) != 4:
                raise AssertionError("verify step does not have 4 weights")
            ax.hlines(np.arange(4) + dy, 0, w, color=C_GRV, lw=0.9)
            ax.plot(w, np.arange(4) + dy, "o", color=C_GRV, mfc=mfc, ms=4.8, label=RES[r])
        ax.set_title(DET[d], pad=3); ax.set_xlabel("Weight (standardised input)"); ax.tick_params(axis="y", length=0)
    axs[0].set_yticks(range(4), list(FEAT.values())); axs[0].set_ylim(3.5, -0.5); axs[0].set_xlim(-0.55, 2.12); axs[0].set_xticks([0, 0.5, 1, 1.5, 2])
    axs[1].legend(loc="center right", handletextpad=0.1)
    fig.tight_layout(pad=0.4, w_pad=0.8)
    return fig


# ------------------------------------------------------------------ real night images
def fig_darkface(t: pd.DataFrame, D: dict):
    """AP50 on DARK FACE for every pipeline, as recorded and after Zero-DCE, with 95% CI. t: `paperlogs.levels`."""
    m = D["real_metrics"]; m = m[m.data == "DARK FACE"].set_index(["arm", "det"]).ap50
    worst = max(abs(r.ap50 - m[r.arm, r.det]) for r in t.itertuples())
    if worst > 1e-9:
        raise AssertionError(f"DARK FACE values differ from the table by {worst:.1e}")
    arms = [a for a in ("P0", "P1", "P2", "P3_gfpgan", "P3_codeformer_0.5", "GRV_gfpgan", "GRV_codeformer_0.5", "VP1", "P3o_gfpgan", "P3o_codeformer_0.5", "E2") if a in set(t.arm)]
    fig, axs = _panels(2.75, sharex=True, sharey=True)
    for ax, d in zip(axs, DETS):
        ax.grid(axis="x", color=GRID, lw=0.6)
        ref = 100 * m["P1", d]
        ax.axvline(ref, color=INK, lw=0.8, ls=(0, (4, 2)), zorder=1)
        for i, a in enumerate(arms):
            for pre, dy, full in (("", -0.17, True), ("LL_", 0.19, False)):
                q = t[(t.arm == pre + a) & (t.det == d)]
                if not len(q):
                    continue
                r, c = q.iloc[0], colour(a)
                ax.hlines(i + dy, 100 * r.lo, 100 * r.hi, color=c, lw=1.1)
                ax.plot(100 * r.ap50, i + dy, marker(a), color=c, mfc=c if full else "white", mec="white" if full else c, mew=0.5 if full else 0.9, ms=4.6 if full else 4.0, zorder=4)
        ax.set_title(DET[d], pad=3); ax.set_xlabel(r"AP$_{50}$ (%)"); ax.tick_params(axis="y", length=0)
        if d == "scrfd_10g":
            ax.text(0.98, arms.index("E2"), "not fine-tuned", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7, color=GREY)
    axs[0].set_yticks(range(len(arms)), [NAMES[a] for a in arms]); axs[0].set_ylim(len(arms) - 0.4, -0.7)
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], marker="o", ls="", color=INK, ms=4.6), Line2D([], [], marker="o", ls="", mfc="white", mec=INK, ms=4.2), Line2D([], [], color=INK, lw=0.8, ls=(0, (4, 2)))],
               ["as recorded", "brightened first (Zero-DCE)", "bicubic, as recorded"], loc="upper center", ncol=3, bbox_to_anchor=(0.57, 1.005), handletextpad=0.3)
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=0.7)
    return fig


def fig_realism(X: dict):
    """Brightness and noise of the synthetic low light against DARK FACE."""
    import matplotlib.pyplot as plt
    t = X["realism"]
    fig, ax = plt.subplots(figsize=(COL1, 2.5))
    ax.grid(color=GRID, lw=0.6)
    names = [s for s in t.source.unique()]
    sty = {"s2_lowlight": ("Synthetic, 2$\\times$", GREY, "D", "white"), "s4_lowlight": ("Synthetic, 4$\\times$", GREY, "^", "white"), "darkface_real": ("DARK FACE (real)", INK, "o", INK)}
    if set(names) != set(sty):
        raise AssertionError(f"unexpected sources {names}")
    for s, (lab, c, mk, mfc) in sty.items():
        q = t[t.source == s]
        ax.plot(q.mean_luma, q.noise_sigma, mk, color=c, mfc=mfc, ms=3.2, mew=0.7, alpha=0.8, label=f"{lab}, {len(q)} images")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2], ["0.002", "0.005", "0.01", "0.02", "0.05", "0.1", "0.2"]); ax.set_yticks([0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05], ["0.0005", "0.001", "0.002", "0.005", "0.01", "0.02", "0.05"]); ax.minorticks_off()
    ax.set_xlabel("Mean brightness (0 to 1)"); ax.set_ylabel("Estimated noise (0 to 1)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=1, handletextpad=0.2, borderaxespad=0.1, labelspacing=0.25)
    fig.tight_layout(pad=0.4)
    return fig


# ------------------------------------------------------------------ CodeFormer weight, quality, training, sizes
def wsweep_rows(X: dict, D: dict) -> pd.DataFrame:
    """CodeFormer w = 0.2 / 0.5 / 0.8 at 4x: AP50 change against bicubic and invented-face rate, per condition and detector."""
    w, h, m = X["wsweep"].set_index(["cond", "arm", "det"]).ap50, X["wtrend"], D["testA_metrics"].set_index(["cond", "arm", "det"]).ap50
    rows = []
    for c in [c for c in CONDS if c.startswith("s4")]:
        for d in DETS:
            if abs(w[c, "P1", d] - m[c, "P1", d]) > 1e-5:      # two runs on different GPUs: they differ in the 7th digit
                raise AssertionError("weight sweep and main run have different bicubic AP50")
            q = h[(h.cond == c) & (h.det == d) & (h.pre == "none")]
            for v in (0.2, 0.5, 0.8):
                ap = m[c, "P3_codeformer_0.5", d] if v == 0.5 else w[c, f"P3_codeformer_{v}", d]
                rows.append({"cond": c, "det": d, "w": v, "dap": ap - (m if v == 0.5 else w)[c, "P1", d], "H": float(q[f"H_{v}"].iloc[0]) if len(q) else np.nan})
    return pd.DataFrame(rows)


def fig_wsweep(X: dict, D: dict):
    t = wsweep_rows(X, D)
    fig, axs = _panels(2.1, 2, COL1 * 1.35)
    for ax, col, lab in zip(axs, ("dap", "H"), (r"Change in AP$_{50}$ (points)", "Invented-face rate $H$ (%)")):
        ax.grid(axis="y", color=GRID, lw=0.6)
        for d in DETS:
            q = t[t.det == d].pivot(index="cond", columns="w", values=col).dropna()
            for _, r in q.iterrows():
                ax.plot(r.index, 100 * r, color=DCOL[d], lw=0.5, alpha=0.3)
            ax.plot(q.columns, 100 * q.mean(), marker=DSTY[d][0], ls=DSTY[d][1], color=DCOL[d], lw=1.5, ms=5, mec="white", mew=0.6, label=DET[d], zorder=4)
        ax.set_xticks([0.2, 0.5, 0.8]); ax.set_xlim(0.12, 0.88); ax.set_xlabel("CodeFormer weight $w$"); ax.set_ylabel(lab)
    axs[0].axhline(0, color=INK, lw=0.8)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.53, 1.01), handlelength=2.2, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=1.0)
    return fig


def quality_cells(X: dict, D: dict) -> pd.DataFrame:
    """One row per condition x pipeline x detector: face quality (100 test-A images) and AP50 change (600). Spearman's rho must equal 16c's."""
    from scipy.stats import spearmanr
    arms = ("P2", "P3_gfpgan", "P3_codeformer_0.5", "P4_gfpgan", "P4_codeformer")
    q, m = X["quality_rows"], D["testA_metrics"].set_index(["cond", "arm", "det"]).ap50
    out = []
    for d in DETS:
        c = q[q.arm.isin(arms) & q.det.isin([d, "all"])].groupby(["arm", "cond"])[["face_psnr", "face_ssim", "face_lpips"]].mean().reset_index()
        c["dap"] = [m[k, a, d] - m[k, "P1", d] for a, k in zip(c.arm, c.cond)]
        out.append(c.assign(det=d))
    t = pd.concat(out, ignore_index=True)
    ref = D["H6_with_P4"].set_index(["det", "metric"]).rho
    for d in DETS:
        for k in ("face_psnr", "face_ssim", "face_lpips"):
            z = t[(t.det == d) & np.isfinite(t[k])]
            if abs(spearmanr(z[k], z.dap).statistic - ref[d, k]) > 1e-9:
                raise AssertionError(f"rank correlation of {d}, {k} differs from 16c")
    return t


def fig_quality(X: dict, D: dict):
    """Face quality against the change in detection, one point per condition and pipeline."""
    t = quality_cells(X, D)
    rho = D["H6_with_P4"].set_index(["det", "metric"]).rho
    fig, axs = _panels(2.15, sharey=True, sharex=True)
    for ax, d in zip(axs, DETS):
        ax.axhline(0, color=INK, lw=0.8); ax.grid(color=GRID, lw=0.6)
        for a in ("P2", "P4_gfpgan", "P4_codeformer", "P3_gfpgan", "P3_codeformer_0.5"):
            z = t[(t.det == d) & (t.arm == a)]
            ax.plot(z.face_lpips, 100 * z.dap, marker(a), color=colour(a), mfc="white" if "codeformer" in a else colour(a), ms=3.8, mew=0.8, label=NAMES[a])
        ax.text(0.97, 0.05, f"rank correlation {rho[d, 'face_lpips']:+.2f}".replace("-", "\u2212"), transform=ax.transAxes, ha="right", va="bottom", fontsize=7, bbox=dict(fc="white", ec="none", pad=1))
        ax.set_title(DET[d], pad=3); ax.set_xlabel("LPIPS of the faces (lower = closer to clean)")
    axs[0].set_ylabel(r"Change in AP$_{50}$ (points)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.52, 1.01), handletextpad=0.1, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=0.8)
    return fig


def yolo_log(txt: str) -> pd.DataFrame:
    """Epoch, box, objectness, landmark and total training loss of a YOLO5Face results.txt."""
    R = []
    for ln in txt.splitlines():
        v = ln.split()
        if len(v) >= 7:
            R.append({"epoch": int(v[0].split("/")[0]) + 1, "box": float(v[2]), "obj": float(v[3]), "landmark": float(v[5]), "total": float(v[6])})
    return pd.DataFrame(R)


def fig_training(X: dict):
    """Training loss of everything we trained: gate, fine-tuned RetinaFace, fine-tuned YOLO5Face (two runs)."""
    fig, axs = _panels(1.95)
    for ax in axs:
        ax.grid(axis="y", color=GRID, lw=0.6)
    for d in DETS:
        l = X["gate"]["gates"][d]["loss"]
        axs[0].plot(range(1, len(l) + 1), l, marker=DSTY[d][0], ls=DSTY[d][1], color=DCOL[d], lw=1.3, ms=3.6, mec="white", mew=0.4, label=DET[d])
    axs[0].set_title("(a) Gate networks", loc="left", pad=3); axs[0].set_xticks([2, 4, 6, 8, 10]); axs[0].set_ylabel("Training loss"); axs[0].set_ylim(0.13, 0.58)
    r = X["ft_retina"].groupby("epoch")[["loc", "conf"]].mean()
    axs[1].plot(r.index, r["conf"], "-o", color=INK, lw=1.3, ms=3.6, mec="white", mew=0.4, label="face or not")
    axs[1].plot(r.index, r["loc"], "--s", color=GREY, lw=1.3, ms=3.6, mec="white", mew=0.4, label="box position")
    axs[1].set_title("(b) RetinaFace, fine-tuning", loc="left", pad=3); axs[1].set_xticks([2, 4, 6, 8, 10, 12])
    for k, ls, mk, c, lab in (("ft_yolo2", "-", "o", INK, "run 1"), ("ft_yolo3", "--", "s", GREY, "run 2")):
        y = yolo_log(X[k])
        axs[2].plot(y.epoch, y.total, ls=ls, marker=mk, color=c, lw=1.3, ms=3.6, mec="white", mew=0.4, label=lab)
    axs[2].set_title("(c) YOLO5Face, fine-tuning", loc="left", pad=3); axs[2].set_xticks([1, 3, 5, 7, 9])
    for ax in axs:
        ax.set_xlabel("Epoch"); ax.legend(loc="upper right")
    fig.tight_layout(pad=0.4, w_pad=1.0)
    return fig


def fig_heights(H: dict):
    """Share of faces up to a given height at the resolution that the pipelines receive. H: {name: heights}."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(COL1, 2.35))
    ax.grid(color=GRID, lw=0.6)
    sty = [("-", INK), ("--", INK), ("-", C_ORA), ("-", C_TOOL), ("--", C_TOOL), (":", C_TOOL)]
    for (n, h), (ls, c) in zip(H.items(), sty):
        x = np.sort(h); y = 100 * np.arange(1, len(x) + 1) / len(x)
        ax.plot(np.r_[x[0], x], np.r_[0, y], color=c, ls=ls, lw=1.3, label=n, drawstyle="steps-post")
    ax.set_xscale("log"); ax.set_xlim(2, 400); ax.set_ylim(0, 101)
    ax.set_xticks([2, 5, 10, 20, 50, 100, 200, 400], ["2", "5", "10", "20", "50", "100", "200", "400"]); ax.minorticks_off()
    ax.set_xlabel("Face height at input resolution (px)"); ax.set_ylabel("Share of faces (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, handlelength=2.2, columnspacing=1.0, borderaxespad=0.1, labelspacing=0.25)
    fig.tight_layout(pad=0.4)
    return fig


# ------------------------------------------------------------------ tables
def core_rows(X: dict, D: dict) -> list:
    """H1-H7 (DECISIONS 7) with the counts that decide them, recounted from the per-cell tables."""
    h1, h2, h4, h7 = X["h1"], X["h2"], X["h4"], X["h7"]
    a = h2[h2.applicable]
    w = X["wtrend"]
    bn = X["h16b"]
    bn = bn[(bn.family == "H3") & (bn.ref == "P0")].groupby("part")["diff"].mean()
    if not (bn["<8"] > 0 and bn["<8"] == bn.max() and (bn["8-16"] + bn["16-32"]) / 2 < 0):
        raise AssertionError("H3: the pattern by face size is not the one described")
    q = D["H6_with_P4"]
    s7 = h7[h7.applicable]
    P3 = D["testA_hallucination"]; P3 = P3[P3.arm.isin([f"P3_{r}" for r in RES]) & (P3.pre == "none")]
    return [("H1", "No restoration helps in all conditions", f"{int(h1.helps_everywhere.sum())} of {len(h1)} pairs help in all 14", "yes"),
            ("H2", "Bicubic gives half of Real-ESRGAN's gain", f"{int(a.p1_captures_most.sum())} of {len(a)} cells (YOLO5Face {int(a[a.det == 'yolo5face_m'].p1_captures_most.sum())} of {int((a.det == 'yolo5face_m').sum())})", "partly"),
            ("H3", "Gains sit at 8--32 px, none below 8 px", f"mean change {_sgn(bn['<8'])} below 8 px, {_sgn((bn['8-16'] + bn['16-32']) / 2)} at 8--32 px", "no"),
            ("H4", "Less help under compression and low light", f"{int(h4.helps_less_when_hard.sum())} of {len(h4)} pairs", "no"),
            ("H5", "Face priors invent faces, more at low $w$", f"$H$ above 0 in {int((P3.H_lo > 0).sum())} of {len(P3)} cells; trend in {int(w.monotonic.sum())} of {len(w)}", "partly"),
            ("H6", "Image quality predicts detection weakly", f"$|\\rho| < 0.5$ in {int(q.weak.sum())} of {len(q)}", "yes"),
            ("H7", "A simple rule keeps most of the recall gain", f"{int((s7.supported == True).sum())} of {len(h7)} cells", "no")]  # noqa: E712


def tab_core(X: dict, D: dict) -> str:
    out = [NOTE + "\\begin{tabular}{@{}lllc@{}}", "\\toprule", " & Hypothesis & Evidence (test-A) & Held \\\\", "\\midrule"]
    out += [" & ".join(r) + " \\\\" for r in core_rows(X, D)]
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def tab_operating(D: dict) -> str:
    """Recall and false alarms per image at the fixed threshold (chosen on val at 1 per image)."""
    arms = ("P1", "P2", "P4_gfpgan", "P3_gfpgan", "P3_codeformer_0.5", "GRV_gfpgan", "GRV_codeformer_0.5", "VP1", "P3o_gfpgan", "E2", "E2GRV_gfpgan")
    A_, R = D["testA_metrics"], D["real_metrics"]
    R = R[R.data == "DARK FACE"]
    names = NAMES | {"E2GRV_gfpgan": "Fine-tuned + GRV, GFPGAN"}
    out = [NOTE + "\\begin{tabular}{@{}l" + "c" * 12 + "@{}}", "\\toprule", " & \\multicolumn{6}{c}{Test-A (mean of 14 conditions)} & \\multicolumn{6}{c}{DARK FACE} \\\\", "\\cmidrule(lr){2-7}\\cmidrule(l){8-13}",
           " & \\multicolumn{3}{c}{Recall (\\%)} & \\multicolumn{3}{c}{False alarms} & \\multicolumn{3}{c}{Recall (\\%)} & \\multicolumn{3}{c}{False alarms} \\\\",
           "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\\cmidrule(l){11-13}", "Pipeline & " + " & ".join(["RF", "SC", "YF"] * 4) + " \\\\", "\\midrule"]
    for a in arms:
        v = []
        for col, f, nd in (("recall", 100, 1), ("fp_per_image", 1, 2)):
            v += [_p(f * mean_ap(A_, a, d, col), nd=nd) if len(A_[(A_.arm == a) & (A_.det == d)]) else "--" for d in DETS]
        for col, f, nd in (("recall", 100, 1), ("fp_per_image", 1, 2)):
            z = R[R.arm == a].set_index("det")[col]
            v += [_p(f * z[d], nd=nd) if d in z.index else "--" for d in DETS]
        out.append(f"{names[a]} & " + " & ".join(v) + " \\\\")
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def tab_strict(D: dict) -> str:
    """AP75: the same comparison with a strict overlap rule."""
    A_, B_, R = D["testA_metrics"], D["testB_metrics"], D["real_metrics"]
    R = R[R.data == "DARK FACE"].set_index(["arm", "det"]).ap75
    out = [NOTE + "\\begin{tabular}{@{}lccccccccc@{}}", "\\toprule", " & \\multicolumn{3}{c}{Test-A} & \\multicolumn{3}{c}{Test-B} & \\multicolumn{3}{c}{DARK FACE} \\\\",
           "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(l){8-10}", "Pipeline & " + " & ".join(["RF", "SC", "YF"] * 3) + " \\\\", "\\midrule"]
    for a in ("P0", "P1", "P2", "P4_gfpgan", "P4_codeformer", "P3_gfpgan", "P3_codeformer_0.5", "GRV_gfpgan", "GRV_codeformer_0.5", "P3o_gfpgan", "E2"):
        v = [_p(100 * mean_ap(m, a, d, "ap75")) if len(m[(m.arm == a) & (m.det == d)]) else "--" for m in (A_, B_) for d in DETS]
        out.append(f"{NAMES[a]} & " + " & ".join(v + [_p(100 * R[a, d]) if (a, d) in R.index else "--" for d in DETS]) + " \\\\")
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def tab_tools(t: pd.DataFrame, real: list) -> str:
    """GRV against the official tools and Real-ESRGAN: number of test-A conditions, and the difference on real images."""
    out = [NOTE + "\\begin{tabular}{@{}llccccc@{}}", "\\toprule", " & & \\multicolumn{3}{c}{Test-A, 14 conditions} & \\multicolumn{2}{c}{Real images (points)} \\\\", "\\cmidrule(lr){3-5}\\cmidrule(l){6-7}",
           "GRV minus & Detector & better & same & worse & ChokePoint 8$\\times$ & DARK FACE \\\\", "\\midrule"]
    R = pd.concat(real, ignore_index=True) if real else pd.DataFrame(columns=["where", "det", "ref", "arm", "diff", "lo", "hi"])
    R = R[R.arm == "GRV_gfpgan"].set_index(["where", "ref", "det"])
    for i, (ref, n) in enumerate((("P4_gfpgan", "GFPGAN tool"), ("P2", "Real-ESRGAN"))):
        if i:
            out.append("\\addlinespace[2pt]")
        for j, d in enumerate(DETS):
            v = t[(t.ref == ref) & (t.arm == "GRV_gfpgan") & (t.det == d)].verdict.value_counts()
            c = [_ci(R.loc[(w, ref, d)]) if (w, ref, d) in R.index else "--" for w in ("ChokePoint x8", "DARK FACE")]
            out.append(f"{n if j == 0 else ''} & {DET[d]} & {v.get('help', 0)} & {v.get('no practical difference', 0)} & {v.get('harm', 0)} & {c[0]} & {c[1]} \\\\")
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def tab_walk(W: dict) -> str:
    """ChokePoint with walk-level intervals (DECISIONS 10.13), SCRFD. W: {name: (comparison rows, invented-face rows)}."""
    out = [NOTE + "\\begin{tabular}{@{}llccc@{}}", "\\toprule", "Frames & Restorer & $H$, restore all (\\%) & $H$, GRV (\\%) & GRV $-$ restore all \\\\", "\\midrule"]
    lab = {"ChokePoint s2": "Original", "ChokePoint x4": "4$\\times$ smaller", "ChokePoint x8": "8$\\times$ smaller"}

    def f(x):
        return f"{100 * x.H:.1f} [{100 * x.H_lo:.1f}, {100 * x.H_hi:.1f}]"
    for n, (c, h) in W.items():
        for j, r in enumerate(RES):
            a, g = (one(h, pre="none", arm=f"{x}_{r}", det="scrfd_10g") for x in ("P3", "GRV"))
            q = one(c, det="scrfd_10g", ref=f"P3_{r}", arm=f"GRV_{r}")
            out.append(f"{lab[n] if j == 0 else ''} & {RES[r]} & {f(a)} & {f(g)} & {_ci(q)} \\\\")
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}"]) + "\n"
