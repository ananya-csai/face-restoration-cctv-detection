"""Example pictures for the paper (notebook 17b), ChokePoint only (docs/licences.md, Decisions).

Examples are chosen from the run logs by fixed rules (DECISIONS 10.12), never by looking at pictures:
  invented faces: background candidates below the detection threshold before restoration that are detected as a face
                  after it (the definition of H, 10.5). The cameras do not move, so the same spot returns in many frames:
                  per camera, spots are ordered by how many frames they fool, and each spot is shown by its frame with
                  the median detection score. A second spot must lie outside the cut-out of the first (another object).
  whole frame:    per camera, the frame with the most invented faces among frames whose real faces are all found by
                  both pipelines (the caption must say so); ties: lowest frame name.
  real face:      the frame with exactly one labelled face whose face height is the median.
The pictures are made again on the GPU. An example is used only if this new run gives the same decisions as the
log; otherwise the next one in the order is tried, and every skip is written to `examples.csv`."""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from . import analysis as A
from . import grvanalysis as G
from . import study
from .boxes import iou_matrix
from .paperfigs import C_ALL, C_GRV, C_ORA, COL1, COL2, GREY, INK, style
from .pipeline import run_image

DET, RESTORER = "scrfd_10g", "gfpgan"
SPOT_IOU = 0.3
CREDIT = "Frames: ChokePoint dataset (Wong et al., 2011), CC BY-NC 4.0, resized and restored."


def camera(image_id: str) -> str:
    """'P2E_S1_C3.1_00004383' -> 'C3' (the two walks of P2E_S1_C3 are one camera)."""
    return image_id.split("_")[2].split(".")[0]


def cands_orig(rec: dict, cond: str, det: str = DET) -> np.ndarray:
    c = A.arr(rec["cands"].get(det)).copy()
    if len(c):
        fx, fy = A.p1_to_orig(rec, cond)
        c[:, [0, 2]] *= fx
        c[:, [1, 3]] *= fy
    return c


def spots(merged: dict, grv_recs: dict, gts: dict, cond: str, tau: float, tau_grv: float) -> pd.DataFrame:
    """One row per background candidate below `tau` before restoration: what restore-all and GRV make of it.
    merged: G.merge records (P3 and GRV detections); grv_recs: records with `cands` and `gate_p`."""
    rows = []
    for iid in sorted(merged):
        co = cands_orig(grv_recs[iid], cond)
        if not len(co):
            continue
        kind = A.candidate_kind(co, *gts[iid])
        gp = np.asarray(grv_recs[iid]["gate_p"][DET], float)
        d3, dg = (A.arr(merged[iid]["dets"][f"{a}_{RESTORER}|{DET}"]) for a in ("P3", "GRV"))
        s3, sg = A.best_score(co, d3), A.best_score(co, dg)
        for j in np.flatnonzero((kind == "bg") & (co[:, 4] < tau)):
            rows.append({"image_id": iid, "camera": camera(iid), "x1": co[j, 0], "y1": co[j, 1], "x2": co[j, 2], "y2": co[j, 3],
                         "score_before": co[j, 4], "score_after": s3[j], "gate_p": gp[j], "score_grv": sg[j],
                         "invented": bool(s3[j] >= tau), "invented_grv": bool(sg[j] >= tau_grv)})
    return pd.DataFrame(rows)


def group_spots(t: pd.DataFrame, iou: float = SPOT_IOU) -> pd.DataFrame:
    """Adds `spot` (per camera) to the invented rows: a box joins the first spot whose first box it overlaps."""
    t = t[t.invented].sort_values(["camera", "image_id", "x1", "y1"]).reset_index(drop=True)
    spot = np.zeros(len(t), int)
    for cam, g in t.groupby("camera"):
        first = []
        for i, r in g.iterrows():
            b = np.array([[r.x1, r.y1, r.x2, r.y2]])
            v = iou_matrix(b, np.array(first))[0] if first else np.zeros(0)
            if len(v) and v.max() >= iou:
                spot[i] = int(np.argmax(v >= iou))
            else:
                first.append(b[0]); spot[i] = len(first) - 1
    return t.assign(spot=spot)


def order_examples(t: pd.DataFrame) -> pd.DataFrame:
    """The committed order: per camera, spots by number of frames (ties: first frame name); inside a spot, frames by
    distance from the spot's median score (ties: frame name). GRV must not call the spot a face."""
    g = group_spots(t)
    size = g.groupby(["camera", "spot"]).agg(frames=("image_id", "nunique"), first=("image_id", "min"), med=("score_after", "median")).reset_index()
    size = size.sort_values(["camera", "frames", "first"], ascending=[True, False, True])
    size["spot_rank"] = size.groupby("camera").cumcount()
    g = g.merge(size, on=["camera", "spot"])
    g["dist"] = (g.score_after - g.med).abs().round(9)
    g = g[~g.invented_grv].sort_values(["camera", "spot_rank", "dist", "image_id"]).reset_index(drop=True)
    g["frame_rank"] = g.groupby(["camera", "spot_rank"]).cumcount()
    return g


def order_frames(merged: dict, t: pd.DataFrame, gts: dict, tau: float, tau_grv: float) -> pd.DataFrame:
    """Frames with at least one labelled face, all found (IoU >= 0.5, above threshold) by restore-all and GRV, at least one
    invented face after restore-all and none after GRV: most invented faces first."""
    rows = []
    n_inv = t[t.invented].groupby("image_id").size()
    n_grv = t[t.invented_grv].groupby("image_id").size()
    for iid in sorted(merged):
        b, ig = gts[iid]
        f = np.asarray(b, float).reshape(-1, 4)[~np.asarray(ig, bool)]
        if not len(f) or not n_inv.get(iid, 0) or n_grv.get(iid, 0):
            continue
        ok = all((A.best_score(f, A.arr(merged[iid]["dets"][f"{a}_{RESTORER}|{DET}"])) >= th).all() for a, th in (("P3", tau), ("GRV", tau_grv)))
        if ok:
            rows.append({"image_id": iid, "camera": camera(iid), "faces": len(f), "invented": int(n_inv[iid])})
    d = pd.DataFrame(rows, columns=["image_id", "camera", "faces", "invented"])
    d = d.sort_values(["camera", "invented", "image_id"], ascending=[True, False, True]).reset_index(drop=True)
    d["frame_rank"] = d.groupby("camera").cumcount()
    return d


def order_faces(gts: dict, ids: list) -> pd.DataFrame:
    """Frames with exactly one labelled face and no ignored one, ordered by distance from the median face height."""
    rows = []
    for i in sorted(ids):
        b, ig = gts[i]
        if len(b) == 1 and not np.asarray(ig, bool).any():
            rows.append({"image_id": i, "face_h": float(b[0][3] - b[0][1])})
    d = pd.DataFrame(rows)
    d["dist"] = (d.face_h - d.face_h.median()).abs().round(6)      # rounded: equal heights must tie exactly
    return d.sort_values(["dist", "image_id"]).reset_index(drop=True)


def separate(a, b, frame_hw, factor: float = 2.0) -> bool:
    """Is the centre of box b outside the cut-out made around box a?"""
    x1, y1, x2, y2 = square_region(a, frame_hw, factor)
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return not (x1 <= cx <= x2 and y1 <= cy <= y2)


# ------------------------------------------------------------------ making the pictures again
def rerun(img, cond: str, iid: str, det, models: dict, gt, arms) -> tuple[dict, dict]:
    """(pipeline output with images, log-style record)."""
    o = run_image(img, cond, iid, {DET: det}, models, arms=arms, gt=gt, keep_images=True)
    return o, study.record(o, iid)


def rerun_merged(rec: dict, cond: str, verify: dict) -> dict:
    return G.merge(rec, rec, None, cond, verify)


def same_decision(row, m: dict, rec: dict, cond: str, tau: float, tau_grv: float) -> tuple[bool, dict]:
    """Does the new run still show the logged invented face, and does GRV still not call it a face?"""
    b = np.array([[row.x1, row.y1, row.x2, row.y2]])
    s0 = A.best_score(b, A.arr(m["dets"][f"P1s|{DET}"]))[0]
    s3 = A.best_score(b, A.arr(m["dets"][f"P3_{RESTORER}|{DET}"]))[0]
    sg = A.best_score(b, A.arr(m["dets"][f"GRV_{RESTORER}|{DET}"]))[0]
    co = cands_orig(rec, cond)
    v = iou_matrix(b, co[:, :4])[0] if len(co) else np.zeros(0)
    gp = float(np.asarray(rec["gate_p"][DET], float)[v.argmax()]) if len(v) and v.max() >= 0.5 else float("nan")
    d3 = A.arr(m["dets"][f"P3_{RESTORER}|{DET}"])
    k = int(np.where(iou_matrix(b, d3[:, :4])[0] >= 0.5, d3[:, 4], -1).argmax()) if len(d3) else -1
    ok = bool(s0 < tau and s3 >= tau and sg < tau_grv)
    return ok, {"new_before": s0, "new_after": s3, "new_grv": sg, "new_gate_p": gp, "box_after": d3[k, :4].tolist() if k >= 0 else None}


def patch(image: np.ndarray, frame_hw, region, size: int = 360) -> np.ndarray:
    """Square RGB cut-out of `region` (x1, y1, x2, y2 in original-frame pixels) from an image of any scale."""
    H, W = frame_hw
    sx, sy = image.shape[1] / W, image.shape[0] / H
    x1, y1, x2, y2 = region
    p = image[int(round(y1 * sy)):int(round(y2 * sy)), int(round(x1 * sx)):int(round(x2 * sx))]
    return cv2.cvtColor(cv2.resize(p, (size, size), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)


def square_region(box, frame_hw, factor: float) -> tuple:
    """Square of side factor x the longer box side around the box centre, moved to stay inside the frame."""
    H, W = frame_hw
    x1, y1, x2, y2 = box
    s = min(factor * max(x2 - x1, y2 - y1), H, W)
    cx = min(max((x1 + x2) / 2, s / 2), W - s / 2)
    cy = min(max((y1 + y2) / 2, s / 2), H - s / 2)
    return cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2


# ------------------------------------------------------------------ figures
def _rect(ax, box, col, ls="-", lw=1.1):
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1], fill=False, ec=col, lw=lw, ls=ls, zorder=4))


def _frame(ax, col="#8a8a8a", lw=0.6):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(col); s.set_linewidth(lw)


def fig_invented_examples(items: list):
    """items: dicts with frame_hw, region, before / after images (BGR), box_after, new_before, new_after, new_gate_p.
    Top row: bicubic input. Bottom row: the same place after restoring every candidate."""
    import matplotlib.pyplot as plt
    style()
    n = len(items)
    fig, axs = plt.subplots(2, n, figsize=(COL1, 2 * COL1 * 0.948 / n + 0.49), squeeze=False)
    for j, it in enumerate(items):
        side = it["region"][2] - it["region"][0]
        k = 360 / side
        for i, im in enumerate((it["before"], it["after"])):
            ax = axs[i, j]
            ax.imshow(patch(im, it["frame_hw"], it["region"]), interpolation="lanczos")
            _frame(ax)
            if i == 1:
                b = np.array(it["box_after"], float)
                b[[0, 2]] = (b[[0, 2]] - it["region"][0]) * k; b[[1, 3]] = (b[[1, 3]] - it["region"][1]) * k
                _rect(ax, b, C_ALL, lw=1.3)
        axs[0, j].set_title(f"score {it['new_before']:.2f}", fontsize=7, pad=2, color=GREY)
        axs[1, j].set_xlabel(f"\"face\" {it['new_after']:.2f}\ngate {it['new_gate_p']:.2f}", fontsize=7, labelpad=2, color=INK, linespacing=1.15)
    axs[0, 0].set_ylabel("Bicubic", fontsize=7.5, labelpad=2); axs[1, 0].set_ylabel("After GFPGAN", fontsize=7.5, labelpad=2)
    h = fig.get_figheight()
    fig.subplots_adjust(left=0.05, right=0.998, top=1 - 0.15 / h, bottom=0.34 / h, wspace=0.05, hspace=0.05)
    return fig


def _corner(boxes: np.ndarray, frame_hw, side: float) -> tuple:
    """Top-left point of the frame corner where a square of `side` covers the least of the boxes."""
    H, W = frame_hw
    g = 6.0
    best = None
    for x, y in ((g, H - side - g), (W - side - g, H - side - g), (g, g), (W - side - g, g)):
        c = 0.0
        for q in boxes:
            c += max(0.0, min(q[2], x + side) - max(q[0], x)) * max(0.0, min(q[3], y + side) - max(q[1], y))
        if best is None or c < best[0] - 1e-9:
            best = (c, x, y)
    return best[1:]


def fig_frame(img: np.ndarray, o: dict, m: dict, gt, tau: float, tau_grv: float):
    """One whole frame: bicubic, restore every candidate, GRV; every detection above the pipeline's threshold is drawn.
    The inset enlarges the same place in all three: the invented face with the highest score.
    Returns (figure, counts): {'P1s': (labelled faces found, invented faces), ..., 'inset_restored_by_grv': bool}."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    style()
    H, W = img.shape[:2]
    b, ig = np.asarray(gt[0], float).reshape(-1, 4), gt[1]
    V = []
    for key, im, th, name in zip(("P1s", f"P3_{RESTORER}", f"GRV_{RESTORER}"), ("P1", f"P3_{RESTORER}|{DET}", f"P3e_{RESTORER}|{DET}"), (tau, tau, tau_grv),
                                 ("Bicubic", "Restore every candidate", "GRV (ours)")):
        d = A.arr(m["dets"][f"{key}|{DET}"]); d = d[d[:, 4] >= th]
        bg = A.candidate_kind(d, b, ig) == "bg" if len(d) else np.zeros(0, bool)
        found = int((iou_matrix(b, d[~bg, :4]).max(1) >= A.BG_IOU).sum()) if len(b) and (~bg).any() else 0
        V.append((key, o["images"][im], name, d, bg, found))
    inv = V[1][3][V[1][4]]
    reg = square_region(inv[inv[:, 4].argmax(), :4], (H, W), 2.0) if len(inv) else None
    side = 0.40 * H
    pos = _corner(np.concatenate([v[3][:, :4] for v in V] + ([np.array([reg])] if reg else [])), (H, W), side)
    fig, axs = plt.subplots(1, 3, figsize=(COL2, COL2 * 0.985 / 3 * H / W + 0.39))
    n = {}
    for ax, (key, im, name, d, bg, found) in zip(axs, V):
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), extent=(0, W, H, 0), interpolation="lanczos")
        _frame(ax)
        for x, w in zip(d, bg):
            p = 3                                       # drawn 3 px outside, so small faces stay visible
            _rect(ax, (x[0] - p, x[1] - p, x[2] + p, x[3] + p), C_ALL if w else C_ORA, "-", 1.2)
        if reg:
            col = C_ALL if key == f"P3_{RESTORER}" else "white"
            ax.imshow(patch(im, (H, W), reg, 420), extent=(pos[0], pos[0] + side, pos[1] + side, pos[1]), interpolation="lanczos", zorder=6)
            from matplotlib.patches import Rectangle
            ax.add_patch(Rectangle(pos, side, side, fill=False, ec=col, lw=1.4, zorder=7))
            c0 = ((reg[0] + reg[2]) / 2, (reg[1] + reg[3]) / 2)
            c1 = (min(max(c0[0], pos[0]), pos[0] + side), min(max(c0[1], pos[1]), pos[1] + side))
            ax.plot([c0[0], c1[0]], [c0[1], c1[1]], color=col, lw=0.8, zorder=5)
            ax.set_xlim(0, W); ax.set_ylim(H, 0)
        n[key] = (found, int(bg.sum()))
        ax.set_title(f"{name}: {found} real, {int(bg.sum())} invented", fontsize=8, pad=3)
    fig.legend([Line2D([], [], color=C_ORA, lw=1.6), Line2D([], [], color=C_ALL, lw=1.6)], ["real face detected", "invented face detected"], loc="lower center",
               bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=7.5, handlelength=1.6, columnspacing=2.0, borderaxespad=0.1)
    f = fig.get_figheight()
    fig.subplots_adjust(left=0.003, right=0.997, top=1 - 0.19 / f, bottom=0.2 / f, wspace=0.03)
    if reg:      # did the gate let this spot through (then the verify step rejected it), or was it never restored?
        n["inset_restored_by_grv"] = bool(np.abs(patch(V[0][1], (H, W), reg, 100).astype(int) - patch(V[2][1], (H, W), reg, 100)).mean() > 0.5)
    return fig, n


def fig_face(img: np.ndarray, o: dict, rec: dict, gt, tau: float):
    """One real face at 8x lower resolution: what each way of enlarging makes of it, with the detector's score."""
    import matplotlib.pyplot as plt
    style()
    hw = img.shape[:2]
    box = np.asarray(gt[0], float)[0]
    reg = square_region(box, hw, 1.7)
    I = o["images"]
    lr = cv2.resize(I["LR"], None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
    P = [("Low-resolution input", lr, None), ("Bicubic", I["P1"], "P1"), ("Real-ESRGAN", I["P2"], "P2"), ("GFPGAN", I[f"P3_gfpgan|{DET}"], "P3_gfpgan"),
         ("CodeFormer", I[f"P3_codeformer_0.5|{DET}"], "P3_codeformer_0.5"), ("Original frame", img, None)]
    fig, axs = plt.subplots(1, 6, figsize=(COL2, COL2 / 6 + 0.36))
    out = {}
    for ax, (t, im, arm) in zip(axs, P):
        ax.imshow(patch(im, hw, reg), interpolation="lanczos"); _frame(ax)
        ax.set_title(t, fontsize=7.6, pad=2.5)
        if arm:
            out[arm] = float(A.best_score(box[None], A.arr(rec["dets"][f"{arm}|{DET}"]))[0])
            ax.set_xlabel(f"score {out[arm]:.2f}", fontsize=7, labelpad=2, color=GREY)
    fig.subplots_adjust(left=0.003, right=0.997, top=0.88, bottom=0.12, wspace=0.04)
    return fig, out


# ------------------------------------------------------------------ second set of pictures (DECISIONS 10.14, rules iv - vii)
METHODS = (("P1", "Bicubic"), ("P2", "Real-ESRGAN"), ("P3_gfpgan", "GFPGAN"), ("P3_codeformer_0.5", "CodeFormer"), (f"GRV_{RESTORER}", "GRV (ours)"))
KINDS = (("none", "no extra damage"), ("blur", "blur"), ("motion", "motion blur"), ("noise", "noise"), ("h264", "H.264"), ("lowlight", "low light"), ("compound", "combined"))


def lost_faces(merged: dict, gts: dict, tau: float, tau_grv: float) -> dict:
    """Labelled faces (ignored ones left out) that bicubic / GRV report at their thresholds, and the ones only one of them reports."""
    a = b = only_a = only_b = n = 0
    for i, m in merged.items():
        x, ig = gts[i]
        f = np.asarray(x, float).reshape(-1, 4)[~np.asarray(ig, bool)]
        if len(f):
            p, g = (A.best_score(f, A.arr(m["dets"][f"{k}|{DET}"])) >= t for k, t in (("P1s", tau), (f"GRV_{RESTORER}", tau_grv)))
            n += len(f); a += int(p.sum()); b += int(g.sum()); only_a += int((p & ~g).sum()); only_b += int((g & ~p).sum())
    return {"faces": n, "bicubic": a, "grv": b, "only_bicubic": only_a, "only_grv": only_b}


def order_failures(t: pd.DataFrame, k: int = 4) -> pd.DataFrame:
    """Rule vii: background spots that GRV still turns into a face, highest score first (ties: frame name)."""
    return t[t.invented_grv].sort_values(["score_grv", "image_id"], ascending=[False, True]).head(k).reset_index(drop=True)


def grv_score(row, m: dict) -> tuple[float, list | None]:
    """GRV's score for the spot of `row` in a new run, and the box that carries it."""
    b = np.array([[row.x1, row.y1, row.x2, row.y2]])
    d = A.arr(m["dets"][f"GRV_{RESTORER}|{DET}"])
    s = float(A.best_score(b, d)[0])
    v = np.where(iou_matrix(b, d[:, :4])[0] >= 0.5, d[:, 4], -1) if len(d) else np.array([-1.0])
    return s, (d[int(v.argmax()), :4].tolist() if v.max() >= 0 else None)


def fig_damage_grid(img: np.ndarray, iid: str, gt):
    """Rule iv: the 14 synthetic conditions on one frame (the frame of rule iii), as the pipelines receive them."""
    import matplotlib.pyplot as plt
    from .degrade import degrade
    style()
    hw = img.shape[:2]
    reg = square_region(np.asarray(gt[0], float)[0], hw, 1.7)
    fig, axs = plt.subplots(2, 7, figsize=(COL2, 2 * COL2 * 0.965 / 7 + 0.24))
    for i, s in enumerate((2, 4)):
        for j, (k, name) in enumerate(KINDS):
            lr, _ = degrade(img, f"s{s}_{k}", iid)
            big = cv2.resize(lr, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
            axs[i, j].imshow(patch(big, hw, reg), interpolation="nearest"); _frame(axs[i, j])
            if i == 0:
                axs[i, j].set_title(name, fontsize=7.6, pad=2.5)
        axs[i, 0].set_ylabel(f"{s}$\\times$ smaller", fontsize=7.6, labelpad=2)
    f = fig.get_figheight()
    fig.subplots_adjust(left=0.024, right=0.998, top=1 - 0.17 / f, bottom=0.01, wspace=0.03, hspace=0.03)
    return fig


def fig_methods(items: list):
    """Rule vi: the spots of rule i after every enlarging method. items: [{'patches': {arm: RGB}, 'scores': {arm: score}, 'taus': {arm: threshold}}]."""
    import matplotlib.pyplot as plt
    style()
    n, m = len(items), len(METHODS)
    cell = COL1 * 0.945 / n
    fig, axs = plt.subplots(m, n, figsize=(COL1, m * (cell + 0.135) + 0.02), squeeze=False)
    for j, it in enumerate(items):
        for i, (a, name) in enumerate(METHODS):
            ax = axs[i, j]
            ax.imshow(it["patches"][a], interpolation="lanczos")
            face = it["scores"][a] >= it["taus"][a]
            _frame(ax, C_ALL if face else "#8a8a8a", 1.6 if face else 0.6)
            s = it["scores"][a]
            ax.set_xlabel(f"\"face\" {s:.2f}" if face else (f"score \u2264 {A.LOG_FLOOR:.2f}" if s <= A.LOG_FLOOR else f"score {s:.2f}"), fontsize=7, labelpad=1.2, color=C_ALL if face else GREY)
            if j == 0:
                ax.set_ylabel(name, fontsize=7.5, labelpad=2)
    fig.subplots_adjust(left=0.05, right=0.995, top=0.997, bottom=0.135 / fig.get_figheight(), wspace=0.05, hspace=0.135 / cell)
    return fig


def fig_failures(items: list):
    """Rule vii: spots that GRV still turns into a face. Top: bicubic input; bottom: after GRV."""
    import matplotlib.pyplot as plt
    style()
    n = len(items)
    cell = min(1.2, COL1 * 0.94 / max(n, 2))
    w = n * cell + 0.22
    fig, axs = plt.subplots(2, n, figsize=(w, 2 * cell + 0.5), squeeze=False)
    for j, it in enumerate(items):
        k = 360 / (it["region"][2] - it["region"][0])
        for i, im in enumerate((it["before"], it["after"])):
            axs[i, j].imshow(im, interpolation="lanczos"); _frame(axs[i, j])
        if it["box"] is not None:
            b = np.array(it["box"], float)
            b[[0, 2]] = (b[[0, 2]] - it["region"][0]) * k; b[[1, 3]] = (b[[1, 3]] - it["region"][1]) * k
            _rect(axs[1, j], b, C_ALL, lw=1.3)
        axs[0, j].set_title(f"score {it['before_score']:.2f}", fontsize=7, pad=2, color=GREY)
        axs[1, j].set_xlabel(f"\"face\" {it['score']:.2f}\ngate {it['gate_p']:.2f}", fontsize=7, labelpad=2, linespacing=1.15)
    axs[0, 0].set_ylabel("Bicubic", fontsize=7.5, labelpad=2); axs[1, 0].set_ylabel("After GRV", fontsize=7.5, labelpad=2)
    h = fig.get_figheight()
    fig.subplots_adjust(left=0.17 / w, right=0.995, top=1 - 0.15 / h, bottom=0.34 / h, wspace=0.05, hspace=0.05)
    return fig


def _tags(ax, items: list, frame_hw):
    """Small labels next to their boxes, inside the frame and apart from each other. items: [(box, text, colour)]."""
    H, W = frame_hw
    px = W / (COL2 * 0.985 / 3 * 72)                             # frame pixels per typographic point
    done = []
    for box, text, col in sorted(items, key=lambda t: (t[0][1], t[0][0])):
        w, h = (3.6 * len(text) + 3) * px, 9.5 * px
        g = 2 * px
        best = None
        for x, y in ((box[0], box[1] - g - h), (box[0], box[3] + g), (box[2] + g, box[1]), (box[0] - g - w, box[1]), (box[2] - w, box[1] - g - h), (box[2] - w, box[3] + g),
                     (box[0], box[1] - 2 * g - 2 * h), (box[0], box[3] + 2 * g + h)):
            x, y = min(max(x, 0), W - w), min(max(y, 0), H - h)
            c = sum(max(0, min(x + w, a + e) - max(x, a)) * max(0, min(y + h, b + f) - max(y, b)) for a, b, e, f in done)
            c += 0.3 * sum(max(0, min(x + w, q[0][2]) - max(x, q[0][0])) * max(0, min(y + h, q[0][3]) - max(y, q[0][1])) for q in items)
            if best is None or c < best[0] - 1e-9:
                best = (c, x, y)
        _, x, y = best
        done.append((x, y, w, h))
        ax.text(x + w / 2, y + h / 2, text, fontsize=7, color=col, ha="center", va="center", zorder=8, bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.88))


def fig_walkthrough(img: np.ndarray, o: dict, rec: dict, m: dict, gt, cond: str, gate_cut: float, tau: float, tau_grv: float):
    """Rule v: GRV on one frame. (a) candidates with their gate probability, (b) the image after restoring the accepted
    ones, (c) detections with their score before and after the verify step. Only detections that at least one of the two scores would report
    are drawn in (c). Returns (figure, counts)."""
    import matplotlib.pyplot as plt
    style()
    H, W = img.shape[:2]
    b, ig = np.asarray(gt[0], float).reshape(-1, 4), gt[1]
    co, gp = cands_orig(rec, cond), np.asarray(rec["gate_p"][DET], float)
    raw, new = (A.arr(m["dets"][f"{a}_{RESTORER}|{DET}"]) for a in ("P3e", "GRV"))
    if raw.shape != new.shape or (len(raw) and np.abs(raw[:, :4] - new[:, :4]).max() > 1e-6):
        raise AssertionError("verify changed the boxes or their order")
    fig, axs = plt.subplots(1, 3, figsize=(COL2, COL2 * 0.985 / 3 * H / W + 0.24))
    P1, PE = o["images"]["P1"], o["images"][f"P3e_{RESTORER}|{DET}"]
    for ax, im, t in zip(axs, (P1, PE, PE), ("(a) Gate: probability of a real face", "(b) Restore: accepted candidates only", "(c) Verify: score before \u2192 after")):
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), extent=(0, W, H, 0), interpolation="lanczos"); _frame(ax)
        ax.set_title(t, fontsize=8, pad=3)
    ok = gp >= gate_cut
    for c, k in zip(co, ok):
        _rect(axs[0], c[:4], C_GRV if k else C_ALL, "-" if k else (0, (2, 1.2)), 1.2)
        if k:
            _rect(axs[1], c[:4], C_GRV, "-", 1.2)
    _tags(axs[0], [(c[:4], f"{p:.2f}", C_GRV if k else C_ALL) for c, p, k in zip(co, gp, ok)], (H, W))
    n = {"candidates": len(co), "accepted": int(ok.sum()), "kept": 0, "removed": 0}
    T = []
    for r, q in zip(raw, new):
        s0, s1 = r[4], q[4]
        if s0 < tau and s1 < tau_grv:
            continue
        keep = s1 >= tau_grv
        n["kept" if keep else "removed"] += 1
        _rect(axs[2], r[:4], C_ORA if keep else C_ALL, "-" if keep else (0, (2, 1.2)), 1.2)
        T.append((r[:4], f"{s0:.2f} \u2192 {s1:.2f}", C_ORA if keep else C_ALL))
    _tags(axs[2], T, (H, W))
    for ax in axs:
        ax.set_xlim(0, W); ax.set_ylim(H, 0)
    f = fig.get_figheight()
    fig.subplots_adjust(left=0.003, right=0.997, top=1 - 0.19 / f, bottom=0.02 / f, wspace=0.03)
    kinds = A.candidate_kind(co, b, ig) if len(co) else np.zeros(0)
    n["faces_accepted"] = int(((kinds == "face") & ok).sum()) if len(co) else 0
    return fig, n
