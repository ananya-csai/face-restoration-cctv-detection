"""Run every pipeline (P0, P1, P2, P3, LL) on one degraded image.

All detections are returned in the coordinates of the ORIGINAL (clean) image,
so they can be scored against the original ground truth. Evaluation by
effective face size divides box heights by the scale s (evaluate.py).

Pipelines (DECISIONS.md §3):
  P0   detect on the low-resolution image, boxes mapped back by s
  P1   bicubic x s, detect (resolution control)
  P2   Real-ESRGAN x s, detect
  P3_* P1 image -> candidates (score >= cand_thr) -> align with 5 landmarks ->
       face restorer -> paste back -> detect on the full image
  LL_* Zero-DCE on the low-resolution image, then P0 / P1 (low-light conditions)

Candidate mode for P3:
  "own"   each detector restores its own candidates (protocol v0.4 wording)
  "union" candidates of both detectors merged (NMS IoU 0.5, higher score keeps
          its landmarks), restored once, and the SAME restored image is given to
          both detectors (proposed for v1.0: half the cost, identical inputs).
"""

from __future__ import annotations

import time

import cv2
import numpy as np

from . import boxes as B
from .degrade import degrade, parse_condition


def _tick(sync):
    if sync:
        sync()
    return time.perf_counter()


def _to_orig(dets: np.ndarray, kps: np.ndarray | None, fx: float, fy: float):
    d = np.asarray(dets, float).reshape(-1, 5).copy()
    d[:, [0, 2]] *= fx
    d[:, [1, 3]] *= fy
    k = None
    if kps is not None and len(kps):
        k = np.asarray(kps, float).reshape(-1, 5, 2).copy()
        k[..., 0] *= fx
        k[..., 1] *= fy
    return d, k


def merge_candidates(cands: list[tuple[np.ndarray, np.ndarray]], thr: float,
                     max_n: int = 100, iou: float = 0.5):
    """cands: [(dets (N,5), kps (N,5,2)), ...] in the same image. Keeps score >= thr,
    removes duplicates across detectors (greedy NMS), returns at most max_n
    (highest scores first): (dets, kps)."""
    D = [np.asarray(d, float).reshape(-1, 5) for d, _ in cands]
    K = [np.asarray(k, float).reshape(-1, 5, 2) for _, k in cands]
    d = np.concatenate(D) if D else np.zeros((0, 5))
    k = np.concatenate(K) if K else np.zeros((0, 5, 2))
    keep = d[:, 4] >= thr
    d, k = d[keep], k[keep]
    order = np.argsort(-d[:, 4], kind="stable")
    d, k = d[order], k[order]
    sel = []
    for i in range(len(d)):
        if sel and B.iou_matrix(d[i:i + 1, :4], d[sel, :4]).max() >= iou:
            continue
        sel.append(i)
        if len(sel) >= max_n:
            break
    return d[sel], k[sel]


def true_face_mask(cand_orig: np.ndarray, gt_boxes, gt_ignore, thr: float = 0.5) -> np.ndarray:
    """Candidates (original pixels) whose IoU with a scored (non-ignored) face is >= thr."""
    c = np.asarray(cand_orig, float).reshape(-1, 5)
    g = np.asarray(gt_boxes, float).reshape(-1, 4)
    ig = np.asarray(gt_ignore, bool).reshape(-1)
    if not len(c) or not len(g) or ig.all():
        return np.zeros(len(c), bool)
    return B.iou_matrix(c[:, :4], g[~ig]).max(1) >= thr


def candidate_blur(img: np.ndarray, boxes: np.ndarray, size: int = 64) -> list[float]:
    """H7 blur input: log(1 + variance of the Laplacian) of each grey candidate crop,
    resized to size x size (DECISIONS 10.1). Low values = blurry."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    H, W = g.shape[:2]
    out = []
    for x1, y1, x2, y2 in np.asarray(boxes, float).reshape(-1, 5)[:, :4] if len(boxes) else []:
        x1, y1 = int(max(0, np.floor(x1))), int(max(0, np.floor(y1)))
        x2, y2 = int(min(W, np.ceil(x2))), int(min(H, np.ceil(y2)))
        if x2 - x1 < 2 or y2 - y1 < 2:
            out.append(0.0)
            continue
        crop = cv2.resize(g[y1:y2, x1:x2], (size, size), interpolation=cv2.INTER_AREA)
        out.append(float(np.log1p(cv2.Laplacian(crop.astype(np.float32), cv2.CV_32F).var())))
    return out


def h7_gate(rules: dict, arm: str, det: str, cands: np.ndarray, blur) -> np.ndarray:
    """Logistic H7 rule (frozen, DECISIONS 10.1/10.6) for arm 'P3g_<restorer>[_<w>]':
    True = restore this candidate. Inputs: log box height and score on the bicubic image,
    and the blur measure."""
    from .analysis import gate
    key = f"{arm[len('P3g_'):]}|{det}"
    c = np.asarray(cands, float).reshape(-1, 5)
    if not len(c):
        return np.zeros(0, bool)
    h = np.log(np.maximum(c[:, 3] - c[:, 1], 1e-3))
    return gate(rules["rules"][key], "logistic", h, c[:, 4], np.asarray(blur, float))


def run_image(img: np.ndarray, cond: str, image_id: str, detectors: dict, models: dict,
              arms=("P0", "P1", "P2", "P3_gfpgan", "P3_codeformer_0.5"),
              cand_mode: str = "own", cand_thr: float = 0.05, max_cands: int = 100,
              score_thr: float = 0.02, sync=None, fp16: bool = False, gt=None,
              keep_images: bool = False) -> dict:
    """Returns {"params", "ms": {...}, "cands": {...}, "dets": {(arm, detector): (N,5)}}.

    Oracle arms "P3o_<restorer>" (v1.0) restore only the candidates that match a scored
    ground-truth face (IoU >= 0.5); they need gt = (boxes (M,4), ignore (M,)) in original
    pixels and give the upper bound for any per-face restore-or-not rule (H7).

    detectors: {name: detector with .detect(img, thr) -> (dets, kps)}
    models: {"esr2"/"esr4": RealESRGAN, "gfpgan"/"codeformer": FaceRestorer, "zerodce": ZeroDCE}
    Arms with the prefix "LL_" (LL_P0, LL_P1, LL_P2, LL_P3_*) apply Zero-DCE to the
    degraded image first and then the same pipeline (v1.0: full low-light factorial).
    cand_mode "own" (v1.0 default): each detector restores its own candidates and
    re-detects on its own restored image; "union": both detectors' candidates are
    merged and restored once.
    """
    H, W = img.shape[:2]
    if cond.startswith("real"):
        # real degraded data (DARK FACE: "real_lowlight_s2", ChokePoint: "real_s2"):
        # no synthetic damage; the restoration arms upscale by s.
        # "real_down<k>_s<s>" (DECISIONS 10.9 B): the real frame is first shrunk k times (INTER_AREA).
        s, lr, params = int(cond.rsplit("_s", 1)[1]), img, {"cond": cond}
        if "_down" in cond:
            k = int(cond.split("_down")[1].split("_")[0])
            lr = cv2.resize(img, (max(1, round(W / k)), max(1, round(H / k))), interpolation=cv2.INTER_AREA)
            params["down"] = k
    else:
        s, _ = parse_condition(cond)
        lr, params = degrade(img, cond, image_id)
    h, w = lr.shape[:2]
    out = {"params": params, "ms": {}, "cands": {}, "dets": {}, "lr_hw": (h, w)}
    imgs = out.setdefault("images", {}) if keep_images else None   # notebook 15: the images each arm made
    if imgs is not None:
        imgs["LR"] = lr
    from .restore import align_faces, paste_faces, restore_candidates

    def detect_all(arm, im):
        fx, fy = W / im.shape[1], H / im.shape[0]
        res = {}
        for name, det in detectors.items():
            t0 = _tick(sync)
            d, k = det.detect(im, score_thr)
            out["ms"][f"{arm}|{name}"] = 1e3 * (_tick(sync) - t0)
            d, k = _to_orig(d, k, fx, fy)
            out["dets"][(arm, name)] = d
            res[name] = (d, k, fx, fy)
        return res

    def branch(pre: str, base: np.ndarray, sub: list[str]):
        """P0..P3 on `base` (the degraded image, or its Zero-DCE version); arm names get `pre`."""
        if "P0" in sub:
            detect_all(pre + "P0", base)
        p3_arms = [a for a in sub if a.startswith(("P3_", "P3o_", "P3g_", "P3e_"))]
        if "P1" not in sub and not p3_arms and pre:
            p1_res = None
        else:
            t0 = _tick(sync)
            p1 = cv2.resize(base, (w * s, h * s), interpolation=cv2.INTER_CUBIC)
            out["ms"][pre + "bicubic"] = 1e3 * (_tick(sync) - t0)
            p1_res = detect_all(pre + "P1", p1)
            if imgs is not None:
                imgs[pre + "P1"] = p1
        if "P2" in sub:
            t0 = _tick(sync)
            p2 = models[f"esr{s}"](base)
            out["ms"][pre + "realesrgan"] = 1e3 * (_tick(sync) - t0)
            detect_all(pre + "P2", p2)
            if imgs is not None:
                imgs[pre + "P2"] = p2
        for arm in [a for a in sub if a.startswith("P4_")]:   # off-the-shelf whole-image restoration
            m = models["p4_" + arm[3:]]
            t0 = _tick(sync)
            p4 = m(base, s)
            out["ms"][pre + arm + "|restore"] = 1e3 * (_tick(sync) - t0)
            out.setdefault("p4_faces", {})[pre + arm] = int(getattr(m, "last_n_faces", -1))
            detect_all(pre + arm, p4)
            if imgs is not None:
                imgs[pre + arm] = p4
        if not p3_arms:
            return
        own = {}   # candidates in P1-image pixel coordinates
        for name, (d, k, fx, fy) in p1_res.items():
            dd = d.copy(); dd[:, [0, 2]] /= fx; dd[:, [1, 3]] /= fy
            kk = k.copy() if k is not None else np.zeros((0, 5, 2))
            if len(kk):
                kk[..., 0] /= fx; kk[..., 1] /= fy
            own[name] = (dd, kk)
        if cand_mode == "union":
            groups = {"union": merge_candidates(list(own.values()), cand_thr, max_cands)}
        else:
            groups = {n: merge_candidates([own[n]], cand_thr, max_cands) for n in own}
        for g, (cd, ck) in groups.items():
            out["cands"][pre + g] = cd   # P1-image pixels; kept for H7 features
            out.setdefault("cand_blur", {})[pre + g] = candidate_blur(p1, cd)
        fxp, fyp = W / p1.shape[1], H / p1.shape[0]
        restored = {}   # (restorer, w, group) -> (restored crops, warp matrices) of the P3 arm
        for arm in p3_arms:
            restorer_name = arm.split("_")[1]
            wgt = float(arm.split("_")[2]) if restorer_name == "codeformer" else 0.5
            restorer = models[restorer_name]
            oracle = arm.startswith("P3o_")
            gated = arm.startswith("P3g_")
            e3 = arm.startswith("P3e_")
            if oracle and gt is None:
                raise ValueError(f"{arm} needs gt=(boxes, ignore)")
            if gated and "h7_rules" not in models:
                raise ValueError(f"{arm} needs models['h7_rules'] (the frozen H7 rules)")
            if e3 and "e3_gates" not in models:
                raise ValueError(f"{arm} needs models['e3_gates'] (the frozen E3 gates, DECISIONS 10.10)")
            # DECISIONS 10.7a (DifFace) and 10.10 E (test-B, all restorers): selected candidates reuse P3's crops
            reuse = getattr(restorer, "oracle_reuses_p3", False) or bool(models.get("reuse_p3_crops", False))
            key_of = lambda g: (restorer_name, wgt, g)  # noqa: E731
            for g, (cd, ck) in groups.items():
                keep = None
                if oracle:
                    keep = true_face_mask(_to_orig(cd, None, fxp, fyp)[0], gt[0], gt[1])
                    ck = ck[keep]
                    out.setdefault("oracle_n", {})[f"{pre}{arm}|{g}"] = int(keep.sum())
                if gated:   # v1.1: restore only the candidates the frozen H7 rule selects
                    keep = h7_gate(models["h7_rules"], arm, g, cd, out["cand_blur"][pre + g])
                    ck = ck[keep]
                    out.setdefault("gated_n", {})[f"{pre}{arm}|{g}"] = int(keep.sum())
                if e3:      # DECISIONS 10.10: restore only the candidates the frozen E3 gate selects
                    gp = out.setdefault("gate_p", {})
                    if pre + g not in gp:
                        from .gate import crops as _crops, features as _feats
                        gp[pre + g] = models["e3_gates"][g].prob(_crops(p1, cd), _feats(cd, out["cand_blur"][pre + g]))
                    keep = np.asarray(gp[pre + g]) >= models["e3_gates"][g].threshold
                    ck = ck[keep]
                    out.setdefault("gated_n", {})[f"{pre}{arm}|{g}"] = int(keep.sum())
                t0 = _tick(sync)
                kw = {"fp16": True} if fp16 else {}
                if reuse and keep is not None and key_of(g) in restored:
                    # DECISIONS 10.7a (DifFace only): the selected candidates are pasted with the very
                    # crops the P3 arm restored, instead of a second, differently seeded diffusion run.
                    faces, mats = restored[key_of(g)]
                    idx = np.flatnonzero(keep)
                    p3 = paste_faces(p1, [faces[i] for i in idx], [mats[i] for i in idx]) if len(idx) else p1
                    out.setdefault("reused", {})[f"{pre}{arm}|{g}"] = int(len(idx))
                elif reuse and keep is None and not arm.startswith(("P3o_", "P3g_", "P3e_")):
                    if len(ck):
                        crops, mats = align_faces(p1, ck)
                        faces = restorer(crops, w=wgt, **kw)
                        restored[key_of(g)] = (faces, mats)
                        p3 = paste_faces(p1, faces, mats)
                    else:
                        restored[key_of(g)] = ([], [])
                        p3 = p1
                else:
                    p3 = restore_candidates(p1, ck, restorer, w=wgt, **kw) if len(ck) else p1
                out["ms"][f"{pre}{arm}|restore|{g}"] = 1e3 * (_tick(sync) - t0)
                if imgs is not None:
                    imgs[f"{pre}{arm}|{g}"] = p3
                targets = detectors if g == "union" else {g: detectors[g]}
                fx, fy = W / p3.shape[1], H / p3.shape[0]
                for name, det in targets.items():
                    t0 = _tick(sync)
                    d, _ = det.detect(p3, score_thr)
                    out["ms"][f"{pre}{arm}|{name}"] = 1e3 * (_tick(sync) - t0)
                    out["dets"][(pre + arm, name)] = _to_orig(d, None, fx, fy)[0]

    branch("", lr, [a for a in arms if not a.startswith("LL_")])
    ll_arms = [a[3:] for a in arms if a.startswith("LL_")]
    if ll_arms and "zerodce" in models:
        t0 = _tick(sync)
        ll = models["zerodce"](lr)
        out["ms"]["zerodce"] = 1e3 * (_tick(sync) - t0)
        branch("LL_", ll, ll_arms)
    return out
