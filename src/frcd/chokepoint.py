"""ChokePoint helpers: read eye annotations, pick frames, draft face boxes,
and move boxes to and from the annotation tool (YOLO text format, as used by
makesense.ai).

ChokePoint ground truth (one XML file per sequence and camera) gives, for some
frames, one person with `<leftEye x= y=/>` and `<rightEye x= y=/>`. It has no
face boxes and does not label every visible person, so our boxes are drafted
from the eyes with a fixed rule and then checked and completed by hand
(DECISIONS.md §4).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ("face", "ignore")   # class ids 0 and 1 in the YOLO files

# Box rule in units of the eye distance d, relative to the mid-point of the eyes:
# width = W*d, height = H*d, centre = (mid_x + DX*d, mid_y + DY*d).
# Defaults are a starting guess only; notebook 06 replaces them with values
# measured from the two detectors on clean validation frames.
DEFAULT_RULE = {"W": 2.3, "H": 2.8, "DX": 0.0, "DY": 0.45}


def parse_gt(xml_path: str | Path) -> dict[str, list[dict]]:
    """{frame number string: [{"person", "le": (x, y), "re": (x, y)}, ...]} for annotated frames."""
    txt = Path(xml_path).read_text()
    out = {}
    for num, body in re.findall(r'<frame number="(\d+)">(.*?)</frame>', txt, re.S):
        people = []
        for pid, pbody in re.findall(r'<person id="([^"]*)">(.*?)</person>', body, re.S):
            eyes = {}
            for tag in re.findall(r"<(leftEye|rightEye)([^>]*)>", pbody):
                x = re.search(r'x="([-\d.]+)"', tag[1])
                y = re.search(r'y="([-\d.]+)"', tag[1])
                if x and y:
                    eyes[tag[0]] = (float(x.group(1)), float(y.group(1)))
            if "leftEye" in eyes and "rightEye" in eyes:
                people.append({"person": pid, "le": eyes["leftEye"], "re": eyes["rightEye"]})
        if people:
            out[num] = people
    return out


def all_frame_numbers(xml_path: str | Path) -> list[str]:
    return re.findall(r'<frame number="(\d+)"', Path(xml_path).read_text())


def eyes_to_box(le, re_, rule: dict = DEFAULT_RULE) -> np.ndarray:
    """x1, y1, x2, y2 from the two eye positions."""
    le, re_ = np.asarray(le, float), np.asarray(re_, float)
    d = float(np.linalg.norm(le - re_))
    mx, my = (le + re_) / 2
    cx, cy = mx + rule["DX"] * d, my + rule["DY"] * d
    w, h = rule["W"] * d, rule["H"] * d
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


def fit_rule(eye_pairs: list[tuple], boxes: np.ndarray) -> dict:
    """Median box geometry (in eye-distance units) from detector boxes matched to
    annotated eyes. eye_pairs: [(le, re)], boxes: (N,4) xyxy."""
    r = {"W": [], "H": [], "DX": [], "DY": []}
    for (le, re_), b in zip(eye_pairs, np.asarray(boxes, float)):
        le, re_ = np.asarray(le, float), np.asarray(re_, float)
        d = float(np.linalg.norm(le - re_))
        if d < 2:
            continue
        mx, my = (le + re_) / 2
        r["W"].append((b[2] - b[0]) / d)
        r["H"].append((b[3] - b[1]) / d)
        r["DX"].append(((b[0] + b[2]) / 2 - mx) / d)
        r["DY"].append(((b[1] + b[3]) / 2 - my) / d)
    return {k: float(np.median(v)) for k, v in r.items()} | {"n": len(r["W"])}


def passes(gt: dict, max_gap: int = 15) -> list[dict]:
    """Group annotated frames into passes: one person walking through the
    portal once (same id, frame gaps <= max_gap)."""
    rows = sorted((int(f), p["person"]) for f, ps in gt.items() for p in ps)
    out, cur = [], None
    for f, pid in rows:
        if cur and pid == cur["person"] and f - cur["frames"][-1] <= max_gap:
            cur["frames"].append(f)
        else:
            cur = {"person": pid, "frames": [f]}
            out.append(cur)
    return out


def sample_frames(gt: dict, per_pass: int = 10, min_len: int = 5) -> list[tuple[str, str, int]]:
    """Evenly spaced frames along each pass (far -> near). Returns
    [(frame number string, person id, pass index)]."""
    width = len(next(iter(gt)))
    picks = []
    for i, p in enumerate(passes(gt)):
        fr = p["frames"]
        if len(fr) < min_len:
            continue
        idx = np.unique(np.linspace(0, len(fr) - 1, min(per_pass, len(fr))).round().astype(int))
        picks += [(str(fr[j]).zfill(width), p["person"], i) for j in idx]
    return picks


def empty_frames(all_numbers: list[str], gt: dict, n: int, margin: int = 60,
                 seed: int = 2026) -> list[str]:
    """Frames at least `margin` frames away from any annotated frame (likely no
    person; still checked by hand)."""
    ann = np.array(sorted(int(f) for f in gt)) if gt else np.array([], int)
    cand = [f for f in all_numbers
            if not len(ann) or np.min(np.abs(ann - int(f))) >= margin]
    rng = np.random.default_rng(seed)
    if len(cand) <= n:
        return sorted(cand)
    return sorted(rng.choice(cand, size=n, replace=False).tolist())


def to_yolo(boxes: np.ndarray, classes, w: int, h: int) -> str:
    lines = []
    for (x1, y1, x2, y2), c in zip(np.asarray(boxes, float).reshape(-1, 4), classes):
        x1, x2 = np.clip([x1, x2], 0, w)
        y1, y2 = np.clip([y1, y2], 0, h)
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        lines.append(f"{int(c)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                     f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    return "\n".join(lines) + ("\n" if lines else "")


def from_yolo(text: str, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """-> boxes (N,4) xyxy in pixels, classes (N,)"""
    rows = [ln.split() for ln in text.strip().splitlines() if ln.strip()]
    if not rows:
        return np.zeros((0, 4)), np.zeros(0, int)
    a = np.array([[float(v) for v in r[:5]] for r in rows])
    cx, cy, bw, bh = a[:, 1] * w, a[:, 2] * h, a[:, 3] * w, a[:, 4] * h
    boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
    return boxes, a[:, 0].astype(int)


def load_reviewed(label_dir: str | Path, manifest: pd.DataFrame, w: int = 800, h: int = 600) -> list[dict]:
    """Reviewed YOLO labels -> ground-truth records for evaluate.py
    (class 'ignore' -> ignore=True). Frames without a label file have no faces."""
    label_dir = Path(label_dir)
    out = []
    for r in manifest.itertuples():
        stem = Path(r.image).stem
        p = label_dir / f"{stem}.txt"
        b, c = from_yolo(p.read_text(), w, h) if p.exists() else (np.zeros((0, 4)), np.zeros(0, int))
        out.append({"image_id": stem, "file": r.image, "boxes": b, "ignore": c == 1})
    return out


# ------------------------------------------------------------ review pass 1
REVIEW_COLS = ["image", "decision", "time"]


def review_flags(row, boxes: np.ndarray, w: int = 800, h: int = 600, edge: int = 4,
                 small_px: float = 24.0) -> list[str]:
    """Reasons to look carefully at a draft (shown first and marked in pass 1).

    row: manifest row (needs kind, n_from_eyes, n_suggested); boxes: (N,4) xyxy drafts.
    """
    f = []
    if row.n_suggested > 0:
        f.append("suggestion")
    if row.kind == "empty" and len(boxes):
        f.append("empty-with-box")
    b = np.asarray(boxes, float).reshape(-1, 4)
    if len(b) and np.any((b[:, 0] <= edge) | (b[:, 1] <= edge) | (b[:, 2] >= w - edge) | (b[:, 3] >= h - edge)):
        f.append("edge")
    if len(b) and np.any((b[:, 3] - b[:, 1]) < small_px):
        f.append("small")
    return f


def review_order(manifest: pd.DataFrame, flags: dict[str, list[str]]) -> list[str]:
    """Validation first, then test sequences; flagged frames first within each."""
    m = manifest.copy()
    m["flagged"] = m.image.map(lambda i: len(flags.get(i, [])) > 0)
    m["split_rank"] = (m.split != "val").astype(int)
    m = m.sort_values(["split_rank", "unit", "flagged", "image"], ascending=[True, True, False, True])
    return m.image.tolist()


def load_review(path: str | Path) -> dict[str, str]:
    p = Path(path)
    if not p.exists():
        return {}
    d = pd.read_csv(p)
    return dict(zip(d.image, d.decision))


def save_review(path: str | Path, decisions: dict[str, str]) -> None:
    import datetime as _dt

    now = _dt.datetime.now().isoformat(timespec="seconds")
    rows = [{"image": k, "decision": v, "time": now} for k, v in sorted(decisions.items()) if v in ("ok", "fix")]
    tmp = Path(str(path) + ".part")
    pd.DataFrame(rows, columns=REVIEW_COLS).to_csv(tmp, index=False)
    tmp.replace(path)


def merge_reviewed(manifest: pd.DataFrame, decisions: dict[str, str], draft_dir: str | Path,
                   fixed: dict[str, str]) -> tuple[dict[str, str], dict]:
    """Final labels: OK frames keep their draft, Fix frames take the makesense export.

    fixed: {image stem: YOLO text} from the exported zips. makesense writes no file
    for an image whose boxes were all deleted, so a Fix frame of a unit that has an
    export but no file for that image means "no boxes". A Fix frame whose unit has
    no export at all is an error (reported, not guessed).
    """
    draft_dir = Path(draft_dir)
    stems_by_unit: dict[str, set] = {}
    for st in fixed:
        u = st.rsplit("_", 1)[0]
        stems_by_unit.setdefault(u, set()).add(st)
    final, rep = {}, {"ok": 0, "fix_from_export": 0, "fix_now_empty": [], "unit_without_export": [],
                      "not_reviewed": [], "extra_in_export": []}
    manifest_stems = set()
    for r in manifest.itertuples():
        stem = Path(r.image).stem
        manifest_stems.add(stem)
        dec = decisions.get(r.image, "")
        if dec == "ok":
            p = draft_dir / f"{stem}.txt"
            final[stem] = p.read_text() if p.exists() else ""
            rep["ok"] += 1
        elif dec == "fix":
            if stem in fixed:
                final[stem] = fixed[stem]
                rep["fix_from_export"] += 1
            elif r.unit in stems_by_unit:
                final[stem] = ""
                rep["fix_now_empty"].append(stem)
            else:
                rep["unit_without_export"].append(stem)
        else:
            rep["not_reviewed"].append(stem)
    rep["extra_in_export"] = sorted(set(fixed) - manifest_stems)
    return final, rep


# ------------------------------------------------- second pass (agreement check)
def agreement_sample(manifest: pd.DataFrame, frac: float = 0.10, seed: int = 2026) -> list[str]:
    """About `frac` of the frames of every sequence (unit), drawn with a fixed seed.
    Frames with and without a person are sampled in proportion."""
    rng = np.random.default_rng(seed)
    out = []
    for _, g in manifest.sort_values("image").groupby(["unit", "kind"], sort=True):
        k = max(1, int(round(frac * len(g))))
        out += list(rng.choice(g.image.to_numpy(), size=min(k, len(g)), replace=False))
    return sorted(out)


def _greedy_match(a: np.ndarray, b: np.ndarray, thr: float) -> list[tuple[int, int, float]]:
    from .boxes import iou_matrix

    if not len(a) or not len(b):
        return []
    m = iou_matrix(a, b)
    pairs, used_a, used_b = [], set(), set()
    for i, j in sorted(np.argwhere(m >= thr).tolist(), key=lambda ij: -m[ij[0], ij[1]]):
        if i in used_a or j in used_b:
            continue
        used_a.add(i); used_b.add(j)
        pairs.append((i, j, float(m[i, j])))
    return pairs


def box_agreement(first: dict[str, str], second: dict[str, str], w: int = 800, h: int = 600,
                  thr: float = 0.5) -> tuple[pd.DataFrame, dict]:
    """Compare two annotation passes of the same frames (YOLO text per image stem;
    a missing stem means 'no boxes').

    Boxes are matched one-to-one by IoU >= thr, whatever their class. Returns per-frame
    rows and a summary: box F1 (2 x matched / (n1 + n2)), mean IoU of matched boxes,
    class agreement of matched boxes, and F1 for the `face` class alone."""
    rows = []
    for stem in sorted(set(first) | set(second)):
        b1, c1 = from_yolo(first.get(stem, ""), w, h)
        b2, c2 = from_yolo(second.get(stem, ""), w, h)
        pairs = _greedy_match(b1, b2, thr)
        f1_, f2_ = b1[c1 == 0], b2[c2 == 0]
        face_pairs = _greedy_match(f1_, f2_, thr)
        rows.append({"image_id": stem, "n_first": len(b1), "n_second": len(b2), "matched": len(pairs),
                     "same_class": sum(int(c1[i] == c2[j]) for i, j, _ in pairs),
                     "iou_sum": sum(v for *_, v in pairs),
                     "faces_first": len(f1_), "faces_second": len(f2_), "faces_matched": len(face_pairs)})
    d = pd.DataFrame(rows)
    n1, n2, m = d.n_first.sum(), d.n_second.sum(), d.matched.sum()
    fm = d.faces_matched.sum()
    summ = {
        "frames": int(len(d)),
        "boxes_first": int(n1), "boxes_second": int(n2), "matched": int(m),
        "box_f1": float(2 * m / (n1 + n2)) if n1 + n2 else 1.0,
        "mean_iou_matched": float(d.iou_sum.sum() / m) if m else float("nan"),
        "class_agreement_matched": float(d.same_class.sum() / m) if m else float("nan"),
        "face_f1": float(2 * fm / (d.faces_first.sum() + d.faces_second.sum()))
        if d.faces_first.sum() + d.faces_second.sum() else 1.0,
        "frames_identical_count": int(((d.n_first == d.n_second) & (d.matched == d.n_first)).sum()),
    }
    return d, summ
