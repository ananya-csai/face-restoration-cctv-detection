"""Paper figures, tables and quoted numbers (notebook 17a), made only from the finished result tables on Drive.

Nothing is re-scored here. Inputs: `outputs/analysis_v1/final` (notebooks 16c, 16d, 18e),
`outputs/analysis_v1/quality` (15) and `outputs/analysis_v1/test` (16b, DifFace only).
AP50 is written in percent and differences in AP points (1 point = 0.01), so the practical-significance
margin of DECISIONS (0.01) is 1 point.

Colours follow the pipeline in every figure: orange = restore every candidate, blue = GRV, green = oracle.
The three were checked for colour-blind readers and contrast on white; shapes differ too, so the figures also
work in grayscale."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

DETS = ("retinaface_r50", "scrfd_10g", "yolo5face_m")
DET = {"retinaface_r50": "RetinaFace", "scrfd_10g": "SCRFD", "yolo5face_m": "YOLO5Face"}
RES = {"gfpgan": "GFPGAN", "codeformer_0.5": "CodeFormer"}
KINDS = ("none", "blur", "motion", "noise", "h264", "lowlight", "compound")
KIND = {"none": "no extra damage", "blur": "blur", "motion": "motion blur", "noise": "noise", "h264": "H.264",
        "lowlight": "low light", "compound": "combined"}
CONDS = tuple(f"s{s}_{k}" for s in (2, 4) for k in KINDS)
C_ALL, C_GRV, C_ORA, INK, GREY, GRID = "#d9541e", "#1f6fd1", "#00896f", "#191919", "#666666", "#e3e3e3"
COL1, COL2 = 3.5, 7.16           # IEEE column and page width in inches

FINAL = ("testA_metrics", "testA_comparisons", "testA_hallucination", "testA_G1", "testA_G2", "testA_G3", "testA_G4",
         "testA_G4_applicable", "testA_G5", "testA_G_verdicts", "testA_timing_ms", "testB_metrics", "testB_comparisons",
         "testB_hallucination", "testB_G1", "testB_G2", "testB_G3", "testB_G4", "testB_G4_applicable", "testB_G5",
         "testB_G_verdicts", "G_confirmed", "real_metrics", "real_comparisons", "real_hallucination",
         "real_G_descriptive", "H6_with_P4", "gate_vs_logistic", "latency_summary", "seeds_testA", "seeds_testB",
         "seeds_real", "seeds_rule")
QUALITY = ("quality_wider_means", "negative_control")
TEST16B = ("difface_metrics", "difface_comparisons", "difface_hallucination")


# ------------------------------------------------------------------ input
def load(analysis_dir: str | Path) -> tuple[dict, pd.DataFrame]:
    """(tables by name, file list with SHA-256). Stops with the names of all missing files."""
    root = Path(analysis_dir)
    files = {n: root / "final" / f"{n}.csv" for n in FINAL}
    files |= {n: root / "quality" / f"{n}.csv" for n in QUALITY} | {n: root / "test" / f"{n}.csv" for n in TEST16B}
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        raise FileNotFoundError("result files missing on Drive: " + ", ".join(missing))
    D, src = {}, []
    for n, p in files.items():
        D[n] = pd.read_csv(p)
        src.append({"table": n, "file": f"{p.parent.name}/{p.name}", "rows": len(D[n]),
                    "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    return D, pd.DataFrame(src)


def one(df: pd.DataFrame, **kw) -> pd.Series:
    """The single row with these values. Comparison tables repeat a pair in several families, always with the
    same numbers; that is checked here."""
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= (df[k] == v).to_numpy()
    d = df[m]
    if not len(d):
        raise KeyError(f"no row with {kw}")
    if len(d) > 1:
        num = [c for c in ("diff", "lo", "hi", "ap50", "H") if c in d]
        if not num or d[num].round(12).drop_duplicates().shape[0] != 1:
            raise ValueError(f"{len(d)} different rows with {kw}")
    return d.iloc[0]


def mean_ap(m: pd.DataFrame, arm: str, det: str, col: str = "ap50") -> float:
    d = m[(m.arm == arm) & (m.det == det)]
    if set(d.cond) != set(CONDS) or len(d) != len(CONDS):
        raise ValueError(f"{arm}|{det}: {len(d)} rows, expected the 14 conditions once each")
    return float(d[col].mean())


def mean_h(h: pd.DataFrame, arm: str, det: str) -> float:
    d = h[(h.arm == arm) & (h.det == det) & (h.pre == "none")]
    if len(d) != len(CONDS):
        raise ValueError(f"H {arm}|{det}: {len(d)} rows")
    return float(d.H.mean())


# ------------------------------------------------------------------ consistency checks
def checks(D: dict) -> list[str]:
    """Re-counts the published verdicts from the per-cell tables and cross-checks files made by different
    notebooks. Raises AssertionError on the first contradiction; returns what was checked."""
    done = []
    for t in ("testA", "testB"):
        v = D[f"{t}_G_verdicts"].set_index(D[f"{t}_G_verdicts"].hypothesis.str[:2])
        g1, g2, g3, g5 = (D[f"{t}_G{k}"] for k in (1, 2, 3, 5))
        g4 = D[f"{t}_G4_applicable"]
        assert len(g1) == len(g2) == len(g3) == len(g5) == 84, f"{t}: G tables do not have 84 cells"
        assert (int(g1.sig_help.sum()), int(g1.sig_harm.sum())) == (v.sig_help["G1"], v.sig_harm["G1"]), f"{t} G1"
        assert (int(g2.sig_help.sum()), int(g2.sig_harm.sum())) == (v.sig_help["G2"], v.sig_harm["G2"]), f"{t} G2"
        assert (int(g3.applicable.sum()), int((g3.recovers_half == True).sum())) == (v.applicable["G3"], v.recovers_half["G3"]), f"{t} G3"  # noqa: E712
        assert (len(g4), int((g4.verdict == "help").sum())) == (v.applicable["G4"], v.help["G4"]), f"{t} G4"
        assert int(g5.fewer.sum()) == v.fewer["G5"], f"{t} G5"
        done.append(f"{t}: G1-G5 counts re-counted from the cells")
        # G1 / G2 cells equal the ablation family of the comparison table and the AP50 table
        c, m = D[f"{t}_comparisons"], D[f"{t}_metrics"]
        ap = m.set_index(["cond", "arm", "det"]).ap50
        worst = 0.0
        for g in (g1, g2):
            for r in g.itertuples():
                worst = max(worst, abs(r.diff - (ap[r.cond, r.arm, r.det] - ap[r.cond, r.ref, r.det])))
        assert worst < 1e-9, f"{t}: G1/G2 differences do not equal AP50 differences ({worst:.1e})"
        s = D[f"seeds_{t}"]
        for r in s[s.pipeline == "E2 seed 2"].itertuples():
            x = one(c, cond=r.cond, det="yolo5face_m", ref="P1", arm="E2", part="all")
            assert abs(x["diff"] - r.diff) < 1e-9 and abs(x.lo - r.lo) < 1e-9, f"{t} {r.cond}: 18e and 16c differ"
        done.append(f"{t}: every G1 / G2 difference equals the AP50 table; first training run equal in 16c and 18e")
    conf = D["G_confirmed"].set_index(D["G_confirmed"].hypothesis.str[:2]).confirmed
    assert conf.to_dict() == {"G1": True, "G2": False, "G3": False, "G4": False, "G5": True}, conf.to_dict()
    done.append("confirmed on both test sets: G1 and G5 only")
    r = D["seeds_real"]
    x = one(D["real_comparisons"], data="DARK FACE", det="yolo5face_m", ref="P1", arm="E2", part="all")
    y = one(r, data="DARK FACE", pipeline="E2 seed 2")
    assert abs(x["diff"] - y["diff"]) < 1e-9, "DARK FACE: 18e and 16c differ"
    n = D["real_metrics"].groupby("data").n_images.max().to_dict()
    assert n == {"ChokePoint s2": 503, "ChokePoint x4": 503, "ChokePoint x8": 503, "DARK FACE": 452,
                 "DARK FACE (450 images)": 450}, n
    done.append("real data: image counts, 16c and 18e agree")
    return done


# ------------------------------------------------------------------ quoted numbers
class Numbers:
    """name -> value, printed text and source. Every number in the paper's text comes from here."""

    def __init__(self):
        self.rows = {}

    def add(self, name: str, value, text: str, source: str):
        if not name.isalpha():
            raise ValueError(f"{name}: LaTeX command names may hold letters only")
        if name in self.rows:
            raise ValueError(f"{name} defined twice")
        self.rows[name] = {"value": float(value), "text": text, "source": source}

    def pct(self, name, v, source):
        self.add(name, v, f"{100 * v:.1f}", source)

    def pts(self, name, v, source):
        t = f"{100 * v:+.1f}"
        self.add(name, v, "$" + t.replace("-", "{-}").replace("+", "{+}") + "$", source)

    def ci(self, name, r, source):
        self.pts(name, r["diff"], source)
        self.add(name + "CI", r.hi - r.lo, f"[${100 * r.lo:.1f}$, ${100 * r.hi:.1f}$]", source + " (95% CI; value = width)")

    def count(self, name, v, source):
        self.add(name, v, f"{int(v)}", source)

    def tex(self) -> str:
        out = ["% Made by notebook 17a. Do not edit by hand: change the source and run 17a again.",
               "% Use in the text as \\GOneHelpA etc. AP50 in %, differences in AP points."]
        for k, r in self.rows.items():
            out.append(f"\\newcommand{{\\{k}}}{{{r['text']}\\xspace}}  % {r['source']}".replace("95% CI", "95 percent CI"))
        return "\n".join(out) + "\n"

    def table(self) -> pd.DataFrame:
        return pd.DataFrame([{"name": k, **r} for k, r in self.rows.items()])


def _ms(x) -> int:
    """Whole milliseconds, halves up."""
    return int(np.floor(float(x) + 0.5 + 1e-9))


DS = {"retinaface_r50": "RF", "scrfd_10g": "SC", "yolo5face_m": "YF"}      # letters used in command names
RS = {"gfpgan": "Gfp", "codeformer_0.5": "Cf"}
WORD = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five"}


def numbers(D: dict) -> Numbers:
    N = Numbers()
    for t, S_ in (("testA", "A"), ("testB", "B")):
        v = D[f"{t}_G_verdicts"].set_index(D[f"{t}_G_verdicts"].hypothesis.str[:2])
        src = f"{t}_G_verdicts.csv"
        N.count(f"GOneHelp{S_}", v.sig_help["G1"], src)
        N.count(f"GOneHarm{S_}", v.sig_harm["G1"], src)
        N.count(f"GTwoHelp{S_}", v.sig_help["G2"], src)
        N.count(f"GTwoHarm{S_}", v.sig_harm["G2"], src)
        N.count(f"GThreeApplicable{S_}", v.applicable["G3"], src)
        N.count(f"GThreeHalf{S_}", v.recovers_half["G3"], src)
        N.count(f"GFourApplicable{S_}", v.applicable["G4"], src)
        N.count(f"GFourHelp{S_}", v.help["G4"], src)
        N.count(f"GFiveFewer{S_}", v.fewer["G5"], src)
        m, c, h = D[f"{t}_metrics"], D[f"{t}_comparisons"], D[f"{t}_hallucination"]
        ab = c[(c.family == "ablation-desc") & (c.part == "all")]
        p3 = ab[ab.arm.isin([f"P3_{r}" for r in RES]) & (ab.ref == "P1")]
        N.count(f"RestoreAllHelp{S_}", (p3.verdict == "help").sum(), f"{t}_comparisons.csv, P3 vs P1, 84 cells")
        N.count(f"RestoreAllHarm{S_}", (p3.verdict == "harm").sum(), f"{t}_comparisons.csv, P3 vs P1, 84 cells")
        e2 = c[(c.family == "E2") & (c.ref == "P1") & (c.part == "all")]
        N.count(f"FtHelp{S_}", ((e2.verdict == "help") & (e2.p_holm < .05)).sum(), f"{t}_comparisons.csv, E2 vs P1, 28 cells")
        N.count(f"FtHarm{S_}", ((e2.verdict == "harm") & (e2.p_holm < .05)).sum(), f"{t}_comparisons.csv, E2 vs P1, 28 cells")
        for d in DETS:
            for arm, nm in (("P1", "Bic"), ("P3_gfpgan", "AllGfp"), ("P3_codeformer_0.5", "AllCf"), ("GRV_gfpgan", "GrvGfp"),
                            ("GRV_codeformer_0.5", "GrvCf"), ("P3o_gfpgan", "OraGfp"), ("VP1", "GateVer")):
                N.pct(f"Ap{nm}{DS[d]}{S_}", mean_ap(m, arm, d), f"{t}_metrics.csv, mean AP50 of 14 conditions, {arm}|{d}")
            if d != "scrfd_10g":
                N.pct(f"ApFt{DS[d]}{S_}", mean_ap(m, "E2", d), f"{t}_metrics.csv, mean AP50, E2|{d}")
            for r in RES:
                for arm, nm in (("P3", "All"), ("GRV", "Grv")):
                    N.pct(f"H{nm}{RS[r]}{DS[d]}{S_}", mean_h(h, f"{arm}_{r}", d), f"{t}_hallucination.csv, mean H, {arm}_{r}|{d}")
        for arm, nm in (("P1", "Bic"), ("P3_gfpgan", "All"), ("GRV_gfpgan", "Grv")):
            fp = mean_ap(m, arm, "scrfd_10g", "fp_per_image")
            N.add(f"Fp{nm}SC{S_}", fp, f"{fp:.1f}", f"{t}_metrics.csv, mean FP per image, {arm}|scrfd_10g")
    # real data
    rc, rh, rm = D["real_comparisons"], D["real_hallucination"], D["real_metrics"]
    k_all = k_grv = k_harm = 0
    for d in DETS:
        for r in RES:
            a = one(rc, data="DARK FACE", det=d, ref="P1", arm=f"P3_{r}", part="all")
            g = one(rc, data="DARK FACE", det=d, ref="P1s", arm=f"GRV_{r}", part="all")
            q = one(D["real_G_descriptive"], data="DARK FACE", table="G1", det=d, restorer=r)
            N.ci(f"DfAll{RS[r]}{DS[d]}", a, f"real_comparisons.csv, DARK FACE, P3_{r} - P1, {d}")
            N.ci(f"DfGrv{RS[r]}{DS[d]}", g, f"real_comparisons.csv, DARK FACE, GRV_{r} - P1, {d}")
            N.ci(f"DfGrvAll{RS[r]}{DS[d]}", q, f"real_G_descriptive.csv, DARK FACE, GRV_{r} - P3_{r}, {d}")
            k_all += a.verdict == "harm"; k_grv += q.verdict == "help"; k_harm += g.verdict == "harm"
        N.ci(f"DfBright{DS[d]}", one(rc, data="DARK FACE", det=d, ref="P1", arm="LL_P1", part="all"),
             f"real_comparisons.csv, DARK FACE, Zero-DCE - P1, {d}")
        x = one(D["testA_comparisons"], cond="s2_lowlight", det=d, ref="P1", arm="LL_P1", part="all")
        N.ci(f"SynBright{DS[d]}", x, f"testA_comparisons.csv, s2_lowlight, Zero-DCE - P1, {d}")
        N.pct(f"DfApBright{DS[d]}", one(rm, data="DARK FACE", arm="LL_P1", det=d).ap50, f"real_metrics.csv, DARK FACE, LL_P1|{d}")
        N.pct(f"DfApBic{DS[d]}", one(rm, data="DARK FACE", arm="P1", det=d).ap50, f"real_metrics.csv, DARK FACE, P1|{d}")
    N.count("DfAllHarm", k_all, "real_comparisons.csv, DARK FACE, P3 vs P1, 6 cells")
    N.count("DfGrvBeatsAll", k_grv, "real_G_descriptive.csv, DARK FACE, GRV vs P3, 6 cells")
    N.count("DfGrvHarm", k_harm, "real_comparisons.csv, DARK FACE, GRV vs P1, 6 cells")
    N.ci("DfFtRF", one(rc, data="DARK FACE", det="retinaface_r50", ref="P1", arm="E2", part="all"), "real_comparisons.csv, DARK FACE, E2 - P1, RetinaFace")
    N.ci("DfFtBrightRF", one(rc, data="DARK FACE", det="retinaface_r50", ref="LL_P1", arm="LL_E2", part="all"), "real_comparisons.csv, DARK FACE after Zero-DCE, E2 - P1, RetinaFace")
    for s, w in ((2, "One"), (3, "Two")):
        N.ci(f"DfFtBrightYF{w}", one(D["seeds_real"], data="DARK FACE", pipeline=f"LL_E2 seed {s}"), f"seeds_real.csv, DARK FACE after Zero-DCE, training run seed {s}")
        N.ci(f"DfFtYF{w}", one(D["seeds_real"], data="DARK FACE", pipeline=f"E2 seed {s}"), f"seeds_real.csv, DARK FACE, training run seed {s}")
        q = D["seeds_rule"].set_index("seed").loc[s]
        N.count(f"FtYFHelpA{w}", q.testA_help, f"seeds_rule.csv, seed {s}, of 14")
        N.count(f"FtYFHelpB{w}", q.testB_help, f"seeds_rule.csv, seed {s}, of 14")
        N.pts(f"FtYFMeanA{w}", q.testA_mean_diff, f"seeds_rule.csv, seed {s}")
        N.pts(f"FtYFMeanB{w}", q.testB_mean_diff, f"seeds_rule.csv, seed {s}")
    for lab, w in (("ChokePoint s2", "One"), ("ChokePoint x4", "Four"), ("ChokePoint x8", "Eight")):
        for arm, nm in (("P3_gfpgan", "All"), ("GRV_gfpgan", "Grv")):
            x = one(rh, data=lab, pre="none", arm=arm, det="scrfd_10g")
            N.pct(f"CpH{nm}{w}", x.H, f"real_hallucination.csv, {lab}, {arm}|scrfd_10g")
            if nm == "All":
                N.count(f"CpHn{w}", x.n_bg, f"real_hallucination.csv, {lab}, background candidates of scrfd_10g")
        N.ci(f"CpAll{w}", one(rc, data=lab, det="scrfd_10g", ref="P1", arm="P3_gfpgan", part="all"), f"real_comparisons.csv, {lab}, P3_gfpgan - P1, scrfd_10g")
    # other tables
    L = D["latency_summary"].set_index("det")
    for d in DETS:
        for a, nm in (("P1", "Bic"), ("P3_gfpgan", "All"), ("GRV_gfpgan", "Grv")):
            N.add(f"Ms{nm}{DS[d]}", L.loc[d, a], f"{_ms(L.loc[d, a])}", f"latency_summary.csv, {a}|{d}, median ms on an L4")
        x = L.loc[d, "gate"] + L.loc[d, "verify_gfpgan"]
        N.add(f"MsGateVer{DS[d]}", x, f"{x:.1f}", f"latency_summary.csv, gate + verify, {d}")
        N.add(f"GateAuc{DS[d]}", one(D["gate_vs_logistic"], det=d).auc_e3, f"{one(D['gate_vs_logistic'], det=d).auc_e3:.3f}", "gate_vs_logistic.csv, val AUC")
    q = D["quality_wider_means"].set_index(["arm", "det"])
    for a, d, nm in (("P1", "all", "Bic"), ("P2", "all", "Esr"), ("P3_gfpgan", "scrfd_10g", "Gfp"), ("P3_codeformer_0.5", "scrfd_10g", "Cf")):
        N.add(f"Psnr{nm}", q.loc[(a, d), "face_psnr"], f"{q.loc[(a, d), 'face_psnr']:.1f}", f"quality_wider_means.csv, {a}|{d}, faces, 100 test-A images")
        N.add(f"Lpips{nm}", q.loc[(a, d), "face_lpips"], f"{q.loc[(a, d), 'face_lpips']:.3f}", f"quality_wider_means.csv, {a}|{d}, faces, 100 test-A images")
    w = D["H6_with_P4"]
    N.count("QualityWeak", w.weak.sum(), "H6_with_P4.csv, |rho| < 0.5")
    N.count("QualityCells", len(w), "H6_with_P4.csv")
    N.add("QualityMaxRho", w.rho.abs().max(), f"{w.rho.abs().max():.2f}", "H6_with_P4.csv, largest |rho|")
    return N


def compare_numbers(N: Numbers, expected: dict, tol: float = 1e-9) -> float:
    """Stops if any quoted number differs from the values checked when this notebook was tested."""
    a, b = set(N.rows), set(expected)
    assert a == b, f"number names changed: {sorted(a ^ b)[:6]}"
    bad = {k: (N.rows[k]["value"], expected[k]) for k in a if not abs(N.rows[k]["value"] - expected[k]) <= tol}
    assert not bad, f"{len(bad)} numbers differ from the checked values, e.g. {dict(list(bad.items())[:4])}"
    return max(abs(N.rows[k]["value"] - expected[k]) for k in a)


# ------------------------------------------------------------------ figures
def style():
    """Times-like text, embedded TrueType fonts (IEEE rejects Type 3), thin recessive axes."""
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.edgecolor": "#9a9a9a", "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK,
        "ytick.color": INK, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": True, "figure.facecolor": "white",
        "savefig.facecolor": "white", "legend.frameon": False, "axes.axisbelow": True, "figure.dpi": 130})


def _label(cond: str) -> str:
    return KIND[cond.split("_", 1)[1]]


def _rows_by_scale(ax, gap: float = 1.0):
    """y position of each condition: 2x block above 4x block. Returns {cond: y}."""
    y, pos = 0.0, {}
    for s in (2, 4):
        for k in KINDS:
            pos[f"s{s}_{k}"] = y
            y += 1
        y += gap
    ax.set_ylim(y - gap - 0.4, -1.1)
    ax.set_yticks(list(pos.values()))
    ax.tick_params(axis="y", length=0)
    return pos


def fig_conditions(D: dict, restorer: str = "gfpgan", test: str = "testA"):
    """AP50 change against bicubic for every condition and detector: restore-all and GRV, 95% CI."""
    import matplotlib.pyplot as plt
    c = D[f"{test}_comparisons"]
    fig, axs = plt.subplots(1, 3, figsize=(COL2, 3.05), sharex=True, sharey=True)
    lo_all = 0
    for ax, d in zip(axs, DETS):
        pos = _rows_by_scale(ax)
        ax.axvline(0, color=INK, lw=0.8, zorder=2)
        ax.grid(axis="x", color=GRID, lw=0.6)
        for arm, ref, col, mk, dy, lab in ((f"P3_{restorer}", "P1", C_ALL, "s", -0.17, "Restore every candidate"),
                                           (f"GRV_{restorer}", "P1s", C_GRV, "o", 0.17, "GRV (ours)")):
            r = [one(c, cond=k, det=d, ref=ref, arm=arm, part="all") for k in CONDS]
            x, lo, hi = (np.array([100 * q[v] for q in r]) for v in ("diff", "lo", "hi"))
            y = np.array([pos[k] for k in CONDS]) + dy
            ax.hlines(y, lo, hi, color=col, lw=1.1, zorder=3)
            ax.plot(x, y, mk, color=col, ms=3.9, mec="white", mew=0.5, zorder=4, label=lab)
            lo_all = min(lo_all, lo.min())
        ax.set_title(DET[d], pad=3)
        ax.set_xlabel(r"Change in AP$_{50}$ (points)")
        for s in (2, 4):
            if ax is axs[0]:
                ax.text(0.015, pos[f"s{s}_none"] - 0.8, f"{s}$\\times$ lower resolution", transform=ax.get_yaxis_transform(), ha="left",
                        va="center", fontsize=7, color=GREY, style="italic", bbox=dict(fc="white", ec="none", pad=0.4), zorder=1.5)
    axs[0].set_yticks([pos[k] for k in CONDS], [_label(k) for k in CONDS])
    axs[0].set_xlim(np.floor(lo_all / 5) * 5 - 1, 5.5)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.54, 1.005), handletextpad=0.3, columnspacing=2.0)
    fig.tight_layout(rect=(0, 0, 1, 0.945), w_pad=0.8)
    return fig


def invented_rows(D: dict) -> pd.DataFrame:
    """Invented-face rate of restore-all and GRV: test-A (mean of 14 conditions), DARK FACE, ChokePoint. ChokePoint is
    shown for SCRFD only: the other two detectors have at most 10 background candidates there."""
    h, r = D["testA_hallucination"], D["real_hallucination"]
    rows = []
    for d in DETS:
        for q in RES:
            rows.append({"group": "Synthetic damage (test-A)", "row": f"{DET[d]} + {RES[q]}", "all": mean_h(h, f"P3_{q}", d),
                         "grv": mean_h(h, f"GRV_{q}", d), "n": h[(h.arm == f"P3_{q}") & (h.det == d) & (h.pre == "none")].n_bg.sum()})
    for lab, name in (("DARK FACE", "Real night images (DARK FACE)"),):
        for d in DETS:
            for q in RES:
                a, g = (one(r, data=lab, pre="none", arm=f"{x}_{q}", det=d) for x in ("P3", "GRV"))
                rows.append({"group": name, "row": f"{DET[d]} + {RES[q]}", "all": a.H, "grv": g.H, "n": a.n_bg})
    for lab, w in (("ChokePoint s2", "original size"), ("ChokePoint x4", r"shrunk 4$\times$"), ("ChokePoint x8", r"shrunk 8$\times$")):
        a, g = (one(r, data=lab, pre="none", arm=f"{x}_gfpgan", det="scrfd_10g") for x in ("P3", "GRV"))
        rows.append({"group": "Real CCTV (ChokePoint, SCRFD + GFPGAN)", "row": w, "all": a.H, "grv": g.H, "n": a.n_bg})
    return pd.DataFrame(rows)


def fig_invented(D: dict):
    """Share of face-free spots that a detector calls a face after restoration."""
    import matplotlib.pyplot as plt
    t = invented_rows(D)
    fig, ax = plt.subplots(figsize=(COL1, 3.35))
    y, ticks, labs = 0.0, [], []
    for g, d in t.groupby("group", sort=False):
        ax.text(0.015, y, g, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7.5, style="italic", color=GREY,
                bbox=dict(fc="white", ec="none", pad=0.6), zorder=6)
        y += 0.95
        for r in d.itertuples():
            ax.plot([100 * r.all, 100 * r.grv], [y, y], color="#bdbdbd", lw=1.3, zorder=2, solid_capstyle="round")
            ax.plot(100 * r.all, y, "s", color=C_ALL, ms=4.6, mec="white", mew=0.5, zorder=3, label="Restore every candidate" if not ticks else None)
            ax.plot(100 * r.grv, y, "o", color=C_GRV, ms=4.8, mec="white", mew=0.5, zorder=4, label="GRV (ours)" if not ticks else None)
            ticks.append(y); labs.append(r.row); y += 1
        y += 0.35
    ax.set_yticks(ticks, labs)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(y - 0.6, -0.7)
    ax.set_xlim(-2, 82)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_xlabel("Face-free spots turned into a detected face (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.36, 1.0), ncol=2, handletextpad=0.2, columnspacing=1.2, borderaxespad=0.1)
    fig.tight_layout(pad=0.4)
    return fig


def flip_rows(D: dict) -> pd.DataFrame:
    """The same change on synthetic low light (test-A, 2x) and on DARK FACE (2x)."""
    c, r, sa, sr = D["testA_comparisons"], D["real_comparisons"], D["seeds_testA"], D["seeds_real"]
    rows = []

    def add(group, row, a, b):
        rows.append({"group": group, "row": row, **{f"syn_{k}": a[k] for k in ("diff", "lo", "hi")}, **{f"real_{k}": b[k] for k in ("diff", "lo", "hi")}})
    kw = dict(det="retinaface_r50", ref="P1", arm="E2", part="all")
    add("Fine-tuning on synthetic damage", "RetinaFace", one(c, cond="s2_lowlight", **kw), one(r, data="DARK FACE", **kw))
    for s, w in ((2, "run 1"), (3, "run 2")):
        add("Fine-tuning on synthetic damage", f"YOLO5Face, {w}", one(sa, cond="s2_lowlight", pipeline=f"E2 seed {s}"), one(sr, data="DARK FACE", pipeline=f"E2 seed {s}"))
    for d in DETS:
        kw = dict(det=d, ref="P1", arm="LL_P1", part="all")
        add("Brightening first (Zero-DCE)", DET[d], one(c, cond="s2_lowlight", **kw), one(r, data="DARK FACE", **kw))
    return pd.DataFrame(rows)


def fig_flip(D: dict):
    """Effects whose sign differs between synthetic low light and real night images."""
    import matplotlib.pyplot as plt
    t = flip_rows(D)
    fig, ax = plt.subplots(figsize=(COL1, 2.25))
    ax.axvline(0, color=INK, lw=0.8, zorder=2)
    ax.grid(axis="x", color=GRID, lw=0.6)
    y, ticks, labs = 0.0, [], []
    for g, d in t.groupby("group", sort=False):
        ax.text(0.015, y, g, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7.5, style="italic", color=GREY,
                bbox=dict(fc="white", ec="none", pad=0.6), zorder=6)
        y += 0.95
        for r in d.itertuples():
            ax.hlines(y - 0.13, 100 * r.syn_lo, 100 * r.syn_hi, color=GREY, lw=1.0, zorder=3)
            ax.hlines(y + 0.13, 100 * r.real_lo, 100 * r.real_hi, color=INK, lw=1.3, zorder=3)
            ax.plot(100 * r.syn_diff, y - 0.13, "D", mfc="white", mec=GREY, mew=1.0, ms=4.0, zorder=4, label="Synthetic low light" if not ticks else None)
            ax.plot(100 * r.real_diff, y + 0.13, "o", color=INK, ms=4.2, zorder=5, label="Real night (DARK FACE)" if not ticks else None)
            ticks.append(y); labs.append(r.row); y += 1
        y += 0.35
    ax.set_yticks(ticks, labs)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(y - 0.55, -0.7)
    ax.set_xlabel(r"Change in AP$_{50}$ against the unchanged detector (points)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.36, 1.0), ncol=2, handletextpad=0.3, columnspacing=1.2, borderaxespad=0.1)
    fig.tight_layout(pad=0.4)
    return fig


def fig_method():
    """GRV as a flow diagram (vector, no image data)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    fig, ax = plt.subplots(figsize=(COL2, 1.95))
    ax.set_xlim(0, 100); ax.set_ylim(0, 27); ax.axis("off")
    fig.subplots_adjust(0.004, 0.01, 0.996, 0.99)

    def box(x, y, w, h, title, body="", new=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9", lw=1.3 if new else 0.8,
                                    ec=C_GRV if new else "#8a8a8a", fc="#eaf2fc" if new else "#f6f6f6", zorder=3))
        ax.text(x + w / 2, y + h - 1.7 if body else y + h / 2, title, ha="center", va="top" if body else "center", fontsize=8.2,
                weight="bold", color=C_GRV if new else INK, zorder=4)
        if body:
            ax.text(x + w / 2, y + h - 5.0, body, ha="center", va="top", fontsize=6.9, linespacing=1.18, zorder=4)

    def arrow(p, q, text="", tx=0, ty=0, style="arc3", **kw):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.9, color=INK, shrinkA=0, shrinkB=0,
                                     connectionstyle=style, zorder=2, **kw))
        if text:
            ax.text((p[0] + q[0]) / 2 + tx, (p[1] + q[1]) / 2 + ty, text, fontsize=6.9, ha="center", va="center", style="italic", color=GREY)
    top, h = 13.0, 13.2
    mid = top + h / 2
    B = [("Upscale", "low-resolution\nframe, bicubic\n2$\\times$ or 4$\\times$", 12.4, False),
         ("Detect", "pretrained detector,\ncandidates with\nscore $\\geq$ 0.05", 14.6, False),
         ("1. Gate", "small CNN: is this\ncandidate a real face?\n(crop, size, score, blur)", 16.0, True),
         ("2. Restore", "GFPGAN or\nCodeFormer,\npaste face back", 11.6, True),
         ("Detect again", "same detector,\nwhole image", 11.6, False),
         ("3. Verify", "re-score each detection:\nscore, score before restoring,\ngate probability, size", 18.4, True)]
    gaps = [2.6, 2.6, 4.2, 2.6, 2.6]
    x, X = 0.3, []
    for i, (t, body, w, new) in enumerate(B):
        box(x, top, w, h, t, body, new)
        X.append((x, x + w))
        x += w + (gaps[i] if i < len(gaps) else 0)
    assert x < 100
    for i in range(5):
        arrow((X[i][1], mid), (X[i + 1][0], mid), "yes" if i == 2 else "", 0, 1.6)
    # rejected candidates: their pixels stay as they are; the second detection sees the whole image
    y0, xg, xd = 6.4, sum(X[2]) / 2, sum(X[4]) / 2
    ax.plot([xg, xg], [top, y0], color=INK, lw=0.9, zorder=2)
    ax.plot([xg, xd], [y0, y0], color=INK, lw=0.9, zorder=2)
    arrow((xd, y0), (xd, top))
    ax.text(xg + 1.2, (top + y0) / 2 - 0.1, "no", fontsize=6.9, ha="left", va="center", style="italic", color=GREY)
    ax.text((xg + xd) / 2, y0 - 0.9, "not restored: pixels stay unchanged", fontsize=6.9, ha="center", va="top", color=INK)
    xv = sum(X[5]) / 2
    arrow((xv, top), (xv, y0 - 0.2))
    ax.text(xv, y0 - 0.8, "final faces", fontsize=8.2, weight="bold", ha="center", va="top")
    ax.text(0.3, 6.6, "Grey: standard pipeline.  Blue: GRV.\nDetector and restorer are not retrained.", fontsize=6.9, va="top", color=GREY, linespacing=1.25)
    return fig


def fig_cost(D: dict):
    """Time per image against mean AP50 (test-A) for bicubic, restore-all and GRV (GFPGAN)."""
    import matplotlib.pyplot as plt
    L, m = D["latency_summary"].set_index("det"), D["testA_metrics"]
    fig, axs = plt.subplots(1, 3, figsize=(COL2, 1.95), sharey=True)
    for ax, d in zip(axs, DETS):
        ax.grid(color=GRID, lw=0.6)
        pts = [("P1", "P1", INK, "^", "Bicubic only"), ("P3_gfpgan", "P3_gfpgan", C_ALL, "s", "Restore every candidate"), ("GRV_gfpgan", "GRV_gfpgan", C_GRV, "o", "GRV (ours)")]
        for a, k, col, mk, lab in pts:
            x, y = L.loc[d, k], 100 * mean_ap(m, a, d)
            ax.plot(x, y, mk, color=col, ms=6, mec="white", mew=0.6, zorder=4, label=lab)
            ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, -11 if a.startswith("P3_") else 5), ha="center", fontsize=7)
        ax.set_xscale("log"); ax.set_xlim(12, 1800); ax.set_ylim(24, 60)
        ax.set_xticks([20, 50, 100, 200, 500, 1000], ["20", "50", "100", "200", "500", "1000"]); ax.minorticks_off()
        ax.set_title(DET[d], pad=3); ax.set_xlabel("Time per image (ms, log scale)")
    axs[0].set_ylabel(r"Mean AP$_{50}$ (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.52, 1.01), handletextpad=0.2)
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=0.8)
    return fig


BINS = ("<8", "8-16", "16-32", ">=32")


def size_rows(D: dict, restorer: str = "gfpgan") -> pd.DataFrame:
    c = D["testA_comparisons"]
    c = c[(c.family == "size-desc") & (c.arm == f"GRV_{restorer}")]
    return c.groupby(["ref", "det", "part"]).agg(diff=("diff", "mean"), n=("diff", "count")).reset_index()


def fig_size(D: dict, restorer: str = "gfpgan"):
    """Mean effect of GRV by face height (height in the original image divided by the resolution loss)."""
    import matplotlib.pyplot as plt
    t = size_rows(D, restorer)
    fig, axs = plt.subplots(1, 3, figsize=(COL2, 1.95), sharey=True)
    for ax, d in zip(axs, DETS):
        ax.axhline(0, color=INK, lw=0.8); ax.grid(axis="y", color=GRID, lw=0.6)
        for ref, col, mk, lab in ((f"P3_{restorer}", C_ALL, "s", "GRV minus restore every candidate"), ("P1s", INK, "^", "GRV minus bicubic")):
            v = t[(t.ref == ref) & (t.det == d)].set_index("part")["diff"].reindex(BINS)
            ax.plot(range(4), 100 * v, "-" + mk, color=col, lw=1.4, ms=4.8, mec="white", mew=0.5, label=lab)
        ax.set_xticks(range(4), ["< 8", "8\u201316", "16\u201332", r"$\geq$ 32"]); ax.set_xlim(-0.3, 3.3)
        ax.set_title(DET[d], pad=3); ax.set_xlabel("Face height at low resolution (px)")
    axs[0].set_ylabel(r"Mean change in AP$_{50}$" + "\n(points)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.52, 1.01), handletextpad=0.4)
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=0.8)
    return fig


def replication(D: dict) -> pd.DataFrame:
    k = ["cond", "det", "restorer"]
    out = []
    for g, nm in (("G1", "GRV minus restore every candidate"), ("G2", "GRV minus bicubic")):
        a = D[f"testA_{g}"][k + ["diff"]].merge(D[f"testB_{g}"][k + ["diff"]], on=k, suffixes=("_A", "_B"), validate="1:1")
        assert len(a) == 84
        out.append(a.assign(what=nm))
    return pd.concat(out, ignore_index=True)


def fig_replication(D: dict):
    """Each of the 84 cells: effect on test-A against effect on test-B."""
    import matplotlib.pyplot as plt
    t = replication(D)
    fig, ax = plt.subplots(figsize=(COL1, 3.0))
    lim = (-14, 1.05 * 100 * t[["diff_A", "diff_B"]].max().max())
    ax.plot(lim, lim, color="#bdbdbd", lw=0.9, zorder=1); ax.axhline(0, color=INK, lw=0.6); ax.axvline(0, color=INK, lw=0.6)
    for (w, d), col, mk in zip(t.groupby("what", sort=False), (C_ALL, INK), ("s", "^")):
        ax.plot(100 * d.diff_A, 100 * d.diff_B, mk, color=col, ms=3.8, mec="white", mew=0.4, label=f"{w} (r = {d.diff_A.corr(d.diff_B):.2f})")
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    ax.set_xlabel(r"Change in AP$_{50}$ on test-A (points)"); ax.set_ylabel(r"Change in AP$_{50}$ on test-B (points)")
    ax.legend(loc="upper left", fontsize=7, handletextpad=0.2, borderaxespad=0.1, frameon=True, facecolor="white", edgecolor="none", framealpha=1)
    fig.tight_layout(pad=0.4)
    return fig


# ------------------------------------------------------------------ LaTeX tables
NOTE = "% Made by notebook 17a from the result files on Drive. Do not edit numbers by hand.\n"


def _p(v, bold=False, nd=1):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    s = f"{v:.{nd}f}"
    return f"\\textbf{{{s}}}" if bold else s


def _sgn(v):
    s = f"{100 * v:+.1f}"
    return "$" + s + "$"


def _ci(r):
    return f"{_sgn(r['diff'])} [{100 * r['lo']:.1f}, {100 * r['hi']:.1f}]".replace("[-", "[$-$").replace(", -", ", $-$")


def tab_main(D: dict) -> str:
    """AP50 of every pipeline on test-A, test-B and DARK FACE. Bold = best plug-in pipeline per column
    (oracle and fine-tuned detectors excluded)."""
    A_, B_, R = D["testA_metrics"], D["testB_metrics"], D["real_metrics"]
    df = R[R.data == "DARK FACE"].set_index(["arm", "det"]).ap50

    def row(arm):
        v = [100 * mean_ap(m, arm, d) if len(m[(m.arm == arm) & (m.det == d)]) else np.nan for m in (A_, B_) for d in DETS]
        return v + [100 * df.get((arm, d), np.nan) for d in DETS]
    plug = [("P0", "No upscaling"), ("P1", "Bicubic upscaling"), ("P2", "Real-ESRGAN (whole image)"), ("P3_gfpgan", "Restore all, GFPGAN"),
            ("P3_codeformer_0.5", "Restore all, CodeFormer"), ("GRV_gfpgan", "\\textbf{GRV (ours)}, GFPGAN"), ("GRV_codeformer_0.5", "\\textbf{GRV (ours)}, CodeFormer")]
    other = [("P3o_gfpgan", "Oracle: true faces only, GFPGAN"), ("E2", "Detector fine-tuned, bicubic input")]
    V = {a: row(a) for a, _ in plug + other}
    best = np.nanmax(np.round([V[a] for a, _ in plug], 1), axis=0)
    out = [NOTE + "\\begin{tabular}{@{}lccccccccc@{}}", "\\toprule",
           " & \\multicolumn{3}{c}{Test-A (synthetic)} & \\multicolumn{3}{c}{Test-B (synthetic)} & \\multicolumn{3}{c}{DARK FACE (real)} \\\\",
           "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(l){8-10}", "Pipeline & " + " & ".join(["RF", "SC", "YF"] * 3) + " \\\\", "\\midrule"]
    for a, n in plug:
        if a == "GRV_gfpgan":
            out.append("\\addlinespace[2pt]")
        out.append(n + " & " + " & ".join(_p(v, round(v, 1) == best[j]) for j, v in enumerate(V[a])) + " \\\\")
    out.append("\\midrule")
    for a, n in other:
        out.append(n + " & " + " & ".join(_p(v) for v in V[a]) + " \\\\")
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def tab_ablation(D: dict) -> str:
    """Which candidates are restored (none / gated / all / true faces) x verify off / on, mean AP50 on test-A.
    'Gated' with verify is GRV. Bold = best per detector, oracle rows excluded."""
    m = D["testA_metrics"]
    rows = [("None (bicubic)", "P1s", "VP1")]
    for key, n in (("P3e", "Gated"), ("P3", "All"), ("P3o", "Oracle")):
        rows += [(f"{n}, {RES[r]}", f"{key}_{r}", f"{'GRV' if key == 'P3e' else 'V' + key}_{r}") for r in RES]
    V = {n: [round(100 * mean_ap(m, a, d), 1) for d in DETS for a in (off, on)] for n, off, on in rows}
    best = [max(max(v[2 * i], v[2 * i + 1]) for n, v in V.items() if not n.startswith("Oracle")) for i in range(3)]
    out = [NOTE + "\\begin{tabular}{@{}lcccccc@{}}", "\\toprule", " & \\multicolumn{2}{c}{RetinaFace} & \\multicolumn{2}{c}{SCRFD} & \\multicolumn{2}{c}{YOLO5Face} \\\\",
           "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-7}", "Candidates restored & no V & V & no V & V & no V & V \\\\", "\\midrule"]
    for n, v in V.items():
        if n in ("Gated, GFPGAN", "All, GFPGAN", "Oracle, GFPGAN"):
            out.append("\\addlinespace[2pt]")
        ora = n.startswith("Oracle")
        out.append(n + " & " + " & ".join(_p(x, not ora and x == best[j // 2]) for j, x in enumerate(v)) + " \\\\")
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def tab_hypotheses(D: dict) -> str:
    """Committed hypotheses: number of cells that decide each one, on both test sets."""
    a, b = (D[f"{t}_G_verdicts"].set_index(D[f"{t}_G_verdicts"].hypothesis.str[:2]) for t in ("testA", "testB"))
    rows = [("G1", "GRV better than restoring all", lambda v: (v.sig_help["G1"], 84), "yes"),
            ("G2", "GRV no worse than bicubic (cells worse)", lambda v: (v.sig_harm["G2"], 84), "no"),
            ("G3", "GRV keeps half of the oracle's gain", lambda v: (v.recovers_half["G3"], v.applicable["G3"]), "no"),
            ("G4", "GRV better than gate and verify alone", lambda v: (v.help["G4"], v.applicable["G4"]), "no"),
            ("G5", "GRV invents fewer faces than restoring all", lambda v: (v.fewer["G5"], 84), "yes")]
    conf = D["G_confirmed"].set_index(D["G_confirmed"].hypothesis.str[:2]).confirmed
    out = [NOTE + "\\begin{tabular}{@{}llccc@{}}", "\\toprule", " & Hypothesis & Test-A & Test-B & Held \\\\", "\\midrule"]
    for g, t, f, y in rows:
        assert (y == "yes") == bool(conf[g]), g
        out.append(f"{g} & {t} & " + " & ".join("%d/%d" % f(v) for v in (a, b)) + f" & {y} \\\\")
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def tab_finetune(D: dict) -> str:
    """Fine-tuned minus pretrained detector, both on bicubic input."""
    out = [NOTE + "\\begin{tabular}{@{}lcccc@{}}", "\\toprule",
           " & \\multicolumn{2}{c}{Synthetic (mean)} & \\multicolumn{2}{c}{DARK FACE (real)} \\\\", "\\cmidrule(lr){2-3}\\cmidrule(l){4-5}",
           "Training run & Test-A & Test-B & Bicubic & Brightened \\\\", "\\midrule"]
    r = D["real_comparisons"]
    q = [mean_ap(D[f"{t}_metrics"], "E2", "retinaface_r50") - mean_ap(D[f"{t}_metrics"], "P1", "retinaface_r50") for t in ("testA", "testB")]
    kw = dict(data="DARK FACE", det="retinaface_r50", part="all")
    out.append("RetinaFace & " + " & ".join(_sgn(x) for x in q) + f" & {_ci(one(r, ref='P1', arm='E2', **kw))} & {_sgn(one(r, ref='LL_P1', arm='LL_E2', **kw)['diff'])} \\\\")
    u = D["seeds_rule"].set_index("seed")
    s = D["seeds_real"]
    for k, w in ((2, "run 1"), (3, "run 2")):
        out.append(f"YOLO5Face, {w} & {_sgn(u.testA_mean_diff[k])} & {_sgn(u.testB_mean_diff[k])} & "
                   f"{_ci(one(s, data='DARK FACE', pipeline=f'E2 seed {k}'))} & {_sgn(one(s, data='DARK FACE', pipeline=f'LL_E2 seed {k}')['diff'])} \\\\")
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def tab_real(D: dict) -> str:
    """AP50 and false positives per image on real data."""
    R = D["real_metrics"]
    out = [NOTE + "\\begin{tabular}{@{}llcccccc@{}}", "\\toprule", " & & \\multicolumn{3}{c}{AP$_{50}$ (\\%)} & \\multicolumn{3}{c}{False positives per image} \\\\",
           "\\cmidrule(lr){3-5}\\cmidrule(l){6-8}", "Data & Pipeline & RF & SC & YF & RF & SC & YF \\\\", "\\midrule"]
    arms = (("P1", "Bicubic"), ("P3_gfpgan", "Restore all"), ("GRV_gfpgan", "GRV (ours)"))
    for i, (lab, n) in enumerate((("ChokePoint s2", "ChokePoint"), ("ChokePoint x4", "ChokePoint, 4$\\times$ smaller"), ("ChokePoint x8", "ChokePoint, 8$\\times$ smaller"), ("DARK FACE", "DARK FACE"))):
        if i:
            out.append("\\addlinespace[2pt]")
        for j, (a, w) in enumerate(arms + ((("LL_P1", "Zero-DCE, bicubic"), ("LL_GRV_gfpgan", "Zero-DCE, GRV")) if lab == "DARK FACE" else ())):
            r = [one(R, data=lab, arm=a, det=d) for d in DETS]
            out.append(f"{n if j == 0 else ''} & {w} & " + " & ".join(_p(100 * x.ap50) for x in r) + " & " + " & ".join(_p(x.fp_per_image, nd=2) for x in r) + " \\\\")
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def tab_invented(D: dict) -> str:
    """Invented-face rate with 95% CI on real data and the number of background candidates."""
    r = D["real_hallucination"]
    out = [NOTE + "\\begin{tabular}{@{}lllccr@{}}", "\\toprule", "Data & Detector & Restorer & Restore all & GRV & Spots \\\\", "\\midrule"]

    def f(x):
        return f"{100 * x.H:.1f} [{100 * x.H_lo:.1f}, {100 * x.H_hi:.1f}]"
    for lab, n, dets in (("ChokePoint s2", "ChokePoint", ("scrfd_10g",)), ("ChokePoint x4", "ChokePoint 4$\\times$", ("scrfd_10g",)),
                         ("ChokePoint x8", "ChokePoint 8$\\times$", ("scrfd_10g",)), ("DARK FACE", "DARK FACE", DETS)):
        for i, d in enumerate(dets):
            for j, q in enumerate(RES):
                a, g = (one(r, data=lab, pre="none", arm=f"{x}_{q}", det=d) for x in ("P3", "GRV"))
                out.append(f"{n if i + j == 0 else ''} & {DET[d] if j == 0 else ''} & {RES[q]} & {f(a)} & {f(g)} & {int(a.n_bg) if j == 0 else ''} \\\\")
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def tab_quality(D: dict) -> str:
    """Face quality against the clean image next to detection: closer-looking faces are not better detected."""
    q, m = D["quality_wider_means"].set_index(["arm", "det"]), D["testA_metrics"]
    out = [NOTE + "\\begin{tabular}{@{}lccccc@{}}", "\\toprule", " & \\multicolumn{2}{c}{Face quality} & \\multicolumn{3}{c}{AP$_{50}$ (\\%)} \\\\",
           "\\cmidrule(lr){2-3}\\cmidrule(l){4-6}", "Pipeline & PSNR $\\uparrow$ & LPIPS $\\downarrow$ & RF & SC & YF \\\\", "\\midrule"]
    for a, n in (("P1", "Bicubic"), ("P2", "Real-ESRGAN"), ("P3_gfpgan", "Restore all, GFPGAN"), ("P3_codeformer_0.5", "Restore all, CodeFormer")):
        k = ["all"] if (a, "all") in q.index else list(DETS)
        ps, lp = (np.mean([q.loc[(a, d), c] for d in k]) for c in ("face_psnr", "face_lpips"))
        out.append(f"{n} & {ps:.1f} & {lp:.3f} & " + " & ".join(_p(100 * mean_ap(m, a, d)) for d in DETS) + " \\\\")
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def tab_latency(D: dict) -> str:
    L = D["latency_summary"].set_index("det")
    out = [NOTE + "\\begin{tabular}{@{}lccccc@{}}", "\\toprule", " & & \\multicolumn{2}{c}{GFPGAN} & \\multicolumn{2}{c}{CodeFormer} \\\\",
           "\\cmidrule(lr){3-4}\\cmidrule(l){5-6}", "Detector & Bicubic & All & GRV & All & GRV \\\\", "\\midrule"]
    for d in DETS:
        out.append(f"{DET[d]} & " + " & ".join(str(_ms(L.loc[d, a])) for a in ("P1", "P3_gfpgan", "GRV_gfpgan", "P3_codeformer_0.5", "GRV_codeformer_0.5")) + " \\\\")
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def tab_conditions(D: dict, test: str) -> str:
    """Appendix: AP50 per condition for the main pipelines."""
    ap = D[f"{test}_metrics"].set_index(["cond", "arm", "det"]).ap50
    arms = (("P1", "Bic."), ("P3_gfpgan", "All"), ("GRV_gfpgan", "GRV"), ("P3o_gfpgan", "Ora."), ("E2", "FT"))
    out = [NOTE + "\\begin{tabular}{@{}l" + "c" * 14 + "@{}}", "\\toprule",
           " & \\multicolumn{5}{c}{RetinaFace} & \\multicolumn{4}{c}{SCRFD} & \\multicolumn{5}{c}{YOLO5Face} \\\\", "\\cmidrule(lr){2-6}\\cmidrule(lr){7-10}\\cmidrule(l){11-15}",
           "Condition & " + " & ".join(n for d in DETS for a, n in arms if (CONDS[0], a, d) in ap.index) + " \\\\", "\\midrule"]
    for c in CONDS:
        if c == "s4_none":
            out.append("\\addlinespace[2pt]")
        out.append(f"{c[1]}$\\times$ {_label(c)} & " + " & ".join(_p(100 * ap[c, a, d]) for d in DETS for a, _ in arms if (c, a, d) in ap.index) + " \\\\")
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def tab_difface(D: dict) -> str:
    """Diffusion restorer (DifFace) on 150 test-A images, 4x blur: change against bicubic and invented faces."""
    c = D["difface_comparisons"]
    h = D["difface_hallucination"].set_index(["arm", "det"]).H
    out = [NOTE + "\\begin{tabular}{@{}lcccccc@{}}", "\\toprule", " & \\multicolumn{3}{c}{Change in AP$_{50}$ (points)} & \\multicolumn{3}{c}{Invented faces (\\%)} \\\\",
           "\\cmidrule(lr){2-4}\\cmidrule(l){5-7}", "Restore all with & RF & SC & YF & RF & SC & YF \\\\", "\\midrule"]
    ap = D["difface_metrics"].set_index(["arm", "det"]).ap50
    for a, n in (("P3_gfpgan", "GFPGAN"), ("P3_codeformer_0.5", "CodeFormer"), ("P3_difface", "DifFace")):
        out.append(f"{n} & " + " & ".join(_sgn(ap[a, d] - ap["P1", d]) for d in DETS) + " & " + " & ".join(_p(100 * h[a, d]) for d in DETS) + " \\\\")
    x = c[(c.arm == "P3_difface") & (c.ref == "P1")].set_index("det")["diff"]
    assert all(abs(x[d] - (ap["P3_difface", d] - ap["P1", d])) < 1e-9 for d in DETS), "DifFace tables disagree"
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def preview(tex: str) -> pd.DataFrame:
    """A .tex table as a DataFrame, for looking at it in the notebook."""
    import re
    rows = []
    for ln in tex.splitlines():
        ln = re.sub(r"\\cmidrule(\([lr]*\))?\{[^}]*\}", "", ln)
        if "&" not in ln:
            continue
        ln = re.sub(r"\\multicolumn\{(\d+)\}\{[^}]*\}\{([^}]*)\}", lambda m: m[2] + " &" * (int(m[1]) - 1), ln)
        ln = re.sub(r"\\textbf\{([^}]*)\}", r"*\1*", ln.rstrip("\\ "))
        ln = ln.replace("$\\times$", "x").replace("AP$_{50}$", "AP50").replace("\\uparrow", "(higher better)").replace("\\downarrow", "(lower better)")
        rows.append([c.replace("$", "").replace("\\%", "%").replace("--", "-").strip() for c in ln.split("&")])
    w = max(map(len, rows))
    return pd.DataFrame([r + [""] * (w - len(r)) for r in rows]).style.hide(axis="index").hide(axis="columns")


# what goes where: name -> (function, main paper or extra, caption notes for the text)
FIGURES = {
    "fig_method": (lambda D: fig_method(), "main", "GRV. Only candidates that the gate accepts are restored; every final detection is re-scored."),
    "fig_conditions": (fig_conditions, "main", "AP50 change against bicubic upscaling, test-A (600 images), GFPGAN. Zero = bicubic. Bars: 95% bootstrap CI."),
    "fig_invented": (fig_invented, "main", "Invented faces: share of face-free candidate spots, below the detection threshold before restoration, that are detected as a face afterwards. Lower is better. Synthetic: mean of 14 conditions. ChokePoint: SCRFD only, the other detectors have 10 or fewer such spots."),
    "fig_flip": (fig_flip, "main", "The same change measured on synthetic low light (test-A, 2x) and on real night images (DARK FACE). Bars: 95% bootstrap CI."),
    "figx_conditions_codeformer": (lambda D: fig_conditions(D, "codeformer_0.5"), "extra", "As fig_conditions, with CodeFormer."),
    "figx_conditions_testB": (lambda D: fig_conditions(D, "gfpgan", "testB"), "extra", "As fig_conditions, on test-B (400 images)."),
    "figx_cost": (fig_cost, "extra", "Median time per image (40 test-A images x 14 conditions, NVIDIA L4) against mean AP50 on test-A, GFPGAN."),
    "figx_size": (fig_size, "extra", "Effect of GRV (GFPGAN) by face height at low resolution, mean over the test-A conditions that have such faces."),
    "figx_replication": (fig_replication, "extra", "Each of the 84 cells (3 detectors x 2 restorers x 14 conditions): effect on test-A against test-B."),
}
TABLES = {
    "tab_main": (tab_main, "main", "table*"), "tab_ablation": (tab_ablation, "main", "table"), "tab_hypotheses": (tab_hypotheses, "main", "table"),
    "tab_finetune": (tab_finetune, "main", "table"), "tabx_real": (tab_real, "extra", "table*"), "tabx_invented": (tab_invented, "extra", "table*"),
    "tabx_quality": (tab_quality, "extra", "table"), "tabx_latency": (tab_latency, "extra", "table"), "tabx_difface": (tab_difface, "extra", "table"),
    "tabx_conditions_testA": (lambda D: tab_conditions(D, "testA"), "extra", "table*"),
    "tabx_conditions_testB": (lambda D: tab_conditions(D, "testB"), "extra", "table*"),
}


def test_page() -> str:
    """A small IEEE-style LaTeX document that shows every table and figure at its real size."""
    out = ["\\documentclass[conference]{IEEEtran}", "\\usepackage{booktabs,graphicx,xspace,amsmath}", "\\input{numbers}", "\\begin{document}",
           "\\title{Check page: figures and tables of notebook 17a}\\maketitle",
           "Numbers test: G1 \\GOneHelpA of 84 on test-A and \\GOneHelpB on test-B; DARK FACE, fine-tuned YOLO5Face \\DfFtYFOne \\DfFtYFOneCI."]
    for n, (_, kind, env) in TABLES.items():
        size = "\\scriptsize" if n.startswith("tabx_cond") else "\\footnotesize"
        out += [f"\\begin{{{env}}}[t]\\centering\\caption{{{n.replace('_', ' ')} ({kind})}}{size}\\setlength{{\\tabcolsep}}{{3.2pt}}", f"\\input{{tables/{n}}}", f"\\end{{{env}}}"]
    for n, (_, kind, cap) in FIGURES.items():
        wide = n not in ("fig_invented", "fig_flip", "figx_replication")
        env = "figure*" if wide else "figure"
        cap = cap.replace("%", "\\%").replace("_", " ")
        out += [f"\\begin{{{env}}}[t]\\centering\\includegraphics[width={'\\textwidth' if wide else '\\columnwidth'}]{{figures/{n}.pdf}}\\caption{{{cap} ({n.replace('_', ' ')}, {kind})}}\\end{{{env}}}"]
    return "\n".join(out + ["\\clearpage\\end{document}"]) + "\n"


def write_all(D: dict, src: pd.DataFrame, N: Numbers, out_dir: str | Path, commit: str = "") -> dict:
    """Writes figures (PDF + 300 dpi PNG), tables, numbers and the source list; returns the figure PNG paths."""
    import matplotlib.pyplot as plt
    out = Path(out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True); (out / "tables").mkdir(exist_ok=True)
    style()
    png = {}
    for n, (f, kind, cap) in FIGURES.items():
        fig = f(D)
        fig.savefig(out / "figures" / f"{n}.pdf", metadata={"CreationDate": None, "Creator": "", "Producer": ""})
        png[n] = out / "figures" / f"{n}.png"
        fig.savefig(png[n], dpi=300)
        plt.close(fig)
    for n, (f, kind, env) in TABLES.items():
        (out / "tables" / f"{n}.tex").write_text(f(D))
    (out / "numbers.tex").write_text(N.tex())
    N.table().to_csv(out / "numbers.csv", index=False)
    src.to_csv(out / "SOURCES.csv", index=False)
    (out / "check_page.tex").write_text(test_page())
    (out / "CAPTIONS.json").write_text(json.dumps({"commit": commit, "figures": {n: {"use": k, "caption": c} for n, (_, k, c) in FIGURES.items()},
                                                   "tables": {n: {"use": k, "environment": e} for n, (_, k, e) in TABLES.items()}}, indent=1))
    return png
