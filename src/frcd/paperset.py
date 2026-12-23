"""The complete paper set of notebook 17a: which figure, table and text file is made from what (DECISIONS 10.12 - 10.14).

`ctx` holds the inputs. Its first part (tables, saved bootstrap values, diagrams) is always there. Its second part needs the
detection logs (walk-level ChokePoint intervals, precision-recall curves, face heights); if a log part fails, only the items that need it
are left out, and the notebook says so."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import paperdiagrams as G
from . import paperfigs as P
from . import paperlogs as L
from . import paperplots as Q

COUNTS = dict(val=200, testA=600, testB=400, dark=452, choke=503, train=12876)
DARK_ARMS = ("P0", "P1", "P2", "P3_gfpgan", "P3_codeformer_0.5", "GRV_gfpgan", "GRV_codeformer_0.5", "VP1", "P3o_gfpgan", "P3o_codeformer_0.5", "E2")

# name: (function of ctx, "main" / "extra", "wide" / "column", caption, ctx parts it needs)
FIGURES = {
    # flowcharts and diagrams
    "fig_study": (lambda c: G.fig_study(COUNTS), "main", "wide", "The study. Every image is damaged (synthetic sets) or used as recorded (real sets), prepared in one of several ways, given to the detectors, and scored with the same rules.", ()),
    "fig_pipelines": (lambda c: G.fig_pipelines(), "main", "wide", "The compared pipelines, step by step. Coloured boxes mark what differs: which candidates are restored, and whether detections are re-scored at the end.", ()),
    "fig_method": (lambda c: P.fig_method(), "main", "wide", "Gate-Restore-Verify (GRV). Only candidates that the gate accepts are restored; every final detection is re-scored.", ()),
    "fig_networks": (lambda c: G.fig_networks(), "main", "wide", "The two learned parts of GRV. (a) The gate network, trained on WIDER FACE train candidates. (b) The verify step, a logistic regression.", ()),
    "fig_invented_rule": (lambda c: G.fig_invented_rule(), "main", "column", "How an invented face is counted. tau is the operating threshold; GRV has its own, set by the same rule.", ()),
    "fig_protocol": (lambda c: G.fig_protocol(COUNTS), "main", "wide", "Data use. Everything is learned and tuned on WIDER FACE train and 200 val images, then frozen, then tested. GRV claims count as confirmed only if they hold on test-A and on the new test-B.", ()),
    "figx_damage": (lambda c: G.fig_damage(), "extra", "wide", "Synthetic damage in capture order. Each condition uses the shrinking step and one more step, or all steps at milder settings (combined; numbers in brackets).", ()),
    # main results
    "fig_overview": (lambda c: Q.fig_overview(c["mean"]), "main", "wide", "Mean change in AP50 against bicubic upscaling on test-A (600 images). Bars: 95% bootstrap CI of the mean. The official tools restore faces found by their own face finder and enlarge the background with Real-ESRGAN.", ()),
    "fig_conditions": (lambda c: P.fig_conditions(c["D"]), "main", "wide", "AP50 change against bicubic upscaling, test-A (600 images), GFPGAN. Zero = bicubic. Bars: 95% bootstrap CI.", ()),
    "fig_invented": (lambda c: P.fig_invented(c["D"]), "main", "column", "Invented faces: share of face-free candidate spots, below the detection threshold before restoration, that are detected as a face afterwards. Lower is better. Synthetic: mean of 14 conditions. ChokePoint: SCRFD only, the other detectors have 10 or fewer such spots.", ()),
    "fig_pr": (lambda c: Q.fig_pr(c["pr"]), "main", "wide", "Precision and recall for all thresholds. Dots: operating point, set on val at one false alarm per image. Top: test-A, 4x lower resolution, all damage types combined. Bottom: DARK FACE.", ("pr",)),
    "fig_flip": (lambda c: P.fig_flip(c["D"]), "main", "column", "The same change measured on synthetic low light (test-A, 2x) and on real night images (DARK FACE). Bars: 95% bootstrap CI.", ()),
    "fig_darkface": (lambda c: Q.fig_darkface(c["dark"], c["D"]), "main", "wide", "All pipelines on DARK FACE (452 real night images), as recorded and brightened first. Bars: 95% bootstrap CI. The official tools were not run completely on this set.", ()),
    # extra results
    "figx_tools": (lambda c: Q.fig_tools(c["tools"]), "extra", "wide", "GRV (GFPGAN) minus the official GFPGAN tool, and minus Real-ESRGAN, on test-A. Above zero: GRV is better. Bars: 95% bootstrap CI. Added after the results were known.", ()),
    "figx_heatmap": (lambda c: Q.fig_heatmap(c["D"]), "extra", "wide", "AP50 change against bicubic for all pipelines and conditions, test-A. Grey: SCRFD was not fine-tuned.", ()),
    "figx_conditions_codeformer": (lambda c: P.fig_conditions(c["D"], "codeformer_0.5"), "extra", "wide", "As fig_conditions, with CodeFormer.", ()),
    "figx_conditions_testB": (lambda c: P.fig_conditions(c["D"], "gfpgan", "testB"), "extra", "wide", "As fig_conditions, on test-B (400 images).", ()),
    "figx_replication": (lambda c: P.fig_replication(c["D"]), "extra", "column", "Each of the 84 cells (3 detectors x 2 restorers x 14 conditions): effect on test-A against test-B.", ()),
    "figx_size": (lambda c: P.fig_size(c["D"]), "extra", "wide", "Effect of GRV (GFPGAN) by face height at low resolution, mean over the test-A conditions that have such faces.", ()),
    "figx_quality": (lambda c: Q.fig_quality(c["X"], c["D"]), "extra", "wide", "Face quality against detection. One point per condition and pipeline; quality from 100 test-A images, AP50 from 600.", ()),
    "figx_weight": (lambda c: Q.fig_wsweep(c["X"], c["D"]), "extra", "wide15", "CodeFormer weight w (low = more generated detail). Thin lines: 4x conditions; thick lines: their mean. Invented-face rate without low light for YOLO5Face (no background spots).", ()),
    "figx_gate": (lambda c: Q.fig_gate(c["X"]), "extra", "wide", "The gate on WIDER val. (a) True faces kept against background let through; dots: the frozen cuts, which keep 90% of the faces; the vertical axis starts at 40%. (b) Background let through at the frozen cut, per condition.", ()),
    "figx_verify": (lambda c: Q.fig_verify(c["X"]), "extra", "wide", "Weights of the verify step. Inputs are standardised, so the weights can be compared.", ()),
    "figx_training": (lambda c: Q.fig_training(c["X"]), "extra", "wide", "Training loss of the gate networks (10 epochs), the fine-tuned RetinaFace (12 epochs) and the two training runs of YOLO5Face (9 epochs).", ()),
    "figx_cost": (lambda c: P.fig_cost(c["D"]), "extra", "wide", "Median time per image (40 test-A images x 14 conditions, NVIDIA L4) against mean AP50 on test-A, GFPGAN.", ()),
    "figx_realism": (lambda c: Q.fig_realism(c["X"]), "extra", "column", "Brightness and noise of the synthetic low light and of DARK FACE, 100 images each.", ()),
    "figx_heights": (lambda c: Q.fig_heights(c["heights"]), "extra", "column", "Share of labelled faces up to a given height, at the resolution that the pipelines receive.", ("heights",)),
}
TABLES = {
    # name: (function of ctx, "main" / "extra", environment, caption, needs)
    "tab_data": (lambda c: G.tab_data(c["data"]), "main", "table", "Data. Faces: scored faces. Height: median over the images of the median face height (px, before any shrinking).", ()),
    "tab_main": (lambda c: P.tab_main(c["D"]), "main", "table*", "AP50 (%). Synthetic sets: mean of 14 conditions. RF RetinaFace, SC SCRFD, YF YOLO5Face. Bold: best pipeline with an unchanged detector (oracle excluded). The official tools were run on test-A only.", ()),
    "tab_ablation": (lambda c: P.tab_ablation(c["D"]), "main", "table", "Which candidates are restored, without and with the verify step (V). Mean AP50 (%) on test-A. Gated with V is GRV.", ()),
    "tab_hypotheses": (lambda c: P.tab_hypotheses(c["D"]), "main", "table", "The five committed claims about GRV and the number of cells that decide each one.", ()),
    "tab_core": (lambda c: Q.tab_core(c["X"], c["D"]), "main", "table*", "The seven committed hypotheses of the core study.", ()),
    "tab_finetune": (lambda c: P.tab_finetune(c["D"]), "main", "table", "Fine-tuned minus pretrained detector (AP50 points), both on bicubic input.", ()),
    "tab_tools": (lambda c: Q.tab_tools(c["tools"], c["real_tools"]), "main", "table*", "GRV (GFPGAN) against the official GFPGAN tool and Real-ESRGAN. ChokePoint: walk-level 95% CI. Added after the results were known.", ()),
    "tab_walk": (lambda c: Q.tab_walk(c["walk"]), "main", "table*", "Real CCTV (ChokePoint, SCRFD): invented-face rate and AP50 change, with 95% CI from resampling whole person walks.", ("walk",)),
    "tabx_damage": (lambda c: G.tab_damage(), "extra", "table", "Parameters of the synthetic damage.", ()),
    "tabx_models": (lambda c: G.tab_models(), "extra", "table", "Models used.", ()),
    "tabx_training": (lambda c: G.tab_training(c["frozen"]), "extra", "table*", "What was trained.", ()),
    "tabx_thresholds": (lambda c: G.tab_thresholds(c["frozen"]), "extra", "table", "Frozen cuts.", ()),
    "tabx_operating": (lambda c: Q.tab_operating(c["D"]), "extra", "table*", "Recall and false alarms per image at the fixed threshold.", ()),
    "tabx_strict": (lambda c: Q.tab_strict(c["D"]), "extra", "table*", "As the main table, with AP75 (%).", ()),
    "tabx_real": (lambda c: P.tab_real(c["D"]), "extra", "table*", "Real images: AP50 and false positives per image.", ()),
    "tabx_invented": (lambda c: P.tab_invented(c["D"], c.get("walk")), "extra", "table*", "Invented-face rate (%) with 95% CI on real images, and the number of background spots.", ()),
    "tabx_quality": (lambda c: P.tab_quality(c["D"]), "extra", "table", "Face quality against the clean image next to detection.", ()),
    "tabx_latency": (lambda c: P.tab_latency(c["D"]), "extra", "table", "Median time per image (ms, NVIDIA L4).", ()),
    "tabx_difface": (lambda c: P.tab_difface(c["D"]), "extra", "table", "A diffusion restorer (DifFace) on 150 test-A images, 4x blur.", ()),
    "tabx_conditions_testA": (lambda c: P.tab_conditions(c["D"], "testA"), "extra", "table*", "AP50 (%) per condition, test-A.", ()),
    "tabx_conditions_testB": (lambda c: P.tab_conditions(c["D"], "testB"), "extra", "table*", "AP50 (%) per condition, test-B.", ()),
}


def context(outputs: str | Path, frozen: str | Path) -> tuple[dict, pd.DataFrame]:
    """The part of ctx that does not need logs, and the list of files used."""
    o = Path(outputs)
    D, s1 = P.load(o / "analysis_v1")
    X, s2 = Q.more(o, frozen)
    cache = o / "analysis_v1" / "final" / "cache"
    miss = [f"testA_{c}.pkl" for c in P.CONDS if not (cache / f"testA_{c}.pkl").exists()]
    if miss or not (cache / "DARK_FACE_real_lowlight_s2.pkl").exists():
        raise FileNotFoundError(f"saved values of 16c missing in {cache}: {miss or 'DARK_FACE_real_lowlight_s2.pkl'}")
    df = cache / "DARK_FACE_real_lowlight_s2.pkl"
    ctx = {"D": D, "X": X, "frozen": Path(frozen), "data": G.data_rows(o),
           "mean": L.mean_changes(cache, P.CONDS, D["testA_metrics"]), "tools": L.against_tools(cache, P.CONDS, D["testA_metrics"]),
           "dark": L.levels(df, "all", DARK_ARMS + tuple("LL_" + a for a in DARK_ARMS)),
           "real_tools": [L.dark_against_p2(df, D["real_metrics"]).assign(where="DARK FACE")]}
    t = ctx["data"].set_index("use").images.to_dict()
    n = {"thresholds, gate cut, verify": COUNTS["val"], "test-A": COUNTS["testA"], "test-B": COUNTS["testB"]}
    if any(t[k] != v for k, v in n.items()) or list(ctx["data"].images[-2:]) != [COUNTS["dark"], COUNTS["choke"]]:
        raise AssertionError(f"image counts differ from the ones in the diagrams: {ctx['data']}")
    return ctx, pd.concat([s1, s2], ignore_index=True)


def numbers(ctx: dict) -> P.Numbers:
    """All quoted numbers that can be checked before the logs are read."""
    D, N = ctx["D"], P.numbers(ctx["D"])
    m, h = D["testA_metrics"], D["testA_hallucination"]
    for d in P.DETS:
        for a, nm in (("P4_gfpgan", "ToolGfp"), ("P4_codeformer", "ToolCf"), ("P2", "Esr"), ("P0", "Raw")):
            N.pct(f"Ap{nm}{P.DS[d]}A", P.mean_ap(m, a, d), f"testA_metrics.csv, mean AP50 of 14 conditions, {a}|{d}")
        N.pct(f"HToolGfp{P.DS[d]}A", P.mean_h(h, "P4_gfpgan", d), f"testA_hallucination.csv, mean H, P4_gfpgan|{d}")
        if d != "scrfd_10g":
            N.pct(f"ApFtGrvGfp{P.DS[d]}A", P.mean_ap(m, "E2GRV_gfpgan", d), f"testA_metrics.csv, mean AP50, E2GRV_gfpgan|{d}")
    t = ctx["tools"]
    for ref, nm in ((("P4_gfpgan", "P4_codeformer"), "Tool"), (("P2",), "Esr")):
        v = t[t.ref.isin(ref)].verdict.value_counts()
        for k, w in (("help", "Better"), ("harm", "Worse"), ("no practical difference", "Same")):
            N.count(f"GrvVs{nm}{w}", v.get(k, 0), f"GRV minus {'/'.join(ref)}, test-A, 84 cells (paperlogs.against_tools)")
    for r in ctx["mean"].itertuples():
        if r.conditions == "all" and r.arm in ("P4_gfpgan", "GRV_gfpgan", "P3_gfpgan", "VP1", "P3o_gfpgan", "E2"):
            nm = {"P4_gfpgan": "ToolGfp", "GRV_gfpgan": "GrvGfp", "P3_gfpgan": "AllGfp", "VP1": "GateVer", "P3o_gfpgan": "OraGfp", "E2": "Ft"}[r.arm]
            N.ci(f"Mean{nm}{P.DS[r.det]}A", pd.Series({"diff": r.diff, "lo": r.lo, "hi": r.hi}), f"mean change against bicubic, 14 conditions of test-A, {r.arm}|{r.det}")
    for r in ctx["real_tools"][0].itertuples():
        if r.arm == "GRV_gfpgan":
            N.ci(f"DfGrvEsr{P.DS[r.det]}", pd.Series({"diff": r.diff, "lo": r.lo, "hi": r.hi}), f"DARK FACE, GRV_gfpgan minus P2, {r.det}")
    for i, q in enumerate(Q.core_rows(ctx["X"], D), 1):
        if q[0] != f"H{i}":
            raise AssertionError("core hypotheses out of order")
    return N


def walk_numbers(N: P.Numbers, ctx: dict) -> list[str]:
    """Adds the walk-level intervals (ChokePoint, SCRFD, GFPGAN); returns the names. Point values equal 16c's (checked before)."""
    out = []
    for n, w in (("ChokePoint s2", "One"), ("ChokePoint x4", "Four"), ("ChokePoint x8", "Eight")):
        if n not in ctx["walk"]:
            continue
        c, h = ctx["walk"][n]
        for ref, arm, nm in (("P1", "P3_gfpgan", "CpWalkAll"), ("P1s", "GRV_gfpgan", "CpWalkGrv"), ("P3_gfpgan", "GRV_gfpgan", "CpWalkGrvAll")):
            N.ci(f"{nm}{w}", P.one(c, det="scrfd_10g", ref=ref, arm=arm), f"{n}, {arm} - {ref}, scrfd_10g, walk-level CI")
            out.append(f"{nm}{w}")
        for arm, nm in (("P3_gfpgan", "CpWalkHAll"), ("GRV_gfpgan", "CpWalkHGrv")):
            r = P.one(h, pre="none", arm=arm, det="scrfd_10g")
            N.add(f"{nm}{w}", r.H, f"{100 * r.H:.1f}\\% [{100 * r.H_lo:.1f}, {100 * r.H_hi:.1f}]", f"{n}, invented-face rate, {arm}|scrfd_10g, walk-level CI")
            out.append(f"{nm}{w}")
    return out


def test_page(figs: list, tabs: list, words: str) -> str:
    """An IEEE-style LaTeX document with every item at its real size, the equations and the algorithm."""
    out = ["\\documentclass[conference]{IEEEtran}", "\\usepackage{booktabs,graphicx,xspace,amsmath,amssymb,algorithm,algpseudocode}", "\\extrafloats{100}", "\\input{numbers}", "\\begin{document}",
           "\\title{Check page: figures, tables, equations and algorithm of notebook 17a}\\maketitle", words, "\\section{Equations}\\input{equations}\\section{Algorithm}\\input{algorithm}\\clearpage"]

    def cap(s):
        return s.replace("%", "\\%").replace("_", "\\_").replace("AP50", "AP$_{50}$").replace("AP75", "AP$_{75}$").replace(" tau ", " $\\tau$ ")
    for k, n in enumerate(tabs):
        _, kind, env, c, _ = TABLES[n]
        size = "\\scriptsize" if n.startswith("tabx_cond") or n == "tabx_operating" else "\\footnotesize"
        out += [f"\\begin{{{env}}}[t]\\centering\\caption{{{cap(c)} ({cap(n)}, {kind})}}{size}\\setlength{{\\tabcolsep}}{{3.2pt}}", f"\\input{{tables/{n}}}", f"\\end{{{env}}}"]
        if k % 8 == 7:
            out.append("\\clearpage")
    out.append("\\clearpage")
    for k, n in enumerate(figs):
        _, kind, w, c, _ = FIGURES[n]
        env, size = ("figure", "\\columnwidth") if w == "column" else ("figure*", "\\textwidth" if w == "wide" else "0.66\\textwidth")
        out += [f"\\begin{{{env}}}[t]\\centering\\includegraphics[width={size}]{{figures/{n}.pdf}}\\caption{{{cap(c)} ({cap(n)}, {kind})}}\\end{{{env}}}"]
        if k % 6 == 5:
            out.append("\\clearpage")
    return "\n".join(out + ["\\clearpage\\end{document}"]) + "\n"


def write_all(ctx: dict, src: pd.DataFrame, N: P.Numbers, out_dir: str | Path, commit: str = "") -> tuple[dict, list]:
    """Writes everything; returns (figure PNG paths, names left out because their log part is missing)."""
    import matplotlib.pyplot as plt
    out = Path(out_dir)
    for d in ("figures", "tables", "values"):
        (out / d).mkdir(parents=True, exist_ok=True)
    P.style()
    png, skipped = {}, []
    for n, (f, kind, w, cap, need) in FIGURES.items():
        if any(k not in ctx for k in need):
            skipped.append(n)
            continue
        fig = f(ctx)
        fig.savefig(out / "figures" / f"{n}.pdf", metadata={"CreationDate": None, "Creator": "", "Producer": ""})
        png[n] = out / "figures" / f"{n}.png"
        fig.savefig(png[n], dpi=300)
        plt.close(fig)
    tabs = []
    for n, (f, kind, env, cap, need) in TABLES.items():
        if any(k not in ctx for k in need):
            skipped.append(n)
            continue
        (out / "tables" / f"{n}.tex").write_text(f(ctx))
        tabs.append(n)
    (out / "equations.tex").write_text(G.equations())
    (out / "algorithm.tex").write_text(G.algorithm())
    (out / "numbers.tex").write_text(N.tex())
    N.table().to_csv(out / "numbers.csv", index=False)
    src.to_csv(out / "SOURCES.csv", index=False)
    ctx["mean"].to_csv(out / "values" / "mean_change_testA.csv", index=False)
    ctx["tools"].to_csv(out / "values" / "grv_against_tools_testA.csv", index=False)
    pd.concat(ctx["real_tools"], ignore_index=True).to_csv(out / "values" / "grv_against_tools_real.csv", index=False)
    for n, (c, h) in ctx.get("walk", {}).items():
        k = n.replace(" ", "_")
        c.to_csv(out / "values" / f"{k}_walk_comparisons.csv", index=False)
        h.to_csv(out / "values" / f"{k}_walk_invented.csv", index=False)
    if "walk_seeds" in ctx:
        ctx["walk_seeds"].to_csv(out / "values" / "ChokePoint_walk_training_runs.csv", index=False)
    words = ("Numbers test: G1 \\GOneHelpA{} of 84 on test-A and \\GOneHelpB{} on test-B; GRV against the official tools: better in \\GrvVsToolBetter, worse in \\GrvVsToolWorse{} of 84 cells; "
             "DARK FACE, fine-tuned YOLO5Face \\DfFtYFOne{} \\DfFtYFOneCI.")
    (out / "check_page.tex").write_text(test_page(list(png), tabs, words))
    (out / "CAPTIONS.json").write_text(json.dumps({
        "commit": commit, "left_out": skipped,
        "figures": {n: {"use": FIGURES[n][1], "width": FIGURES[n][2], "caption": FIGURES[n][3]} for n in png},
        "tables": {n: {"use": TABLES[n][1], "environment": TABLES[n][2], "caption": TABLES[n][3]} for n in tabs}}, indent=1))
    return png, skipped
