# Experiment Protocol Decisions

**Status:** v0.5 — direction approved by Ananya Shukla on 2026-12-06; v0.3 changes (§9) approved on 2026-12-08; v0.4 ChokePoint details (§4) added on 2026-12-09.
Protocol details below are a working draft. They are frozen (status changed to
"Frozen v1.0" with a commit hash) after the Week-2 pilot and **before any test
split is evaluated**.

## 0. Constraints

- Compute: Google Colab free tier only (no lab GPU). Every job must be
  resumable and write outputs to Google Drive.
- Data: only datasets downloadable without application or signed agreement
  (`docs/data/datasets.md`).
- Time: about six weeks to submission (target mid-January 2027).

## 1. Scope

Face **detection** (boxes), not recognition. Question: does plug-in restoration
help, keep, or harm detection on degraded surveillance-style images, and why?

## 2. Detectors (pretrained, frozen)

| Detector | Source | Licence |
| --- | --- | --- |
| 2026-12-17 | §10.9 C details: subsets, crop sizes, 700 negative-control boxes, BRISQUE instead of NIQE | Fixed before notebook 15 is run |
| 2026-12-16 | §10.9 A/B implementation: P4 = GFPGANer steps with facexlib helper for both restorers, seeded noise; `real_down4_s4`; notebook 20 checks | Fixed before notebook 20 is run |
| 2026-12-16 | §10.7a DifFace: P3o reuses P3's restored crops; exact pre-run time estimate with a 16 h stop; DifFace check passed (identical to the official script) | First speed check: 898 s/image (37 h); stopped before any image was saved |
| 2026-12-15 | §10.9 plan after the first test analysis: P4 off-the-shelf pipelines and ChokePoint x4 (post-hoc), quality notebook (H6, negative control, low-light realism), exact E1/E2/E3 designs, final analysis 16c | Address the weak points found in the test results; designs fixed before they touch test images |
| RetinaFace-R50 | facexlib 0.3.0 (`detection_Resnet50_Final.pth`), PyTorch | MIT (facexlib and Pytorch_Retinaface); weights trained on WIDER FACE |
| SCRFD-10GF | insightface 2.1, `det_10g.onnx` from the buffalo_l pack | Non-commercial research only |

- Detector input size: the image's own resolution (long side capped at 1024 px)
  for **every** pipeline, so detector-side resizing cannot erase or add an
  upscaling effect. The cap is applied identically to all arms.
- No detector may upscale an image internally. RetinaFace runs with
  `use_origin_size=True`. SCRFD gets the image pasted at scale 1 onto a square
  canvas of 320, 640 or 1024 px (smallest that fits), so its internal resize
  factor is exactly 1; detections centred in the padding are dropped.
- Score threshold for logging: 0.02 (full precision-recall curve).
- Wrapper check (verification, not a study result): RetinaFace-R50 on all clean
  WIDER val images, scored with a port of the official WIDER evaluation
  (`src/frcd/wider_official.py`), must be within 0.5 AP points of the published
  original-scale numbers (95.48 / 94.04 / 84.43). See `docs/evaluation_protocol.md`.
  This run touches the subset's test images on clean data only; nothing is tuned on it.
- Weights recorded with SHA-256 in each run's `*_meta.json`.

## 3. Pipelines and restoration arms

| ID | Pipeline |
| --- | --- |
| P0 | Detect on the degraded low-resolution image itself; boxes are mapped back to original coordinates by the scale factor |
| P1 | Bicubic upscale ×s → detect (resolution control) |
| P2 | Real-ESRGAN ×s (x2plus / x4plus) → detect |
| P3-G | P1 image → candidates (score ≥ 0.05) → align with the **detector's own** 5 landmarks → GFPGAN v1.4 → paste back → detect on full image |
| P3-C | Same as P3-G with CodeFormer, w ∈ {0.2, 0.5, 0.8} |
| P3-D | Same with DifFace, one condition, ≤150 images |
| LL | Zero-DCE before P0/P1/P3 (low-light and DARK FACE only) |

- Confound avoided: the packaged GFPGAN/CodeFormer face helper (facexlib) is
  **not** used for detection or alignment.
- GFPGAN determinism (9 Dec): the official inference draws fresh random noise
  maps on every call, so the same face gives slightly different outputs. We use
  the fixed noise maps stored in the released v1.4 weights
  (`randomize_noise=False`): outputs are reproducible and do not depend on batch
  size (checked: max difference 1 grey level between batch sizes). Only fine
  texture is affected.
- Implementation: `src/frcd/pipeline.py` runs every arm for one degraded image and
  returns detections in original-image coordinates; face crops are restored in
  batches of 8. Candidate mode ("own" per detector vs "union" of both detectors,
  restored once) is compared in the pilot (notebook 09) and fixed at v1.0.
- Licences (checked 8 Dec, `docs/licences.md`): GFPGAN Apache-2.0 except
  third-party parts (NVIDIA StyleGAN2 licence, DFDNet CC BY-NC-SA); Real-ESRGAN
  BSD-3-Clause; CodeFormer and DifFace NTU S-Lab 1.0 (non-commercial); Zero-DCE
  non-commercial research only (README, CC BY-NC 4.0).

## 4. Data and splits

| Set | Size | Split |
| --- | --- | --- |
| WIDER FACE val, stratified by face size | 800 images, manifest `wider_subset_v2.csv` (scored faces = official Hard list, v0.3; 1–60 scored faces each; 4 quartile bins of median face height; seed 2026) | 200 validation / 600 test, stratified by bin |
| DARK FACE train/val subset | 600 images | 150 / 450 |
| ChokePoint frames with our boxes | ~500 frames | 100 / 400, split by video sequence |

ChokePoint boxes: initial box from the provided eye positions with a fixed
geometric rule, then manual check and correction by Ananya; 10% re-checked a
second time and agreement reported.

ChokePoint details (v0.4, after inspecting the data on 8 Dec):
- The ground truth gives eye positions for **one** person per annotated frame;
  other visible people are not labelled (seen in P1E_S1_C1 frame 233). Manual
  correction therefore also adds missing faces. Classes: `face`, `ignore`
  (unsure faces; neither hits nor false detections). Guide:
  `docs/data/chokepoint_annotation_guide.md`.
- Sequences (frontal cameras per the dataset README): validation P1E_S2/C2
  (indoor); test P1E_S1/C1 (indoor) and P2E_S1/C3 (outdoor). About 10 frames per
  person walk, evenly spaced from far to near; plus face-free frames (≥ 60 frames
  away from any annotated frame) as negatives: 20 val, 50 per test sequence.
- Box rule: width, height and offset in units of the eye distance, measured
  as the median of RetinaFace and SCRFD boxes matched to annotated eyes on
  **validation** frames, averaged over the two detectors (`box_rule_v1.json`).
  Measured on 9 Dec (150 matched faces per detector): RetinaFace W 2.18, H 2.92,
  DX 0.05, DY 0.21; SCRFD W 2.13, H 2.89, DX 0.07, DY 0.23; rule used W 2.15,
  H 2.91, DX 0.06, DY 0.22 (eye-distance units). Package v1: val 100 person + 20
  empty frames; test P1E_S1 200 + 50, P2E_S1 203 + 50; 68 extra suggestions.
- Annotation done 9 Dec by Ananya (notebooks 07, 08 + makesense.ai): pass 1 marked
  559 frames OK and 64 Fix; all 64 corrected in makesense.ai. Final ground truth
  `outputs/chokepoint_annot/final_v1/` (623 frames):
  val P1E_S2_C2 120 frames, 101 faces, 1 ignore, 20 frames without a face;
  test P1E_S1_C1 250 frames, 212 faces, 10 ignore, 50 without a face;
  test P2E_S1_C3 (sessions .1 + .2) 253 frames, 203 faces, 44 ignore, 50 without a face.
  Most `ignore` boxes are reflections in the outdoor glass door and the distant
  person in P1E_S1_C1.
- Agreement check (fixed 9 Dec, before the second pass): notebook 10 draws 10% of
  the frames per sequence and per kind (person / no person), seed 2026 (62 frames).
  Ananya labels them again from scratch (images only, no boxes shown). Boxes of the
  two passes are matched one-to-one at IoU >= 0.5 whatever their class; reported:
  box F1, face-class F1, mean IoU of matched boxes, class agreement of matched boxes.
  Same annotator twice, so this is intra-annotator agreement and is called that in the
  paper. The first-pass ground truth is not changed after seeing the comparison.
- Agreement result (9 Dec, 62 frames): 54 boxes in pass 1, 56 in pass 2, 53 matched;
  box F1 0.964, face F1 0.980, class agreement of matched boxes 1.00, mean IoU of
  matched boxes 0.727; 59 of 62 frames identical in count and matching. Differences:
  P1E_S1_C1_00000856 (one box each, no match at IoU 0.5), P2E_S1_C3.1_00002299 and
  P2E_S1_C3.1_00002774 (one extra box in pass 2). Ground truth left unchanged.
  Box size (matched pairs): pass-2 boxes median 0.93x width and 0.89x height of the
  final boxes. Cause: pass-1 drafts follow the detectors' box style (eye rule), pass 2
  was drawn tight by hand. Frame 00000856: near-camera face with lowered head; the
  eye-rule box is larger than the face (noted as a limitation). Extra boxes in
  2299/2774 are faint reflections in the glass door.
- Consequence (v0.6, 9 Dec, before any test run): the two passes agree well on
  *which* faces exist but only moderately on exact box placement (mean IoU 0.73,
  close to the 0.75 threshold). On ChokePoint, AP50 is the main metric; AP75 is not
  reported for ChokePoint because it would mostly measure annotation noise. WIDER
  FACE and DARK FACE keep AP50 and AP75.
  Extra suggestions: RetinaFace detections (score ≥ 0.5) not overlapping the
  annotated person. Every frame is then checked by hand. Known limitation: the
  rule and the suggestions come from the detectors being evaluated; manual
  correction and the added faces limit this, and it is stated in the paper.
- Statistics on ChokePoint: bootstrap resamples **person walks**, not frames
  (frames of one walk are not independent).
- No training happens on any data, so the same people appearing in val and test
  sequences does not leak into the results; only thresholds are chosen on val.

## 5. Degradations (CCTV-style generator)

Every condition = distance downscale s ∈ {2, 4} plus one of:
{none, optical blur, motion blur, sensor noise, H.264 compression, low light,
compound (all of the above at mild level)} → 14 conditions. Parameters drawn
per image from fixed ranges, logged per image, seeded. Restoration always
returns the image to its original size, so a clean reference exists.

Ranges (`src/frcd/degrade.py`, draft v0.2.1, after visual check on 6 Dec):

| Factor | Range (LR pixels / linear light) | Compound (mild) |
| --- | --- | --- |
| Optical blur σ | 0.8–1.6 | 0.4–0.8 |
| Motion blur length | 3–7 px, random angle | 2–4 px |
| Sensor noise (shot gain, read σ) | 0.002–0.010, 0.010–0.030 | 0.001–0.004, 0.005–0.012 |
| H.264 (libx264, yuv420p) CRF | 32–40 | 26–30 |
| Low-light exposure | 0.01–0.05 (+ fixed sensor noise) | 0.15–0.35 |

Change on 6 Dec: low-light exposure lowered from 0.08–0.20 (too bright, mean
intensity barely changed) and motion length lowered from 5–11 (too strong at
×4) after rendering all conditions on a test face.

## 6. Metrics and operating points

- AP at IoU 0.5 and 0.75.
- Recall at a fixed false-positives-per-image budget, threshold chosen on the
  validation split and applied unchanged to test.
- Background candidate (for the hallucination rate): a restored candidate whose
  IoU with every annotated face, ignored faces included, is below 0.3.
- Results per effective face-height bin (height after degradation):
  <8, 8–16, 16–32, ≥32 px.
- False positives per image; **hallucination rate**: share of non-face
  candidates whose score crosses the operating threshold after restoration;
  **negative-control hit rate** on face-free patches pushed through P3.
- PSNR / SSIM / LPIPS (face regions and whole image) on WIDER only; NIQE on
  real sets.
- Latency per image and FPS on the Colab GPU (GPU model recorded per run).
- Paired bootstrap 95% CIs over images (1,000 resamples).
- Practical-significance margin (v0.5): a difference |ΔAP| < 1.0 AP point (0.01)
  is called "no practical difference" even if its CI excludes 0; claims of help or
  harm need the CI to lie entirely beyond ±0.01.
- Multiple comparisons (v0.5): confirmatory tests (H1–H6) are corrected with the
  Holm–Bonferroni method within each hypothesis family (e.g. H1 over all
  condition × arm × detector cells); bootstrap p-values from the same resamples.
  Everything else is reported as descriptive.

## 7. Hypotheses (fixed before test data is opened)

| ID | Hypothesis | Decision rule |
| --- | --- | --- |
| H1 | No restoration arm improves AP in every condition | Count conditions with CI of ΔAP > 0 |
| H2 | Bicubic (P1) captures most of the gain of learned SR (P2) over P0 | ΔAP(P1−P0) ≥ 50% of ΔAP(P2−P0), judged only in conditions where the 95% CI of ΔAP(P2−P0) is above 0; other conditions reported as "not applicable" and counted |
| H3 | Gains concentrate in the 8–32 px bins and vanish or reverse below 8 px | Sign of ΔAP per bin with CIs |
| H4 | Restoration helps less under compression and low light than under blur/downscale | Compare ΔAP across conditions |
| H5 | Face priors raise false detections; more so as CodeFormer w falls | CI of Δ hallucination rate > 0; monotonic trend in w |
| H6 | Image-quality metrics predict ΔAP only weakly | Spearman \|ρ\| < 0.5 |
| H7 | (conditional) A size/score/blur gate keeps most recall gain with fewer FPs | Evaluated only if H1/H3 show mixed effects |

## 8. Evaluation protocol vs official WIDER code

Our evaluator (`src/frcd/evaluate.py`) is the study protocol: continuous IoU,
WIDER faces in the official Hard list scored (v0.3), others ignored, greedy matching to the best unmatched face. It
differs from the official WIDER FACE code on purpose; the differences are listed
in `docs/evaluation_protocol.md`. Published Easy/Medium/Hard numbers are never
compared with our numbers.

## 9. v0.3 changes (approved by Ananya Shukla, 8 Dec 2026; applied)

| # | Proposal | Why |
| --- | --- | --- |
| 1 | WIDER FACE: faces outside the official Hard keep list (almost all faces < 10 px) are *ignored*, and the subset is re-selected with the same rule | 6,356 valid faces under 10 px are scored now; their boxes are unreliable and after ×4 they are < 2.5 px |
| 2 | H2 is decided only in conditions where the 95% CI of ΔAP(P2−P0) is above 0; elsewhere "not applicable" | The ratio rule is undefined when ΔAP(P2−P0) ≤ 0 |

## 10. Planned extensions (agreed 9 Dec 2026)

| ID | Extension | Status |
| --- | --- | --- |
| H7 | Restore-or-not rule per candidate (face size, detector score, blur); simple thresholds or logistic regression | **Planned** (no longer conditional). Inputs, fitting and baselines (always / never restore) defined in the v1.0 freeze |
| E1 | Invented-face check: keep a detection on a restored face only if the unrestored image shows supporting evidence (weak detection with matching landmarks) | Optional; start only if the core is on time at the end of Week 3 |
| E2 | RetinaFace fine-tuned on WIDER *train* images passed through our degradations, compared with restore-then-detect | Stretch; only if E1 is done and Colab GPUs are reliable |

Rules for every extension: (1) the core study is protected and finishes first;
(2) a literature check is done before any novelty claim; (3) the design —
inputs, training data (validation/train only), parameters and comparisons — is
written here and committed **before** it is run on any test data, exactly as
for H7. An extension that is not finished is left out of the paper.

### 10.1 H7 design (written 9 Dec 2026, before any test run; part of v1.0)

Everything below is computed from the logs of the normal P1 and P3 runs, so H7 needs
**no extra GPU run**.

- **Unit:** one P3 candidate `c` (box from the bicubic image, score >= 0.05).
- **Inputs (all available at test time):**
  1. `log h_c`: candidate box height in pixels on the bicubic image;
  2. `s_U(c)`: detector score of the candidate on the bicubic image;
  3. `b_c`: blur measure = log(1 + variance of the Laplacian) of the grey candidate crop
     on the bicubic image, resized to 64x64 (standard focus measure, cheap).
- **Score after restoration** `s_R(c)`: highest score of a P3 detection with IoU >= 0.5
  to `c`; 0.02 (the logging floor) if there is none.
- **Label (did restoring this candidate help?):** candidate matched to a scored face
  (IoU >= 0.5): y = 1 if s_R > s_U. Background candidate (IoU < 0.3 to every face,
  ignored faces included): y = 1 if s_R < s_U. Candidates in between, or overlapping an
  `ignore` face, are left out of fitting.
- **Rules compared:** (a) logistic regression on the three inputs, class-balanced,
  restore if p >= 0.5 (Eq. 7 of the paper); (b) a depth-2 decision tree on the same
  inputs (readable thresholds); (c) always restore (= P3); (d) never restore (= P1).
- **Fitting:** WIDER FACE validation images only (200), all 14 conditions pooled; the
  condition is *not* an input. One rule per restorer x detector (GFPGAN, CodeFormer
  w=0.5; RetinaFace, SCRFD). Inputs standardised with validation statistics.
- **Applying the rule:** detection-level fusion. Inside the box of a candidate with
  g = 1, keep the P3 detections; inside a candidate with g = 0, keep the P1
  detections; outside all candidates, the P1 detections (P1 and P3 images are
  identical there). Restoration is local to candidates, so this equals restoring only
  the selected faces up to effects of context near the pasted faces (stated as a
  limitation).
- **Test evaluation (once, after fitting):** AP50, recall at the fixed FPPI, and
  hallucination rate H for (a)-(d) on the 600 WIDER test images per condition, plus
  DARK FACE and ChokePoint with the same frozen rules (no refitting). H7 is supported
  if (a) or (b) keeps >= 80% of the recall gain of always-restore over never-restore
  while having a lower H, with bootstrap CIs.

### 10.2 v1.0 freeze checklist (decided from the pilot, before any test run)

Scope rule agreed with Ananya (9 Dec): **no restorer, detector, condition or test is
dropped to save compute.** Compute is solved with more GPU (Colab Pro, lab GPU, a
second machine running other shards), not with a smaller study.

| Item | Decision rule | Status |
| --- | --- | --- |
| P3 candidate mode (union vs own) | **own (decided 9 Dec).** Pilot P3-GFPGAN AP50, own vs union: RetinaFace s4_blur 0.400 vs 0.201, s4_compound 0.115 vs 0.053; SCRFD 0.105 vs 0.113 and 0.014 vs 0.014. In union mode one detector's result depends on the other detector's candidates, which is not a plug-in system and would make a third detector's results depend on the first two. own = each detector proposes, the restorer restores, the same detector re-detects; it also gives restoration its best fair chance. Cost about +30% for P3 | fixed |
| fp16 for face restorers | **fp32 (decided 9 Dec).** Pilot: fp16 is 1.5x (CodeFormer) and 1.3x (GFPGAN) faster with whole-image mean abs difference 0.45 / 0.12 grey levels, but that mean is diluted by the unchanged background, so the effect on the faces themselves is not shown and no AP check exists. fp32 is the models' reference precision; the saving (~25% of P3 time) does not justify an open reviewer question | fixed |
| Conditions at the floor (all arms AP50 < 0.10) | **Kept** and reported as a floor effect (not dropped). Pilot: no condition at the floor | fixed |
| Real data (DARK FACE, ChokePoint) | No synthetic damage; P1/P2/P3 upscale by s = 2. The 1024-px input cap would undo the upscaling on these larger images, so on real data the cap is 2048 px for every arm (P0 included). Needs a check that SCRFD accepts a 2048 canvas and fits T4 memory (notebook 11) | proposed |
| Third detector of a different family | **YOLO5Face (YOLOv5m-Face)**: a face detector built on the general YOLOv5 object detector, 5 landmarks, published WIDER AP 95.30/93.76/85.28 (640 px). Code: clibdev/yolov5-face fork (PyTorch >= 2.5 fixes, GPL-3.0) at commit d3246815; weights: release yolov5m-face.pt, SHA-256 ca90ccc1..., loaded with the weights-only unpickler (static scan of the pickle: only model, torch and numpy classes). **Adopted only if** our run at 640 px reproduces the published numbers within 0.5 AP points (notebook 11, part C); then run like the other two at its own resolution, in own-candidate mode, scheduled after the two-detector core runs | notebook 11 |
| YOLO5Face check, run 1 (11 Dec) | Our 640-px run is **above** the published numbers: Easy 95.53 vs 95.30, Medium 94.00 vs 93.76, Hard 86.28 vs 85.28 (+1.00 > the 0.5 rule). A broken wrapper would be expected to lower AP, not raise it; the published table may come from an older evaluation. Because the published numbers cannot separate these, **the deciding check (written before running it) compares our wrapper with the repo's own test script** (same weights, 640 px, same official evaluation): adopt YOLO5Face if they agree within 0.1 AP points in all three settings, otherwise do not use it. Also reported for information: our detections re-scored with the repo's rounding (integer corners, 3-decimal scores). The repo script loads the checkpoint with weights_only=False; the file is SHA-256-checked and its pickle was statically scanned (model, torch and numpy classes only) | notebook 11, cell C2+C3 |
| YOLO5Face check, run 2 (11 Dec) | Repo script vs published: 95.36/93.80/85.96 vs 95.30/93.76/85.28. Our wrapper vs repo script: +0.17/+0.20/+0.32 -> **the 0.1 rule FAILED**. Cause found in the repo code: its scale_coords removes the letterbox padding as (padded size - scaled size)/2 with the unrounded scaled size, while the image content actually starts at the integer padding row/column; its boxes are therefore shifted by up to about half a pixel of the 640-px input (about one original pixel), which costs IoU on tiny faces. Our wrapper uses the integer padding. **Diagnostic, rule written before running:** apply the repo's padding formula and its rounding to our logged detections; if the result is within 0.1 AP points of the repo script in all three settings, the model outputs are the same and the gap is fully explained by the repo's coordinate mapping; YOLO5Face is then adopted and this deviation is reported in the paper. Otherwise YOLO5Face is not used | notebook 11, cell C4 |
| Precision of each model | Each model at its official inference default: Real-ESRGAN fp16 (official script default), GFPGAN and CodeFormer fp32, detectors fp32 | fixed |
| Low-light arm | Protocol says Zero-DCE before P0/P1/P3 but the pilot code ran only LL_P0/LL_P1. **Fixed: full factorial** {none, Zero-DCE} x {P0, P1, P2, P3} on the low-light conditions and DARK FACE (pilot: Real-ESRGAN was the best arm under low light and Zero-DCE lowered AP, so LL_P2/LL_P3 are needed to interpret this). Cheap: few candidates in dark images | fixed |
| Sanity gate before the main runs | Pilot: P3-GFPGAN far below bicubic even on s2_none (SCRFD 0.606 vs 0.888). Before spending GPU hours we rule out a bug: (1) on validation, P3 restricted to candidates that match a ground-truth face vs only background candidates, which splits the drop into damaged real faces and invented faces; (2) visual check of aligned, restored and pasted faces on ChokePoint frames; (3) P3 with an identity "restorer" (aligned crop returned unchanged, then pasted back) must give AP50 within 1 point of P1; the warp there and back interpolates twice, so this measures what the align-and-paste step alone costs. Main runs start only if (3) passes and (1)-(2) show no misalignment | **Run 1 (10 Dec, L4): FAILED** for SCRFD (identity vs P1: s2_none 0.888 -> 0.862, s4_blur 0.433 -> 0.397; RetinaFace within 0.01). Cause found: the paste warped the restored crop with a black border, and the soft blend mixed that black into the image around small candidates (mean error ~20 grey levels for 8-px faces). SCRFD proposes ~35-41 candidates per image, mostly small, so it was hit hardest. Fix: replicated borders when warping back (round-trip error 8 px: 20 -> 1.9; 16 px: 7.9 -> 0.9). Regression test added. **Run 2 (11 Dec, L4): PASSED** — identity vs P1 largest |difference| 0.0005 AP50 (all 4 detector x condition cells). Validation observation (48 pilot images; not a result): GFPGAN restoring only true-face candidates vs P1: RetinaFace s2_none 0.820 vs 0.842, s4_blur 0.522 vs 0.492; SCRFD 0.897 vs 0.888, 0.586 vs 0.433. Only background candidates: RetinaFace 0.770 / 0.304, SCRFD 0.607 / 0.039. CodeFormer (w 0.5) true-face only is below P1 in all four cells (0.777, 0.443, 0.846, 0.357); background-only harms less than GFPGAN. Validation-only observation from run 1 (to be re-checked in run 2): restoring only true-face candidates raised AP50 (SCRFD+GFPGAN s4_blur 0.433 -> 0.584), restoring only background candidates collapsed it (0.037) |
| Compute plan | GPU hours from pilot timing; WIDER test split into shards over machines (`tools/run_study.py`, `frcd.study`) | Pilot (union, fp32, T4): 15.5 s per image per condition, 44.6 h for WIDER 800 x 14. With own mode and the full low-light arm: about 55-60 T4-hours for WIDER, plus about 15 h for the CodeFormer w sweep, about 7 h for DARK FACE and ChokePoint; a third detector adds about 40%. Run as shards on Colab Pro and the lab GPU | fixed |

### 10.3 Planned extensions (agreed 10 Dec 2026; made firm on 11 Dec: all three are done, after the core study)

Internship runs to 10 Jan 2027; target is to finish experiments by end of December. Order below. The core study (H1-H7) is finished first; each extension design is committed here before it touches test images, and its result is reported whether it helps or not.
1. **E2 degradation-aware detector fine-tuning**: fine-tune RetinaFace and/or SCRFD on
   WIDER FACE **train** images (never our val/test) with `frcd.degrade`; compare with the
   restoration pipelines. Baseline for "why not train the detector instead?".
2. **E1 invented-face check**: keep a detection on the restored image only if the
   unrestored (bicubic) image supports it (score floor and/or landmark consistency). No
   training.
3. **E3 small learned restore-or-not network** (a tiny CNN) on the face crop, compared with the
   logistic H7 rule and the oracle upper bound.
Not planned: a new large restoration or detection architecture.

## 10.4 PROTOCOL v1.0 — FROZEN (11 Dec 2026, before any test image is scored)

Everything above, plus:
- **Detectors (3):** RetinaFace-R50, SCRFD-10GF, YOLO5Face-m. Each at its own resolution;
  long side capped at 1024 px (WIDER) and 2048 px (DARK FACE, ChokePoint). YOLO5Face
  adopted on 11 Dec: our wrapper's outputs equal the repo script's within 0.09 AP points
  once the repo's padding offset is applied (notebook 11, C4); we use exact integer padding,
  which scores up to 0.32 points higher on WIDER Hard at 640 px (reported in the paper).
- **Arms (WIDER, all 14 conditions):** P0, P1, P2 (Real-ESRGAN x2/x4, fp16 as officially),
  P3 GFPGAN v1.4 and CodeFormer w 0.5 (fp32) on each detector's **own** candidates
  (score >= 0.05, at most 100), and the **oracle** arms P3o (only candidates with IoU >= 0.5
  to a scored face are restored; upper bound for H7, not a deployable method). On s2/s4
  lowlight, the same arms after Zero-DCE (LL_*).
- **Real data:** DARK FACE subset 600 images (148 val / 452 test; 1,218 / 3,901 faces; median
  face height 11.25 px), condition real_lowlight_s2 with the LL arms; ChokePoint condition
  real_s2 (AP50 only). Same arms as WIDER.
- **Later notebooks (designs fixed here):** CodeFormer w 0.2 and 0.8 on the 7 s4 conditions of
  WIDER test (H5); DifFace on <= 150 WIDER test images, one condition (s4_blur); H7 per §10.1
  fitted on WIDER val logs, committed, then applied to test and real data unchanged.
- **Sanity gate:** passed (identity within 0.0005 AP50 after the paste fix).
- **Compute (measured):** L4 at about 2.73 units/hour; WIDER about 15-20 s per image-condition
  with three detectors and oracle arms (re-measured by notebook 12's speed check). Expected
  total about 190-220 units for the core study: Colab (200 units) plus one 100-unit top-up
  or the lab GPU.
- **Runs:** notebook 12 (WIDER val, then test; sharded, resumable, no test metrics computed),
  notebook 13 (real data), 14 (w sweep, DifFace), 16 (analysis). Test metrics are computed
  only in notebook 16, after the H7 rule is committed.

## 10.5 Analysis details (fixed 12 Dec 2026, from validation logs only, before any test image is scored)

These fill in points that §6 and §10.1 left open. Written before the analysis notebook was
run on any data.
- **Operating threshold:** one score threshold per detector, tau_d = the lowest threshold at
  which P1 has at most **1.0 false positive per image**, pooled over the 200 WIDER val images
  and all 14 conditions. The same tau_d is used for every arm, condition and data set (test,
  DARK FACE, ChokePoint): recall, precision and FP per image at tau_d. A fixed threshold per
  detector is what a deployed system has, and it lets restoration-induced false positives
  show up instead of being absorbed by a new threshold.
- **Hallucination rate H (per arm, condition, detector):** among background candidates
  (IoU < 0.3 to every annotated face, ignored faces included) with s_U < tau_d, the share whose
  score after restoration s_R (highest P3 detection with IoU >= 0.5 to the candidate) is
  >= tau_d. Defined for the P3 and P3o arms. P0/P1/P2 are compared through FP per image.
- **Effective face size:** WIDER bins use box height / s (s = 2 or 4); DARK FACE and
  ChokePoint use the box height itself (no synthetic downscaling). AP75 is reported overall
  only; ChokePoint AP50 only (v0.6).
- **H7 for three detectors:** one rule per restorer (GFPGAN, CodeFormer w 0.5) x detector
  (RetinaFace, SCRFD, YOLO5Face), fitted on the non-Zero-DCE P3 arms of WIDER val, all 14
  conditions pooled. On LL_ arms the same rule is applied to the LL_ candidates.
- **H7 detection-level fusion, exact rule:** every detection (P1 and P3, original pixels) is
  assigned to the candidate whose box contains the detection's centre (if several, the one
  with the highest IoU); a detection assigned to a candidate with g = 1 is taken from P3, one
  assigned to a candidate with g = 0 or to no candidate is taken from P1.
- **Check of the fusion step (added before the analysis was run):** fusion with g = 1 for every
  candidate is compared with the real P3 run, and fusion with g = 1 only on true faces with the
  real P3o run (AP50 difference per condition and detector). Small differences mean the fusion is
  a fair stand-in for restoring only the selected faces; large ones are reported as a limitation.
- **H7 decision rule (§10.1):** supported if the logistic or the tree rule keeps >= 80% of the
  recall gain at tau_d of always-restore (P3) over never-restore (P1), with a lower H than P3,
  with paired bootstrap CIs on test. On validation the rules are in-sample (reported as such).
- **Validation is used for:** checking the logs for errors, tau_d, and fitting H7. Validation
  numbers appear in the paper only as clearly labelled validation results.

## 10.6 PROTOCOL v1.1 (12 Dec 2026): frozen H7 rules and real gated restoration; before any test image is processed

**Frozen from WIDER validation (notebook 16, 12 Dec):**
- Operating thresholds `configs/frozen/operating_thresholds_v1.json`
  (SHA-256 8db566671545f8c526e221f8f9d9a1953d9b721634a0292d0de744bb480d3bac):
  RetinaFace 0.1372, SCRFD 0.2305, YOLO5Face 0.1036.
- H7 rules `configs/frozen/h7_rules_v1.json`
  (SHA-256 f253225533b3da1a5a63cf9990e22cbed5ed74800c9b3469518fc9ac7c6e7bc6), fitted exactly as in
  §10.1 (logistic and depth-2 tree, 6 restorer x detector pairs, 12,715-81,942 labelled candidates each).

**Why v1.1.** The fusion check registered in §10.5 failed for some pairs. On validation, fusion with
g = 1 everywhere matches the real P3 run (|ΔAP50| mean 0.002, max 0.020), but fusion with g = 1 on
true faces is below the real P3o run by 0.008-0.154 AP50 on average per pair (max 0.263, SCRFD +
GFPGAN). When every candidate is restored, invented faces next to real faces change how the real
faces are detected, and fusion cannot remove that. So fusion is a biased (pessimistic) stand-in for
"restore only the selected faces".

**Change.** On WIDER test, DARK FACE and ChokePoint the logistic H7 rule is run as real gated
restoration: arms **P3g_gfpgan** and **P3g_codeformer_0.5** restore only the candidates the frozen
logistic rule selects (inputs computed in the pipeline exactly as for fitting), then detect. The
H7 decision rule of §10.1/§10.5 uses P3g. The tree rule and the fusion results are reported as
descriptive. Nothing else changes. No test image had been processed when this was decided.

**Validation observations (not results; recorded so they cannot be adjusted later).** P1 is a strong
baseline; P2 helps on s2 blur/noise and low light but not at s4 or under H.264; GFPGAN invents faces
very often (H 0.39-0.80 per detector, CodeFormer 0.04-0.25); P3o often beats P1 (e.g. SCRFD +
GFPGAN s4_blur 0.636 vs 0.541); the fitted logistic rules are close to never-restore in-sample; on
synthetic low light, bicubic and Zero-DCE lower AP while Real-ESRGAN raises it.

**Compute.** P3g adds roughly 20-25% to the test runs.

## 10.7 Notebook 14 details (13 Dec 2026; before it is run)

- **CodeFormer w sweep:** arms P3_codeformer_0.2 and P3_codeformer_0.8 (own candidates, fp32) on the
  7 s4 conditions of all 600 WIDER test images, 3 detectors; on s4_lowlight also after Zero-DCE
  (LL_), as for every arm. w = 0.5 comes from notebook 12; candidates are the same (same seeded
  degradation and detectors).
- **DifFace:** official code at commit 5c9ab801b2872544b221d4bfdeead7d430af4ed2 and release V1.0
  weights (SHA-256 recorded in `frcd/difface.py`), run unchanged in a separate process (its
  `utils`/`models` packages clash with YOLO5Face). Settings of the official aligned-face command:
  SwinIR estimator, DDIM 250 respaced steps from t = 100, eta 0.5, gamma 0, fp32. Seed per call =
  hash of the crops (same input gives the same output). Before any image, the wrapper must match the
  official script on one of DifFace's own example faces (PSNR > 35 dB).
- **DifFace images:** the 150 WIDER test images with the lowest `stable_seed('difface_subset_v1', id)`,
  condition s4_blur, arms P3_difface and P3o_difface (P3o added so DifFace has the same oracle
  comparison as GFPGAN and CodeFormer; it costs little). Compared with the other arms on the same
  150 images.

## 10.7a DifFace run details (16 Dec 2026; before any DifFace result exists)

The first speed check on Colab (L4) took 898 s for one image (about 37 h for the 150 images,
about 100 units): DifFace runs about 100 diffusion steps per 512x512 crop and P3 restores every
candidate (up to 100 per detector). The run was stopped before any image was saved. Changes, decided
before any DifFace output was looked at:
- **P3o_difface reuses P3's restored crops.** The true-face candidates are pasted with the very crops
  the P3_difface arm restored for the same image and detector, instead of a second, differently seeded
  diffusion run. Same procedure in expectation; P3 and P3o then differ only in which crops are pasted
  (cleaner for H5/H7), and the oracle costs no extra diffusion. GFPGAN/CodeFormer are deterministic
  and are not affected (`oracle_reuses_p3` is set only for DifFace).
- **Exact time estimate before the run:** crops per image are taken from the notebook 12 logs (same
  seeded degradation and detectors, checked on the timed image), times the measured seconds per crop
  on a typical image. The notebook stops before the real run if the estimate is above 16 h.
- Unchanged: fp32, official sampler settings, 150 images, s4_blur, the fidelity check (passed on
  16 Dec: wrapper and official script give identical images).

## 10.8 Test analysis plan (14 Dec 2026; written before any test metric is computed)

All comparisons are paired over the same images; 1,000 bootstrap resamples (seed 0) of images;
95% percentile CIs; two-sided bootstrap p-values; margin ±0.01 AP (§6). "Help" = CI entirely
above +0.01; "harm" = CI entirely below -0.01; otherwise "no practical difference". Restoration
arms R = {P2, P3_gfpgan, P3_codeformer_0.5}. Detectors: all three. Conditions: the 14 WIDER
conditions (600 test images).
- **H1** (family of 3 arms x 14 conditions x 3 detectors = 126 tests, Holm): ΔAP50(R - P0).
  Supported if no arm x detector shows Holm-significant "help" in all 14 conditions.
- **Size vs detail (main table; family D, 126 tests, Holm):** ΔAP50(R - P1), i.e. what the
  restorer adds beyond plain bicubic upscaling to the same size. Also ΔAP50(P1 - P0) (size alone).
- **H2:** per condition x detector where the CI of ΔAP50(P2 - P0) is above 0: share =
  ΔAP50(P1 - P0) / ΔAP50(P2 - P0) with bootstrap CI; "P1 captures most of the gain" if the share's
  CI lower bound >= 0.5. Other cells: "not applicable", counted.
- **H3:** ΔAP50(R - P0) and ΔAP50(R - P1) per effective-height bin (<8, 8-16, 16-32, >=32 px), Holm
  within each bin.
- **H4:** for each arm x detector, mean ΔAP50(R - P1) over the compression and low-light conditions
  (h264, lowlight at s2 and s4) minus the mean over the blur/downscale conditions (none, blur,
  motion at s2 and s4), bootstrap CI. Supported if the CI is below 0 for most of the 9 arm x
  detector pairs. ΔAP vs P1 is used because H4 is about the restoration step itself.
- **H5:** hallucination rate H (§10.5) of each P3 arm with bootstrap CI over images, and
  ΔFP/image (P3 - P1) at the operating thresholds. Trend in w (CodeFormer 0.2 / 0.5 / 0.8, s4
  conditions, notebook 14): paired CIs of H(0.2) - H(0.5) and H(0.5) - H(0.8); supported if both
  > 0 in most condition x detector cells.
- **H6:** needs image-quality metrics on restored images, which the runs did not save; a separate
  small quality notebook (PSNR/SSIM/LPIPS on face regions vs the original image, plus the
  negative-control patches of §6) will be specified and committed before it is run.
- **H7 (v1.1):** at the operating threshold, recall share = (R(P3g) - R(P1)) / (R(P3) - R(P1)) and
  ΔH = H(P3g) - H(P3), bootstrap CIs, per restorer x condition x detector. Applicable where the
  CI of R(P3) - R(P1) is above 0. Supported if, in most applicable cells, the share's CI lower
  bound >= 0.8 and the CI of ΔH is below 0. Also reported: AP50 of P3g vs P1, P3, P3o, and the
  fusion (logistic, tree) results as descriptive.
- **Real data:** the same ΔAP tables (DARK FACE with LL arms and size bins by box height;
  ChokePoint AP50 only), descriptive, no refitting of anything.
- **Bootstrap AP with resampling weights:** a resample is a vector of image multiplicities; AP is
  computed with weighted cumulative TP/FP. With all weights 1 it equals our AP exactly (tested).
- **Timing:** median ms per image per arm from the logs (GPU recorded per run).

## 10.9 Plan after the first test analysis (15 Dec 2026; before any item below touches test images)

Written after notebook 16b (test results of §10.8). Nothing in §10.4-10.8 changes, and no frozen
file is refitted. Items A and B are **post-hoc**: they were added after the test results were
seen, and the paper reports them as robustness checks added after the main analysis. E1-E3 were
planned before any test run (§10.3); their exact designs are fixed here, before they touch test
images. Every new rule or threshold is frozen into `configs/frozen/` (with SHA-256) before it is
applied to test data.

**A. Off-the-shelf restoration pipelines, arms P4 (post-hoc).** Answers the objection that face
restoration was applied in an unusual way (on the detector's own candidates). P4_gfpgan: the
official GFPGAN v1.4 whole-image pipeline (`GFPGANer`, its own facexlib RetinaFace face finder,
upscale = s, background by Real-ESRGAN x2plus as in the official script, other options at the
script defaults). P4_codeformer: the official CodeFormer script settings (w = 0.5, face finder
retinaface_resnet50, background Real-ESRGAN x2plus, face_upsample off, other options default).
The restored image does not depend on the detector, so it is computed once and given to all three
detectors. Data: WIDER test (14 conditions; LL_ after Zero-DCE on low-light conditions), ChokePoint
real_s2 and real_s4, DARK FACE. Analysis: ΔAP50 vs P1 and vs P2, own Holm family
(2 arms x 14 conditions x 3 detectors = 84 tests), plus FP/image at the frozen thresholds.

**B. ChokePoint at x4, condition real_s4 (post-hoc).** At real_s2 almost every arm reaches
AP50 ≈ 1, so differences cannot show. Each ChokePoint test frame is downscaled x4
(cv2.INTER_AREA), nothing else; all real_s2 arms run with s = 4 (P0, P1, P2 with Real-ESRGAN x4,
P3, P3o, P3g, P4); frozen thresholds and rules unchanged; size bins by box height / 4; AP50 only,
bootstrap as for real_s2. DARK FACE is not shrunk (median face height is already 11 px).

**C. Notebook 15: image quality (H6), negative control, low-light realism.**
- Images: 100 WIDER test images (lowest `stable_seed('quality_subset_v1', id)`), all 14
  conditions; arms P1, P2, P3_gfpgan, P3_codeformer_0.5 (per detector, as in the main runs), P4.
- Metrics against the original image: PSNR, SSIM, LPIPS (AlexNet) on the scored face boxes
  (enlarged x1.2, faces >= 8 px effective height) and on the whole image. NIQE on DARK FACE and
  ChokePoint outputs (no reference there).
- H6 (§7): per detector, Spearman rho over the arm x condition cells between mean face-region
  quality and ΔAP50(arm - P1) of the full 600-image test run. Supported if |rho| < 0.5 for most
  of the 3 metrics x 3 detectors; bootstrap CIs over cells reported.
- Negative control (§6): 600 random background boxes (IoU 0 with every face, ignored faces
  included; height 16-64 px on the bicubic image; one per image-condition at s4, seeded) are
  restored with a canonical five-point face template as landmarks; hit rate = share where the
  detector then scores >= its frozen threshold at that box (IoU >= 0.5).
- Low-light realism (descriptive): mean luminance and estimated noise sigma
  (skimage `estimate_sigma`) of our s2_lowlight / s4_lowlight images vs DARK FACE test images.

**D. E1 invented-face check (no training, computed from logs).** Arm P3e1 (and the same filter
on P3g, P4 and P3e): a detection of a restored image is kept only if a P1 detection with IoU >= 0.5
(original-image coordinates) has score >= f; otherwise it is removed. f per restorer x detector
is chosen on WIDER val (non-LL P3 arms, 14 conditions pooled) from {0.02, 0.05, 0.1, 0.2, 0.3, 0.5}
by the highest mean AP50 (ties: smaller f), frozen to `configs/frozen/e1_floors_v1.json`. Landmark
agreement is not used (the logs keep boxes and scores only). E1 can only remove detections:
expected effect is fewer invented faces, never more recall than P3.

**E. E2 degradation-aware fine-tuning.**
- Detectors: RetinaFace-R50 (facexlib network = Pytorch_Retinaface; that repo's MultiBox loss)
  and YOLO5Face-m (pinned clibdev commit, its `train.py`). SCRFD-10GF is fine-tuned only if its
  official training stack (mmdet 2.x, mmcv-full 1.x) installs on Colab within one 2-hour
  attempt; otherwise not, stated as a limitation (we use its released ONNX weights).
- Training data: WIDER FACE **train** only (12,880 images). Built once (notebook 18a, CPU):
  per image, with probability 0.15 clean, otherwise one of the 14 conditions uniformly
  (seed `stable_seed('e2_train_v1', id)`), degraded with `frcd.degrade` and bicubic-upscaled x s
  back to the original size (the P1 input form); saved as JPEG quality 95. Boxes = WIDER train labels.
- Training: from the same pretrained weights; each repo's fine-tuning defaults with learning rate
  0.1 x its from-scratch value; seed 0; number of epochs = what fits about 4 L4-hours per
  detector, fixed from a speed check before any evaluation; the last checkpoint is used (no
  checkpoint selection on val or test).
- Evaluation: arm E2 = fine-tuned detector on the P1 input (LL_E2 after Zero-DCE on low-light
  conditions). Operating threshold of each fine-tuned detector by the §10.5 rule on WIDER val.
  WIDER test (14 conditions), ChokePoint real_s2/real_s4, DARK FACE. Main comparisons: E2 vs P1
  (same input, pretrained vs fine-tuned) and E2 vs P2, P3, P3o; own Holm family.

**F. E3 learned restore-or-not gate.**
- Label: true face (IoU >= 0.5 to a WIDER face) = 1, background (IoU < 0.3 to every face,
  ignored included) = 0, others left out. This differs from the H7 label ("did restoring help")
  because the oracle results show that restoring true faces is what gives the gain, and the H7
  label would need restoration of every training candidate.
- Training data: candidates (score >= 0.05, at most 100) of each pretrained detector on the E2
  training images (WIDER train only). Model: one small CNN per detector (3 conv blocks of
  16/32/64 channels + global pooling) on the RGB candidate crop (box x1.5, resized to 32x32),
  joined with the three H7 inputs (log h, s_U, blur); class-balanced loss, Adam, 10 epochs,
  seed 0, last checkpoint.
- Threshold: on WIDER val candidates (non-LL, 14 conditions), the highest threshold at which at
  least 90% of true-face candidates are selected. Weights + thresholds frozen to
  `configs/frozen/e3_gate_v1.json` before test.
- Arms P3e_gfpgan and P3e_codeformer_0.5: restore only the candidates the gate selects, then
  detect (exactly as P3g). WIDER test 14 conditions (+LL_), ChokePoint real_s2/real_s4, DARK FACE.
- Analysis: the H7 rule of §10.8 applied to P3e (recall share vs P3, ΔH), AP50 vs P1, P3g, P3o;
  val AUC of E3 vs the logistic H7 inputs for the true-face label (descriptive); P3e + E1 (descriptive).

**G. Considered and not added.** UFDD (real weather/blur degradations, web photos rather than
CCTV) and a second ChokePoint annotator (agreement already measured, F1 0.98): time and scope.
No new large restoration or detection network (§10.3).

**H. Final analysis (notebook 16c)** = §10.8 unchanged, plus families for P4 (A), E2 (E), P3e (F),
E1 (D) and real_s4 (B); Holm within each new family; post-hoc items labelled.

**Compute (estimate, to be replaced by each notebook's speed check):** about 30-35 L4-hours beyond
DifFace (P4 + real_s4 about 10 h, quality about 3-4 h, E2 about 10 h, E3 about 8 h, figures < 1 h).

**10.9 A/B implementation details (16 Dec 2026, before notebook 20 is run).**
- P4 copies the steps of GFPGAN's official `GFPGANer.enhance` (gfpgan 1.3.8): facexlib
  `FaceRestoreHelper(upscale=s, face_size=512, crop_ratio=(1,1), det_model='retinaface_resnet50',
  use_parse=True)`, `get_face_landmarks_5(only_center_face=False, eye_dist_threshold=5)` (facexlib
  keeps faces with score >= 0.97), `align_warp_face`, restorer on each crop, background
  `RealESRGANer.enhance(img, outscale=s)` with x2plus (tile 400, pad 10, fp16; Lanczos resize when
  s = 4), `get_inverse_affine`, `paste_faces_to_input_image`. The **same helper is used for CodeFormer**
  (w = 0.5; CodeFormer's own script uses a fork of this helper), so P4_gfpgan and P4_codeformer differ
  only in the restorer. GFPGAN keeps its official random noise; the random state is seeded from the
  input image (repeatable). Networks are our vendored copies with the official weights.
- The x4 ChokePoint condition is named `real_down4_s4` (frame shrunk 4 times with INTER_AREA, then s = 4).
- Notebook 20 checks before saving anything: P4 restores at least one face on a ChokePoint frame, and
  P1 detections on one WIDER image equal notebook 12's (same data and code).
- Observation from a CPU test (not a result): on small faces the helper finds few faces (score 0.97,
  eyes >= 5 px), so P4 is then close to Real-ESRGAN x2 upscaling of the whole image.

**10.9 C implementation details (17 Dec 2026, before notebook 15 is run).**
- Subsets: WIDER `stable_seed('quality_subset_v1', id)` lowest 100 test ids; real data
  `stable_seed('quality_real_v1', id)` lowest 100 DARK FACE and 100 ChokePoint test images.
- Arms scored: P1, P2, P3_gfpgan, P3_codeformer_0.5 (per detector), P4_gfpgan, P4_codeformer.
  Each output is resized (bicubic) to the original size. Face PSNR/SSIM on the native crop, face LPIPS
  on crops resized to 64x64, whole-image SSIM at a 1024 px long side, whole-image LPIPS at 512.
- H6 uses P2 and P3 (their AP50 changes vs P1 exist from 16b); P4 is added in 16c.
- Negative control: one background box per image for each of the 7 s4 conditions (700 boxes; §10.9 C
  said 600, an arithmetic slip), seeded by `stable_seed('negctrl_v1', id, cond)`; hit = a detection
  with IoU >= 0.5 and score >= the frozen operating threshold. The same box without restoration is
  scored as the baseline.
- **No-reference metric: BRISQUE (piq) instead of NIQE.** pyiqa (NIQE) installs many packages that
  could change the Colab environment; piq needs only torchvision. Images at a 1024 px long side;
  DARK FACE also with Zero-DCE (LL_) arms.
- Low-light realism: mean luma (Y of YCrCb) and `estimate_sigma` (at a 512 px long side) of our
  s2/s4_lowlight images vs 100 DARK FACE test images.

**10.9 F1: E3 gate implementation details (18 Dec 2026, notebook 19a, before any gate is trained).**
- Run before the 21 Dec meeting because the E3 design is already committed (§10.9 F, 15 Dec) and uses
  WIDER train + val only; GRV (§10.10) uses this gate unchanged. If the design changes on 21 Dec, the gate is
  retrained and both versions are reported.
- Candidates: for each pretrained detector, the P3 rule on the P1 image (detect at score >= 0.02, keep
  >= 0.05, at most 100, highest first; `gate.candidates`), on all 12,880 images of the 18a shards (clean ones
  included; P1 form = bicubic x s of the stored image). 19a first checks on a WIDER val image that its
  candidates and blur values equal notebook 12's logged P3 candidates.
- Labels: `analysis.candidate_kind` with the WIDER train boxes mapped to the P1 image; invalid-flagged
  boxes are the ignored faces. Face = IoU >= 0.5 to a non-ignored face (and not >= 0.5 to an ignored one);
  background = IoU < 0.3 to every box; others left out of training.
- Inputs: RGB crop of the box enlarged 1.5 x around its centre (outside the image: black), resized to
  32 x 32 with INTER_AREA, scaled to [-0.5, 0.5]; log box height (P1 pixels), P1 score, blur (H7 blur),
  standardised with the training mean and std of that detector.
- Network: 3 blocks (3x3 conv, batch norm, ReLU, 2x2 max pool) of 16/32/64 channels, global average
  pooling, concatenated with the 3 inputs, Linear 67 -> 32, ReLU, Linear 32 -> 1.
- Training: BCE with positive weight n_bg / n_face, Adam lr 1e-3, batch 512, 10 epochs, seed 0
  (deterministic cuDNN), no augmentation, last epoch kept. In-sample train AUC printed as a sanity check.
- Threshold: WIDER val (200 images x 14 conditions), non-LL P1 candidates labelled with the val ground
  truth (Hard-list rule): the highest t with at least 90% of true-face candidates at p >= t. The same
  threshold is used for LL_ candidates in P3e/GRV. Val AUC (face vs background), the share of background
  candidates selected, and every val candidate with its gate probability are saved (descriptive; the
  comparison with the H7 logistic inputs is done in 16c).
- Frozen: `outputs/e3_v1/e3_gate_v1.json` (thresholds, SHA-256 of each `gate_<det>.pt`, training facts),
  copied to `configs/frozen/` before any test image goes through a gate.
- **Check fix (18 Dec, 19:15, before any training).** The first 19a start stopped at its check: candidates
  equal to notebook 12 for YOLO5Face, not for RetinaFace and SCRFD. Cause: notebook 12's **val** run for those
  two detectors was on a **Tesla T4** (run_info.jsonl), 19a runs on an L4; the L4 computes convolutions in
  TF32 (PyTorch and ONNX Runtime defaults), the T4 cannot, so scores and boxes differ by rounding and a
  candidate near the 0.05 cut can appear or not. Not a code difference: notebook 12's **test** run and 18c ran
  on L4 and 18c / notebook 20 reproduced them exactly. The check now compares with a WIDER *test* image of
  notebook 12 (detection logs only, nothing scored; as in 18c and notebook 20) and prints the val-image
  difference for information. Same change in 19b's check 1. Consequence recorded: the operating thresholds
  and H7 rules of §10.5/10.6 come from T4 val logs and are applied to L4 test logs; the gate thresholds
  (19a) and verify models (19b, P1/P3e parts) come from L4 val outputs; the V-P3 / V-P3o verify models use the
  T4 val P3 / P3o detections (no rerun). The size of the T4-L4 difference is reported from the info lines.
- **19a run (18 Dec, L4, about 0.9 h; commit 931bc12).** Check passed (L4 test logs identical). T4-L4 info on
  the val image: same candidate counts (2 / 46 / 2), largest score difference 0.0000 / 0.0002 / 0.0000.
  Training candidates (labelled face / background / left out): RetinaFace 64,037 / 34,311 / 9,005;
  SCRFD 72,376 / 324,630 / 36,959; YOLO5Face 63,153 / 24,095 / 6,622. In-sample train AUC 0.946 / 0.970 /
  0.948. Val (descriptive): thresholds 0.3041 / 0.2084 / 0.2125, faces selected 0.900, background selected
  0.205 / 0.126 / 0.232, AUC 0.934 / 0.957 / 0.932. Frozen file copied to `configs/frozen/e3_gate_v1.json`.

**10.9 E2: E2 implementation details (18 Dec 2026, before any E2 result).**
Notebook 18b (`tools/kaggle/run_e2.py`, repo commit logged in each run).
- **Platform and budget: Colab L4, one detector per session, 4 L4-hours of training each** (as
  committed in §10.9 E). The number of epochs is fixed by a speed check before training (formulas
  below); the last checkpoint is used; every finished epoch is saved on Drive (`outputs/e2_v1/`).
  Safety stops (never reached in a normal run): RetinaFace stops at an epoch boundary after
  1.1 x budget (constant learning rate, so harmless); the session stops a trainer at budget + 1.5 h
  and keeps its last saved epoch. Either case is recorded in the run summary.
- **Training data: the notebook 18a shards on Drive** (exactly the committed data). Each training
  image is the P1 form (bicubic x s of the stored image; clean images unchanged), written once per
  session as lossless PNG (`frcd.e2train.build_shard`; identical to rebuilding, tested); md5 of
  every stored image in `e2_train_manifest.csv`. Faces: WIDER train boxes not flagged invalid,
  mapped to the P1 image, clipped, >= 1 px wide and high, duplicates removed; images left
  without a face are not used (Pytorch_Retinaface cannot train on them). No landmarks: both repos
  mask the landmark loss for faces marked -1.
- **Kaggle attempt (18 Dec, not used).** We first started both trainers at once on Kaggle (2 x T4,
  9 T4-hours each, data rebuilt there). RetinaFace stopped at the start with an error in our code
  (negative random seed for the data-loading workers in the speed check; the CPU dry run had used no
  worker processes). The run was abandoned and nothing from it is used. Fix: worker seed
  1000 x (epoch + 1) + worker; the dry runs now use worker processes. Kaggle is not used further.
- **RetinaFace:** the loop of Pytorch_Retinaface `train.py` (commit b984b4b7): its dataset,
  `preproc` (840 px), MultiBoxLoss(2, 0.35, True, 0, True, 7, 0.35, False), PriorBox,
  loss = 2 loc + conf + landmark, SGD momentum 0.9, weight decay 5e-4, no warm-up; network
  identical to facexlib's (same 456 tensors, outputs equal, checked 18 Dec), started from the
  facexlib weights our detector uses (SHA-256 6d1de9c2...). Learning rate 1e-4 (0.1 x 1e-3),
  constant (the repo's decay epochs 70/90 are not reached). Batch 8 on one GPU (halved, before
  training, only if the speed check runs out of memory). Seed 0. Epochs = floor(4 h /
  (seconds per iteration over 120 timed iterations after 5 warm-up ones x iterations per epoch));
  the weights are reloaded after the check.
- **YOLO5Face:** the repo's `train.py` (pinned commit) with `hyp.finetune.yaml` + `landmark: 0.005`
  (from hyp.scratch.yaml; the fine-tune file lacks the key the loss needs), image size 800,
  batch 16 (8 if 16 runs out of memory in the speed check), `--noautoanchor` (keep the released
  anchors), `--notest`. Its seed is the repo's own (2). Three changes, all to make the run
  possible, none to the method: (1) the start file is the released model with its old training
  state removed (epoch 118 -> -1, optimizer state dropped; the repo's own `strip_optimizer` form),
  otherwise train.py adds our epochs to 118 and restores an old optimizer; (2) the fork saves
  checkpoints only after epoch 20 (`and epoch > 20`); that condition is removed so the last
  epoch is always saved; (3) environment: torch.load with weights_only=False, W&B blocked (train.py
  then runs with wandb = None), the label pair plot skipped, and `np.trapz` pointed at
  `np.trapezoid` (NumPy >= 2.4 removed the old name; the repo's AP code uses it). Two YOLO5Face
  starts on 18 Dec stopped in the speed check, before any training: at 13:50 on the missing
  np.trapz; at 14:10 because wandb, pre-installed on Colab, read a batch picture that was still
  being written to Drive (WANDB_MODE=disabled did not prevent this). Both fixed, retested with
  wandb installed and on real face images; then rerun. Epochs = floor(4 h / (seconds per image in a one-epoch run on 1,000
  training images x training images)); the check run includes start-up time, so it errs short.
- **SCRFD:** one attempt (at most 2 hours) to install its training stack on Colab; if it fails,
  SCRFD has no E2 arm (limitation, as committed).
- **Checks done before the run (18 Dec):** CPU dry runs of the whole script and of the notebook's
  own cells on fake images and a fake 18a shard (both trainers to the end with 2 data-loading
  workers, checkpoints written, fine-tuned RetinaFace loads into our detector with all keys); the YOLO5Face repo's end-of-run AP code run on real face images
  (mAP computed; this path was not reached with the fake images); label formats checked on a real face image with the
  released models (RetinaFace loss 0.05 loc / 0.23 conf with our label vs 4.1 / 12.8 with a
  shifted label; YOLO5Face 0.0085 vs 0.034); unit tests `tests/test_e2train.py`.
- Evaluation (18c, Colab) unchanged from §10.9 E.
- **Training runs (18 Dec, facts only; no evaluation yet).** RetinaFace: 12 of 12 planned epochs,
  3.8 L4-hours, batch 8, 0.699 s per iteration, peak memory 19.5 GB; weights
  `run_retinaface/retinaface/retinaface_e2_last.pth`, SHA-256 b503db7a.... YOLO5Face: 9 of 9 planned
  epochs, 1.43 L4-hours of training (1.6 h session), batch 16; weights `run_yolo5face/yolo5face/train/weights/last.pt`
  (43 MB: train.py removes the optimizer state and stores half precision at the end), SHA-256 25be281b....
  The YOLO5Face speed check (115 s for one epoch of 1,000 images, start-up included) predicted
  24.7 min per epoch; the real epochs took about 9.5 min, so YOLO5Face used about 1.4 of its 4 hours.
  As committed, the epoch count from the speed check stands (no rerun, no extra epochs); reported as is.
  Both runs used the same 12,876 training images with 156,991 faces.

**10.9 E2 evaluation details (18 Dec 2026, notebook 18c, before any E2 detection is computed).**
- Detectors `retinaface_r50_e2` and `yolo5face_m_e2` are the 18b weights loaded into our own detector
  classes (`detectors.build_e2_detector`): RetinaFace state_dict with strict keys over the facexlib
  network; YOLO5Face checkpoint via the pinned repo code. Loading is refused unless the run summary shows
  all planned epochs finished and the file has the SHA-256 in that summary. Same input rules as the
  pretrained detectors (no internal upscaling, long side capped at 1024 px for WIDER, 2048 px for real data,
  score >= 0.02 logged, same NMS).
- Arms: `P1|<det>_e2` and, on low-light conditions, `LL_P1|<det>_e2` (Zero-DCE first). Logged by the same
  pipeline code as notebooks 12/13/20, under tags `wider_val_e2`, `wider_test_e2`, `chokepoint_test_e2`,
  `darkface_test_e2`.
- ChokePoint conditions: `real_s2` and `real_down4_s4`. §10.9 E wrote "real_s4"; the x4 ChokePoint
  condition was later named `real_down4_s4` (§10.9 B), so this is the same condition. ChokePoint x8 has
  no E2 arm (not committed).
- Operating thresholds of the E2 detectors: §10.5 rule (1.0 false positive per image) on the pooled
  WIDER **val** P1 records of the 14 conditions, computed in 18c only once all val logs are complete;
  saved to `analysis_v1/val/operating_thresholds_e2_v1.json` and frozen in `configs/frozen/` before
  notebook 16c scores any test image. 18c computes no test metric.
- Checks before any image is saved: the pretrained RetinaFace and YOLO5Face, run with 18c's code, give
  exactly notebook 12's P1 detections on a WIDER test image (so only the weights differ); the E2 detections
  differ from the pretrained ones; each E2 detector scores >= 0.5 on the largest face of a clean WIDER val
  image (s2_none), a sanity check of loading only.
- **18c run (18 Dec, 0.8 L4-hours):** both checks passed; 12,658 of 12,658 image-conditions saved, 0 errors.
  E2 operating thresholds (val only): RetinaFace-E2 0.2731, YOLO5Face-E2 0.2801, frozen in
  `configs/frozen/operating_thresholds_e2_v1.json` before any test image is scored (16c).

## 10.10 Proposed method GRV, test-B and the last runs (18 Dec 2026; frozen before notebook 19b, before any GRV output exists)

Frozen now instead of after the 21 Dec meeting (the meeting is a progress report; the design is not
decided there). Nothing below has touched a test image. Everything is fitted on WIDER train (gate)
or WIDER val (thresholds, verify); test-A (the 600 test images) and test-B (below) are only scored.

**A. GRV = Gate -> Restore -> Verify** (per pretrained detector d and restorer r in {GFPGAN, CodeFormer w 0.5}).
1. *Gate:* the frozen E3 gate of d (§10.9 F1) gives p_gate for each P3 candidate; selected = p_gate >= its
   frozen threshold (same threshold on LL_ candidates).
2. *Restore (arm P3e_r):* exactly P3g with the E3 selection: the selected candidates are aligned with
   d's landmarks, restored with r, pasted back; d detects again on the whole image.
3. *Verify:* each final detection gets a new score from a logistic regression (per d x r) on four
   standardised inputs: logit of its score (clipped to [0.02, 0.999]); logit of the matched bicubic score
   (highest P1 detection score with IoU >= 0.5 to it, 0.02 if none); p_gate of the candidate with the
   highest IoU to it if that IoU >= 0.5, else 0; log of its height in P1-image pixels. Label for fitting:
   1 if IoU >= 0.5 with a scored (non-ignored) face, excluded if it overlaps only an ignored face by
   >= 0.5, else 0. sklearn LogisticRegression (lbfgs, C = 1, max_iter 1000, no class weights: only the
   ranking and calibration matter for AP), fitted on WIDER val, 14 conditions pooled, non-LL outputs,
   all logged detections (score >= 0.02). Boxes are unchanged; only scores change. Applied unchanged to
   LL_ arms, test-A, test-B, ChokePoint and DARK FACE.
4. *Operating threshold* of every verified arm: the §10.5 rule (1.0 FP/image) on its own val outputs.

**B. Ablation, a 4 x 2 factorial** (restoration mode x verify), each verify model fitted the same way on
its own val outputs: none (P1) / gated (P3e) / all candidates (P3) / oracle (P3o) x without / with verify.
Names: P1, P3e, P3, P3o; V-P1 ("gate-only": no restoration; the 3 inputs other than the bicubic score,
which equals the score), GRV (= V-P3e), V-P3 ("no gate"), V-P3o (upper bound). P3g and E1 stay as
before. All verified arms are computed from the logs (re-scoring only; no GPU).

**C. Hypotheses** (§10.8 conventions: paired bootstrap 1,000 resamples, seed 0, 95% CIs, margin
±0.01 AP50, help / harm / no practical difference; Holm within each family of 6 detector x restorer
pairs x 14 conditions = 84 tests). Primary: test-A. Replication: test-B. A hypothesis is *confirmed* if
supported on both.
- **G1 (better than restoring everything):** ΔAP50(GRV - P3). Supported if no Holm-significant harm in
  any of the 84 cells and help in at least half of them.
- **G2 (safe):** ΔAP50(GRV - P1). Supported for a pair if Holm-significant harm in at most 2 of its 14
  conditions; reported per pair; supported overall if it holds for at least 5 of the 6 pairs.
- **G3 (uses the oracle gap):** cells where the CI of ΔAP50(P3o - P1) is above +0.01; share =
  ΔAP50(GRV - P1) / ΔAP50(P3o - P1) with bootstrap CI. Supported if the share's point estimate is
  >= 0.5 in most applicable cells (CIs reported); "not applicable" cells counted.
- **G4 (restoration matters, not only re-scoring):** same applicable cells; ΔAP50(GRV - V-P1).
  Supported if "help" in most applicable cells.
- **G5 (fewer invented faces):** H_arm = share of background candidates (§10.5) with s_U < tau_P1 whose
  best matching detection (IoU >= 0.5) in the arm scores >= tau_arm (tau_arm = the arm's operating
  threshold; for P3, tau_P1 as in §10.5). Supported if the CI of H(GRV) - H(P3) is below 0 and
  ΔFP/image (GRV - P3) at the operating thresholds is below 0 in most cells.
- **Latency:** median ms per image of P1, P3, P3e and GRV (gate + restore + detect + verify), per GPU.
- Real data (ChokePoint s2, x4, x8; DARK FACE with LL): the same tables, descriptive.

**D. GRV on the fine-tuned detectors (transfer).** retinaface_r50_e2 and yolo5face_m_e2 use the gate of
their pretrained version (weights and threshold unchanged); P3e as above with their own candidates; the
verify model is refitted on their WIDER val P3e outputs (their score scale differs). Arms E2-P1, E2-P3e,
E2-GRV; descriptive (no Holm family). SCRFD has no E2 version unless §10.9 E allows it.

**E. Runs.**
- *19b (L4):* WIDER val 200 x 14, non-LL, arms P1, P3e_gfpgan, P3e_codeformer_0.5 for the 3 pretrained
  and the 2 E2 detectors, gate probabilities of every candidate logged; checks: P1 identical to notebook 12
  (pretrained) and 18c (E2), gate probabilities identical to 19a's val table. Then (CPU, same notebook)
  every verify model of A/B/D is fitted on val and frozen as `grv_v1.json` (+ operating thresholds of every
  verified arm), copied to `configs/frozen/` before 19c.
- *19c (L4):* test-A WIDER 600 x 14 (LL_ on low light), ChokePoint real_s2 and real_down4_s4, DARK FACE
  (LL_): P3e arms for the 5 detectors with gate probabilities. **ChokePoint x8** (`real_down8_s4`, post-hoc
  label, decided 18 Dec before any x8 result: frame shrunk 8 times, then s = 4, the largest scale of the
  study and of our Real-ESRGAN models): every arm (P0-P3g, P4, P3e) for the 3 pretrained detectors and
  P1 + P3e for the 2 E2 detectors.
- *21 test-B (L4, resumable):* WIDER val images not among the 800 of `wider_subset_v2`, chosen with
  `select_wider_subset` (same eligibility and face-size strata, records after the Hard-list rule), seed
  `stable_seed('testB_v1')`, n = 600, no val split. 14 conditions (LL_ on low light). Arms: P0, P1, P2,
  P3_gfpgan, P3_codeformer_0.5, P3o_x2, P3e_x2 for the 3 pretrained detectors; E2-P1 (+LL_P1) for the 2 E2
  detectors. P3o and P3e paste the crops already restored for P3 in the same image (identical inputs; the
  reuse rule of §10.7a, now for all restorers). Compute rule fixed now: if the notebook's speed check
  (before any test-B image is saved) estimates more than 24 L4-hours, n = 400 (same function and seed).
  P3g, P4 and DifFace are not run on test-B.
- *16c:* everything above plus §10.8 / §10.9 H; test-B reported separately (never pooled with test-A).
- **19c check fix (19 Dec, 11:30, before any 19c image was saved).** The first 19c start stopped at check 1
  (same image as 19b, compared with 19b's log line). P1 and the gate are deterministic; the restored images
  are not bit-identical between two runs (cuDNN chooses convolution algorithms at run time), so P3e boxes can
  move by fractions of a pixel, beyond the 0.01 tolerance used. Check 1 now prints its parts separately: P1
  identical, gate probabilities identical, restored counts identical, and P3e detections matched with
  `checks.similar` (every box with score >= 0.3 has a partner with IoU >= 0.9 and score within 0.02).
  Notebook 21's P3o-reuse check uses the same rule. Nothing about the runs or the analysis changes.
- **Second 19c start (19 Dec, 11:55) also stopped, now at the P1 part:** P1 (no restoration) itself differed
  from 19b for all five detectors, and so did some gate probabilities. P1 is deterministic within one software
  environment (19a/19b reproduced notebook 12's L4 test logs exactly on 18 Dec), so the Colab runtime's software
  changed between the 18 Dec sessions and 19 Dec (PyTorch / cuDNN build), which changes rounding. Decision:
  checks across sessions verify the pipeline, not bit identity. 19c and 21 now print the environment and assert
  only that P1 matches the earlier run closely (boxes >= 0.3: IoU >= 0.8, score within 0.05); gate probabilities,
  restored counts and P3e / P3o agreement are printed for information. Consequence recorded for the paper:
  arms computed in different sessions can differ by rounding; every paired comparison of GRV (P3e and its P1)
  uses detections from the same 19c / 21 session; P3 / P3o of test-A come from notebook 12.
- **19c run 1 (19-20 Dec, L4, 16.7 h, 0 errors): Drive lost written lines.** WIDER test 14 x 600 and ChokePoint
  s2 / x4 complete; ChokePoint x8 showed 503/503 when its job ended but only 132 lines remained on Drive at the
  end of the session (the Drive copy of that file was last modified 5 minutes into the job), and DARK FACE ended
  at 450/452 after two redo passes. Cause: many small appends to one large file on the Drive mount; Drive kept an
  older copy of the file. Fix (before rerunning anything): `study.run_shard` writes every 20 images to a NEW chunk
  file (`<shard>_c<time>_<k>.jsonl`, temporary name then rename) and never appends to a file after writing it;
  resume and analysis read the main file plus all chunks (last record wins). The missing x8 / DARK FACE images are
  rerun with the same code and settings (19c run 2). 16c checks every image-condition before scoring.
- **19b run (18-19 Dec, L4, about 4 h incl. fitting; commit 931bc12):** both checks passed; 2,800 of 2,800 val
  image-conditions; 25 verify models frozen (`configs/frozen/grv_v1.json`) before 19c. Fact for the transfer
  test: the fine-tuned detectors log far more low-score detections (verify fitting rows: RetinaFace-E2 about
  1.1-1.4 M vs 28 k for RetinaFace) and their gate selects more candidates (24 vs 2 on the check image).
- *Notebook 21 details (18 Dec, before any test-B image):* the face-size quartile bins of `select_wider_subset`
  are computed on the remaining pool (WIDER val minus the 800); the manifest is saved as
  `manifests/wider_testB_v1_n<N>.csv` and the size decision as `manifests/wider_testB_size.json` (written once,
  at the first speed check, before any test-B image is saved). Checks before saving: P1 on a test-A image
  identical to notebook 12 / 18c; P3o with reused P3 crops equal to notebook 12's P3o (boxes with score >= 0.1,
  tolerance 0.01: restored images can differ by GPU rounding). Order: the fine-tuned detectors' P1 first, then
  the pretrained arms; at most 22 h per session, resumable.

**10.10 G. Compute budget amendment (20 Dec 2026, 13:45; before any test-B image was processed).**
- *How it arose (recorded honestly):* commit 7b09743 (the chunk-file fix) also carried edits to the 19c and 21
  notebook builders that had not been reviewed: (i) 19c: the fine-tuned detectors removed from the DARK FACE and
  WIDER jobs; (ii) 21: a new test-B size rule. They were not in this file. 19c run 1 (all of WIDER and 450 DARK FACE
  images) ran with the earlier version (fine-tuned detectors included, as §10.10 E says); only 19c run 2 used the
  edited builder. Change (i) is reverted (19c builder = what ran). Run 2 redid 2 DARK FACE images with the
  pretrained detectors only, so the fine-tuned detectors' DARK FACE transfer results cover 450 of 452 images
  (descriptive; reported with n = 450).
- *Test-B size (adopted now, on compute grounds only, before any test-B image):* the largest of 600 / 400 / 300 /
  200 images whose first speed-check estimate is at most 16 L4-hours. The speed check estimated 20.4 L4-hours for
  600 images (about 56 Colab units; about 40 remain), so test-B uses **n = 400** (same function and seed). This
  replaces the 24-hour rule of §10.10 E. No test-B detection existed when this was decided.

**10.10 H. Notebooks 16c / 16d details (22 Dec 2026; written before 16c scores any test image).**
- *Check before scoring (must pass).* 16c first re-derives all 30 frozen operating thresholds (3 pretrained
  from notebook 12's val logs, 2 fine-tuned from 18c's, 25 verify models from 19b's val logs) through its own
  merge and re-scoring code, and stops if any differs by more than 1e-9. This tests the log reading, the arm
  naming, the gate-probability and candidate matching and the verify features on real logs before any test
  image is scored.
- *E1 floors (§10.9 D).* `configs/frozen/e1_floors_v1.json` was never made. 16c chooses the floors on WIDER
  **val** only (notebook 12's `wider_val` logs, 200 images x 14 conditions, non-LL P3 arms, rule of §10.9 D) and
  saves them (`analysis_v1/final/e1_floors_v1.json`) before any test cell runs; a rerun must reproduce them. A
  detection is kept only if a P1 detection with IoU >= 0.5 really exists and scores >= f (an unmatched detection is
  removed even at f = 0.02). E1 family: E1-P3 vs P3 and vs P1 (Holm); E1 on P3g, P3e, P4: descriptive. P3e is
  filtered with the P1 of its own session.
- *Which P1.* On test-A, GRV, V-P1 and P3e are compared with the P1 of the same 19c session (P1s), because 19c ran
  on newer Colab software than notebook 12 (§10.10 E check fixes); P3, P3o, P3g come from notebook 12. G3's
  applicability and denominator use notebook 12 (P3o - P1, one session); the numerator is GRV - P1s. The size of
  the session difference is reported (|AP50(P1) - AP50(P1s)|, and E2 of 18c vs 19c). On test-B all arms come
  from one session.
- *G5.* "below 0 in most cells" read literally: the CI of H(GRV) - H(P3) entirely below 0 and the ΔFP/image point
  estimate below 0. Background candidates come from the GRV run (19c; on test-B the same run).
- *Holm families* as in 16b: within family x reference arm. G1, G2, G4: 84 tests each. E2 (vs P1, P2, P3, P3o),
  F (P3e vs P1s, P3g, P3o) and E1 as committed in §10.9 H. Families named "-desc" (ablation, E2 transfer, P4,
  low-light, E1 on other arms, face-size bins of GRV / P3e / P3o / E2) and all real-data tables get no Holm
  p-values. The H7 rule of §10.8 is applied to P3e (recall share vs always-restore, ΔH) as §10.9 F says.
- *H6 with P4* (§10.9 C: "P4 is added in 16c"): notebook 15's face-quality rows with the 16c test-A AP50 of P2,
  P3 (both restorers) and P4 (both), Spearman per detector x metric, same rule.
- *Resume.* Each condition's results are kept in Drive (`analysis_v1/final/cache`) under a key of the code commit,
  log file sizes, frozen-file hashes, E1 floors and bootstrap size; a rerun reuses only exact matches.
- *Latency (16d).* The logs time detection and restoration, not the gate or the verify step. 16d (L4) runs P1 and
  P3e for the 3 pretrained detectors on 40 test-A images (lowest `stable_seed('latency_v1', id)`) x 14
  conditions (non-LL) after a warm-up, times the gate (candidate blur, crops, features, CNN) and verify
  (features + logistic regression) separately, checks that the separately timed gate gives the run's own
  probabilities, and reports median ms of P1, P3e and GRV = P3e + gate + verify per detector, with P3 of the same
  images from notebook 12's logs. No accuracy metric. Descriptive.
- *Real data.* ChokePoint s2, x4, x8 and DARK FACE: all arms that every image has; the fine-tuned detectors'
  DARK FACE P3e / GRV on the 450 images that have them (§10.10 G). G1-G5 tables are computed for each and marked
  descriptive.

**10.10 I. DARK FACE P4 log incomplete (22 Dec 2026, found by 16c's completeness check).** Notebook 20 (17 Dec)
showed the DARK FACE P4 job as finished, but its log on Drive holds 37 of 452 images: lines appended to one large
file were lost on the Drive mount, the same fault as in 19c run 1, fixed by the chunk files of 7b09743. (The ledger's
"logs complete" for this job was wrong.) 16c therefore scores DARK FACE without the P4 and E1-P4 arms. P4 is a
post-hoc, descriptive arm; no hypothesis (G1-G5, E2, F, E1 families) uses it on DARK FACE. All other logs passed the
check. This change was made after the test-A and test-B tables were seen; it touches neither. The 16c cache key now
uses the last commit that changed `src/frcd` or `configs/frozen`, so a notebook text change keeps finished conditions.

**10.11 Second training seed for the fine-tuned YOLO5Face (22 Dec 2026; written after the 16c results, before any new
training).** Post-hoc addition. *Why:* in 16c the fine-tuned detectors (one training run each) beat P1 on both synthetic
test sets but were worse than P1 on DARK FACE. A result that changes sign should not rest on one training run.
- *What is trained.* YOLO5Face-m again with **seed 3** (the first run used the repo's own seed, 2). Everything else as in
  §10.9 E2 and fixed, not re-estimated: the 18a images, hyp file, image size 800, batch 16, **9 epochs**, last checkpoint,
  L4. No speed check. Library versions may differ from 18 Dec (written to `env.json`). Only seed 3 is added: the
  optional seed 4 of the first version of this section was dropped before any seed 3 result existed.
- *RetinaFace is not repeated:* its training needs 19.5 GB of GPU memory (more than a T4 has) and about 12 L4 units, which
  are not available. It keeps one training run; stated as a limitation.
- *Runs (18e).* P1 input (LL_P1 too on low light) on WIDER val, test-A, test-B, ChokePoint s2 / x4 / x8 and DARK FACE test.
  May run on a T4: the T4-L4 score difference measured in 19a was at most 0.0002. Operating threshold per seed from WIDER
  val (§10.5 rule).
- *Analysis.* AP50 of each seed minus AP50 of pretrained P1, paired bootstrap as before (1,000, margin 0.01), Holm over the
  14 conditions per seed and test set. Before any new number is shown, the code must reproduce 16c's published
  E2 - P1 rows of the first seed. Also reported: the range over seeds.
- *How the wording is decided (fixed now).* "Synthetic gain holds": every new seed has Holm-significant help in at least 7
  of 14 conditions on test-A and on test-B. "Real loss holds": every new seed has the CI of E2 - P1 on DARK FACE entirely
  below 0 (without Zero-DCE). If either fails, the paper says the result depends on the training run. All seeds are
  reported whatever they show; none is dropped.
- *Result (23 Dec, notebooks 18d / 18e).* Seed 3: 9/9 epochs, 1.44 L4-h, weights sha256 8cd9d843..., threshold 0.2766. The
  first-seed rows of 16c were reproduced (largest difference 9.7e-17). Both parts of the rule hold: Holm-significant help
  in 13/14 (test-A) and 12/14 (test-B), no harm; DARK FACE E2 - P1 = -0.035 [-0.044, -0.026] (first seed -0.028
  [-0.037, -0.018]).

**10.12 Paper figures and example pictures (23 Dec 2026; written before any example picture was made or looked at).**
- *17a (CPU).* Figures, tables and every number quoted in the text come only from the finished result tables; nothing is
  re-scored. The notebook re-counts G1-G5 from the 84 cells, cross-checks 16c with 18e, and stops if any quoted number differs
  from `configs/paper_numbers_v1.json` (made from the same Drive files when the notebook was tested).
- *17b (T4).* Example pictures from ChokePoint test frames only (`docs/licences.md`), SCRFD with GFPGAN, the pair with enough
  background candidates there (549 at original size; the other two detectors have 10 or fewer). Rules, applied to the logs:
  (i) invented faces, original-size frames (`real_s2`): the H definition of §10.5; per camera, spots ordered by the number
  of frames they fool (boxes with IoU >= 0.3 are one spot), the two most frequent spots of each camera (the second outside the first's
  cut-out, so another object), each shown by its frame with the median score; (ii) whole frame: per camera, the frame with the most invented faces among frames whose labelled faces are all
  found by both pipelines and where GRV has none (the caption says it is chosen this way); (iii) one real face at 8x lower
  resolution: the frame with exactly one labelled face of median height. An example is used only if the new GPU run gives the
  log's decision again, else the next in order; all skips are listed in `examples.csv`. Captions also give the rate over all
  503 frames, so the pictures are not read as the evidence.
- *Purpose:* illustration. No result depends on them. Before choosing, 17b must reproduce 16c's H for this pair.

**10.13 Correction: unit of the ChokePoint bootstrap (23 Dec 2026; written before any corrected interval was computed).**
- *What was wrong.* §4 (v0.4, 9 Dec) says the ChokePoint bootstrap resamples person walks, because frames of one walk are
  not independent. Notebooks 16b, 16c and 18e resampled single frames, as for the other data sets. No later section
  withdrew the walk rule, so this is a deviation from the plan, found in an audit of the paper notebooks on 23 Dec. Test-A,
  test-B and DARK FACE are not affected (independent images). Point estimates are not affected.
- *Correction (17a).* All ChokePoint AP50 differences and H intervals (s2, x4, x8; 16c's tables and 18e's seeds) are computed
  again from the same logs with 16c's own functions; only the resampling changes: whole clusters are drawn with
  replacement. Cluster = person walk (`pass` in `gt_final_v1.csv`); face-free frames of one sequence that are at most
  15 frames apart (the gap rule of `chokepoint.passes`) form one cluster. 1,000 resamples, seed 0, margin 0.01 as before.
- *Reporting.* The paper gives the walk-level intervals. Every verdict that changes against 16c is listed, whatever its
  direction. Point estimates must equal 16c's (1e-9) or 17a stops. The same background spots return in many walks because the
  cameras do not move, so these intervals describe these two cameras, not CCTV cameras in general (stated in the paper).

**10.14 Paper set, second part (23 Dec 2026; written before any of the items below was computed or any new picture was made).**
- *Off-the-shelf tools (P4) belong in the main table.* The first version of 17a left them out, and our summary of 22 Dec called
  "gate + verify without restoration" the best plug-in pipeline. That is wrong: on test-A the official GFPGAN and CodeFormer
  tools (P4) have a mean AP50 of 54.7 / 54.2-54.3 / 54.5-54.6 (RetinaFace / SCRFD / YOLO5Face) against 54.0 / 50.9 / 47.2 for
  GRV with GFPGAN. The main table now lists P4 (test-A only: not run on test-B by §10.10, log incomplete on DARK FACE), and bold marks
  the best of all plug-in pipelines, P2 and P4 included.
- *GRV against P4 and P2 (test-A), descriptive.* GRV_r - P4_r and GRV_r - P2 for the 84 cells, from the bootstrap values that 16c
  saved for its own tables (same resamples), same margin. The means above were already known, so this is post hoc, has no
  hypothesis and no Holm family, and is reported whatever it shows.
- *Precision-recall curves.* s4_compound on test-A and DARK FACE, three detectors: bicubic, restore-all, GRV, oracle (GFPGAN). Chosen
  because s4_compound is the condition with all damage types and DARK FACE is the real set with enough faces. The
  area under every curve must equal the AP50 table (1e-9).
- *More pictures in 17b* (rules of §10.12 continue): (iv) the 14 damage conditions on the frame of rule (iii), same cut-out, so one person
  only; (v) GRV step by step on the frame of rule (ii) of camera C1; (vi) the four spots of rule (i) after every enlarging
  method (bicubic, Real-ESRGAN, GFPGAN, CodeFormer) with the detector score; (vii) failures: the face-free spots that GRV still
  turns into a face at 8x (`real_down8_s4`, all of them up to four, highest score first). Real faces that GRV misses are given as counts, not as
  pictures, to keep the one-enlarged-person limit.
- *Notes from the build (23 Dec, after the rules above; all descriptive).* (a) The same comparison is also made on real images: ChokePoint with
  walk-level intervals (GRV - P4, GRV - P2) and DARK FACE (GRV - P2 only, P4 is incomplete there). (b) The overview figure shows the mean change
  over the 14 test-A conditions with a 95% CI: the saved bootstrap values are averaged per resample (all conditions use the same 600 images and the
  same resamples). It is shown for all 14 conditions and for the 12 without low light, because the low-light gain of Real-ESRGAN decides much of the
  mean of P2 and P4. (c) Results: test-A, GRV against the tools: better in 21, worse in 35, no practical difference in 28 of 84 cells; against
  Real-ESRGAN 38 / 30 / 16. DARK FACE, GRV (GFPGAN) minus Real-ESRGAN: +3.7 / +4.0 / +4.7 points (better in 3 of 3); GRV (CodeFormer): no
  practical difference in 3 of 3. ChokePoint 8x, GRV (GFPGAN) minus the GFPGAN tool: +3.5 [1.6, 5.4] / +1.9 [0.1, 3.6] / +4.4 [2.6, 6.3] points
  (better / no practical difference / better).
  So the tools are ahead on synthetic damage, GRV with GFPGAN is ahead of whole-image Real-ESRGAN on these real images, and neither beats bicubic
  there. (d) The picture of rule (vi) also shows GRV on the same spots; by rule (i) GRV does not report them, so it is an illustration only.

## 10.15 Which spots does each rule repair? (24 Dec 2026; post hoc; before any test-A, test-B or DARK FACE number of this kind exists)

GRV is described as useful for systems that also need repaired faces, but how many of the repaired spots are real faces was never reported.
A reader can also ask whether the gate network is needed, or whether a rule on the detector's own score is enough. Notebook 17c answers both from
the saved logs of the gated runs (CPU, no model is run, nothing is fitted on test images).

- *Rules compared.* `all`: every candidate (P3). `gate`: the frozen gate cut-off (GRV). `score`: bicubic score at or above a cut-off that keeps 90% of the
  true faces on WIDER val, the same rule as the gate's own cut-off. `reported`: bicubic score at or above the frozen operating threshold, i.e. only faces
  that the detector already reports. `gate_m`: a second gate cut-off that keeps, on val, the same share of true faces as `reported`.
  The new cut-offs are in `configs/frozen/repair_rules_v1.json`, computed from the val candidates of notebook 19a only.
- *Measures.* Real-face share: face / (face + background) among the repaired spots, with the kinds of §10.5 (spots in between are left out and counted).
  Coverage: share of the labelled faces with a repaired spot at IoU >= 0.5. Both pooled over the 14 non-LL conditions; 95% intervals from 1,000
  resamples of images (ChokePoint: person walks, §10.13).
- *Decision rule.* Two comparisons at the same share of faces kept on val: `gate` against `score`, and `gate_m` against `reported`. A comparison counts for
  a detector if the real-face share is higher with the lower interval end above 1 point and coverage is at most 1 point lower. It counts overall if this
  holds for at least 2 of 3 detectors on test-A and on test-B. Both: the gate earns its place. One: partly. None: a simple score rule is enough, and the
  paper says so. ChokePoint and DARK FACE are reported but do not decide.
- *Descriptive.* `gate` against `reported`; faces that GRV and gate + verify report but bicubic does not, and the reverse, from the real runs.
  No detection result is given for `score`, `reported` or `gate_m`: they were never run.
- *What was already seen.* All shares on WIDER val and on ChokePoint (SCRFD at original size: all 42.6%, gate 94.5%, score 88.3%, reported 99.0%). On val the
  gate and `reported` keep different shares of the faces (90 against 93 / 77 / 95%), which is why the comparison at equal shares was chosen.
- *Checks.* The gate cut-offs must be re-derived from val; background spots, recall and false alarms of bicubic, gate + verify and GRV must equal 16c's tables;
  the number of repaired spots must equal the one stored by the run.
- GRV itself does not change. Its claims G1 and G5 do not depend on this result.
- *Result (24 Dec, run at 713ac93; every published number reproduced).* Both comparisons hold for 3 of 3 detectors on test-A and on test-B: the gate earns
  its place. `gate` against `score`, real-face share in points (RetinaFace / SCRFD / YOLO5Face): test-A +2.8 / +16.1 / +3.2, test-B +2.9 / +16.1 / +3.8.
  `gate_m` against `reported`: +2.9 / +7.0 / +4.4 and +2.9 / +7.6 / +4.9. Coverage differs by at most 0.4 points.
  Real-face share on test-A, everything repaired -> frozen gate: 63.5 -> 89.6, 13.8 -> 53.5, 70.8 -> 91.5%.
- *Limits to report with it.* (a) The frozen gate and `reported` are different working points: on test-A with SCRFD, `reported` is cleaner (80.9 against 53.5%) and
  reaches fewer faces (48.3 against 55.4%); with the other two detectors it is the other way round. (b) DARK FACE: the gate is cleaner in all 12
  comparisons (+10.9 to +29.1 points), but there it also repairs 2.3 to 6.1 points fewer of the real faces, so the shares kept on val do not carry over.
  (c) ChokePoint: small or no differences, except SCRFD against `score` at original size (+6.1) and 4x (+2.8). (d) By condition the gate is cleaner in
  77 and 78 of 84 cells; the clearest exception is RetinaFace in 2x low light (-2.5 to -5.9). (e) This is about which spots are repaired, not about AP50.

## 11. Change log

| Date | Change | Reason |
| --- | --- | --- |
| 2026-12-06 | File created | Stage 2 complete |
| 2026-12-06 | v0.2: constraints, public-only data, pipelines, metrics, hypotheses | Direction approved; Colab-only and no-application data constraints |
| 2026-12-06 | v0.2.1: detector input rules, P0 definition, subset rule, degradation ranges | Implementation of Week 1 code |
| 2026-12-06 | Hallucination-rate background rule (IoU < 0.3 with every annotated face) | Written into the proposal; needed to define H exactly |
| 2026-12-08 | Licences confirmed (facexlib, DifFace, Zero-DCE and all first-baseline items) | `docs/licences.md` |
| 2026-12-08 | Notebook-02 gate "val AP50 ≥ 0.75" replaced by the official-protocol RetinaFace check; our-protocol numbers reported without a threshold; clean baseline scores only the 200 val images with our protocol | The 0.75 value had no basis and our protocol scores faces the official one ignores; test images stay unopened under our protocol |
| 2026-12-08 | Proposed v0.3 changes listed in §9 | Found in the pre-run audit |
| 2026-12-14 | §10.8 test analysis plan (families, Holm, H2-H7 decision details, H6 needs a quality notebook) | Written before any test metric is computed |
| 2026-12-13 | §10.7 notebook 14 details (w sweep, DifFace wrapper, 150-image subset, P3o_difface) | Fixed before notebook 14 is run |
| 2026-12-12 | **Protocol v1.1** (§10.6): operating thresholds and H7 rules frozen from validation; H7 evaluated by real gated restoration (P3g) because the registered fusion check failed | Fusion with true faces up to 0.26 AP50 below real P3o on validation |
| 2026-12-12 | §10.5 analysis details: operating threshold (1.0 FP/image on P1, val), exact hallucination rate, size scale, H7 for 3 detectors, exact fusion rule | Needed for the analysis notebook; fixed from validation only, before test is scored |
| 2026-12-11 | Extensions E1-E3 made firm (all three, after the core study; target end of December) | Agreed with Ananya; internship until 10 Jan 2027 |
| 2026-12-11 | **Protocol v1.0 frozen** (§10.4): three detectors, oracle arms, real-data settings, compute plan | All checks of notebook 11 passed |
| 2026-12-10 | Sanity gate run 1 failed (identity control, SCRFD); paste dark-halo bug fixed with replicated borders; gate run 2 required | Notebook 11 did its job before any main run |
| 2026-12-09 | Notebook 11 (checks before the main runs): sanity gate with identity restorer and face/background split, visual check, YOLO5Face reproduction, DARK FACE subset (600: 150/450, same stratified rule as WIDER), ChokePoint run manifest, real-data memory with 2048-px cap | All pass rules written before running |
| 2026-12-09 | Pilot decisions: own candidate mode, all 14 conditions kept, full low-light factorial, sanity gate before main runs (§10.2) | Pilot results on 48 val images |
| 2026-12-09 | fp32 for face restorers; ROI-based paste of restored faces (same output up to 1 grey level, ~14x faster paste) | Pilot fp16 check not conclusive for face regions; paste speed-up is engineering only |
| 2026-12-09 | No scope cuts for compute; v1.0 checklist (§10.2); real-data scale s=2 with 2048-px cap proposed; portable sharded runner | Agreed with Ananya; compute solved with more GPU |
| 2026-12-09 | H7 design fixed (§10.1): inputs, label, logistic + depth-2 tree, fitting on WIDER val, detection-level fusion, decision rule | Written before any test run; computed from existing logs, no extra GPU |
| 2026-12-09 | v0.6: ChokePoint agreement result; AP75 not reported on ChokePoint | Two annotation passes agree on faces (F1 0.98) but mean box IoU is 0.73 |
| 2026-12-09 | v0.5: practical-significance margin (±1 AP point) and Holm–Bonferroni correction per hypothesis family | Many conditions × arms × detectors; needed for a credible journal-level analysis. Decided before any test run |
| 2026-12-09 | ChokePoint ground truth final_v1 (623 frames; 415 test faces) | Annotation pass 1 + makesense fixes merged |
| 2026-12-09 | GFPGAN fixed noise maps; pipeline module; pilot notebook (48 val images) | Reproducibility and compute planning before the v1.0 freeze |
| 2026-12-09 | H7 made planned; extensions E1/E2 added with the design-before-test rule (§10) | Agreed with Ananya to strengthen the contribution |
| 2026-12-09 | Figures: no modified WIDER FACE or DARK FACE images; qualitative figures from ChokePoint. SCRFD (buffalo_l) kept | Licence terms (`docs/licences.md`, Decisions) |
| 2026-12-09 | v0.4: ChokePoint sequences, frame sampling, face-free negatives, box rule, `ignore` class, walk-level bootstrap | Data inspection showed one labelled person per frame and near-duplicate frames |
| 2026-12-08 | v0.3 approved and applied: WIDER faces outside the official Hard list ignored, subset re-selected as `wider_subset_v2.csv` (v1 never used for any result); H2 rule restricted | Approved by Ananya before any experiment |
| 2026-12-18 | §10.9 E2: E2 exact training settings, the YOLO5Face run fixes; Colab L4, 4 L4-h per detector, on the 18a shards. A first Kaggle attempt failed at the start (our worker-seed bug) and is not used | Written before any E2 result |
| 2026-12-18 | §10.9 E2: training facts of both 18b runs (YOLO5Face used about 1.4 of 4 L4-hours: the speed check over-estimated; epoch count kept as committed); 18c evaluation details (E2 loaders, arms, ChokePoint condition name, threshold step, checks) | Written before any E2 detection is computed |
| 2026-12-18 | E2 operating thresholds frozen (from 18c val logs) | Before any E2 test metric |
| 2026-12-18 | §10.9 F1: E3 gate implementation details (notebook 19a), run before the 21 Dec meeting (design already committed in §10.9 F; train + val only) | Written before any gate is trained |
| 2026-12-18 | §10.10 frozen: GRV (gate, restore, verify), 4 x 2 ablation, G1-G5, E2 transfer, runs 19b / 19c (incl. ChokePoint x8 = real_down8_s4, post-hoc) / 21 test-B (n 600, or 400 by a compute rule) | Before 19b and before any GRV output; the 21 Dec meeting is a progress report |
| 2026-12-18 | 19a / 19b checks compare with notebook 12 test logs (L4); notebook 12 val logs were made on a T4 (TF32 rounding differences) | First 19a start stopped at its check; fixed before any gate was trained |
| 2026-12-19 | 19c / 21 checks: restored-image detections compared by IoU >= 0.9 and score within 0.02 (boxes >= 0.3), parts printed separately | First 19c start stopped at check 1; fixed before any 19c image was saved |
| 2026-12-20 | Logs written in once-written chunk files (Drive lost appended lines of the ChokePoint x8 and DARK FACE 19c logs); missing images rerun | Data-safety fix; no change to methods or analysis |
| 2026-12-20 | §10.10 G: test-B n = 400 (<= 16 L4-h rule, unit budget); unreviewed builder edits in 7b09743 recorded, 19c builder reverted to what ran; fine-tuned DARK FACE transfer n = 450 | Before any test-B image |
| 2026-12-22 | §10.10 H: notebooks 16c / 16d details (threshold re-derivation check, E1 floors chosen on val inside 16c before test, P1 of the same session, literal G5 reading, Holm families, H6 with P4, resume cache, 16d latency with gate + verify, DARK FACE n = 450) | Written before 16c scores any test image |
| 2026-12-22 | §10.10 I: DARK FACE scored without P4 (log has 37 of 452 images, Drive line loss); 16c cache key by analysis code | After test-A / test-B tables; affects neither |
| 2026-12-22 | §10.11: second training seed (3; optionally 4) for the fine-tuned YOLO5Face, notebooks 18d / 18e, wording rules | Post-hoc, after 16c; written before any new training |
| 2026-12-22 | §10.11: no seed 4. Remaining runs are final: 18d, 18e, 17a (figures, tables), 17b (example pictures); no further experiments, DARK FACE P4 is not rerun | Scope closed before any seed 3 result |
| 2026-12-23 | §10.11: results of 18d / 18e added | Rule fixed on 22 Dec, applied unchanged |
| 2026-12-23 | §10.12: paper figures (17a) and example pictures (17b), selection rules | Written before any example picture was made |
| 2026-12-23 | §10.13: ChokePoint intervals with walk-level resampling as committed in §4; 16b, 16c and 18e had resampled frames | Deviation found in an audit; rule written before any corrected interval was computed |
| 2026-12-23 | §10.14: off-the-shelf tools added to the main table (omitted in the first 17a, and wrongly not named as best plug-in in the 22 Dec summary); descriptive GRV - P4 / P2 comparison; precision-recall curves; picture rules (iv)-(vii) | Audit of the paper notebooks; written before the new comparison and pictures were made |
| 2026-12-24 | §10.15: which spots each rule repairs, and whether the gate is needed (notebook 17c) | Post hoc, from saved logs; rules written before any test-A, test-B or DARK FACE number of this kind was computed |
