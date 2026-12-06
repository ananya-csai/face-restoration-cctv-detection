# Experiment Protocol Decisions

**Status:** v0.2 — direction approved by Ananya Shukla on 2026-12-06.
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
| RetinaFace | insightface model zoo | Non-commercial research only |
| SCRFD-10GF | insightface model zoo | Non-commercial research only |

- Detector input size: the image's own resolution (long side capped at 1024 px)
  for **every** pipeline, so detector-side resizing cannot erase or add an
  upscaling effect. The cap is applied identically to all arms.
- Weights recorded with SHA-256 before the baseline run.

## 3. Pipelines and restoration arms

| ID | Pipeline |
| --- | --- |
| P0 | Detect on the degraded image (upsampled with nearest-neighbour only if a size match is needed for scoring) |
| P1 | Bicubic upscale ×s → detect (resolution control) |
| P2 | Real-ESRGAN ×s (x2plus / x4plus) → detect |
| P3-G | P1 image → candidates (score ≥ 0.05) → align with the **detector's own** 5 landmarks → GFPGAN v1.4 → paste back → detect on full image |
| P3-C | Same as P3-G with CodeFormer, w ∈ {0.2, 0.5, 0.8} |
| P3-D | Same with DifFace, one condition, ≤150 images |
| LL | Zero-DCE before P0/P1/P3 (low-light and DARK FACE only) |

- Confound avoided: the packaged GFPGAN/CodeFormer face helper (facexlib) is
  **not** used for detection or alignment.
- Licences: GFPGAN Apache-2.0; Real-ESRGAN BSD-3-Clause; CodeFormer NTU S-Lab
  1.0 (non-commercial). DifFace and Zero-DCE licences to be confirmed in Week 1.

## 4. Data and splits

| Set | Size | Split |
| --- | --- | --- |
| WIDER FACE val, stratified by face size | 800 images | 200 validation / 600 test, fixed by seed |
| DARK FACE train/val subset | 600 images | 150 / 450 |
| ChokePoint frames with our boxes | ~500 frames | 100 / 400, split by video sequence |

ChokePoint boxes: initial box from the provided eye positions with a fixed
geometric rule, then manual check and correction by Ananya; 10% re-checked a
second time and agreement reported.

## 5. Degradations (CCTV-style generator)

Every condition = distance downscale s ∈ {2, 4} plus one of:
{none, optical blur, motion blur, sensor noise, H.264 compression, low light,
compound (all of the above at mild level)} → 14 conditions. Parameters drawn
per image from fixed ranges, logged per image, seeded. Restoration always
returns the image to its original size, so a clean reference exists.

## 6. Metrics and operating points

- AP at IoU 0.5 and 0.75.
- Recall at a fixed false-positives-per-image budget, threshold chosen on the
  validation split and applied unchanged to test.
- Results per effective face-height bin (height after degradation):
  <8, 8–16, 16–32, ≥32 px.
- False positives per image; **hallucination rate**: share of non-face
  candidates whose score crosses the operating threshold after restoration;
  **negative-control hit rate** on face-free patches pushed through P3.
- PSNR / SSIM / LPIPS (face regions and whole image) on WIDER only; NIQE on
  real sets.
- Latency per image and FPS on the Colab GPU (GPU model recorded per run).
- Paired bootstrap 95% CIs over images (1,000 resamples).

## 7. Hypotheses (fixed before test data is opened)

| ID | Hypothesis | Decision rule |
| --- | --- | --- |
| H1 | No restoration arm improves AP in every condition | Count conditions with CI of ΔAP > 0 |
| H2 | Bicubic (P1) captures most of the gain of learned SR (P2) over P0 | ΔAP(P1−P0) ≥ 50% of ΔAP(P2−P0) |
| H3 | Gains concentrate in the 8–32 px bins and vanish or reverse below 8 px | Sign of ΔAP per bin with CIs |
| H4 | Restoration helps less under compression and low light than under blur/downscale | Compare ΔAP across conditions |
| H5 | Face priors raise false detections; more so as CodeFormer w falls | CI of Δ hallucination rate > 0; monotonic trend in w |
| H6 | Image-quality metrics predict ΔAP only weakly | Spearman \|ρ\| < 0.5 |
| H7 | (conditional) A size/score/blur gate keeps most recall gain with fewer FPs | Evaluated only if H1/H3 show mixed effects |

## 8. Change log

| Date | Change | Reason |
| --- | --- | --- |
| 2026-12-06 | File created | Stage 2 complete |
| 2026-12-06 | v0.2: constraints, public-only data, pipelines, metrics, hypotheses | Direction approved; Colab-only and no-application data constraints |
