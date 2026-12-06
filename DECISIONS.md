# Experiment Protocol Decisions

**Status:** Draft — not yet approved. Nothing below is frozen until this line
says "Approved" with a date.

## 1. Scope

- Task: face **detection** (boxes), not recognition.
- Question: does plug-in restoration help, keep, or harm detection on degraded
  surveillance-style images, and why?

## 2. Detectors (pretrained, not fine-tuned in the main study)

- RetinaFace (ResNet-50) and SCRFD (variant to be fixed after a Colab speed check).
- Exact weights, source URLs and SHA-256 hashes: to be recorded before baseline runs.

## 3. Restoration arms

| Arm | Model | Applied to |
| --- | --- | --- |
| P1 | Bicubic upscaling | Whole image |
| P2 | Real-ESRGAN | Whole image |
| P3-G | GFPGAN | Candidate crops with context |
| P3-C | CodeFormer, w ∈ {to be fixed} | Candidate crops with context |
| P3-D | DifFace | Candidate crops, subset only |
| LL | Zero-DCE | Low-light condition only |

- Confound to control: GFPGAN's packaged pipeline uses its own face detector
  (facexlib). P3 must use our own candidate list, not the packaged detector.

## 4. Data

- Synthetic paired set: stratified subset of WIDER FACE val (size to be fixed).
- Real adverse conditions: UFDD, DARK FACE.
- Real surveillance: UCCS and/or CVBL-CCTV-Face frames — subject to access.

## 5. Degradations

To be fixed: downsampling factors, blur, noise, JPEG/H.264 quality, low light,
compound CCTV chain, and severities. All parameters logged per image with a
global seed.

## 6. Metrics and operating points

- AP (IoU 0.5) and AP75; recall at a fixed false-positive budget chosen on
  validation data; per face-size bin.
- False positives per image; negative-control hit rate on face-free patches.
- PSNR / SSIM / LPIPS only on the synthetic paired set; NIQE where no reference exists.
- Latency per image and FPS on one stated GPU.
- Paired bootstrap 95% confidence intervals.

## 7. Hypotheses (to be frozen before test data is opened)

H1–H7 as listed in the Stage 2 review; thresholds (e.g. what counts as a "weak"
correlation for H6) to be fixed here before any test run.

## 8. Change log

| Date | Change | Reason |
| --- | --- | --- |
| 2026-12-06 | File created | Stage 2 complete |
