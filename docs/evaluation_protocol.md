# Evaluation protocol: ours vs the official WIDER FACE code

Two evaluators live in this repository:

| File | Used for |
| --- | --- |
| `src/frcd/evaluate.py` | **Every experiment in the study** (AP50, AP75, size bins, recall at a fixed FPPI, paired bootstrap) |
| `src/frcd/wider_official.py` | **Only** to check that our detector wrappers are correct, by reproducing published WIDER FACE Easy/Medium/Hard numbers |

## 1. Is `wider_official.py` faithful?

It is a NumPy port of `widerface_evaluate/evaluation.py` and `box_overlaps.pyx`
from Pytorch_Retinaface (MIT), commit `b984b4b775b2c4dced95c1eadd195a5c7d32a60b`.
Check done on 8 Dec 2026 (in the cloud workspace, not in Colab):

- compiled the original Cython `bbox_overlaps` and ran the original
  `evaluation.py` on the real WIDER FACE val ground truth with synthetic
  predictions (jittered ground-truth boxes, random boxes, duplicates, empty
  images; integer boxes as written by the original test script);
- ran our port on the same predictions;
- result, seed 1: Easy 0.13630898338885478, Medium 0.1988422755751312,
  Hard 0.2577679518033631 from **both**; seed 7: 0.13642523575814713 /
  0.1979279896462425 / 0.2505472369907718 from **both**. Identical to every
  printed digit. (The AP values are low only because the scores were random.)

Unit tests in `tests/test_wider_official.py` fix the main behaviours (the +1 IoU
rule, duplicates as false positives, dropped predictions on non-kept faces,
sorted input, missing images).

## 2. The detector check (gate in notebook 02)

RetinaFace-R50 is run on all 3,226 clean val images at original size
(`use_origin_size=True`, score > 0.02, NMS 0.4: the same settings as
Pytorch_Retinaface's `test_widerface.py`). Boxes are written the way that
script writes them (integer-truncated corners, sorted by score) and scored with
the port.

| | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Published, Pytorch_Retinaface README, ResNet-50, "original image scale" | 95.48 | 94.04 | 84.43 |

Pass if every setting is within 0.5 AP points. 0.5–1.5: close, investigate
before going on. Above 1.5: the wrapper has a bug.

Known reasons for a small difference: our long-side cap of 1,024 px (WIDER
images are typically 1,024 px wide; the run log stores each image size, so this
can be checked), GPU
non-determinism, library versions.

SCRFD-10GF is reported next to the insightface table (SCRFD_10G_KPS:
95.40 / 94.01 / 82.80), but that table was measured at **VGA (640 px)** input,
while our SCRFD sees the image at its own size on a 320/640/1024 canvas. So
SCRFD is a plausibility check only, not a gate. (`det_10g.onnx` in buffalo_l is
most likely the SCRFD_10G_KPS model, but this is not stated on an official page.)

The full-val run includes the 600 subset test images, on clean images only. It
is used only as a pass/fail check; no parameter or threshold is chosen from it.

## 3. Where our protocol differs from the official code

| Point | Official code | Ours (`evaluate.py`) | Effect |
| --- | --- | --- | --- |
| IoU | +1 pixel rule (`x2 = x + w`, area `(w+1)(h+1)`) | Continuous, area `w·h` | Ours is stricter for tiny boxes, and correct for non-integer boxes (our boxes are rescaled by s) |
| Which faces count | Setting keep list. Hard keeps 31,958 of 39,708 faces | Since v0.3: the same Hard list (before v0.3: every non-invalid face, 39,123) | Same faces; remaining differences are IoU and matching |
| Matching | Best-IoU face only; if already found, the prediction is a false positive | Best *unmatched* valid face (greedy), then ignored faces | Ours can be slightly kinder in crowds (test `test_no_fallback_differs_from_our_protocol`) |
| Ignored faces | Prediction dropped if its best face is not kept | Prediction dropped if it overlaps any ignored face ≥ IoU thr and matched no valid face | Same idea, small differences |
| Images without faces | Skipped (their false positives are not counted) | False positives counted | Ours penalises false detections on empty images (wanted for the hallucination analysis) |
| PR curve | Scores min-max normalised, sampled at 1,000 thresholds | Exact curve over all detections | Tiny numerical difference |
| AP | VOC all-point | VOC all-point | Same |

Height of WIDER val faces against the official Hard list (from the `.mat` files):

| Face height | All faces | Not *invalid* | Kept in Hard |
| --- | --- | --- | --- |
| < 8 px | 3,484 | 3,160 | 0 (0.0%) |
| 8–10 px | 3,420 | 3,199 | 3 (0.1%) |
| 10–16 px | 8,957 | 8,917 | 8,108 (90.5%) |
| 16–32 px | 11,185 | 11,185 | 11,185 (100%) |
| ≥ 32 px | 12,662 | 12,662 | 12,662 (100%) |

**Consequence (before v0.3).** Our AP50 "on all valid faces" included about
6,400 faces under 10 px that the official protocol never scores. Since v0.3 we
score the Hard list too, but our numbers are still not directly comparable with
published ones (IoU rule, matching, subset of images). The old notebook-02 rule "val AP50 ≥ 0.75" was
a guess and could fail even with a correct detector, so it was replaced by the
official-protocol check above. Our own numbers are now reported without a
pass/fail threshold.

## 4. Protocol changes v0.3 (approved 8 Dec 2026, applied)

Both were approved by Ananya before any experiment and are recorded in
DECISIONS.md §9. Rule 1 is applied by `datasets.apply_wider_keep`; the subset
manifest is `wider_subset_v2.csv`.

1. **Faces under 10 px in WIDER FACE.** Their annotations are unreliable (the
   official protocol drops them), and after ×4 downscaling they are under
   2.5 px. Proposal: in WIDER FACE, treat faces outside the official Hard
   keep list as *ignored* (not positives, not false positives), and select the
   800-image subset with the same rule. Size bins stay on effective height
   after degradation. Effect: cleaner AP numbers; the `<8 px` effective bin
   would then contain only faces that were 10–16 px (×2) or 10–32 px (×4)
   before downscaling.
   Cost: the subset manifest must be rebuilt before any experiment.
2. **H2 decision rule.** "ΔAP(P1−P0) ≥ 50% of ΔAP(P2−P0)" is undefined or
   meaningless when ΔAP(P2−P0) ≤ 0. Proposal: evaluate H2 only in conditions
   where the 95% CI of ΔAP(P2−P0) is above 0; elsewhere report "not
   applicable" and count those conditions.
3. **Keep continuous IoU** as the study protocol (no change), and state the
   difference from the official +1 rule in the paper.
