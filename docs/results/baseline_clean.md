# Clean-image baseline (run 1)

Run by Ananya Shukla in Google Colab (free tier, Tesla T4) on 8 Dec 2026, code at
commit `1eb886b`, protocol v0.3. Numbers copied from the notebook 02 output;
the CSV files are on Drive (`outputs/baseline_clean/official_check.csv`,
`outputs/baseline_clean/baseline_clean_val.csv`). Detector logs:
`outputs/wider_val_full/*.jsonl`.

## Detector check (official WIDER protocol, all 3,226 val images)

| Detector | Setting | Ours (AP %) | Published (AP %) | Difference |
| --- | --- | --- | --- | --- |
| RetinaFace-R50 | Easy | 95.38 | 95.48 (original scale) | −0.10 |
| RetinaFace-R50 | Medium | 93.86 | 94.04 | −0.18 |
| RetinaFace-R50 | Hard | 83.99 | 84.43 | −0.44 |
| SCRFD-10GF | Easy | 93.51 | 95.40 (VGA, not comparable) | −1.89 |
| SCRFD-10GF | Medium | 93.09 | 94.01 (VGA, not comparable) | −0.92 |
| SCRFD-10GF | Hard | 88.68 | 82.80 (VGA, not comparable) | +5.88 |

Gate: PASSED (largest RetinaFace difference 0.44 < 0.5). All three RetinaFace
values are slightly below the published ones; likely library/GPU differences,
not investigated further because the study compares pipelines with each other.
SCRFD at original size is better on Hard and slightly worse on Easy than the
published 640-px numbers, as expected from the input-size difference.

## Our protocol, 200 validation images of `wider_subset_v2.csv` (clean)

1,241 scored faces. Face-height bins on clean images (no face is < 8 px after
the v0.3 rule; that bin fills only after downscaling).

| Detector | AP50 | AP75 | AP50 8–16 px (171) | AP50 16–32 px (340) | AP50 ≥32 px (730) | Median ms/img (full val) |
| --- | --- | --- | --- | --- | --- | --- |
| RetinaFace-R50 | 0.872 | 0.576 | 0.466 | 0.835 | 0.961 | 68.4 |
| SCRFD-10GF | 0.896 | 0.609 | 0.638 | 0.864 | 0.956 | 50.4 |

Notes
- Small faces (8–16 px) are already the weak point on clean images, especially
  for RetinaFace; this is where restoration has room to help or hurt.
- Timing includes the canvas/resize wrapper; GPU model T4. Not yet a fair
  latency comparison (warm-up, I/O) — measured properly in the timing notebook.
- Test images were not scored with our protocol.
