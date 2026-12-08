# Restoration check (notebook 04, run 1)

Run by Ananya Shukla on 8 Dec 2026, commit `1179e1e`. **CPU runtime** (no free
GPU was available), so the timings are CPU timings and are not used. 4 WIDER
validation images, condition `s4_blur`. Qualitative only; nothing here is a
study result.

- All five weight files downloaded and matched the official SHA-256.
- All arms ran end to end (P0, P1, P2 Real-ESRGAN x4, P3 GFPGAN, P3 CodeFormer
  w=0.5, Zero-DCE). 1–7 candidates (score ≥ 0.05) per image.

Observations (to be tested quantitatively, not claimed from 4 images):
1. Real-ESRGAN on small blurred faces produced strongly distorted faces
   (smeared eyes and mouth), while sharpening the background.
2. GFPGAN produced sharp faces that, on small faces, did not look like the same
   person (different face shape, expression, apparent age/sex). On one large
   face it restored a close likeness.
3. GFPGAN turned out-of-focus background people / blobs (low-score candidates)
   into sharp faces — the behaviour the hallucination audit (H5) measures.
4. CodeFormer w=0.5 changed small faces much less than GFPGAN; on two background
   candidates it pasted visible dark/noisy square patches.
5. Zero-DCE brightened `s4_lowlight` strongly but amplified the colour noise.

To redo on a GPU: the timing cell (needed for the compute plan).
