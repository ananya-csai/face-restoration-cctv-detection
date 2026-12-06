# Face Restoration for Surveillance Face Detection

Research code, experiment records and paper source for a study of whether
facial restoration helps, does nothing to, or harms **face detection** (not
face recognition) in degraded CCTV-style images.

> Working title: *Bigger, Sharper, or Fake? A Controlled Study of Face
> Restoration as a Plug-in for Surveillance Face Detection*
>
> Ananya Shukla — winter research internship, Computer Vision and Biometrics
> Lab (CVBL), IIIT Allahabad

**Status:** Stage 2 (literature review) complete; research direction awaiting
approval. No experiments have been run yet, and no results are reported here.

---

## Research questions (draft)

| RQ | Question |
| --- | --- |
| RQ1 | Does plug-in restoration change face detection AP and recall at a fixed false-positive budget? |
| RQ2 | How much of any gain comes from higher resolution alone (bicubic control)? |
| RQ3 | How does the effect vary with face size? |
| RQ4 | How does it vary with degradation type and compound CCTV degradation? |
| RQ5 | Do generative face priors create false face detections? |
| RQ6 | Do image-quality metrics (PSNR, SSIM, LPIPS, NIQE) predict detection usefulness? |
| RQ7 | *(conditional)* Can a cheap rule decide when to restore? |

Hypotheses and every frozen protocol choice live in [`DECISIONS.md`](DECISIONS.md).

## Pipelines

| ID | Pipeline | Role |
| --- | --- | --- |
| P0 | Detect on the degraded image | Baseline |
| P1 | Bicubic upscale, then detect | Resolution control |
| P2 | Whole-frame blind SR (Real-ESRGAN), then detect | General restoration |
| P3 | Low-threshold detection, restore each candidate crop (GFPGAN / CodeFormer / DifFace), re-score, fixed threshold | Face restoration |

Detectors: RetinaFace and SCRFD (pretrained). Low-light conditions add a
Zero-DCE enhancer arm.

## Repository layout

```
docs/
  literature/   literature matrix (CSV) and search log
  proposal/     internship proposal (LaTeX source)
configs/        experiment and path configuration
src/            degradations, restorers, detectors, evaluation
notebooks/      Colab notebooks (setup first)
experiments/    manifests, logs, CSV results (no images)
paper/          manuscript source
```

## Running on Google Colab

1. Open [`notebooks/00_colab_setup.ipynb`](notebooks/00_colab_setup.ipynb) in Colab.
2. Select a GPU runtime.
3. Add a GitHub token as a Colab secret named `GITHUB_TOKEN` (needed while the repo is private).
4. Run all cells: it mounts Google Drive, clones this repo, installs
   dependencies and checks the GPU.

Large files (datasets, model weights, restored images) are stored on Google
Drive, never in this repository.

## Data and ethics

- WIDER FACE is used under its non-commercial licence; images are not
  redistributed here.
- CVBL-CCTV-Face (if used) is accessed under the lab's licence agreement. No
  face images from it are published in this repository.
- Only code, configuration, manifests and aggregate results are committed.

## Literature

The Stage 2 review covers 30 core papers across surveillance face detection,
low-resolution detection, face super-resolution, blind face restoration,
deblurring, denoising, low-light enhancement and task-oriented restoration.
See [`docs/literature/literature_matrix.csv`](docs/literature/literature_matrix.csv)
and [`docs/literature/search_log.md`](docs/literature/search_log.md).
