# Datasets

Rule for this project (DECISIONS.md §0): only datasets that can be downloaded
without an application or a signed agreement. Nothing from any dataset
(original, degraded or restored images, or face crops) is committed to this
repository. Licence details and open questions are in [`../licences.md`](../licences.md).

## Used

| Dataset | What we use | Source (as downloaded by `src/frcd/colab.py`) | Annotations | Licence / terms |
| --- | --- | --- | --- | --- |
| WIDER FACE | Validation set: 3,226 images, 39,708 annotated boxes; an 800-image subset (200 val / 600 test) for the degradation study | Hugging Face mirror `CUHK-CSE/wider_face` (`data/WIDER_val.zip`, `data/wider_face_split.zip`) | Face boxes with blur, expression, illumination, occlusion, pose and *invalid* flags; Easy/Medium/Hard lists in `.mat` files | CC BY-NC-ND 4.0 (official page and Hugging Face card) |
| WIDER FACE Easy/Medium/Hard lists | Official-protocol check of the detectors only | `wider_{face,easy,medium,hard}_val.mat` from Pytorch_Retinaface, pinned commit, SHA-256 checked (`src/frcd/wider_official.py`) | Which faces count in each setting | Derived from WIDER FACE annotations |
| DARK FACE | 600-image subset of the 6,000 labelled train/val low-light images (150 val / 450 test) | Google Drive link on the official page (https://flyywh.github.io/CVPRW2019LowLight/) | Face boxes | No licence stated on the page; we cite the UG2+ paper and do not redistribute anything |
| ChokePoint | Ground truth + sequences P1E_S1 and P2E_S1; about 500 frames with our own face boxes (100 / 400, split by sequence) | Zenodo record 815657 (file names read from the Zenodo API) | Eye positions only, no face boxes. We derive boxes from the eye positions with a fixed rule and check them by hand | CC BY-NC 4.0; Zenodo asks users to cite Wong et al., CVPRW 2011 |

### Notes on each

- **WIDER FACE.** Faces marked *invalid* are ignored in every evaluation. The
  official Hard setting also drops almost all faces under 10 px tall (see
  `docs/evaluation_protocol.md`); our own protocol does not, so our numbers
  are not comparable with published Easy/Medium/Hard numbers. The degraded
  images are synthetic (our CCTV-style generator), so a clean reference exists.
  Only the val split is used, because test annotations are not public.
- **DARK FACE.** Real low-light images with real sensor noise. There is no
  clean reference, so PSNR/SSIM/LPIPS are not computed on it. The Google Drive
  link can hit a download quota; the notebook then prints how to download by hand.
- **ChokePoint.** Real surveillance-style video (portal cameras, people walking
  towards the camera). Because the provided ground truth gives eye positions
  rather than face boxes, our boxes are our own annotation and must be described
  as such in the paper. Frames from one video sequence never go into both splits.

## Considered and not used

| Dataset | Why not used now |
| --- | --- |
| UCCS | Needs an access agreement (breaks the no-application rule). Could be added later with the supervisor's approval. |
| CVBL-CCTV-Face | Lab dataset built for enhancement and recognition; access and its annotation type (detection boxes or not) to be checked with the supervisor before any use. |
| SCface | Face *recognition* dataset distributed under a signed agreement; not a detection benchmark. |
| QMUL-SurvFace | Face *recognition* dataset of cropped faces with identity labels; no full-frame detection boxes. |
| TinyFace | Low-resolution face *recognition* dataset (face crops); no detection boxes. |
| UFDD | Public detection dataset (weather, blur, lens obstructions), but not part of the approved design (DECISIONS.md §4). It was listed in an old config file by mistake and has been removed. Possible extra real-degradation test set if time allows. |

## Folder layout on Google Drive

Matches `src/frcd/colab.py` and `configs/paths.example.yaml`:

```
MyDrive/cvbl_face_restoration/
  datasets/
    wider_face/   WIDER_val.zip, wider_face_split.zip, eval_gt/*.mat
    dark_face/    DarkFace_Train.zip
    chokepoint/   groundtruth.tar.xz, README.txt, P1E_S1*, P2E_S1* (names as listed by Zenodo)
  weights/        buffalo_l/det_10g.onnx, facexlib/detection_Resnet50_Final.pth
  outputs/        manifests/, wider_val_full/, baseline_clean/, previews/
  logs/
```

Archives are extracted to the Colab local disk (`/content/data/`) once per session.
