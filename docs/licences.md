# Licences and terms of use

Checked on 8 December 2026 on the official pages or the licence files in the
official repositories. A free download does not mean unrestricted use: almost
everything below is **non-commercial**, and several items forbid or limit
redistribution. This file is a record for the project, not legal advice.

What the project does with each item: downloads it to a private Google Drive,
runs it in Colab, and publishes only code, configuration, manifests (file names,
seeds, parameters), our own ChokePoint boxes, and aggregate numbers.

## First baseline (clean WIDER FACE, two detectors)

| Item | Licence / terms (where checked) | What it allows / forbids for us | Status |
| --- | --- | --- | --- |
| WIDER FACE images + annotations | CC BY-NC-ND 4.0 (official WIDER FACE page; Hugging Face card of `CUHK-CSE/wider_face`) | Non-commercial use with attribution. **No derivatives may be shared**: our degraded and restored WIDER images must not be redistributed (we don't). See open question 1 on paper figures. | OK with conditions |
| WIDER Easy/Medium/Hard `.mat` lists | Hosted in Pytorch_Retinaface (MIT); content derived from WIDER FACE annotations | Downloaded at run time from a pinned commit; not stored in this repo | OK |
| RetinaFace-R50 code | Pytorch_Retinaface: MIT (`LICENSE.MIT`). facexlib: MIT (`LICENSE` in the repo; note: its PyPI metadata says Apache-2.0, both permissive) | Free use; keep notices | OK |
| RetinaFace-R50 weights (`detection_Resnet50_Final.pth`) | Distributed by facexlib, which says to follow the original project's licence (Pytorch_Retinaface, MIT). The weights were trained on WIDER FACE (CC BY-NC-ND) | Use for research; we do not redistribute the weights | OK; see open question 2 |
| insightface library 2.1 | MIT ("for academic and commercial use", python-package README) | Free use | OK |
| SCRFD-10GF weights (`det_10g.onnx` from buffalo_l) | "Pretrained models provided with this library are for non-commercial research only" (insightface README). The README (update 2025-11-24) adds that licensing of the buffalo_l pack is handled by email | Non-commercial research use only; **never commit or share the ONNX file** | OK for this study; see open question 3 |
| onnxruntime / onnxruntime-gpu | MIT (package metadata of onnxruntime 1.29) | Free use | OK |
| PyTorch, torchvision | BSD-style (package metadata) | Free use | OK |
| NumPy, SciPy, scikit-image, pandas | BSD-style (package metadata) | Free use | OK |
| OpenCV (`opencv-python`) | Apache-2.0 (package metadata) | Free use | OK |
| matplotlib | PSF-based matplotlib licence (package metadata) | Free use | OK |
| PyYAML, tqdm | MIT; MPL-2.0 + MIT (package metadata) | Free use | OK |
| huggingface_hub, gdown | Not re-checked in this pass (download tools only; they do not change the terms of what they download) | — | Check before publishing the code release |
| ffmpeg / libx264 (H.264 degradation) | Colab's system ffmpeg; libx264 is GPL | We call it as a program and do not distribute it, so GPL terms do not reach our code | OK |

## Later stages (not used in the first baseline)

| Item | Licence (licence file in the official repo) | Consequence |
| --- | --- | --- |
| DARK FACE | No licence on the official page | Treat as research-only; cite UG2+; never redistribute images |
| ChokePoint | CC BY-NC 4.0 (Zenodo record 815657); cite Wong et al. 2011 | Non-commercial; adaptations allowed with attribution, so releasing our own boxes is allowed if we credit ChokePoint and keep the NC terms |
| Real-ESRGAN | BSD-3-Clause | Free use |
| GFPGAN | Apache-2.0, **except third-party parts** listed in its LICENSE (StyleGAN2 code under the NVIDIA licence, DFDNet parts under CC BY-NC-SA 4.0) | Research use fine; do not redistribute weights |
| CodeFormer | NTU S-Lab License 1.0 (non-commercial) | Non-commercial research only |
| DifFace | NTU S-Lab License 1.0 (non-commercial) | Non-commercial research only |
| Zero-DCE | No LICENSE file; README: "for non-commercial use only", "academic research purpose only", CC BY-NC 4.0 | Non-commercial research only |
| LPIPS | Not re-checked in this pass | Check before Week 2 |

## Decisions (9 Dec 2026, made without asking the supervisor, at Ananya's request)

1. **Paper figures:** no degraded, restored or annotated-over WIDER FACE image appears in
   any figure (ND forbids sharing adapted versions; academic use does not change that).
   WIDER FACE is used only for numbers. Qualitative figures use **ChokePoint** frames
   (CC BY-NC 4.0 allows adapted versions with attribution), credited in the caption.
   DARK FACE (no licence stated) is also not shown in modified form.
   *Re-checked 23 Dec 2026.* ChokePoint: Zenodo record 815657 states CC BY-NC 4.0; the official page
   (arma.sourceforge.net/chokepoint) allows use for non-commercial research and names scientific
   publications. Conditions: cite Wong et al. 2011 and NICTA, keep the licence notice, and say clearly that the
   pictures were altered. Neither page says anything about showing the people, so that is an ethics question for the
   supervisor and the venue. WIDER FACE: CC BY-NC-ND on the official page. DARK FACE: no terms on the UG2+ page.
2. **SCRFD / buffalo_l:** kept. Our use is non-commercial academic research, and the
   weights are never redistributed. The paper states the source and terms.

## Earlier open questions (now decided above)

1. **Paper figures with WIDER FACE.** A figure showing a degraded or restored
   WIDER image is, strictly, sharing an adapted version of a CC BY-NC-ND image.
   Many papers do this, but the licence text does not allow it. Options: ask the
   supervisor; use ChokePoint frames (CC BY-NC allows adaptations) for the
   qualitative figures; or show WIDER examples only as unmodified originals.
2. **Weights trained on a non-commercial dataset.** RetinaFace weights carry an
   MIT code licence but were trained on CC BY-NC-ND data. For a non-commercial
   academic study this is the normal situation; it would matter only for
   commercial use.
3. **buffalo_l terms.** insightface states non-commercial research use for all
   its pretrained models and, since November 2025, refers licensing questions for
   buffalo_l to an email address. Our use (non-commercial research, no
   redistribution) fits the stated terms. If the supervisor wants extra safety,
   SCRFD weights from the SCRFD model zoo can replace `det_10g.onnx`, at the
   cost of re-checking the published numbers.
4. **Non-commercial terms and the publisher.** Publishing results (numbers,
   figures) in a paper is academic use. Publishing in a venue run by a commercial
   publisher is normal practice for NC datasets, but worth confirming with the
   supervisor if a figure contains dataset images.
5. **People in the images.** WIDER FACE, DARK FACE and ChokePoint show real,
   identifiable people. We do no recognition and no identity analysis and keep
   figures to the minimum needed. (Updated 23 Dec 2026: enlarged cut-outs come from
   ChokePoint only. They show background spots, plus at most one real person, the
   same in `fig_face` and `fig_damage_examples`; both are optional. Decided by
   Ananya on 23 Dec 2026: they may be used, since the licence allows it; the supervisor sees them in the full
   draft before submission. `fig_failures` shows a second person and is described in the text instead.)

## Vendored code (`src/frcd/vendor/`)

Network definitions are copied into the repository because basicsr does not
build on Colab's Python 3.13. Each file names its source repository, commit and
licence in its header; licence texts are in `src/frcd/vendor/licenses/`.
BasicSR, Real-ESRGAN and GFPGAN parts: Apache-2.0 / BSD-3. CodeFormer parts:
NTU S-Lab 1.0, which allows redistribution for non-commercial purposes with the
licence kept. Zero-DCE model code: non-commercial research only (CC BY-NC 4.0,
README excerpt kept). Weights are not vendored; `restore.py` downloads them from
the official releases and checks SHA-256.


## YOLO5Face (third detector, added 9 Dec 2026)

- Code: https://github.com/clibdev/yolov5-face (fork of deepcam-cn/yolov5-face with
  PyTorch >= 2.5 fixes), pinned commit d3246815d8747d26a91bf980afef2485bc29f839.
  Licence: GPL-3.0. We clone and call it at run time; none of its code is copied into
  this repository.
- Weights: `yolov5m-face.pt` from the fork's release page (listed there as an original
  pretrained model), SHA-256 ca90ccc1b76c06d330a501bdb2cba63d3740fd3ef39baea89c7acc602557a4a2.
  Loaded with `torch.load(weights_only=True)` and an explicit list of allowed classes.
- Paper: Qi, Tan, Yao, Liu, "YOLO5Face: Why Reinventing a Face Detector", ECCV Workshops 2022
  (arXiv:2105.12931).
