# Literature search log — Stage 2

**Date of search:** 6 December 2026
**Searcher:** Ananya Shukla (with AI-assisted search tools; every included record was checked against its publisher, CVF, arXiv or official project page)

## Sources

| Source | What it covers | Use |
| --- | --- | --- |
| Consensus semantic search | Semantic Scholar, OpenAlex, PubMed records | 5 searches (page sizes 40, 30, 30, 30, 10) |
| Consensus research agent (Pro) | Same corpus, multi-step | 1 thread on the core question (link below) |
| Web search | Publisher pages, CVF Open Access, arXiv, project pages, GitHub | ~35 targeted queries |
| Official pages | CVF, IEEE Xplore records, ACM, Springer, IJCAI, arXiv, dataset sites | Metadata verification |

Consensus thread (core question): https://consensus.app/search/research-question-has-any-published-study-20152026/cLEqTnHgQTy0kFdWqJ7OOg/

## Consensus queries

1. `face detection performance after super-resolution or image enhancement on low-resolution degraded images` (40 records, from 2015)
2. `blind face restoration effect on downstream face detection and recognition evaluation GFPGAN CodeFormer` (30)
3. `joint image restoration and face detection low-light dark face detector end-to-end` (30)
4. `Devkatte Dubey Singh Hadid facial super-resolution hallucination` (10; CVBL work)
5. Research-agent brief: has any study compared multiple restorers as preprocessing for downstream face *detection*; list detection vs recognition studies; bicubic controls; hallucinated false positives.

## Main web query groups

- Restoration → face detection: GFPGAN/CodeFormer + face detection; super-resolution + RetinaFace; face SR evaluated by detection
- Low-light: DARK FACE, UG2+, HLA-Face, VE-LOL, Zero-DCE, LLIE survey, MAET
- Task-driven restoration: task-driven SR, denoising meets high-level tasks, haze removal and classification, RestoreDet, TaskGuard
- Datasets: WIDER FACE licence, UFDD, UCCS, SCface, QMUL-SurvFace, ChokePoint, CVBL datasets
- CVBL: CVBL-CCTV-Face, Dubey/Singh face SR, lab dataset page, dataset GitHub

## Screening

- Records returned: about 110 Consensus records + research-agent run + about 300 web results (with heavy overlap).
- Screened on title and abstract. Included: work on face detection under degradation, face restoration/SR, restoration evaluated on a downstream task, surveillance face datasets, and CVBL work.
- Excluded: medical/remote-sensing SR without face or detection link, deepfake detection, low-quality venues with no controls (kept only as examples), duplicates.
- **Core matrix:** 30 papers (`literature_matrix.csv`).
- **Supporting records:** 14 (listed in the review document).

## Limits of this search

- Not a full PRISMA protocol: one searcher, title/abstract screening, no double coding.
- Some paywalled papers were assessed from abstract, introduction and official pages only; this is marked in the matrix where it matters.
- "Not found" statements refer to this search only and will be re-checked before submission.

## 9 Dec 2026 — refresh before writing

Searches (web): face SR/restoration improving face detection in surveillance (2025);
blind face restoration hallucination / identity evaluation (2025); does restoration help
object detection, evaluation studies (2024–2025); diffusion-based blind face restoration
(2024–2025). Plus the full arXiv page of TaskGuard (2609.08011).

Findings that affect the novelty wording:
- TaskGuard (V. Pham, arXiv Sep 2026, unreviewed): restore-or-not controller for generic
  object detection (COCO, DAWN rain), image-level, trained on Gaussian degradation. Closest
  idea to H7. Our H7 differs: faces, super-resolution and face-prior restorers, decision per
  candidate face, invented-face risk. TaskGuard itself reports that utility varies within an
  image, which supports a per-region decision.
- Underwater enhancement -> detection studies (Saleem et al., Remote Sensing 2025; Awad et
  al., J. Imaging 2026): image quality metrics do not predict detection; effects vary per
  image; selective enhancement proposed. So "IQA does not predict detection" (H6) and
  "selective use" (H7) are not new in general; our claim must be limited to surveillance
  face detection with face-prior restoration, resolution control and invented-face audit.
- No study found (in these searches) that evaluates GFPGAN / CodeFormer / Real-ESRGAN as a
  plug-in before face detection with a bicubic control or a false-detection audit.
Rows 36–44 updated/added in the matrix; `candidate` rows must be verified before citing.

## 10 Dec 2026 — finalisation pass for 2024–2026 work

Sources: Consensus (Semantic Scholar/OpenAlex; year >= 2024), open web search, CVF open
access, ICLR proceedings, AAAI OJS, arXiv. Queries: blind face restoration hallucination
and identity fidelity (diffusion/GAN priors); face restoration or super-resolution before
face detection in surveillance; face detection robustness under blur, noise, compression
and low resolution; low-light face detection (DARK FACE); restoration utility for
downstream tasks vs perceptual quality. Screening on title/abstract; every added record
checked on its official page (venue, year, pages).

Added (9): miao2024waveface (CVPR 2024), wang2025osdface (CVPR 2025), chen2025ntireface
(CVPRW 2025), tao2025mgfr (ICLR 2025), cheng2018survface (arXiv), du2024dainet (CVPR
2024), wang2024lowlightfsr (AAAI 2024, DOI resolves), kim2024sr4ir (CVPR 2024),
chen2025unirestore (CVPR 2025). IEEE DOIs for the CVPR papers could not be resolved from
this environment, so official CVF/CVPR URLs are used instead of DOIs.

Not added: many 2024–2026 BFR method papers (BFRffusion, InterLCM, DynFaceRestore, ...):
one survey + representative methods suffice; low-venue face detection robustness papers
(weak evidence); 2026 arXiv-only task-utility preprints (unreviewed).

Outcome of the detection-side searches: no peer-reviewed study was found that places
pretrained face restorers in front of fixed face detectors on surveillance-quality images
with a size control and a hallucination audit, which is consistent with the gap stated in
Section 2 (still "to our knowledge").

Final reference list: 48 entries, all with DOI or official URL; 18 from 2024–2026.

## 24 Dec 2026 — check of works close to GRV (before writing)

Sources: open web search, arXiv, CVF open access, SSRN, Consensus. Queries: selective or gated
restoration before detection; restoring candidate regions and rejecting false detections; GFPGAN /
CodeFormer / Real-ESRGAN before face detection; selective re-detection with score calibration.

Closest works found (GRV = gate per face, restore, re-score with evidence from before restoration):
- Tommy et al., JOIV 9(3), 2025, doi 10.62527/joiv.9.3.3160: CCTV faces, two-step FSRCNN, then a
  DLib validator against false positives. Abstract read only; full text still to be read.
- TaskGuard (arXiv 2609.08011), SafeRestore (arXiv 2609.03475), DetAS (arXiv 2605.31174): decide
  per image whether a restored version is used; none names a face restorer.
- LQTARanker (Neurocomputing 704:134815, 2026): per-image enhance-or-not, as described in TaskGuard;
  not read.
- Bai et al. (CVPR 2018): super-resolves detector candidates and classifies face / non-face, trained
  together; no gate described.
- Yang and Seong (SSRN 6592821, 2026, preprint): candidate-guided acceptance and score calibration for
  a second detection pass on small objects; abstract read only.
- Spektor et al. (Technologies 14(12):858, 2026): enhancement, restoration and fine-tuning for road
  object detection, with paired bootstrap and Holm; relevant to the study design, not to GRV.

Effect on the wording: each part of GRV has a close relative, so the paper says "we propose GRV" and
does not call it novel or first. The study gap (face restorers before fixed face detectors, with a
size control and a count of invented faces) was still not filled by any work found.

## 24 Dec 2026 — survey closed, final reference list

The survey is closed after three rounds (6 December; 9-10 December; 24 December 2026). The paper cites 37
works: the data, models and measures the study uses, and the closest related work. 18 other checked
works are not cited; they are kept in `references_not_used.bib`, with a reason for each in
`reference_check.csv`. Unreviewed preprints are cited only when they are very close to the study
(TaskGuard, SafeRestore, Yang and Seong) and are named as preprints. One short update search is
planned just before submission.
