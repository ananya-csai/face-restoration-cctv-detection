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

## 9 Dec 2026 — refresh before writing (Claude)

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
