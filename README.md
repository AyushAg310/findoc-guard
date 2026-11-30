<div align="center">

# FinDoc Guard

**Phone photo or video of a cheque or invoice → a checked, structured record and an explainable fraud report.**

[![CI](https://github.com/AyushAg310/findoc-guard/actions/workflows/ci.yml/badge.svg)](https://github.com/AyushAg310/findoc-guard/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![Tests](https://img.shields.io/badge/tests-246%20passing-brightgreen)
![Coverage](https://img.shields.io/badge/coverage-94%25-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)

[What it does](#what-it-does) · [Results](#results) · [What's new](#whats-new-compared-with-earlier-work) · [How it works](#how-it-works) · [Run it](#quick-start) · [Learning guide](docs/learn/README.md)

![Review screen: a cheque whose amount in words and figures disagree](docs/images/phase8_review.png)

</div>

FinDoc Guard is a computer vision system for Indian cheques and GST invoices. You upload a phone
photo or a short video; it finds the page, **flattens it (in 3D if the paper is bent)**,
recognises the bank, reads every field, runs fraud checks and gives a **0–100 risk score with the
reason for every point**. A reviewer approves, escalates or rejects it in a web app.

> Built by **Ayush** ([@AyushAg310](https://github.com/AyushAg310)) and **Jash** as the Computer
> Vision term project at LNMIIT Jaipur. Only synthetic or consented documents are used; real
> cheques, models and datasets are never committed.

## What it does

| Stage | Technique | Code |
| --- | --- | --- |
| Video → best frame | KLT optical flow with a forward-backward check, homography + RANSAC, keyframe selection | [`findoc/track/`](findoc/track) |
| Find the page | **U-Net** segmentation (PyTorch → ONNX, run in OpenCV DNN), classical edge fallback | [`findoc/segment/`](findoc/segment), [`preprocess/detect.py`](findoc/preprocess/detect.py) |
| Flatten a bent page | **Structure from motion** (SIFT, essential matrix, PnP, bundle adjustment, focal-length search), thin-plate surface, **ARAP** unrolling | [`findoc/recon3d/`](findoc/recon3d) |
| Flatten a flat page | Perspective homography, shadow removal | [`preprocess/`](findoc/preprocess) |
| Which bank? | SIFT + RANSAC against each bank's blank cheque | [`localize/align.py`](findoc/localize/align.py) |
| Read the fields | Template ink subtraction + EasyOCR; LayoutLMv3 for invoices | [`findoc/recognize/`](findoc/recognize) |
| Edited areas | JPEG recompression error curves per 16×16 block + gradient-boosted trees → heatmap | [`fraud/tamper.py`](findoc/fraud/tamper.py) |
| Same cheque twice | SIFT on the handwriting + RANSAC | [`fraud/duplicates.py`](findoc/fraud/duplicates.py) |
| Signature | HOG + ink-layout grid, compared with the account's saved signatures | [`fraud/signature.py`](findoc/fraud/signature.py) |
| Rules | Amount in words = figures, stale / post-dated, IFSC, MICR, GSTIN check digit, GST arithmetic | [`fraud/rules.py`](findoc/fraud/rules.py), [`fraud/invoice_rules.py`](findoc/fraud/invoice_rules.py) |
| Risk score | Points × severity × confidence, every contribution listed | [`fraud/risk.py`](findoc/fraud/risk.py) |
| Product | FastAPI + PostgreSQL job queue (`SKIP LOCKED`), React review desk, audit log, Docker | [`app/`](app), [`frontend/`](frontend) |

## Results

Every step is compared with the simple way of doing it, on data where the right answer is known.

| Step | FinDoc Guard | Simple baseline |
| --- | --- | --- |
| Choosing the video frame: fields read correctly | **94.4%** | 19.0% (first frame) |
| Finding the page in 320 hard photos | **96%** | 45% (edge detection) |
| Flattening a folded cheque: position error (% of width) | **0.072%** | 0.179% (2D homography) |
| Recognising the bank (144 photos, 12 banks) | **100%**, box overlap 0.995 | — |
| Tamper map: edited vs untouched pixels (AUC) | **0.953** on the original capture | 0.858 on the flattened page |
| Forged cheques: edited field named / clean flagged | **97.5%** / **0%** | — |
| Invoice line items at 3% OCR errors (F1) | **0.93** (LayoutLMv3) | 0.63 (rules) |
| Photo to review-ready / 500 queued jobs | **~2.5 s** / each processed exactly once | — |

On 15 real invoice photos with planted mistakes, all 15 were caught (1 of 15 clean invoices was
sent for a second look). Most figures are on synthetic data, because only synthetic data gives exact
ground truth (true corners, true 3D shape, true edited pixels) and real cheques are private. The
scripts are in [`experiments/`](experiments) and every number is explained in the
[learning guide](docs/learn/README.md).

## What's new compared with earlier work

| Earlier work | What it does | What FinDoc Guard adds |
| --- | --- | --- |
| DocUNet (CVPR 2018), DewarpNet (ICCV 2019) | A network *guesses* the paper's shape from one photo | Measures the real shape from a few video frames, unrolls it like paper (no stretching), and falls back to 2D when the page is flat |
| COLMAP (CVPR 2016) | General structure from motion | Tuned for a nearly flat sheet on a desk: focal-length search, desk-relative surface, checks that reject a collapsed reconstruction |
| JPEG ghosts (Farid 2009), DocTamper (CVPR 2023) | Forgery detection on clean images and scans | Detects edits on the **original capture before flattening** (which would erase the traces), then maps the heatmap onto each cheque field |
| LayoutLMv3 (ACM MM 2022) | Reads document layouts | Fine-tuned on synthetic GST invoices; its output is cross-checked by the invoice arithmetic |

## How it works

```mermaid
flowchart LR
    A[Photo or video] --> B{Video?}
    B -- yes --> C[KLT tracking<br/>best frame + keyframes]
    B -- no --> D
    C --> D[Quality check<br/>blur, exposure]
    D --> E[Find page<br/>U-Net]
    E --> F{Page bent?}
    F -- yes --> G[3D: SfM + ARAP<br/>flatten]
    F -- no --> H[2D homography]
    G --> I[Bank template<br/>SIFT + RANSAC]
    H --> I
    I --> J[Read fields<br/>OCR / LayoutLMv3]
    J --> K[Rules]
    E -. original capture .-> L[Tamper heatmap]
    I --> M[Duplicate + signature]
    K --> N[Risk score<br/>with reasons]
    L --> N
    M --> N
    N --> O[Review desk<br/>approve / escalate / reject]
```

Each step is a function that takes the `Document` and returns it with more filled in; the order is
in [`findoc/pipeline.py`](findoc/pipeline.py). Every Python file in `findoc/` has line-by-line
comments.

## Engineering

- **Tests and CI:** 246 tests, 94% coverage, `ruff` lint and format, all run by GitHub Actions on every push.
- **Service:** FastAPI with OpenAPI docs, JWT and API keys, three roles, RFC 9457 errors, `/health` and Prometheus `/metrics`.
- **Job queue:** a PostgreSQL table with `FOR UPDATE SKIP LOCKED`; 500 jobs with several workers ran exactly once each, and 2 workers were 1.97× faster than 1.
- **Privacy:** account numbers masked in the API and covered in every image, EXIF stripped, raw uploads purged after 30 days.
- **Deploy:** `docker compose up` for PostgreSQL, the API and N workers.

## Limitations

- Most evaluation is on synthetic cheques; a consented real dataset is the next step.
- A real bank needs a template (drawn once in the template editor) before its cheques can be read.
- The page finder can mistake a white sheet under the cheque for the page; photograph cheques on a darker surface.
- The tamper model is trained on JPEG photos, so for videos (H.264) the heatmap is shown but not scored.
- 3D flattening of a full-resolution phone video can take one to two minutes on a CPU.
- Signature checking compares shape only, so a careful tracing can pass. Scores support a human reviewer; they do not replace one.

## The review desk

**A web service and review desk (Phase 8).** Upload photos or videos from the browser or
through the REST API. Workers process them in the background. Every screen leads with the
result: an upload turns into a live card that steps through the pipeline and ends with the
verdict, the main reason and the amount; the queue says why each document was flagged and how
much it is for. A reviewer opens one and sees a **verdict card** first (score gauge, a
suggested action, what the score is made of), then the page with every field box (colour = how
confident the reading was), the checks that fired with their reasons and points, and the
fields to correct. Clicking a flag lights up its region on the page. **A** approves, **R**
rejects and **E** escalates (an admin decides escalations), and everything goes into an
audit trail. Results export to Excel or JSON.

| A page nothing could be read from goes to a person | Dark mode |
| --- | --- |
| ![Not verified](docs/images/not_verified.png) | ![Dark mode](docs/images/review_dark.png) |

The review screen has:
- a **before / after** slider between the photo as taken and the flattened page;
- zoom and pan;
- the tamper heatmap laid over the page with an opacity slider (**H**);
- **J** / **K** to step through the queue, and "approve and open the next";
- a command palette (**Ctrl K**), shortcuts help (**?**) and dark mode.

The queue sorts, selects and decides in bulk. An **Overview** page starts with outcomes: money
stopped by reviewers and sent for a closer look, how often reviewers agreed with the risk score,
and the time to a decision. Below are charts of volumes, decisions, risk scores and why
documents are flagged.

| Upload: each file ends in its result | Overview: outcomes first |
| --- | --- |
| ![Upload results](docs/images/phase8_upload_results.png) | ![Overview](docs/images/phase8_overview.png) |

**Cheque banks:** twelve fictional built-in banks for synthetic data, each with its own colour,
security pattern and logo. Real banks are added by an admin in the **template editor**: upload
a blank leaf, drag the field boxes into place, save. The bank is recognised from the next
upload. Its template stays on that machine and is git-ignored.

- **API:** FastAPI with OpenAPI docs at `/docs`. Authentication is by JWT for people and
  hashed API keys for systems. Roles are submitter, reviewer and admin, and other users'
  documents answer 404. Errors use RFC 9457 problem details. `/health` and Prometheus
  `/metrics` are included.
- **Jobs:** the PostgreSQL table is the queue (`FOR UPDATE SKIP LOCKED`), with 3 attempts,
  requeueing of jobs from crashed workers, and live stage progress.
- **Privacy:**
  - account numbers are masked in the API and covered in every rendered image;
  - uploads are re-encoded, which strips EXIF;
  - raw media is purged after 30 days;
  - documents are deleted on request.
- **Deploy:** run `docker compose up` for PostgreSQL, the API and N workers. On one machine,
  `findoc api serve` uses SQLite.

| Measured (PostgreSQL, CPU, EasyOCR) | Result |
| --- | --- |
| Cheque photo, upload to decision-ready | 2.3-2.6 s (target: 20 s on CPU) |
| Invoice photo | ~15 s (almost all full-page OCR) |
| 500 queued cheques, 1 / 2 workers (2-core machine, OCR off) | 12.5 / 6.3 min: 40 / 79 per minute, 1.97× |
| Lost or repeated jobs | none: every document processed exactly once |
| Bank identification, 144 synthetic cheque photos, 12 banks | 100% |

## How each stage works


**GST invoices (Phase 7).** An invoice photo is classified (cheque / invoice / receipt / other),
read, and its fields and line items are extracted: vendor, buyer, both GSTINs, invoice number,
date, the item table (description, HSN, quantity, rate, amount), subtotal, CGST/SGST or IGST,
and total. Then it's checked:

- **GSTIN**: format, state code and the official mod-36 check character;
- **arithmetic**: lines, subtotal, GST rate, CGST = SGST, total. It uses the invoice's own
  redundancy (sum of lines, amount in words) to tell an OCR misread from a wrong number;
- **tax type**: CGST + SGST within a state, IGST between states.

Extraction runs either rule-based (keyword anchors and table geometry, no training) or with
**LayoutLMv3** fine-tuned on synthetic Indian invoices (text + layout + image). Results export to
Excel (`findoc export`).

| Extraction, 90 synthetic invoices, OCR errors 0% / 1% / 3% | Header field F1 | Line-item cells |
| --- | --- | --- |
| Rules | 1.00 / 0.92 / 0.82 | 1.00 / 0.88 / 0.63 |
| LayoutLMv3 (fine-tuned on an RTX 3050, ~50 ms per invoice) | 1.00 / 0.95 / **0.86** | 1.00 / 0.98 / **0.93** |
| Real EasyOCR on 30 invoice photos, LayoutLMv3 | 0.94 | 0.95 |

| Invoice checks (40 per kind), OCR errors 0% / 1% | Result |
| --- | --- |
| Clean invoices sent to review | 0% / 15% |
| Wrong total, wrong line, wrong tax type caught | 100% / 88-98% |
| Invalid GSTIN sent to review | 90% / 90% |
| Real EasyOCR, 30 photos: clean sent to review / planted errors caught | 7% / 100% |

The [Phase 7 guide](docs/learn/phase-7-invoices.md#38-results-experimentsresultsphase7json) has
the 3% numbers, how the false alarms were brought down, and the GPU steps for LayoutLMv3.

**Fraud engine (Phase 6).** Three checks that consistent-looking fraud can't hide from, and one
explainable risk score:

- **Edited photo** (`TAMPER_REGION`): a small gradient-boosted model reads JPEG compression
  traces per 16x16 block **on the original capture**; its heatmap is then carried to the flat
  page through the same homography or 3D correspondence map, so dewarping never touches the
  evidence. The report names the field that was changed.
- **Duplicate presentation** (`DUPLICATE`): the handwriting left after template subtraction is
  matched (SIFT + RANSAC) against an index of cheques already seen.
- **Signature** (`SIGNATURE_MISMATCH`): shape descriptors compared with the account's reference
  signatures.
- **Risk score**: points x severity x confidence per fired check, capped at 100, with low /
  medium / high bands and every contribution listed.

<p align="center"><img src="docs/images/phase6_demo.jpg" width="640" alt="Phase 6: forged cheque photo with the amount rewritten; tamper heatmap computed on the original and mapped onto the flat page highlights the amount, risk 89/100 high"></p>

Measured on synthetic captures ([`experiments/phase6_tamper_eval.py`](experiments/phase6_tamper_eval.py),
[`experiments/phase6_fraud_eval.py`](experiments/phase6_fraud_eval.py)):

| Tamper detection, 40 clean + 40 forged photos | Pixel AUC | Cheque AUC | Edited field named |
| --- | --- | --- | --- |
| Model on the **original, heatmap mapped** to the flat page | **0.953** | **0.956** | **97.5%** |
| Model trained on flat pages, run on the flat page | 0.858 | 0.923 | 90.0% |
| Untrained JPEG ghost, original + map / flat page | 0.707 / 0.602 | 0.446 / 0.398 | 20% / 8% |

| End to end | Result |
| --- | --- |
| Forged photos flagged / clean photos flagged | 77.5% / 0% (retype 100%, splice 69%, copy-move 62%) |
| Duplicate: second photo of a cheque matched / false matches | 20 of 20 / 0 of 82 |
| Signature: random / skilled forgeries caught; genuine sent to review | 100% / 87%; 13% |

On 6 bent-cheque videos the mapped heatmap also wins on pixel AUC (0.77 vs. 0.72), but that's
too few videos for a cheque-level conclusion. All forgeries and signers are synthetic; the
[Phase 6 guide](docs/learn/phase-6-fraud-engine.md#38-results) explains the limits.

**Folded and curled cheques flattened in 3D (Phase 5).** From a few seconds of video, the
document's 3D shape is reconstructed (structure from motion: SIFT, essential matrix and
homography initialisation, PnP, bundle adjustment with focal-length search), a smooth surface is
fitted to the page, and the surface is unrolled flat with ARAP, the way paper actually unbends.
Flat pages are recognised first and keep the exact 2D homography.

<p align="center"><img src="docs/images/phase5_demo.jpg" width="760" alt="Phase 5: folded cheque in a video frame, its reconstructed 3D surface, 2D homography result vs. 3D flattening"></p>

Measured on 15 synthetic hand-held videos with exact ground truth (4 s, 1280x720; error left
after the best homography to the true flat cheque, % of cheque width;
[`experiments/phase5_recon_eval.py`](experiments/phase5_recon_eval.py)):

| Bend | 2D homography | 3D, focal estimated | 3D, calibrated camera |
| --- | --- | --- | --- |
| Flat | 0.244% | kept 2D (correct) | kept 2D |
| Wave | 0.397% | 0.270% | 0.277% |
| Curl (one end) | 0.170% | 0.166% (2 of 3 judged flat) | 0.163% |
| Curl (both ends) | 0.376% | 0.258% | 0.276% |
| Fold | 0.179% | **0.072%** | 0.094% |

3D adds 15-55 s per clip on a laptop CPU, about a third of that once the phone is calibrated
with a printed checkerboard (`findoc calibrate`). How the result went from losing to 2D to
winning (a biased metric, then an ARAP solver stopped too early) is in the
[Phase 5 guide](docs/learn/phase-5-3d-reconstruction.md#39-results-experimentsphase5_recon_evalpy).

**Page detection that doesn't depend on the background (Phase 4).** Real phone videos showed the
classical detector failing on a pale wooden board (it outlined the whole board) and on patterned
cloth. A small U-Net, trained only on synthetic images with deliberately hard backgrounds and
run through OpenCV DNN (no PyTorch needed at runtime), now finds the page; the classical
detector remains as a fallback.

Measured on 320 hard synthetic images (1280x720, unseen documents) plus 160 where the page runs
off the frame ([`experiments/phase4_segmentation_eval.py`](experiments/phase4_segmentation_eval.py)),
model trained in 55 min on an RTX 3050 laptop GPU (validation IoU 0.993):

| Metric | Classical | Learned |
| --- | --- | --- |
| Page found (corners within 2% of the diagonal) | 45% | 96% |
| ... on a near-white table / bright board / white-text poster | 5% / 8% / 25% | 100% / 88% / 100% |
| Corner error when found (% of diagonal) | 0.56% | 0.14% |
| Cut-off page wrongly called whole | 0% | 0% |

On three real phone videos, the learned detector processes the one filmed correctly (whole
cheque on a pale wooden board: 102 of 137 frames usable, 7 keyframes, rectified to 2.28:1, a
standard cheque is 2.21:1), which the classical detector rejected, and still rejects the two
where the cheque runs off the frame.

**Video (Phase 3).** Film the cheque for a few seconds instead of taking a photo. The document is
tracked through every frame with KLT optical flow (Shi-Tomasi corners, pyramidal Lucas-Kanade,
forward-backward check, RANSAC homography, drift correction and SIFT re-localisation when it
leaves the view). The sharpest, most head-on frame goes to the cheque pipeline, and a set of
sharp keyframes from spread-out viewpoints is kept for 3D reconstruction (Phase 5):

<p align="center"><img src="docs/images/phase3_demo.jpg" width="760" alt="Phase 3: blurred frame skipped, best frame chosen, sharpness over time with keyframes, keyframe contact sheet"></p>

Measured on 18 synthetic hand-held clips (4 s, 1280x720) with exact ground truth: clean, a thumb
covering a corner, and the camera panning away and back
([`experiments/phase3_tracking_eval.py`](experiments/phase3_tracking_eval.py)):

| Metric | Result |
| --- | --- |
| Corner error, clean / thumb / pan-away (% of frame diagonal) | 0.14% / 1.34% / 0.26% |
| In-view frames tracked through pan-away and back | 99.5% |
| Keyframes blurred > 3 px (selected vs. evenly spaced) | 0% vs. 18.5% |
| Bank identified on the selected frame vs. first / random frame | 100% vs. 22% / 44% |
| Field accuracy with real OCR (EasyOCR, RTX 3050, v0.4.0) on selected vs. first / random frame | 94.4% vs. 19.0% / 44.4% |
| Processing time for a 4 s clip (laptop CPU, no OCR) | ~2.6 s |

On these clips a per-frame page detector is as accurate as tracking (0.14% on clean clips), so
tracking is not claimed to be more accurate. Its value is consistent outlines across frames for
keyframe selection, recovery when the edges are hidden or out of view, and the point tracks
Phase 4 needs ([discussion](docs/learn/phase-3-video-tracking.md#39-experimentsphase3_tracking_evalpy-results)).

**Cheques (Phase 2).** A cheque photo is matched to its bank's template with SIFT features and a RANSAC
homography, every field box is placed, the pre-printed template is subtracted so only the
writing remains, and each field is read, parsed and checked:

<p align="center"><img src="docs/images/phase2_demo.jpg" width="760" alt="Phase 2: cheque detected, registered to template, field crops after template subtraction"></p>

Checks so far: amount in words vs. figures (Indian lakh/crore system), stale and post-dated
cheques (RBI 3-month validity), IFSC / account / MICR format, missing signature.

Measured on 120 synthetic cheque photos from four fictional banks
([`experiments/phase2_cheque_eval.py`](experiments/phase2_cheque_eval.py)):

| Metric | Result |
| --- | --- |
| Bank template identification | 100% |
| Field-box IoU vs. ground truth (mean / worst) | 0.995 / 0.982 |
| Signature presence | 100% |
| Median template matching time (4 templates, laptop CPU) | ~0.2 s (v0.9.1: ~1 s with 12-13 banks on a 2-core machine; it grows with the number of banks) |

With **real OCR** (EasyOCR on an RTX 3050 laptop GPU, 100 cheques, v0.3.2):

| Metric | Result |
| --- | --- |
| Field accuracy: date, payee, amount in words and figures, account, IFSC, MICR | 100% each |
| Fraud recall: amount mismatch / stale / post-dated / unsigned | 100% each |
| Clean cheques with any flag (false alarms) | 0% |
| Field reading time per cheque (GPU) | ~0.5 s |

Getting the boxed date digits right took an ablation: read as written 96%, re-spaced 45% (the
recogniser splits the slashed zero into "0" + "8"), digit by digit 100%. The pipeline tries them in
turn and keeps the first valid calendar date
([ablation](experiments/date_reading_ablation.py), v0.3.0: 94% date accuracy, 8% false alarms).
A simulated-OCR sweep shows how errors would hurt: at a 2% character error rate fraud recall stays
high but false alarms rise, mostly from a misread digit looking like an altered amount, which is
why the Phase 6 risk score weights every check by OCR confidence
([details](docs/learn/phase-2-cheques.md#312-experimentsphase2_cheque_evalpy-results)).

**Any document (Phase 1).** Quality gate, page detection, perspective correction, shadow removal
and OCR: 100% page detection and 0.10% mean corner error on 200 synthetic photos
([details](docs/learn/phase-1-flat-photo.md#311-experimentsphase1_detection_evalpy-measuring-the-pipeline)).

<p align="center"><img src="docs/images/phase1_demo.jpg" width="640" alt="Phase 1: detected page, perspective corrected, shadows removed"></p>

Synthetic data is easier than real photos; real-capture results will be added in Phase 9.

## Architecture

<p align="center"><img src="docs/diagrams/architecture.png" width="760" alt="FinDoc Guard architecture"></p>

<details>
<summary>End-to-end processing flow</summary>
<p align="center"><img src="docs/diagrams/pipeline-flow.png" width="760" alt="Pipeline flow"></p>
</details>

<details>
<summary>3D reconstruction and flattening module</summary>
<p align="center"><img src="docs/diagrams/recon3d-module.png" width="760" alt="3D module"></p>
</details>

Full requirements and design: [`docs/FinDoc_Guard_SRS_SDD.pdf`](docs/FinDoc_Guard_SRS_SDD.pdf).

**Learning guide:** every file is explained, phase by phase, in [`docs/learn/`](docs/learn/README.md).

## Roadmap

Each phase is a working, demoable increment released as a new minor version.

| Phase | Version | Adds | Status |
| --- | --- | --- | --- |
| 0 | 0.1 | Scaffold: package, CLI, tests, CI, Docker | ✅ Done |
| 1 | 0.2 | Flat-photo pipeline: quality gate, detection, rectification, OCR | ✅ Done |
| 2 | 0.3 | Cheque understanding: templates, field recognition, amount-in-words, rules | ✅ Done |
| 3 | 0.4 | Video + KLT tracking + keyframe selection | ✅ Done |
| 4 | 0.5 | Learned page detection: U-Net document segmentation trained on synthetic hard backgrounds, ONNX | ✅ Done |
| 5 | 0.6 | 3D reconstruction: SfM, surface fit, ARAP flattening, camera calibration | ✅ Done |
| 6 | 0.7 | Fraud engine: tamper mapping, duplicates, signature, risk score | ✅ Done |
| 7 | 0.8 | Invoices: classifier, rules + LayoutLMv3 extraction, GSTIN, invoice arithmetic, Excel export | ✅ Done |
| 8 | 0.9 | Product: FastAPI, PostgreSQL, workers, React review UI (results-first in 0.9.2, "security paper and stamps" design in 0.9.5), Docker Compose | ✅ Done |
| 9 | 1.0 | Evaluation, ablations, demo video, term paper | ⏳ Next |

Phase 4 was added after real phone videos showed that classical page detection depends on the
background (it failed on a pale wooden board and on patterned cloth); 3D reconstruction moved to
Phase 5.

## Quick start

```bash
git clone https://github.com/AyushAg310/findoc-guard.git
cd findoc-guard
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e ".[dev,ui]"        # add ",ocr" for text recognition (installs PyTorch)

findoc --help
findoc process data/samples/synthetic_cheque_mismatch.jpg --save-dir outputs
findoc process data/samples/synthetic_shadow.jpg --save-dir outputs --out outputs/result.json
findoc synth --kind cheque --n 20  # synthetic cheque photos with ground truth
findoc synth --kind video --n 1 --seed 3 -o data/synthetic/video   # hand-held cheque video
findoc process data/synthetic/video/video_0003.mp4 --save-dir outputs   # tracking + keyframes
pip install -e ".[train]"         # PyTorch + onnx, only to train the page detector
findoc segment train              # ~55 min on a laptop GPU; writes models/docseg.onnx
findoc segment check photo.jpg    # what the page detector sees
findoc synth --kind video --n 1 --seed 4 --bend fold -o data/synthetic/fold   # folded cheque
findoc process data/synthetic/fold/video_0004.mp4 --save-dir outputs   # 3D: points, mesh, flat page
findoc calibrate board.mp4 --save # phone focal length from a printed checkerboard (faster 3D)
findoc tamper train               # ~5 min on a CPU; writes models/tamper.pkl
findoc classify train             # ~2 min on a CPU; cheque / invoice / receipt / other
findoc synth --kind invoice --n 5 # GST invoice photos with ground truth
pip install -e ".[layout]" && findoc invoice train   # LayoutLMv3 on a GPU (~21 min, 2 epochs)
findoc process invoice.jpg --out outputs/inv.json && findoc export outputs/*.json --out invoices.xlsx
findoc process cheque.jpg --register            # check, then add to the duplicate index
findoc signatures add 123456789012 ref1.jpg ref2.jpg   # reference signatures of an account
findoc process cheque.jpg --account 123456789012 --save-dir outputs   # + signature check
findoc templates list
streamlit run demo/streamlit_app.py
pytest
```

For GPU OCR on Windows with an NVIDIA card, install the CUDA build of PyTorch first
(see [pytorch.org](https://pytorch.org/get-started/locally/)), then `pip install -e ".[ocr]"`.

### The web service (Phase 8)

On one machine (SQLite, a worker thread inside the server):

```bash
pip install -e ".[api,ocr]"
cd frontend && npm ci && npm run build && cd ..      # the review UI (Node 18+)
findoc api create-user --email you@example.com --role admin
findoc api serve                                      # http://127.0.0.1:8000 (API docs: /docs)
```

The full stack with Docker (PostgreSQL, API, workers):

```bash
cp .env.example .env          # set the passwords and the JWT secret
docker compose up --build     # http://localhost:8000, admin from .env
docker compose up --scale worker=3
```

For UI development, run `npm run dev` in `frontend/` (http://localhost:5173). It sends API calls
to `findoc api serve`.

The CLI in Docker:

```bash
docker build -t findoc-guard .
docker run --rm -v "$PWD:/work" -w /work findoc-guard process data/samples/synthetic_tilted.jpg --no-ocr
```

## Project structure

```
findoc-guard/
├── findoc/              # Core library
│   ├── pipeline.py      # Stage-based pipeline and process() entry point
│   ├── types.py         # Document, Field, CheckResult models
│   ├── cli.py           # `findoc` command-line tool
│   ├── preprocess/      # Phase 1  quality, detection, rectification
│   ├── segment/         # Phase 4  learned page detection: U-Net, ONNX inference
│   ├── recognize/       # Phase 1-2 OCR, handwriting, MICR, amount parser
│   ├── classify/        # Phase 7  document-type classifier (cheque/invoice/receipt/other)
│   ├── localize/        # Phase 2  cheque templates, SIFT + RANSAC registration
│   ├── track/           # Phase 3  KLT tracking, keyframes
│   ├── recon3d/         # Phase 5  SfM, surface fit, ARAP flattening, calibration
│   ├── fraud/           # Phase 2  rules; Phase 6 tamper, duplicates, signature, risk score
│   └── export/          # Phase 7  Excel export
├── app/                 # Phase 8  FastAPI service: routers, models, auth, job worker
├── frontend/            # Phase 8  React + TypeScript review UI (Vite)
├── data/                # Synthetic generators and samples (no real documents)
├── experiments/         # Evaluation configs and notebooks
├── docs/                # SRS/design document and diagrams
└── tests/
```

## Tech stack

Python · OpenCV (SIFT, KLT, homography, DNN) · PyTorch (U-Net, exported to ONNX) · Hugging Face Transformers (LayoutLMv3) · SciPy (bundle adjustment, ARAP) · scikit-learn (tamper and document-type models) · EasyOCR · FastAPI · SQLAlchemy · PostgreSQL · React + TypeScript (Vite) · Docker Compose · GitHub Actions

## Responsible use

This is a decision-support tool: a human reviewer makes the final decision. Fraud scores can be
wrong, so every flag shows its evidence and confidence. Only synthetic or consented documents
are processed or stored.

## License

[MIT](LICENSE)
