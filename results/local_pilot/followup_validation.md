# Follow-up validation

## Receipt extraction

I evaluated Date and Total on the first 60 rows of the SROIE test split at mirror revision `bffe40c26759f3376ec2b3ae9031dbba54cd587c`. These are real scanned receipts. The benchmark compares both extractors on the same OCR lines. Scoring ignores whitespace and case and retains punctuation, including dates and decimal separators. An ambiguous result has multiple candidates and requires a reviewer. [SROIE dataset](https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE) · [Frozen rows](../../manifests/sroie_test_60.json) · [Per-receipt outcomes](receipt_validation.json)

| Field | Matcher | Exact | Wrong | Missing | Ambiguous |
| --- | --- | ---: | ---: | ---: | ---: |
| Date | Inline | 0 | 7 | 53 | 0 |
| Date | Layout | 0 | 7 | 53 | 0 |
| Total | Inline | 1 | 2 | 56 | 1 |
| Total | Layout | 1 | 9 | 47 | 3 |
| Date | Layout with sparse-text OCR | 2 | 1 | 57 | 0 |
| Total | Layout with sparse-text OCR | 5 | 10 | 44 | 1 |

Layout with automatic OCR recovered more candidates for Total, with no increase in exact matches. Sparse-text OCR was selected using a separate 20-receipt training split check and was tested on the same 60 test receipts. It increased exact totals from 1 to 5 and still produced 10 wrong totals. [Sparse-text results](receipt_validation_sparse.json) Values inferred from position carry a review flag. The result establishes a baseline for better layout and field validation. The dataset has date and total labels and leaves invoice numbers and Indian GSTIN outside this check.

## Multilingual OCR

The extended sample has 50 IndicVisionBench pages, five per language, including the 30 original pages. It averaged 23.1% character error, 50.2% word error and 0.91 seconds per page. The small groups ranged from 8.3% character error on Hindi to 59.4% on Malayalam. [Per-page results](indic_extended.json)

A separate sensitivity run used one page per language and all five presets for each of the five image changes. Clean mean character error was 20.9%. Perspective skew raised it to 94.0% by level 3, and JPEG error moved from 27.4% at level 1 to 19.5% at level 2. The full 50-page calibration run confirmed the issue across 1,300 OCR calls. Clean mean CER was 23.1%. Perspective skew reached 96.3% at level 3. JPEG stayed between 22.6% and 26.1% across all levels. Mild blur and downscale sometimes improved recognition, so the presets are still provisional. Freeze revised parameters against a clear target before confirmatory inference. [10-page check](indic_calibration.json) · [50-page calibration](indic_calibration_50.json)

## FUNSD question and crop audit

I examined all 12 legacy form images with the annotated regions projected into the page. The audit found clear label mismatches. For example, one CASE NAME question was paired with the CASE TYPE value, and a TYPE OF PACKINGS question was paired with text under MARKET GEOGRAPHY. The earlier FUNSD layout scores also used normalized coordinates as pixels. In the rerun on the same heuristic labels, LLaVA-Phi3 crop ANLS changed from 0.0000 to 0.2932, with clean-page ANLS still at 0.0833. The effect illustrates the coordinate defect. Use the official-links set for layout analysis. The FUNSD source normalizes each axis to 0–1000, and the adapter now converts to pixels before cropping. [FUNSD dataset conversion source](https://huggingface.co/datasets/nielsr/funsd/blob/f515662179498ed802de0a25c97eda718ffce4f4/funsd.py)

The original FUNSD archive supplies official entity links and pixel boxes. The new loader uses those links and keeps uniquely labeled one-to-one question/answer pairs. The frozen 100-item control covers 47 pages, selected round-robin so each eligible page contributes before a second question is drawn. The 12-item pilot is a subset of those questions. Reserve the remaining questions for analysis after finalizing the study design. [100-item control](../../manifests/funsd_official_100.json) · [12-item pilot](../../manifests/funsd_official_pilot_12.json)

On the 12 officially linked forms, the Tesseract and Qwen cascade scored 0.2946 on clean images and 0.3889 with the reference transcript. LLaVA-Phi3 scored 0.0000 on clean images, 0.2108 with the answer crop, and 0.5595 with reference text. These results describe the pilot set and local models. [Official-link results](funsd_official/tables.md) · [Legacy crop rerun](funsd_crop_fix/tables.md)

## Confirmatory study dependencies

The pinned IndicVisionBench OCR split has 83–90 pages per language. The original planned allocation of five languages with 100 distinct pages each exceeds those counts. A candidate allocation uses ten languages with 50 distinct pages each. It preserves the overall count and changes the per-language sample size. The draft records the change and the data and review protocol. Update the per-language power calculation before confirmatory use. [Draft study amendment](../../docs/study_amendment_draft.md)

The candidate manifest contains one question per page for 500 verified pages. Its page IDs are disjoint from all 50 pages in the calibration cache. The full 3B and 7B comparison and two independent bilingual annotations of 100 failures are open. [Candidate manifest](../../manifests/indic_candidate_500.json)

## Reproduce

Download the original FUNSD archive from the dataset authors at [FUNSD dataset and paper](https://guillaumejaume.github.io/FUNSD/). Save it to `data/cache/funsd_official/dataset.zip`. The archive used here has SHA-256 `c31735649e4f441bcbb4fd0f379574f7520b42286e80b01d80b445649d54761f`.

```powershell
.\.venv\Scripts\python -m scripts.build_probe_set --mode funsd_official --max-samples 100 --out outputs/funsd_official_100.json
.\.venv\Scripts\python -m scripts.run_experiment --config configs/laptop_paired.yaml --mode funsd_official --manifest manifests/funsd_official_pilot_12.json --max-samples 12 --severity level_3 --resume --output-dir outputs/official_funsd_12
.\.venv\Scripts\python -m scripts.prepare_local_data --dataset indic_ocr --per-language 5 --out-dir data/cache/indic_extended --manifest outputs/indic_extended_manifest.json
.\.venv\Scripts\python -m scripts.benchmark_local_ocr --cache data/cache/indic_extended --output outputs/indic_extended.json
.\.venv\Scripts\python -m scripts.prepare_indic_candidate --exclude-cache data/cache/indic_extended --output-cache data/cache/indic_candidate_500 --manifest outputs/indic_candidate_500.json
.\.venv\Scripts\python -m pip install rapidfuzz==3.14.7
.\.venv\Scripts\python -m scripts.calibrate_local_ocr --cache data/cache/indic_extended --per-language 5 --workers 6 --output outputs/indic_calibration_50.json
```

For receipt reproduction, retrieve the test split at the source revision above. Save the first 60 receipt images under their manifest filenames and place a copy of the manifest beside them. The runner checks image bytes before scoring.

```powershell
.\.venv\Scripts\python -m scripts.benchmark_receipts --manifest data/cache/sroie/manifest.json --output outputs/receipt_validation.json
.\.venv\Scripts\python -m scripts.benchmark_receipts --manifest data/cache/sroie/manifest.json --layout sparse --output outputs/receipt_validation_sparse.json
```
