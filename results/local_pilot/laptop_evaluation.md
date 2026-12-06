# Laptop evaluation, 6 December 2026

> The [follow-up validation](followup_validation.md) found coordinate and label defects in the legacy FUNSD pilot. Use that audit and the official-link pilot for layout analysis.

## Multilingual OCR

The evaluation used all 30 locally cached IndicVisionBench OCR test pages, three per language. Tesseract 5.5.4 ran on CPU with a separate pinned language model for each language. Mean character error rate was 20.1%, mean word error rate was 46.9%, and OCR took an average of 0.92 seconds per page on this laptop. These are arithmetic means of per-page scores. The time includes OCR engine initialization and image decoding and excludes scoring and model downloads.

| Language | Pages | Character error | Word error | Seconds per page |
| --- | ---: | ---: | ---: | ---: |
| Bengali | 3 | 18.2% | 30.1% | 0.77 |
| Gujarati | 3 | 18.8% | 45.3% | 1.25 |
| Hindi | 3 | 8.6% | 28.5% | 1.35 |
| Kannada | 3 | 16.9% | 34.0% | 0.96 |
| Malayalam | 3 | 54.5% | 93.5% | 0.83 |
| Marathi | 3 | 13.3% | 25.7% | 0.87 |
| Odia | 3 | 17.7% | 42.5% | 0.95 |
| Punjabi | 3 | 20.6% | 28.8% | 0.75 |
| Tamil | 3 | 14.7% | 71.1% | 0.70 |
| Telugu | 3 | 18.1% | 69.4% | 0.78 |

Character error compares NFC-normalized strings and includes line breaks. Word error collapses whitespace and folds case. Differences across these small groups can reflect scan quality, layout and reference transcription as well as language. The per-page output includes image, reference and model hashes. [Page-level OCR results](indic_tesseract.json)

## Invoice extraction check

The field extractor read the final, fully rendered image of each of ten synthetic tax invoices from the repository's form generator. Across 40 fields, the invoice number, date and total matched their references on all ten pages. The tax identifier matched on zero pages. On the first invoice, OCR read the leading zero as the letter O. Highlighting the source line makes this error visible to the reviewer. This single-template check measures that workflow only.

## Question answering on forms

One field question was selected from each of the first 12 eligible FUNSD test pages before running inference. The same questions, page images, seed (42) and level-3 Gaussian blur were used for each model. FUNSD answers were derived from the project's existing spatial pairing heuristic. ANLS is a normalized string similarity score averaged over questions, on a scale from 0 to 1.

| System | Clean page | Blurred page | Oracle text |
| --- | ---: | ---: | ---: |
| ollama:moondream | 0.0000 | 0.0000 | 0.0000 |
| tesseract_fast+qwen2.5:1.5b | 0.0611 | 0.0000 | 0.0000 |
| ollama:llava-phi3 | 0.0833 | 0.0000 | 0.0778 |

Moondream returned empty answers on 9 of the 12 clean pages. LLaVA-Phi3 was evaluated as a second vision model after observing that failure. The two VLMs share a prompt protocol, which may suit each model differently. Each prediction record includes the raw model output and the parsed answer.

The sample supports debugging the local stack. Model selection followed inspection of a first run, the sample is small, and its questions have heuristic labels. The 600-item pre-registered experiment, FP16 model-size comparison and bilingual human review remain open. [moondream tables](moondream/tables.md). [llava phi3 tables](llava_phi3/tables.md). [Frozen FUNSD sample](../../manifests/local_funsd_paired_12.json)

## Question answering on Indic pages

The Tesseract and Qwen cascade answered one generated question per page on the 30-page OCR sample. Twenty-five questions used a fill-in-the-blank template and five used extractive templates. Mean ANLS was 0.0909 on clean scans, 0.1242 after blur and 0.2333 when the reader received the reference transcript. Even with the reference text, the reader struggled on this task. [Condition scores and intervals](indic_cascade/tables.md)

## Reproduce

Use the Windows environment in the repository quickstart. The caches already exist on the evaluation laptop. On a fresh machine, the following commands prepare them. Row selection from the remote dataset service can change. The frozen manifest verifies that the sample hashes match for QA evaluation.

```powershell
.\.venv\Scripts\python -m scripts.prepare_local_data --dataset funsd --max-rows 50 --manifest outputs/cache_funsd_manifest.json
.\.venv\Scripts\python -m scripts.prepare_local_data --dataset indic_ocr --per-language 3 --manifest outputs/cache_indic_manifest.json
.\.venv\Scripts\doc-ocr setup eng ben guj hin kan mal mar ori pan tam tel
.\.venv\Scripts\python -m scripts.benchmark_local_ocr --output outputs\indic_tesseract.json
```

Start the local Ollama server as described in the README. Install the desired model tags on that server. The evaluation used Ollama 0.5.7 and logged the resolved model digests in each prediction. On the 6 GB RTX 3050, Ollama reported 100% GPU placement for Moondream and 92% GPU / 8% CPU placement for LLaVA-Phi3.

```powershell
$env:OLLAMA_HOST = '127.0.0.1:11489'
ollama pull qwen2.5:1.5b
ollama pull llava-phi3
.\.venv\Scripts\python -m scripts.run_experiment --config configs/laptop_paired.yaml --ollama-host http://127.0.0.1:11489 --mode funsd_local --manifest manifests/local_funsd_paired_12.json --models both --max-samples 12 --severity level_3 --seed 42 --resume --output-dir outputs/paired_reproduction
.\.venv\Scripts\python -m scripts.run_experiment --config configs/laptop_paired.yaml --ollama-host http://127.0.0.1:11489 --mode indic_ocr_local --manifest manifests/local_indic_ocr.json --models ocr --max-samples 30 --severity level_3 --seed 42 --resume --output-dir outputs/indic_reproduction
```

For the first vision model, install `moondream`, set both primary VLM model identifiers to `moondream` in a copy of the YAML and use a separate output directory. Compare the model digests, selected IDs and image hashes before comparing new scores.
