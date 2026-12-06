"""Score offline extraction against every cached IndicVisionBench OCR transcript."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from scripts.document_ocr import extract
from src.models.local_tesseract import DEFAULT_MODELS, LANGUAGES, REVISION
from src.evaluation.metrics import compute_cer, compute_matra_error_rate, compute_wer


def benchmark(cache, directory):
    results = []
    rows = cache / "rows.jsonl"
    for line in rows.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        # Historical Windows caches also work when evaluated on Linux.
        path = cache / row["image_path"].replace("\\", "/")
        lang = LANGUAGES[row["language"]]
        result = extract(path, directory, lang)
        prediction = "\n".join(page["text"] for page in result["pages"])
        gold = row["text"]
        results.append(
            {
                "id": row["id"],
                "language": row["language"],
                "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "reference_sha256": hashlib.sha256(gold.encode()).hexdigest(),
                "model_sha256": result["model_sha256"],
                "engine": result["engine"],
                "cer": compute_cer(prediction, gold),
                "wer": compute_wer(prediction, gold),
                "mark_error_rate": compute_matra_error_rate(prediction, gold),
                "seconds": result["elapsed_seconds"],
            }
        )
    if not results:
        raise ValueError("No reference pages in cache")
    groups = {}
    for language in sorted({item["language"] for item in results}):
        subset = [item for item in results if item["language"] == language]
        groups[language] = {
            "pages": len(subset),
            **{
                key: round(mean(item[key] for item in subset), 4)
                for key in ("cer", "wer", "mark_error_rate", "seconds")
            },
        }
    return {
        "scope": "Descriptive OCR pilot on cached IndicVisionBench test pages",
        "tessdata_fast_revision": REVISION,
        "rows_sha256": hashlib.sha256(rows.read_bytes()).hexdigest(),
        "pages": len(results),
        "per_language": groups,
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/cache/indic_ocr"))
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = benchmark(args.cache, args.models_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Scored {report['pages']} pages. Results in {args.output}")


if __name__ == "__main__":
    main()
