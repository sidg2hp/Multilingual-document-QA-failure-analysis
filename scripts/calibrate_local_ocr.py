"""Measure the existing perturbation grid against local reference OCR transcripts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path
from statistics import mean
import unicodedata

from PIL import Image
from rapidfuzz.distance import Levenshtein

from scripts.document_ocr import write_atomic
from src.models.local_tesseract import LocalTesseractEngine
from src.perturbations.degrade import SEVERITY_PRESETS, apply_perturbation

FAMILIES = (
    "gaussian_blur",
    "resolution_downscale",
    "salt_and_pepper",
    "jpeg_artifacts",
    "perspective_skew",
)


def measure_page(row, cache):
    language = row["language"]
    path = cache / row["image_path"].replace("\\", "/")
    gold = unicodedata.normalize("NFC", row["text"].strip())
    with Image.open(path) as source:
        image = source.convert("RGB")
    ocr = LocalTesseractEngine()
    text, engine = ocr.extract_text(image, language)
    scores = {"clean": cer(text, gold)}
    for family in FAMILIES:
        for level in range(1, 6):
            severity = f"level_{level}"
            rendition = apply_perturbation(image, family, severity=severity, seed=42)
            text, _ = ocr.extract_text(rendition, language)
            scores[f"{family}/{severity}"] = cer(text, gold)
    print(f"Measured {row['id']}", flush=True)
    return {
        "id": row["id"],
        "language": language,
        "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "reference_sha256": hashlib.sha256(gold.encode()).hexdigest(),
        "ocr": engine,
        "cer": scores,
    }


def cer(text, reference):
    return round(
        Levenshtein.distance(unicodedata.normalize("NFC", text), reference) / len(reference), 5
    )


def run(cache, per_language, workers):
    rows = (
        json.loads(line) for line in (cache / "rows.jsonl").read_text(encoding="utf-8").splitlines()
    )
    seen = {}
    selected = []
    for row in rows:
        language = row["language"]
        if seen.get(language, 0) < per_language:
            seen[language] = seen.get(language, 0) + 1
            selected.append(row)
    measure = partial(measure_page, cache=cache)
    if workers == 1:
        records = list(map(measure, selected))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            records = list(pool.map(measure, selected))
    if not records:
        raise ValueError("No calibration pages")
    return {
        "scope": "pilot sensitivity check, presets remain provisional",
        "seed": 42,
        "pages": len(records),
        "presets": {key: SEVERITY_PRESETS[key] for key in FAMILIES},
        "mean_cer": {
            condition: round(mean(row["cer"][condition] for row in records), 5)
            for condition in records[0]["cer"]
        },
        "results": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/cache/indic_ocr"))
    parser.add_argument("--per-language", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.per_language < 1 or args.workers < 1:
        parser.error("--per-language and --workers must be positive")
    write_atomic(
        args.output, json.dumps(run(args.cache, args.per_language, args.workers), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
