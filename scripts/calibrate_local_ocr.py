"""Measure the existing perturbation grid against local reference OCR transcripts."""

import argparse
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


def run(cache, per_language):
    rows = (
        json.loads(line) for line in (cache / "rows.jsonl").read_text(encoding="utf-8").splitlines()
    )
    seen = {}
    records = []
    ocr = LocalTesseractEngine()
    for row in rows:
        language = row["language"]
        if seen.get(language, 0) >= per_language:
            continue
        seen[language] = seen.get(language, 0) + 1
        path = cache / row["image_path"].replace("\\", "/")
        gold = unicodedata.normalize("NFC", row["text"].strip())
        with Image.open(path) as source:
            image = source.convert("RGB")
        conditions = {"clean": image}
        for family in FAMILIES:
            for level in range(1, 6):
                severity = f"level_{level}"
                conditions[f"{family}/{severity}"] = apply_perturbation(
                    image, family, severity=severity, seed=42
                )
        scores = {}
        for condition, rendition in conditions.items():
            text, engine = ocr.extract_text(rendition, language)
            scores[condition] = round(
                Levenshtein.distance(unicodedata.normalize("NFC", text), gold) / len(gold), 5
            )
        records.append(
            {
                "id": row["id"],
                "language": language,
                "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "reference_sha256": hashlib.sha256(gold.encode()).hexdigest(),
                "ocr": engine,
                "cer": scores,
            }
        )
        print(f"Measured {row['id']}", flush=True)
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
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.per_language < 1:
        parser.error("--per-language must be positive")
    write_atomic(args.output, json.dumps(run(args.cache, args.per_language), indent=2) + "\n")


if __name__ == "__main__":
    main()
