"""Compare inline-only and layout-aware Date/Total extraction on SROIE receipts."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from scripts.document_ocr import extract, find_field, write_atomic
from src.models.local_tesseract import DEFAULT_MODELS

FIELDS = ("date", "total")


def normalize(value):
    # Keep digits and punctuation so both format and OCR errors remain visible.
    return "".join(value.casefold().split())


def score(candidates, expected):
    if not candidates:
        return "missing"
    if len(candidates) > 1:
        return "ambiguous"
    return "exact" if normalize(candidates[0]) == normalize(expected) else "wrong"


def benchmark(manifest_path, models_dir, layout="auto"):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest["rows"]:
        raise ValueError("Manifest contains no receipt rows")
    counts = {method: {field: Counter() for field in FIELDS} for method in ("inline", "layout")}
    items = []
    for row in manifest["rows"]:
        image = manifest_path.parent / row["image"]
        if hashlib.sha256(image.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Receipt hash mismatch for {row['id']}")
        result = extract(image, models_dir, "eng", layout=layout)
        outcomes = {}
        for field in FIELDS:
            inline = re.compile(r"^\s*" + field + r"\s*[:：]\s*(\S.*)$", re.I)
            previous = [
                match[1]
                for page in result["pages"]
                for line in page["lines"]
                if (match := inline.match(line["text"]))
            ]
            current = [entry["value"] for entry in find_field(field, result["pages"])["candidates"]]
            outcomes[field] = {}
            for method, values in (("inline", previous), ("layout", current)):
                outcome = score(values, row[field])
                counts[method][field][outcome] += 1
                outcomes[field][method] = outcome
        items.append({"id": row["id"], "image_sha256": row["sha256"], "outcomes": outcomes})
    return {
        "dataset": manifest["dataset"],
        "revision": manifest["revision"],
        "split": manifest["split"],
        "engine": result["engine"],
        "layout": layout,
        "model_sha256": result["model_sha256"],
        "documents": len(items),
        "counts": counts,
        "items": items,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layout", choices=("auto", "sparse"), default="auto")
    args = parser.parse_args()
    result = benchmark(args.manifest, args.models_dir, args.layout)
    write_atomic(args.output, json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["counts"], indent=2))


if __name__ == "__main__":
    main()
