"""Prepare the candidate Indic evaluation set from the pinned public OCR split."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import requests

from scripts.document_ocr import write_atomic
from scripts.prepare_local_data import fetch_rows
from src.data.datasets import INDIC_VISION_BENCH_REVISION, sample_from_indic_ocr_row
from src.data.local_cache import load_indic_ocr_cache
from src.data.manifest import build_manifest
from src.data.qa_generation import generate_qa_items

DATASET = "krutrim-ai-labs/IndicVisionBench"


def select_rows(rows, excluded):
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        row_id = row["id"]
        if row_id in seen:
            raise ValueError(f"Duplicate dataset row {row_id}")
        seen.add(row_id)
        if row_id not in excluded and generate_qa_items(
            sample_from_indic_ocr_row({**row, "image": None}), max_items=1
        ):
            groups[row["language"]].append(row)
    if len(groups) != 10 or any(len(group) < 50 for group in groups.values()):
        raise ValueError("Candidate requires 50 question-bearing pages in each of ten languages")
    selected = []
    for language, group in sorted(groups.items()):
        group.sort(key=lambda row: hashlib.sha256(f"42|{row['id']}".encode()).hexdigest())
        selected.extend(group[:50])
        print(f"{language}: 50 pages selected", flush=True)
    return selected


def cache_image(row, output):
    row = dict(row)
    url = row.pop("image")["src"]
    path = output / f"{row['id']}.jpg"
    if not path.is_file():
        for attempt in range(4):
            try:
                response = requests.get(url, timeout=60)
                response.raise_for_status()
                temporary = path.with_suffix(".partial")
                temporary.write_bytes(response.content)
                temporary.replace(path)
                break
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(attempt + 1)
    row["image_path"] = path.name
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exclude-cache", type=Path, required=True, help="Disjoint calibration cache"
    )
    parser.add_argument("--output-cache", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    metadata = requests.get(f"https://huggingface.co/api/datasets/{DATASET}", timeout=30)
    metadata.raise_for_status()
    if metadata.json()["sha"] != INDIC_VISION_BENCH_REVISION:
        raise ValueError("Dataset revision differs from the pinned revision")
    excluded = {
        json.loads(line)["id"]
        for line in (args.exclude_cache / "rows.jsonl").read_text(encoding="utf-8").splitlines()
    }
    all_rows = []
    for offset in range(0, 10000, 100):
        batch = fetch_rows(DATASET, "ocr", "test", offset, 100)
        all_rows.extend(batch)
        if len(batch) < 100:
            break
    selected = select_rows(all_rows, excluded)
    args.output_cache.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(12) as pool:
        rows = list(pool.map(lambda row: cache_image(row, args.output_cache), selected))
    write_atomic(
        args.output_cache / "rows.jsonl",
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
    )
    items = load_indic_ocr_cache(str(args.output_cache), max_pages=500)
    if len(items) != 500 or len({item.page_id for item in items}) != 500:
        raise ValueError("Expected exactly one question per page across 500 candidate pages")
    result = build_manifest(
        items, str(args.manifest), name="candidate_10_languages_50_pages_each_seed_42"
    )
    print(result["content_sha256"])


if __name__ == "__main__":
    main()
