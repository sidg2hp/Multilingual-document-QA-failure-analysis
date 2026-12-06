"""Offline scan extraction with pinned Tesseract language packs."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from urllib.parse import urlparse

from PIL import Image, ImageOps, ImageSequence

from src.models.local_tesseract import DEFAULT_MODELS, DIGESTS, model_path, read_page
from src.review import render_review, thumbnail


def pages(path):
    if path.suffix.lower() == ".pdf":
        import pypdfium2 as pdfium

        document = pdfium.PdfDocument(path)
        try:
            for page in document:
                try:
                    width, height = page.get_size()
                    scale = min(300 / 72, math.sqrt(16_000_000 / (width * height)))
                    bitmap = page.render(scale=scale)
                    try:
                        yield bitmap.to_pil().convert("RGB")
                    finally:
                        bitmap.close()
                finally:
                    page.close()
        finally:
            document.close()
    else:
        with Image.open(path) as source:
            for frame in ImageSequence.Iterator(source):
                yield ImageOps.exif_transpose(frame).convert("RGB")


def find_field(label, pages_read):
    label = label.strip()
    normalized = label.casefold()
    shape = {
        "total": r"(?:[A-Z]{2,3}\s*|[$₹€£]\s*)?\d[\d,. ]*",
        "date": r"\d{1,4}\s*[-/.]\s*\d{1,2}\s*[-/.]\s*\d{2,4}",
        "gstin": r"[A-Z0-9]{15}",
    }.get(normalized)
    pattern = re.compile(r"^\s*" + re.escape(label) + r"\s*[:：]\s*(\S.*)$", re.I)
    separated = re.compile(r"^" + re.escape(label) + r"\s*[:：]?$", re.I)
    candidates = []
    for page in pages_read:
        for line in page["lines"]:
            spatial_match = False
            match = pattern.match(line["text"])
            if match:
                value_lines = [(match[1], line)]
            elif shape and (
                match := re.fullmatch(
                    re.escape(label) + r"\s+(" + shape + ")", line["text"].strip(), re.I
                )
            ):
                value_lines = [(match[1], line)]
            elif label and separated.fullmatch(line["text"].strip()):
                spatial_match = True
                value_lines = [
                    (item["text"].strip(), item)
                    for item in nearby_values(line, page["lines"], shape)
                ]
            else:
                continue
            for value, evidence in value_lines:
                candidate = {"value": value, "page": page["page"], **evidence}
                if spatial_match:
                    candidate["review_reason"] = "Value inferred from label position"
                if normalized == "gstin":
                    validate_gstin(candidate)
                candidates.append(candidate)
    status = ("missing", "found", "ambiguous")[min(len(candidates), 2)]
    if status == "found" and candidates[0].get("review_reason"):
        status = "needs_review"
    return {"label": label, "status": status, "candidates": candidates}


def nearby_values(label_line, lines, shape):
    left, top, right, bottom = label_line["bbox"]
    height = max(1, bottom - top)
    row = []
    below = []
    for line in lines:
        text = line["text"].strip()
        if line is label_line or not text or re.match(r"^[^\d:：]+[:：]", text):
            continue
        if shape and not re.fullmatch(shape, text, re.I):
            continue
        x0, y0, _, y1 = line["bbox"]
        if (
            x0 >= right
            and x0 - right <= 12 * height
            and min(y1, bottom) - max(y0, top) >= height / 2
        ):
            row.append((x0 - right, line))
        if 0 <= y0 - bottom <= 2 * height and left - height <= x0 <= right:
            below.append((y0 - bottom, line))
    return [line for _, line in sorted(row or below, key=lambda entry: entry[0])]


GSTIN_PATTERN = re.compile(r"[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]")


def validate_gstin(candidate):
    raw = candidate["value"].upper()
    if GSTIN_PATTERN.fullmatch(raw):
        return
    candidate["review_reason"] = "GSTIN does not match the expected structure"
    suggested = "".join(
        {"O": "0", "I": "1", "L": "1"}.get(char, char) if index in (0, 1, 7, 8, 9, 10) else char
        for index, char in enumerate(raw)
    )
    if suggested != raw and GSTIN_PATTERN.fullmatch(suggested):
        candidate["suggested_value"] = suggested


def answer_question(reader, question, pages_read):
    """Keep proposed answers with whole-span evidence in the supplied OCR lines."""
    candidates = []
    for page in pages_read:
        lines = page["lines"]
        start = 0
        while start < len(lines):
            end = start + 1
            length = len(lines[start]["text"])
            while end < len(lines) and length + 1 + len(lines[end]["text"]) <= 3000:
                length += 1 + len(lines[end]["text"])
                end += 1
            chunk = lines[start:end]
            start = end
            answer = reader.answer_from_text(question, "\n".join(line["text"] for line in chunk))
            if not answer or answer == "UNANSWERABLE":
                continue
            span = re.compile(r"(?<!\w)" + re.escape(answer) + r"(?!\w)", re.I)
            for line in chunk:
                match = span.search(line["text"])
                if match:
                    candidates.append({"value": match[0], "page": page["page"], **line})
    values = {candidate["value"].casefold() for candidate in candidates}
    status = "unanswered" if not values else "matched" if len(values) == 1 else "ambiguous"
    return {"question": question, "status": status, "candidates": candidates}


def extract(path, directory, lang, fields=(), previews=None, layout="auto"):
    import tesserocr

    page_mode = {"auto": tesserocr.PSM.AUTO, "sparse": tesserocr.PSM.SPARSE_TEXT}[layout]
    model_path(directory, lang)
    started = time.perf_counter()
    with tesserocr.PyTessBaseAPI(path=str(directory), lang=lang, psm=page_mode) as api:
        result = []
        for number, image in enumerate(pages(path), start=1):
            result.append({"page": number, **read_page(api, image)})
            if previews is not None:
                previews.append(thumbnail(image))
    return {
        "schema_version": 1,
        "source": path.name,
        "language": lang,
        "layout": layout,
        "engine": tesserocr.tesseract_version().splitlines()[0],
        "model_sha256": DIGESTS[lang],
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "pages": result,
        "fields": [find_field(label, result) for label in fields],
    }


def write_atomic(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def apply_corrections(result, corrections):
    """Attach reviewed values while retaining the original candidates."""
    if not isinstance(corrections, dict) or not corrections:
        raise ValueError("Corrections must be a JSON object mapping field labels to values")
    updates = []
    for label, value in corrections.items():
        matches = [field for field in result["fields"] if field["label"] == label]
        if len(matches) != 1:
            raise ValueError(f"Unknown or duplicate field label: {label}")
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Expected a nonempty string for {label}")
        updates.append((matches[0], value.strip()))
    for field, value in updates:
        field["correction"] = {"value": value}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("setup", help="Download and verify OCR language packs")
    setup.add_argument("languages", nargs="+", choices=sorted(DIGESTS))
    scan = commands.add_parser("extract", help="Read a scan or multi-page PDF")
    scan.add_argument("input", type=Path)
    scan.add_argument("--language", choices=sorted(DIGESTS), default="eng")
    scan.add_argument("--layout", choices=("auto", "sparse"), default="auto")
    scan.add_argument(
        "--field", action="append", default=[], help="Exact inline label preceding a colon"
    )
    scan.add_argument("--output", type=Path)
    scan.add_argument(
        "--review", type=Path, help="Write an offline HTML review with highlighted source lines"
    )
    scan.add_argument("--question", action="append", default=[], help="Ask a local Ollama reader")
    scan.add_argument("--reader", default="qwen2.5:1.5b", help="Installed text model for questions")
    correct = commands.add_parser("correct", help="Export reviewed JSON with original OCR evidence")
    correct.add_argument("input", type=Path, help="Existing extraction JSON")
    correct.add_argument(
        "--values", type=Path, required=True, help="JSON mapping field labels to corrections"
    )
    correct.add_argument("--output", type=Path, required=True)
    for command in (setup, scan):
        command.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS)
    args = parser.parse_args()
    try:
        if args.command == "correct":
            if len({p.resolve() for p in (args.input, args.values, args.output)}) != 3:
                parser.error("Use distinct extraction, corrections and output paths")
            result = json.loads(args.input.read_text(encoding="utf-8-sig"))
            apply_corrections(result, json.loads(args.values.read_text(encoding="utf-8-sig")))
            write_atomic(args.output, json.dumps(result, ensure_ascii=False, indent=2) + "\n")
            return
        if args.command == "setup":
            for language in args.languages:
                print(model_path(args.models_dir, language, install=True))
            return
        paths = [p.resolve() for p in (args.input, args.output, args.review) if p]
        if len(set(paths)) != len(paths):
            parser.error("Use distinct paths for the input, JSON and review")
        previews = [] if args.review else None
        result = extract(
            args.input, args.models_dir, args.language, args.field, previews, args.layout
        )
        if args.question:
            from src.models.ollama_runner import OllamaVLMRunner

            host = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434")
            if "://" not in host:
                host = f"http://{host}"
            if urlparse(host).hostname not in {"127.0.0.1", "::1", "localhost"}:
                parser.error("--question requires a loopback OLLAMA_HOST for local processing")
            reader = OllamaVLMRunner(args.reader, host=host)
            try:
                result["reader"] = {"model": args.reader, "digest": reader.model_revision}
                result["questions"] = [
                    answer_question(reader, question, result["pages"]) for question in args.question
                ]
            finally:
                reader.unload()
        data = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        if args.review:
            write_atomic(args.review, render_review(result, previews))
        if args.output:
            write_atomic(args.output, data)
        else:
            sys.stdout.buffer.write(data.encode("utf-8"))
    except ImportError as error:
        parser.exit(1, f"Install the local-ocr extra: {error}\n")
    except (ValueError, RuntimeError, OSError) as error:
        parser.exit(1, f"OCR failed: {error}\n")


if __name__ == "__main__":
    main()
