"""Load PNG pages and annotated question-answer links from the original FUNSD archive."""

from collections import defaultdict
import hashlib
from io import BytesIO
import json
from pathlib import PurePosixPath
import re
from zipfile import ZipFile

from PIL import Image

from src.data.schema import BoundingBox, DocumentQASample, ScriptType


def load_official_funsd(path):
    archive_digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with ZipFile(path) as archive:
        prefix = "dataset/testing_data/"
        names = sorted(
            name
            for name in archive.namelist()
            if name.startswith(prefix + "annotations/") and name.endswith(".json")
        )
        if not names:
            raise ValueError("FUNSD archive has no test annotations")
        for name in names:
            page_id = PurePosixPath(name).stem
            entities = json.loads(archive.read(name))["form"]
            by_id = {entry["id"]: entry for entry in entities}
            links = defaultdict(set)
            for entity in entities:
                for first, second in entity.get("linking", []):
                    links[first].add(second)
                    links[second].add(first)
            with Image.open(BytesIO(archive.read(f"{prefix}images/{page_id}.png"))) as page:
                image = page.convert("RGB")
            readable = [entry for entry in entities if entry["text"].strip()]
            readable.sort(key=lambda entry: (entry["box"][1], entry["box"][0]))
            blocks = [
                BoundingBox(*entry["box"], text=entry["text"], label=entry["label"])
                for entry in readable
            ]
            transcript = "\n".join(entry["text"].strip() for entry in readable)
            label_counts = defaultdict(int)
            for entry in readable:
                if entry["label"] == "question":
                    label_counts[entry["text"].strip().rstrip(":").casefold()] += 1
            for entry in readable:
                if entry["label"] != "question":
                    continue
                label = entry["text"].strip().rstrip(":").strip()
                if not re.search(r"\w", label) or label_counts[label.casefold()] != 1:
                    continue
                answers = [
                    by_id[i]
                    for i in sorted(links[entry["id"]])
                    if by_id[i]["label"] == "answer" and by_id[i]["text"].strip()
                ]
                if len(answers) != 1:
                    continue
                answer = answers[0]
                yield DocumentQASample(
                    sample_id=f"official_{page_id}_q{entry['id']}",
                    dataset_name="FUNSD:official",
                    language="en",
                    language_code="en",
                    script_type=ScriptType.MONOLINGUAL_LATIN,
                    question=f'What is the value of "{label}"?',
                    ground_truth_answers=[answer["text"].strip()],
                    page_id=page_id,
                    answer_bbox=BoundingBox(*answer["box"], text=answer["text"]),
                    oracle_text=transcript,
                    layout_blocks=blocks,
                    image_obj=image,
                    dataset_revision=archive_digest,
                    split="test",
                    supports_text_oracle=True,
                    supports_layout_oracle=True,
                    question_type="field_extraction",
                    metadata={"pairing": "official_linking", "field_label": label},
                )
