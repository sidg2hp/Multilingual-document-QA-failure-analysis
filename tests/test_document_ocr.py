"""Regression checks for the offline extraction and review contract."""

from PIL import Image, ImageDraw, ImageFont
import pytest

from scripts.document_ocr import extract, find_field
from src.models.local_tesseract import DEFAULT_MODELS, model_path


def test_field_requires_unique_inline_evidence():
    lines = [
        {"text": value, "confidence": 88, "bbox": [2, 3, 60, 20]}
        for value in ("Total: 100", "Subtotal: 90", "TOTAL: 120")
    ]
    pages = [{"page": 1, "lines": lines}]
    assert find_field("To", pages)["status"] == "missing"
    total = find_field("Total", pages)
    assert total["status"] == "ambiguous"
    assert [item["value"] for item in total["candidates"]] == ["100", "120"]
    assert find_field("Subtotal", pages)["candidates"][0]["page"] == 1


def test_missing_or_modified_pack_fails_offline(tmp_path):
    (tmp_path / "eng.traineddata").write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="doc-ocr setup eng"):
        model_path(tmp_path, "eng")


@pytest.mark.parametrize("layout", ["auto", "sparse"])
def test_actual_pdf_and_blank_page(tmp_path, layout):
    pytest.importorskip("tesserocr")
    pytest.importorskip("pypdfium2")
    if not (DEFAULT_MODELS / "eng.traineddata").is_file():
        pytest.skip("English model required for native integration")
    page = Image.new("RGB", (900, 400), "white")
    font = ImageFont.load_default(size=46)
    ImageDraw.Draw(page).text((55, 110), "Invoice: 12345", fill="black", font=font)
    path = tmp_path / "invoice.pdf"
    page.save(
        path, save_all=True, append_images=[Image.new("RGB", page.size, "white")], resolution=150
    )
    result = extract(path, DEFAULT_MODELS, "eng", ["Invoice", "Date"], layout=layout)
    assert result["layout"] == layout
    assert len(result["pages"]) == 2
    assert not result["pages"][1]["lines"]
    invoice, date = result["fields"]
    assert date["status"] == "missing"
    assert invoice["status"] == "found"
    (candidate,) = invoice["candidates"]
    assert candidate["value"] == "12345" and candidate["page"] == 1
    x1, y1, x2, y2 = candidate["bbox"]
    assert 0 <= x1 < x2 <= result["pages"][0]["width"]
    assert 0 <= y1 < y2 <= result["pages"][0]["height"]


def test_question_answer_requires_whole_span_evidence():
    from scripts.document_ocr import answer_question

    class Reader:
        def __init__(self, answers):
            self.answers = iter(answers)

        def answer_from_text(self, question, context):
            return next(self.answers)

    pages = [
        {"page": index, "lines": [{"text": text, "bbox": [1, 2, 3, 4], "confidence": 90}]}
        for index, text in enumerate(["Invoice: 12345", "Invoice: 56789"], 1)
    ]
    for guesses, expected in [
        (["123", "fabricated"], "unanswered"),
        (["12345", "UNANSWERABLE"], "matched"),
        (["12345", "56789"], "ambiguous"),
    ]:
        assert answer_question(Reader(guesses), "Invoice number?", pages)["status"] == expected


def test_review_escapes_source_text_and_links_to_the_correct_page():
    from src.review import render_review

    line = {"text": "Name: <sample>", "bbox": [10, 20, 60, 40], "confidence": 90}
    pages = [{"page": 1, "width": 100, "height": 100, "lines": [line]}]
    result = {
        "source": "a&b.jpg",
        "engine": "tesseract",
        "language": "eng",
        "pages": pages,
        "fields": [find_field("Name", pages)],
    }
    html = render_review(result, [""])
    assert "a&amp;b.jpg" in html and "&lt;sample&gt;" in html
    assert "<sample>" not in html
    assert 'href="#p1-line0"' in html and 'id="p1-line0"' in html


def test_field_finds_same_row_and_below_values_without_stealing_other_fields():
    def line(text, box):
        return {"text": text, "bbox": box, "confidence": 90}

    pages = [
        {
            "page": 1,
            "lines": [
                line("Total", [10, 10, 65, 30]),
                line("$14.00", [230, 11, 295, 31]),
                line("Date:", [10, 55, 60, 75]),
                line("Customer:", [160, 55, 260, 75]),
                line("2026-11-01", [11, 81, 110, 101]),
                line("Jane", [162, 81, 200, 101]),
            ],
        }
    ]
    (total,) = find_field("Total", pages)["candidates"]
    assert total["value"] == "$14.00"
    assert total["text"] == "$14.00"
    (date,) = find_field("Date", pages)["candidates"]
    assert date["value"] == "2026-11-01"


def test_tax_identifier_flags_ambiguous_characters_in_typed_positions():
    pages = [
        {
            "page": 1,
            "lines": [
                {"text": "GSTIN: O9ABCDE1234F1Z5", "bbox": [10, 10, 300, 30], "confidence": 95},
            ],
        }
    ]
    field = find_field("GSTIN", pages)
    assert field["status"] == "needs_review"
    (candidate,) = field["candidates"]
    assert candidate["value"] == "O9ABCDE1234F1Z5"
    assert candidate["suggested_value"] == "09ABCDE1234F1Z5"


def test_review_correction_preserves_raw_value_and_requires_unique_field():
    from scripts.document_ocr import apply_corrections

    result = {"fields": [{"label": "GSTIN", "candidates": [{"value": "O9ABCDE1234F1Z5"}]}]}
    apply_corrections(result, {"GSTIN": "09ABCDE1234F1Z5"})
    assert result["fields"][0]["correction"] == {"value": "09ABCDE1234F1Z5"}
    assert result["fields"][0]["candidates"][0]["value"] == "O9ABCDE1234F1Z5"
    with pytest.raises(ValueError, match="Unknown or duplicate"):
        apply_corrections(result, {"Total": "17"})
