"""Pinned multilingual Tesseract models and page recognition."""

import hashlib
from pathlib import Path
import tempfile
from urllib.request import urlopen

REVISION = "87416418657359cb625c412a48b6e1d6d41c29bd"
DEFAULT_MODELS = Path("models/cache/tessdata")
LANGUAGES = {
    "English": "eng",
    "Bengali": "ben",
    "Gujarati": "guj",
    "Hindi": "hin",
    "Kannada": "kan",
    "Malayalam": "mal",
    "Marathi": "mar",
    "Odia": "ori",
    "Punjabi": "pan",
    "Tamil": "tam",
    "Telugu": "tel",
}
DIGESTS = {
    "ben": "31163084c279aaebd376216f0c3d5c17ad4b5fee8db49dae79c20000b5de5964",
    "eng": "7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2",
    "guj": "fa69658614b4946a9afae8853d67e0689838803dfa3d12c2e35ec53ee6f8df34",
    "hin": "4c73ffc59d497c186b19d1e90f5d721d678ea6b2e277b719bee4e2af12271825",
    "kan": "bd31e6b6ae93271e3bcf5383d306d8eefbb91542937cd6d735a5930c970e61d8",
    "mal": "bd05cbf1b197e7810d2903419aedb06f9ef77bfedf50b358673c1d18d707cdb4",
    "mar": "0ba3f2d116972e72fe9e176bc84c38e81dfb6670f4ed1f7f6c8e16a27da7cb61",
    "ori": "36f3135e61d501a3acfad41f5fe60b8e791274fff4c5375c969fdcca980cdbac",
    "pan": "1ec0907fc3534065ea9ae190c6bb7ec9e5c74fd9d2fa996aaec7407f11ad8131",
    "tam": "d02fbec24be4b07e32e80d0ccfc3b6b67a3c5d61c9d0a7c8532677990912c6ec",
    "tel": "d10691fddd5b67802e1c12800ebb321d3b8bcd8d24a2ac3ff206f93188c04ab5",
}


def model_path(directory, lang, install=False):
    path = directory / f"{lang}.traineddata"
    digest = DIGESTS[lang]
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
        return path
    if not install:
        raise ValueError(
            f'Missing or damaged {lang} model. Run doc-ocr setup {lang} --models-dir "{directory}"'
        )
    url = f"https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/{REVISION}/{path.name}"
    with urlopen(url, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Digest mismatch for {path.name}")
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as tmp:
        tmp.write(data)
    try:
        Path(tmp.name).replace(path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return path


def read_page(api, image):
    from tesserocr import RIL

    api.SetImage(image)
    api.Recognize()
    text = api.GetUTF8Text().strip()
    iterator = api.GetIterator()
    lines = []
    while iterator and not iterator.Empty(RIL.TEXTLINE):
        line_text = iterator.GetUTF8Text(RIL.TEXTLINE).strip()
        if line_text:
            lines.append(
                {
                    "text": line_text,
                    "bbox": iterator.BoundingBox(RIL.TEXTLINE),
                    "confidence": round(iterator.Confidence(RIL.TEXTLINE), 2),
                }
            )
        if not iterator.Next(RIL.TEXTLINE):
            break
    return {"width": image.width, "height": image.height, "text": text, "lines": lines}


class LocalTesseractEngine:
    name = "tesseract_fast"

    def __init__(self, directory=DEFAULT_MODELS):
        self.directory = Path(directory)

    def extract_text(self, image, language):
        import tesserocr

        lang = "eng" if language == "en" else LANGUAGES.get(language)
        if lang is None:
            raise ValueError(f"Unsupported OCR language {language}")
        model_path(self.directory, lang)
        with tesserocr.PyTessBaseAPI(path=str(self.directory), lang=lang) as api:
            api.SetImage(image)
            text = api.GetUTF8Text().strip()
        return text, {
            "engine": self.name,
            "version": tesserocr.tesseract_version().splitlines()[0],
            "language": lang,
            "model_sha256": DIGESTS[lang],
        }
