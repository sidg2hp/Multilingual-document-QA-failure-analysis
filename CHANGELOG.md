# Changelog

## Unreleased

- Propose adjacent or below-label values with a review flag and keep reviewed corrections alongside the original OCR evidence.
- Flag malformed GSTIN values and suggest character substitutions for numeric positions.
- Convert normalized FUNSD coordinates to pixels and support the original dataset's official links.
- Add real receipt, extended multilingual OCR, and perturbation sensitivity measurements.

## 0.2.0

- Extract printed text from images, multi-page PDFs and TIFFs with eleven pinned Tesseract language packs. Export page coordinates and review field candidates in a self-contained HTML file.
- Ask a local Ollama reader questions and trace matched answers to the OCR lines that contain them.
- Compare a Tesseract and Qwen cascade with vision models using frozen sample hashes, bounded sample counts and resumable experiment exports.
- Reproduce the laptop evaluation on 30 Indic pages and 12 FUNSD forms. Across the Indic sample, mean character error was 20.1%. On ten generated invoices, the tax identifier failed exact match on every page. [Measurements and limitations](results/local_pilot/laptop_evaluation.md)
- Install with the `local-ocr` extra on Windows using Python 3.12. The original research runner and its optional GPU dependencies remain available. [Installation and example](README.md#run-it-on-your-documents)
