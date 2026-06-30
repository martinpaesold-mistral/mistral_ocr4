# Mistral OCR Document Processing

Extracts text, tables, images, confidence scores, and document classification from PDFs using the Mistral OCR API.

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install mistralai pydantic python-dotenv pymupdf
```

Copy `.env_example` to `.env` and add your Mistral API key:

```bash
cp .env_example .env
```

## Usage

### 1. OCR Processing

Place a PDF in the project directory and update the `file_path` in `ocr_processing.py`, then run:

```bash
python ocr_processing.py
```

This will:
- Run OCR on the PDF using `mistral-ocr-4-0`
- Extract word-level confidence scores
- Extract paragraph-level blocks with bounding boxes
- Extract tables as structured HTML
- Extract and save images to `ocr_images/`
- Classify the document using a structured schema
- Save all output to `ocr_output.json`

### 2. Annotated PDF + Markdown Export

```bash
python annotate_pdf.py
```

This will:
- Create `ocr_annotated.pdf` with color-coded block bounding boxes and red highlights on low-confidence words (< 0.9)
- Merge all page markdown into `ocr_full_text.md`

## Output Files

| File | Description |
|------|-------------|
| `ocr_output.json` | Full OCR results (text, confidence scores, blocks, tables, images, classification) |
| `ocr_annotated.pdf` | Annotated copy of the PDF with block boxes and low-confidence highlights |
| `ocr_full_text.md` | Merged markdown text from all pages |
| `ocr_images/` | Extracted images saved as individual files |
