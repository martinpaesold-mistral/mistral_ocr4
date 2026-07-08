# Mistral OCR Document Processing

Extracts text, tables, images, signatures, confidence scores, and document classification from PDFs using the Mistral OCR API.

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

```bash
python ocr_processing.py <path_to_pdf>
```

This will:
- Run OCR on the PDF using `mistral-ocr-4-0`
- Extract word-level confidence scores
- Extract paragraph-level blocks with bounding boxes
- Extract tables as structured HTML to `ocr_tables/`
- Extract and save images to `ocr_images/`
- Detect signatures using a two-pass approach (full-page OCR + re-OCR of overlapping page halves) and save to `ocr_signatures/`
- Classify the document using a structured schema
- Save all output to `ocr_output.json`

All output is written to the same folder as the input PDF.

### 2. Annotated PDF + Markdown Export

```bash
python annotate_pdf.py <path_to_pdf>
```

This will:
- Create `ocr_annotated.pdf` with color-coded block bounding boxes, red highlights on low-confidence words (< 0.9), and dashed outlines for pass2-detected signatures
- Merge all page markdown into `ocr_full_text.md`

### Example

```bash
python ocr_processing.py document_1/contract.pdf
python annotate_pdf.py document_1/contract.pdf
# Output is written to document_1/
```

## Output Files

All output files are placed in the same directory as the input PDF.

| File | Description |
|------|-------------|
| `ocr_output.json` | Full OCR results (text, confidence scores, blocks, tables, images, signatures, classification) |
| `ocr_annotated.pdf` | Annotated copy of the PDF with block boxes, low-confidence highlights, and signature outlines |
| `ocr_full_text.md` | Merged markdown text from all pages |
| `ocr_images/` | Extracted images saved as individual files |
| `ocr_tables/` | Tables extracted as individual HTML files |
| `ocr_signatures/` | Signature regions cropped at 300 DPI |
