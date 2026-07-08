import json
import os
import sys

import fitz  # PyMuPDF

if len(sys.argv) < 2:
    print("Usage: python annotate_pdf.py <path_to_pdf>")
    sys.exit(1)

PDF_PATH = sys.argv[1]
doc_dir = os.path.dirname(os.path.abspath(PDF_PATH))
OCR_PATH = os.path.join(doc_dir, "ocr_output.json")
OUTPUT_PDF = os.path.join(doc_dir, "ocr_annotated.pdf")
OUTPUT_MD = os.path.join(doc_dir, "ocr_full_text.md")
CONFIDENCE_THRESHOLD = 0.9

# Block type -> color (RGB 0-1)
BLOCK_COLORS = {
    "title": (0.0, 0.4, 0.8),
    "text": (0.2, 0.7, 0.2),
    "list": (0.5, 0.0, 0.5),
    "table": (0.8, 0.5, 0.0),
    "image": (0.0, 0.7, 0.7),
    "header": (0.6, 0.6, 0.0),
    "footer": (0.6, 0.6, 0.0),
    "signature": (0.8, 0.0, 0.0),
    "caption": (0.4, 0.4, 0.4),
    "code": (0.3, 0.3, 0.3),
    "equation": (0.0, 0.0, 0.8),
    "references": (0.5, 0.3, 0.0),
    "aside_text": (0.4, 0.2, 0.6),
}
DEFAULT_BLOCK_COLOR = (0.5, 0.5, 0.5)

with open(OCR_PATH) as f:
    ocr_data = json.load(f)

doc = fitz.open(PDF_PATH)
markdown_parts = []

for ocr_page in ocr_data["pages"]:
    page_idx = ocr_page["index"]
    page = doc[page_idx]
    page_rect = page.rect
    dims = ocr_page["dimensions"]
    ocr_w, ocr_h = dims["width"], dims["height"]

    # Scale factors from OCR pixel coords to PDF points
    sx = page_rect.width / ocr_w
    sy = page_rect.height / ocr_h

    # --- Draw block bounding boxes ---
    blocks = ocr_page.get("blocks") or []
    for block in blocks:
        x0 = block["top_left_x"] * sx
        y0 = block["top_left_y"] * sy
        x1 = block["bottom_right_x"] * sx
        y1 = block["bottom_right_y"] * sy
        rect = fitz.Rect(x0, y0, x1, y1)
        color = BLOCK_COLORS.get(block["type"], DEFAULT_BLOCK_COLOR)

        # Draw rectangle
        annot = page.add_rect_annot(rect)
        annot.set_colors(stroke=color)
        annot.set_border(width=1.0)
        annot.set_opacity(0.7)
        annot.update()

        # Add small label
        label_pt = fitz.Point(x0 + 1, y0 - 1)
        if label_pt.y < 5:
            label_pt = fitz.Point(x0 + 1, y1 + 7)
        page.insert_text(
            label_pt,
            block["type"],
            fontsize=5,
            color=color,
        )

    # --- Highlight low-confidence words ---
    # Map each block to its start position in the markdown so we can locate
    # which block a low-confidence word belongs to via start_index.
    scores = ocr_page.get("confidence_scores")
    if scores and blocks:
        markdown_text = ocr_page["markdown"]
        block_ranges = []
        for block in blocks:
            content_plain = block["content"].lstrip("# ").strip()
            pos = markdown_text.find(content_plain)
            if pos >= 0:
                block_ranges.append((pos, pos + len(content_plain), block))

        word_scores = scores.get("word_confidence_scores") or []
        low_conf_words = [
            w for w in word_scores if w["confidence"] < CONFIDENCE_THRESHOLD
        ]

        for w in low_conf_words:
            word_text = w["text"].strip()
            if not word_text:
                continue
            si = w["start_index"]

            # Find the block that contains this word
            containing_block = None
            for bstart, bend, block in block_ranges:
                if bstart <= si < bend:
                    containing_block = block
                    break
            if not containing_block:
                # Fallback: find nearest block
                best_dist = float("inf")
                for bstart, bend, block in block_ranges:
                    dist = min(abs(si - bstart), abs(si - bend))
                    if dist < best_dist:
                        best_dist = dist
                        containing_block = block

            if containing_block:
                bx0 = containing_block["top_left_x"] * sx
                by0 = containing_block["top_left_y"] * sy
                bx1 = containing_block["bottom_right_x"] * sx
                by1 = containing_block["bottom_right_y"] * sy
                rect = fitz.Rect(bx0, by0, bx1, by1)

                # Red highlight rectangle over the block
                highlight = page.add_rect_annot(rect)
                highlight.set_colors(stroke=(1.0, 0.0, 0.0), fill=(1.0, 0.85, 0.85))
                highlight.set_border(width=1.5)
                highlight.set_opacity(0.35)
                highlight.update()

                # Label with word and confidence
                label = f'"{word_text}" conf={w["confidence"]:.2f}'
                label_pt = fitz.Point(bx1 + 3, (by0 + by1) / 2)
                page.insert_text(
                    label_pt,
                    label,
                    fontsize=6,
                    color=(1.0, 0.0, 0.0),
                )

    # --- Draw pass2 signature blocks (already in PDF-point coordinates) ---
    pass2_sigs = ocr_page.get("pass2_signatures") or []
    for sig in pass2_sigs:
        rect = fitz.Rect(sig["top_left_x"], sig["top_left_y"],
                         sig["bottom_right_x"], sig["bottom_right_y"])
        color = BLOCK_COLORS["signature"]
        annot = page.add_rect_annot(rect)
        annot.set_colors(stroke=color)
        annot.set_border(width=1.5, dashes=[2, 2])
        annot.set_opacity(0.8)
        annot.update()
        label_pt = fitz.Point(rect.x0 + 1, rect.y0 - 1)
        if label_pt.y < 5:
            label_pt = fitz.Point(rect.x0 + 1, rect.y1 + 7)
        page.insert_text(label_pt, "signature (pass2)", fontsize=5, color=color)

    # --- Collect markdown ---
    markdown_parts.append(f"<!-- Page {page_idx + 1} -->\n\n{ocr_page['markdown']}")

# Save annotated PDF
doc.save(OUTPUT_PDF)
doc.close()
print(f"Saved annotated PDF to {OUTPUT_PDF}")

# Save merged markdown
with open(OUTPUT_MD, "w") as f:
    f.write("\n\n---\n\n".join(markdown_parts))
print(f"Saved merged markdown to {OUTPUT_MD}")

# Summary
low_conf_total = 0
for ocr_page in ocr_data["pages"]:
    scores = ocr_page.get("confidence_scores")
    if scores:
        for w in (scores.get("word_confidence_scores") or []):
            if w["confidence"] < CONFIDENCE_THRESHOLD:
                low_conf_total += 1
print(f"Total low-confidence words (<{CONFIDENCE_THRESHOLD}): {low_conf_total}")
