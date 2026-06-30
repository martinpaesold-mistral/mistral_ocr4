import base64
import json
import os

from dotenv import load_dotenv
from mistralai.client import Mistral

load_dotenv()
from mistralai.extra import response_format_from_pydantic_model
from pydantic import BaseModel, Field
from enum import Enum
from typing import Optional


# --- Classification schema ---
class DocumentType(str, Enum):
    CSA = "Credit Support Annex"
    ISDA_MASTER = "ISDA Master Agreement"
    CONFIRMATION = "Trade Confirmation"
    AMENDMENT = "Amendment"
    NOTICE = "Notice"
    SCHEDULE = "Schedule"
    OTHER = "Other"


class DocumentClassification(BaseModel):
    document_type: DocumentType = Field(
        ..., description="The type of financial/legal document."
    )
    parties: list[str] = Field(
        ..., description="The parties involved in the agreement."
    )
    execution_date: Optional[str] = Field(
        None, description="The date the document was executed, if identifiable."
    )
    governing_law: Optional[str] = Field(
        None, description="The governing law or jurisdiction, if stated."
    )
    summary: str = Field(
        ..., description="A brief summary of the document's purpose and key terms."
    )


# --- API setup ---
api_key = os.environ["MISTRAL_API_KEY"]
client = Mistral(api_key=api_key)


# --- Encode PDF ---
def encode_file(file_path):
    with open(file_path, "rb") as pdf_file:
        return base64.b64encode(pdf_file.read()).decode("utf-8")


file_path = "./1000759706 SSGA - SCB - CSA - EXECUTED - ANON (CLEAN).pdf"
base64_file = encode_file(file_path)

# --- OCR with confidence scores, blocks, and classification ---
ocr_response = client.ocr.process(
    model="mistral-ocr-4-0",
    document={
        "type": "document_url",
        "document_url": f"data:application/pdf;base64,{base64_file}",
    },
    include_image_base64=True,
    confidence_scores_granularity="word",
    include_blocks=True,
    table_format="html",
    document_annotation_format=response_format_from_pydantic_model(
        DocumentClassification
    ),
)

# --- Save full response ---
output = {
    "model": ocr_response.model,
    "document_annotation": (
        json.loads(ocr_response.document_annotation)
        if isinstance(ocr_response.document_annotation, str)
        else ocr_response.document_annotation
    ),
    "pages": [],
}

images_dir = "./ocr_images"
os.makedirs(images_dir, exist_ok=True)

for page in ocr_response.pages:
    page_data = {
        "index": page.index,
        "markdown": page.markdown,
        "dimensions": page.dimensions.__dict__ if page.dimensions else None,
        "header": page.header,
        "footer": page.footer,
        "confidence_scores": None,
        "blocks": None,
        "images": [],
        "tables": [],
        "hyperlinks": [],
    }

    if page.confidence_scores:
        page_data["confidence_scores"] = {
            "average_page_confidence_score": page.confidence_scores.average_page_confidence_score,
            "minimum_page_confidence_score": page.confidence_scores.minimum_page_confidence_score,
            "word_confidence_scores": [
                {"text": w.text, "confidence": w.confidence, "start_index": w.start_index}
                for w in (page.confidence_scores.word_confidence_scores or [])
            ],
        }

    if page.blocks:
        page_data["blocks"] = [
            {
                "type": block.type,
                "content": block.content,
                "top_left_x": block.top_left_x,
                "top_left_y": block.top_left_y,
                "bottom_right_x": block.bottom_right_x,
                "bottom_right_y": block.bottom_right_y,
            }
            for block in page.blocks
        ]

    # Save images to files and store metadata
    for img in (page.images or []):
        img_data = {
            "id": img.id,
            "top_left_x": img.top_left_x,
            "top_left_y": img.top_left_y,
            "bottom_right_x": img.bottom_right_x,
            "bottom_right_y": img.bottom_right_y,
            "image_base64": img.image_base64,
            "image_annotation": img.image_annotation,
        }
        if img.image_base64:
            # Also save image to file
            b64_data = img.image_base64
            ext = "png"
            if b64_data.startswith("data:"):
                header, b64_data = b64_data.split(",", 1)
                if "jpeg" in header or "jpg" in header:
                    ext = "jpg"
            img_filename = f"page{page.index}_{img.id}.{ext}"
            img_path = os.path.join(images_dir, img_filename)
            with open(img_path, "wb") as img_f:
                img_f.write(base64.b64decode(b64_data))
            img_data["saved_to"] = img_path
        page_data["images"].append(img_data)

    # Save tables
    for tbl in (page.tables or []):
        tbl_data = {
            "id": tbl.id,
            "content": tbl.content,
            "format": tbl.format_,
        }
        if tbl.word_confidence_scores:
            tbl_data["word_confidence_scores"] = [
                {"text": w.text, "confidence": w.confidence, "start_index": w.start_index}
                for w in tbl.word_confidence_scores
            ]
        page_data["tables"].append(tbl_data)

    # Save hyperlinks
    for link in (page.hyperlinks or []):
        page_data["hyperlinks"].append(link.__dict__ if hasattr(link, '__dict__') else str(link))

    output["pages"].append(page_data)

output_path = "./ocr_output.json"
with open(output_path, "w") as f:
    json.dump(output, f, indent=2, default=str)

print(f"Saved OCR output to {output_path}")
print(f"Pages processed: {len(output['pages'])}")
print(f"\nClassification:\n{json.dumps(output['document_annotation'], indent=2)}")

# Print summary per page
total_images = 0
total_tables = 0
for page_data in output["pages"]:
    scores = page_data["confidence_scores"]
    n_images = len(page_data["images"])
    n_tables = len(page_data["tables"])
    total_images += n_images
    total_tables += n_tables
    parts = []
    if scores:
        parts.append(
            f"avg conf={scores['average_page_confidence_score']:.4f}, "
            f"min={scores['minimum_page_confidence_score']:.4f}, "
            f"words={len(scores['word_confidence_scores'])}"
        )
    if n_images:
        parts.append(f"images={n_images}")
    if n_tables:
        parts.append(f"tables={n_tables}")
    print(f"Page {page_data['index']}: {', '.join(parts)}")

print(f"\nTotal images saved to {images_dir}: {total_images}")
print(f"Total tables: {total_tables}")
