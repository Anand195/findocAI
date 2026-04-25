from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class OCRTask(str, Enum):
    plain = "ocr_plain"
    layout = "ocr_layout"


class DocumentType(str, Enum):
    auto = "auto"
    general = "general"
    invoice = "invoice"
    form = "form"
    id_document = "id_document"
    table = "table"
    article = "article"


class OCRRegion(BaseModel):
    category: str
    confidence: float
    text: str
    bbox: list[float] | None = None


class PageResult(BaseModel):
    page_number: int
    task: OCRTask
    plain_text: str | None = None
    regions: list[OCRRegion] | None = None
    raw_content: Any = None
    tokens_generated: int = 0
    inference_ms: float = 0.0


class OCRResult(BaseModel):
    doc_id: str
    filename: str
    document_type: DocumentType
    total_pages: int
    pages: list[PageResult]
    total_tokens: int = 0
    total_inference_ms: float = 0.0


class OCRRequest(BaseModel):
    task: OCRTask = OCRTask.layout
    document_type: DocumentType = DocumentType.auto
    max_image_size: int = Field(default=1536, ge=256, le=4096)
    pages: list[int] | None = Field(
        default=None,
        description="Page numbers to process (1-indexed). None = all pages.",
    )


class BatchOCRRequest(BaseModel):
    task: OCRTask = OCRTask.layout
    document_type: DocumentType = DocumentType.auto
    max_image_size: int = Field(default=1536, ge=256, le=4096)


class HealthResponse(BaseModel):
    status: str
    falcon_server: str
    falcon_server_url: str
    gpu_count: int | None = None
