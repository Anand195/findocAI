from __future__ import annotations

import base64
import io
import time
from typing import Any

import httpx
from PIL import Image

from backend.models import DocumentType, OCRRegion, OCRTask, PageResult


# Prompts that give Falcon-OCR better context per document type
DOC_TYPE_PROMPTS: dict[DocumentType, str] = {
    DocumentType.auto: "",
    DocumentType.general: "",
    DocumentType.invoice: "Extract all text including vendor details, line items, totals, dates, and invoice numbers.",
    DocumentType.form: "Extract all form fields, labels, and their corresponding values.",
    DocumentType.id_document: "Extract all text including name, dates, numbers, and identifiers.",
    DocumentType.table: "Extract all table data preserving row and column structure.",
    DocumentType.article: "Extract all text preserving headings, paragraphs, and section structure.",
}


class FalconOCRClient:
    def __init__(self, server_url: str, timeout: float = 120.0):
        self.server_url = server_url.rstrip("/")
        self.timeout = timeout

    async def health(self) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(f"{self.server_url}/health")
            resp.raise_for_status()
            return resp.json()

    async def ocr_page(
        self,
        image: Image.Image,
        page_number: int,
        task: OCRTask,
        document_type: DocumentType,
    ) -> PageResult:
        prompt = DOC_TYPE_PROMPTS.get(document_type, "")

        buf = io.BytesIO()
        image.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()

        payload = {
            "image": b64,
            "task": task.value,
            "prompt": prompt,
        }

        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(f"{self.server_url}/predict", json=payload)
            resp.raise_for_status()
            data = resp.json()
        elapsed_ms = (time.perf_counter() - t0) * 1000

        return _parse_response(data, page_number, task, elapsed_ms)


def _parse_response(
    data: dict[str, Any],
    page_number: int,
    task: OCRTask,
    elapsed_ms: float,
) -> PageResult:
    content = data.get("content", "")
    tokens = data.get("tokens", 0)
    server_ms = data.get("timings", {}).get("total_ms", elapsed_ms)

    if task == OCRTask.plain:
        return PageResult(
            page_number=page_number,
            task=task,
            plain_text=content if isinstance(content, str) else str(content),
            raw_content=content,
            tokens_generated=tokens,
            inference_ms=server_ms,
        )

    # Layout mode: content is either a list of region dicts or raw markdown/html
    regions: list[OCRRegion] = []
    plain_parts: list[str] = []

    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict):
                text = item.get("text", item.get("content", ""))
                regions.append(
                    OCRRegion(
                        category=item.get("category", "text"),
                        confidence=float(item.get("confidence", 1.0)),
                        text=text,
                        bbox=item.get("bbox"),
                    )
                )
                plain_parts.append(text)
    else:
        plain_parts.append(str(content))

    return PageResult(
        page_number=page_number,
        task=task,
        plain_text="\n\n".join(plain_parts) if plain_parts else str(content),
        regions=regions if regions else None,
        raw_content=content,
        tokens_generated=tokens,
        inference_ms=server_ms,
    )
