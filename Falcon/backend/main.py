from __future__ import annotations

import asyncio
import os
import uuid
from typing import Annotated

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend.document_processor import (
    is_image,
    is_pdf,
    load_images_from_bytes,
    resize_for_inference,
)
from backend.models import (
    BatchOCRRequest,
    DocumentType,
    HealthResponse,
    OCRRequest,
    OCRResult,
    OCRTask,
)
from backend.ocr_client import FalconOCRClient

FALCON_SERVER_URL = os.getenv("FALCON_SERVER_URL", "http://localhost:7680")

app = FastAPI(
    title="Falcon OCR Service",
    description="Document OCR powered by Falcon-Perception",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_client() -> FalconOCRClient:
    return FalconOCRClient(FALCON_SERVER_URL)


@app.get("/api/health", response_model=HealthResponse)
async def health():
    client = get_client()
    try:
        data = await client.health()
        return HealthResponse(
            status="ok",
            falcon_server="ok",
            falcon_server_url=FALCON_SERVER_URL,
            gpu_count=data.get("gpu_count"),
        )
    except (httpx.ConnectError, httpx.TimeoutException):
        return HealthResponse(
            status="degraded",
            falcon_server="unreachable",
            falcon_server_url=FALCON_SERVER_URL,
        )


@app.post("/api/ocr", response_model=OCRResult)
async def ocr_document(
    file: Annotated[UploadFile, File(description="Document to OCR (image or PDF)")],
    task: Annotated[OCRTask, Form()] = OCRTask.layout,
    document_type: Annotated[DocumentType, Form()] = DocumentType.auto,
    max_image_size: Annotated[int, Form(ge=256, le=4096)] = 1536,
    pages: Annotated[str | None, Form(description="Comma-separated page numbers, e.g. '1,2,3'. Empty = all.")] = None,
):
    content_type = file.content_type or ""
    filename = file.filename or "upload"

    if not (is_pdf(content_type, filename) or is_image(content_type, filename)):
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{content_type}'. Accepted: PDF, JPEG, PNG, TIFF, BMP, WebP.",
        )

    data = await file.read()
    try:
        all_images = load_images_from_bytes(data, content_type, filename)
    except RuntimeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    page_filter: set[int] | None = None
    if pages:
        try:
            page_filter = {int(p.strip()) for p in pages.split(",") if p.strip()}
        except ValueError:
            raise HTTPException(status_code=422, detail="'pages' must be comma-separated integers, e.g. '1,2,3'.")

    selected: list[tuple[int, object]] = []
    for i, img in enumerate(all_images, start=1):
        if page_filter is None or i in page_filter:
            selected.append((i, img))

    if not selected:
        raise HTTPException(status_code=422, detail="No matching pages found.")

    client = get_client()
    tasks = [
        client.ocr_page(
            resize_for_inference(img, max_image_size),
            page_num,
            task,
            document_type,
        )
        for page_num, img in selected
    ]

    try:
        page_results = await asyncio.gather(*tasks)
    except httpx.ConnectError:
        raise HTTPException(
            status_code=503,
            detail=f"Cannot reach Falcon server at {FALCON_SERVER_URL}. Start it with: python -m falcon_perception.server",
        )
    except httpx.HTTPStatusError as exc:
        raise HTTPException(status_code=502, detail=f"Falcon server error: {exc.response.text}") from exc

    total_tokens = sum(p.tokens_generated for p in page_results)
    total_ms = sum(p.inference_ms for p in page_results)

    return OCRResult(
        doc_id=str(uuid.uuid4()),
        filename=filename,
        document_type=document_type,
        total_pages=len(page_results),
        pages=list(page_results),
        total_tokens=total_tokens,
        total_inference_ms=total_ms,
    )


@app.post("/api/ocr/batch", response_model=list[OCRResult])
async def ocr_batch(
    files: Annotated[list[UploadFile], File(description="Multiple documents")],
    task: Annotated[OCRTask, Form()] = OCRTask.layout,
    document_type: Annotated[DocumentType, Form()] = DocumentType.auto,
    max_image_size: Annotated[int, Form(ge=256, le=4096)] = 1536,
):
    if len(files) > 20:
        raise HTTPException(status_code=422, detail="Batch limit is 20 files per request.")

    async def process_one(f: UploadFile) -> OCRResult:
        content_type = f.content_type or ""
        filename = f.filename or "upload"
        data = await f.read()
        try:
            images = load_images_from_bytes(data, content_type, filename)
        except RuntimeError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        client = get_client()
        page_tasks = [
            client.ocr_page(resize_for_inference(img, max_image_size), i + 1, task, document_type)
            for i, img in enumerate(images)
        ]
        try:
            page_results = await asyncio.gather(*page_tasks)
        except httpx.ConnectError:
            raise HTTPException(status_code=503, detail=f"Cannot reach Falcon server at {FALCON_SERVER_URL}.")

        return OCRResult(
            doc_id=str(uuid.uuid4()),
            filename=filename,
            document_type=document_type,
            total_pages=len(page_results),
            pages=list(page_results),
            total_tokens=sum(p.tokens_generated for p in page_results),
            total_inference_ms=sum(p.inference_ms for p in page_results),
        )

    results = await asyncio.gather(*[process_one(f) for f in files])
    return list(results)
