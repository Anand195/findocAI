# Falcon OCR Service

A document OCR service built on top of [Falcon-Perception](https://github.com/tiiuae/falcon-perception) by TII. Upload PDFs or images and get back structured text — with layout understanding for tables, headings, forms, invoices, and more.

## Architecture

```
┌─────────────────────┐     HTTP      ┌──────────────────────┐     HTTP      ┌──────────────────────────┐
│  Streamlit frontend │ ────────────> │  FastAPI backend     │ ────────────> │  falcon_perception       │
│  localhost:8501     │               │  localhost:8000       │               │  server localhost:7680   │
└─────────────────────┘               └──────────────────────┘               └──────────────────────────┘
                                       - PDF → image conversion                - Falcon-OCR model
                                       - batching                              - GPU inference
                                       - doc-type prompting                    - paged KV cache
```

Three independent processes. The Falcon model server is the only component that requires a GPU.

## Requirements

- Python 3.10+
- CUDA-capable GPU (for the Falcon model server)
- CUDA 12.6 or 12.8 drivers

## Quick start

```bash
# 1. Clone this repo
git clone <this-repo>
cd Falcon

# 2. Install everything (clones falcon-perception, installs all deps)
bash setup.sh

# 3. Start all three services
bash start.sh
```

Then open **http://localhost:8501** in your browser.

## Manual setup

If you prefer to install step by step:

```bash
# Clone and install the Falcon-Perception model library
git clone https://github.com/tiiuae/falcon-perception.git
cd falcon-perception
pip install -e ".[ocr,server,demo]"
cd ..

# Install backend and frontend dependencies
pip install -r backend/requirements.txt
pip install -r frontend/requirements.txt
```

> **PDF support** requires `pypdfium2` (included in `backend/requirements.txt`).
> Alternatively, install `pdf2image` + Poppler if you prefer that backend.

## Running services individually

Start each service in a separate terminal:

```bash
# Terminal 1 — Falcon model server (requires GPU)
python -m falcon_perception.server --config.port 7680

# Terminal 2 — FastAPI backend
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 3 — Streamlit frontend
streamlit run frontend/app.py --server.port 8501
```

To point the backend at a different model server:

```bash
FALCON_SERVER_URL=http://my-gpu-server:7680 uvicorn backend.main:app --port 8000
```

## Project structure

```
Falcon/
├── backend/
│   ├── main.py               # FastAPI app — API endpoints
│   ├── models.py             # Pydantic request/response models
│   ├── ocr_client.py         # HTTP client for the Falcon model server
│   ├── document_processor.py # PDF→images, format detection, resizing
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── app.py                # Streamlit UI
│   ├── requirements.txt
│   └── Dockerfile
├── setup.sh                  # One-time install script
├── start.sh                  # Start all three services
├── start_backend.sh          # Start only the FastAPI backend
└── docker-compose.yml        # Docker deployment (backend + frontend)
```

## Features

### Supported document formats

| Format | Extension |
|--------|-----------|
| PDF (multi-page) | `.pdf` |
| JPEG | `.jpg`, `.jpeg` |
| PNG | `.png` |
| TIFF | `.tiff`, `.tif` |
| BMP | `.bmp` |
| WebP | `.webp` |

### OCR modes

| Mode | When to use |
|------|-------------|
| **Layout-aware** (`ocr_layout`) | Extracts structure: headings, paragraphs, tables, captions. Best for most documents. |
| **Plain text** (`ocr_plain`) | Fast full-page text dump. Best when you only need raw content. |

### Document type hints

Selecting a document type adds a targeted prompt to improve accuracy:

| Type | Extra prompt context |
|------|----------------------|
| Auto / General | No extra prompt |
| Invoice / Receipt | Vendor details, line items, totals, dates, invoice numbers |
| Form / Survey | Field labels and their values |
| ID / Passport / License | Names, dates, numbers, identifiers |
| Table / Spreadsheet | Row and column structure |
| Article / Book page | Headings, paragraphs, sections |

### Output formats

Results can be downloaded from the UI as:

- `.txt` — plain concatenated text
- `.md` — Markdown with headings and code blocks for tables
- `.json` — full structured response including per-region confidence scores, bounding boxes, and timing data

## API reference

Interactive docs are available at **http://localhost:8000/docs** once the backend is running.

### `POST /api/ocr`

OCR a single document.

**Form fields**

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `file` | file | required | Document to OCR (PDF or image) |
| `task` | string | `ocr_layout` | `ocr_layout` or `ocr_plain` |
| `document_type` | string | `auto` | See document type hints above |
| `max_image_size` | int | `1536` | Resize longest edge to this before inference (256–4096) |
| `pages` | string | _(all)_ | Comma-separated page numbers, e.g. `1,3,5` |

**Example**

```bash
curl -X POST http://localhost:8000/api/ocr \
  -F "file=@invoice.pdf" \
  -F "task=ocr_layout" \
  -F "document_type=invoice"
```

**Response**

```json
{
  "doc_id": "3f2a1b...",
  "filename": "invoice.pdf",
  "document_type": "invoice",
  "total_pages": 2,
  "total_tokens": 312,
  "total_inference_ms": 4210.5,
  "pages": [
    {
      "page_number": 1,
      "task": "ocr_layout",
      "plain_text": "INVOICE\nVendor: Acme Corp\n...",
      "regions": [
        {
          "category": "title",
          "confidence": 0.98,
          "text": "INVOICE",
          "bbox": [120.0, 80.0, 400.0, 130.0]
        },
        {
          "category": "table",
          "confidence": 0.95,
          "text": "Item | Qty | Price\nWidget A | 2 | $10.00",
          "bbox": null
        }
      ],
      "tokens_generated": 158,
      "inference_ms": 2105.2
    }
  ]
}
```

### `POST /api/ocr/batch`

OCR up to 20 documents in one request. Returns a list of `OCRResult` objects in the same order as the uploaded files.

**Form fields**

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `files` | file[] | required | Documents to OCR (repeat field for each file) |
| `task` | string | `ocr_layout` | Same as single |
| `document_type` | string | `auto` | Same as single |
| `max_image_size` | int | `1536` | Same as single |

**Example**

```bash
curl -X POST http://localhost:8000/api/ocr/batch \
  -F "files=@doc1.pdf" \
  -F "files=@doc2.png" \
  -F "task=ocr_plain"
```

### `GET /api/health`

Returns the status of the backend and the Falcon model server.

```json
{
  "status": "ok",
  "falcon_server": "ok",
  "falcon_server_url": "http://localhost:7680",
  "gpu_count": 1
}
```

`status` is `"degraded"` if the Falcon model server is unreachable.

## Docker deployment

The backend and frontend can be containerised. The Falcon model server still runs on the host (it needs GPU access).

```bash
# Start the Falcon model server on the host first
python -m falcon_perception.server --config.port 7680

# Then start backend + frontend via Docker Compose
FALCON_SERVER_URL=http://host.docker.internal:7680 docker-compose up --build
```

Services will be available at:
- Frontend: http://localhost:8501
- Backend API: http://localhost:8000/docs

## Troubleshooting

**"Falcon server is not running" in the UI**

The `falcon_perception.server` process is not reachable. Make sure you started it:
```bash
python -m falcon_perception.server
```
Check the sidebar in the UI for the exact URL it's trying to reach.

**`CUDA_HOME` or CUDA errors on install**

Edit `falcon-perception/pyproject.toml` to match your CUDA driver version before installing:
```toml
# CUDA 12.6 (driver >= 560.x)
url = "https://download.pytorch.org/whl/cu126"
```

**PDF pages not converting**

`pypdfium2` is the default PDF backend. If you see import errors, install it manually:
```bash
pip install pypdfium2
```
Or install `pdf2image` with Poppler instead — the code will use whichever is available.

**`ImportError: cannot import name 'backend'`**

Run uvicorn from the project root (not from inside the `backend/` directory):
```bash
# Correct — run from Falcon/
uvicorn backend.main:app --reload

# Wrong
cd backend && uvicorn main:app --reload
```

## License

This service is MIT-licensed. It depends on [Falcon-Perception](https://github.com/tiiuae/falcon-perception) which is Apache-2.0 licensed.
