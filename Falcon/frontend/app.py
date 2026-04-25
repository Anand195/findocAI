from __future__ import annotations

import io
import json
import time
from pathlib import Path

import requests
import streamlit as st
from PIL import Image

# ── Config ──────────────────────────────────────────────────────────────────

BACKEND_URL = "http://localhost:8000"

TASK_LABELS = {
    "ocr_layout": "Layout-aware OCR  (extracts structure: headings, tables, paragraphs)",
    "ocr_plain": "Plain text OCR  (fast, full-page text dump)",
}

DOC_TYPE_LABELS = {
    "auto": "Auto-detect",
    "general": "General document",
    "invoice": "Invoice / Receipt",
    "form": "Form / Survey",
    "id_document": "ID / Passport / License",
    "table": "Table / Spreadsheet",
    "article": "Article / Book page",
}

ACCEPT_TYPES = ["pdf", "png", "jpg", "jpeg", "tiff", "tif", "bmp", "webp"]

st.set_page_config(
    page_title="Falcon OCR",
    page_icon="🦅",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── Helpers ──────────────────────────────────────────────────────────────────

def backend_health() -> dict:
    try:
        r = requests.get(f"{BACKEND_URL}/api/health", timeout=5)
        return r.json()
    except Exception:
        return {"status": "unreachable", "falcon_server": "unreachable"}


def run_ocr(
    file_bytes: bytes,
    filename: str,
    mime: str,
    task: str,
    doc_type: str,
    max_size: int,
    pages: str,
) -> dict:
    data = {"task": task, "document_type": doc_type, "max_image_size": str(max_size)}
    if pages.strip():
        data["pages"] = pages.strip()
    files = {"file": (filename, io.BytesIO(file_bytes), mime)}
    r = requests.post(f"{BACKEND_URL}/api/ocr", data=data, files=files, timeout=300)
    r.raise_for_status()
    return r.json()


def run_batch_ocr(
    uploads: list[tuple[str, bytes, str]],
    task: str,
    doc_type: str,
    max_size: int,
) -> list[dict]:
    data = {"task": task, "document_type": doc_type, "max_image_size": str(max_size)}
    files = [("files", (name, io.BytesIO(b), mime)) for name, b, mime in uploads]
    r = requests.post(f"{BACKEND_URL}/api/ocr/batch", data=data, files=files, timeout=600)
    r.raise_for_status()
    return r.json()


def result_to_text(result: dict) -> str:
    lines: list[str] = []
    for page in result.get("pages", []):
        if result["total_pages"] > 1:
            lines.append(f"=== Page {page['page_number']} ===\n")
        lines.append(page.get("plain_text", ""))
        lines.append("")
    return "\n".join(lines).strip()


def result_to_markdown(result: dict) -> str:
    lines: list[str] = [f"# {result['filename']}\n"]
    for page in result.get("pages", []):
        if result["total_pages"] > 1:
            lines.append(f"## Page {page['page_number']}\n")
        regions = page.get("regions")
        if regions:
            for r in regions:
                cat = r.get("category", "text").lower()
                text = r.get("text", "")
                if cat in ("title", "heading", "section_header"):
                    lines.append(f"### {text}\n")
                elif cat == "table":
                    lines.append(f"```\n{text}\n```\n")
                elif cat in ("figure_caption", "caption"):
                    lines.append(f"*{text}*\n")
                else:
                    lines.append(f"{text}\n")
        else:
            lines.append(page.get("plain_text", "") + "\n")
    return "\n".join(lines)


def render_layout_regions(regions: list[dict]):
    CATEGORY_COLORS = {
        "title": "🔷",
        "heading": "🔶",
        "section_header": "🔶",
        "text": "📄",
        "paragraph": "📄",
        "table": "📊",
        "figure": "🖼️",
        "figure_caption": "🏷️",
        "caption": "🏷️",
        "list": "📋",
        "formula": "🔢",
        "code": "💻",
        "footnote": "📎",
        "header": "⬆️",
        "footer": "⬇️",
    }
    for region in regions:
        cat = region.get("category", "text").lower()
        icon = CATEGORY_COLORS.get(cat, "📝")
        conf = region.get("confidence", 1.0)
        text = region.get("text", "")
        with st.expander(f"{icon} {cat.replace('_', ' ').title()}  —  {conf:.0%}", expanded=True):
            if cat == "table":
                st.code(text)
            elif cat in ("title", "heading", "section_header"):
                st.markdown(f"### {text}")
            else:
                st.write(text)


def display_result(result: dict, show_page_selector: bool = True):
    pages = result.get("pages", [])
    total = result.get("total_pages", 1)

    col_meta1, col_meta2, col_meta3 = st.columns(3)
    with col_meta1:
        st.metric("Pages processed", total)
    with col_meta2:
        st.metric("Total tokens", result.get("total_tokens", "—"))
    with col_meta3:
        ms = result.get("total_inference_ms", 0)
        st.metric("Inference time", f"{ms / 1000:.1f}s" if ms else "—")

    if total > 1 and show_page_selector:
        page_idx = st.selectbox(
            "View page",
            options=list(range(len(pages))),
            format_func=lambda i: f"Page {pages[i]['page_number']}",
        )
        pages_to_show = [pages[page_idx]]
    else:
        pages_to_show = pages

    for page in pages_to_show:
        if total > 1:
            st.markdown(f"#### Page {page['page_number']}")

        regions = page.get("regions")
        if regions:
            render_layout_regions(regions)
        else:
            st.text_area(
                "Extracted text",
                value=page.get("plain_text", ""),
                height=400,
                key=f"text_{result['doc_id']}_{page['page_number']}",
            )

    # Downloads
    st.markdown("---")
    dl1, dl2, dl3 = st.columns(3)
    stem = Path(result["filename"]).stem
    with dl1:
        st.download_button(
            "⬇ Download .txt",
            data=result_to_text(result),
            file_name=f"{stem}_ocr.txt",
            mime="text/plain",
            key=f"dl_txt_{result['doc_id']}",
        )
    with dl2:
        st.download_button(
            "⬇ Download .md",
            data=result_to_markdown(result),
            file_name=f"{stem}_ocr.md",
            mime="text/markdown",
            key=f"dl_md_{result['doc_id']}",
        )
    with dl3:
        st.download_button(
            "⬇ Download .json",
            data=json.dumps(result, indent=2),
            file_name=f"{stem}_ocr.json",
            mime="application/json",
            key=f"dl_json_{result['doc_id']}",
        )


# ── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("🦅 Falcon OCR")
    st.caption("Powered by Falcon-Perception")

    st.markdown("---")
    health = backend_health()
    falcon_ok = health.get("falcon_server") == "ok"
    backend_ok = health.get("status") != "unreachable"

    st.markdown("**Service status**")
    st.markdown(
        f"{'🟢' if backend_ok else '🔴'} Backend  &nbsp;&nbsp; "
        f"{'🟢' if falcon_ok else '🔴'} Falcon model"
    )
    if health.get("gpu_count"):
        st.caption(f"GPUs: {health['gpu_count']}")

    if not falcon_ok:
        st.warning(
            "Falcon server is not running.\n\n"
            "Start it with:\n"
            "```\npython -m falcon_perception.server\n```"
        )

    st.markdown("---")
    st.markdown("**OCR settings**")
    task = st.radio(
        "Mode",
        options=list(TASK_LABELS.keys()),
        format_func=lambda k: TASK_LABELS[k].split("(")[0].strip(),
        help="Layout-aware extracts structure (tables, headings). Plain is faster.",
    )
    doc_type = st.selectbox(
        "Document type",
        options=list(DOC_TYPE_LABELS.keys()),
        format_func=lambda k: DOC_TYPE_LABELS[k],
        help="Hint the model about the document type for better results.",
    )
    max_size = st.slider(
        "Max image size (px)",
        min_value=512,
        max_value=4096,
        value=1536,
        step=256,
        help="Larger = better quality but slower. Resize longest edge to this.",
    )

    st.markdown("---")
    st.caption("Supported formats: PDF, PNG, JPEG, TIFF, BMP, WebP")


# ── Main tabs ────────────────────────────────────────────────────────────────

tab_single, tab_batch, tab_history = st.tabs(["Single Document", "Batch Processing", "History"])

# ─── Single Document ─────────────────────────────────────────────────────────
with tab_single:
    st.header("OCR a Document")

    uploaded = st.file_uploader(
        "Upload a document",
        type=ACCEPT_TYPES,
        help="PDF, image (PNG/JPEG/TIFF/BMP/WebP)",
    )

    pages_input = ""
    if uploaded:
        col_prev, col_opts = st.columns([1, 1])

        with col_prev:
            st.subheader("Preview")
            file_bytes = uploaded.read()
            uploaded.seek(0)
            if uploaded.type == "application/pdf" or uploaded.name.lower().endswith(".pdf"):
                st.info(f"PDF: **{uploaded.name}**")
            else:
                try:
                    img = Image.open(io.BytesIO(file_bytes))
                    w, h = img.size
                    display_img = img.copy()
                    if max(w, h) > 800:
                        scale = 800 / max(w, h)
                        display_img = img.resize((int(w * scale), int(h * scale)))
                    st.image(display_img, caption=f"{uploaded.name}  ({w}×{h}px)")
                except Exception:
                    st.info(f"File: **{uploaded.name}**")

        with col_opts:
            st.subheader("Options")
            if uploaded.type == "application/pdf" or uploaded.name.lower().endswith(".pdf"):
                pages_input = st.text_input(
                    "Pages to process",
                    placeholder="e.g. 1,2,3 — leave blank for all",
                    help="Comma-separated page numbers (1-indexed).",
                )
            st.caption(f"Task: **{TASK_LABELS[task].split('(')[0].strip()}**")
            st.caption(f"Type: **{DOC_TYPE_LABELS[doc_type]}**")
            st.caption(f"Max size: **{max_size}px**")

        if st.button("Run OCR", type="primary", use_container_width=True):
            if not falcon_ok:
                st.error("Falcon model server is not running. See sidebar for instructions.")
            else:
                file_bytes = uploaded.read()
                with st.spinner(f"Running OCR on **{uploaded.name}**…"):
                    t0 = time.time()
                    try:
                        result = run_ocr(
                            file_bytes=file_bytes,
                            filename=uploaded.name,
                            mime=uploaded.type or "application/octet-stream",
                            task=task,
                            doc_type=doc_type,
                            max_size=max_size,
                            pages=pages_input,
                        )
                        elapsed = time.time() - t0
                        st.success(f"Done in {elapsed:.1f}s")

                        if "history" not in st.session_state:
                            st.session_state.history = []
                        st.session_state.history.insert(0, result)

                        st.subheader("Results")
                        display_result(result)

                    except requests.HTTPError as e:
                        st.error(f"Server error: {e.response.status_code} — {e.response.text}")
                    except requests.ConnectionError:
                        st.error(f"Cannot connect to backend at {BACKEND_URL}.")
                    except Exception as e:
                        st.error(f"Unexpected error: {e}")


# ─── Batch Processing ─────────────────────────────────────────────────────────
with tab_batch:
    st.header("Batch OCR")
    st.caption("Upload up to 20 documents at once. All documents share the same settings from the sidebar.")

    batch_files = st.file_uploader(
        "Upload documents",
        type=ACCEPT_TYPES,
        accept_multiple_files=True,
        key="batch_uploader",
    )

    if batch_files:
        st.write(f"**{len(batch_files)} file(s) selected:**")
        for f in batch_files:
            size_kb = len(f.read()) / 1024
            f.seek(0)
            st.write(f"  • {f.name} ({size_kb:.0f} KB)")

        if st.button("Run Batch OCR", type="primary", use_container_width=True):
            if not falcon_ok:
                st.error("Falcon model server is not running. See sidebar for instructions.")
            elif len(batch_files) > 20:
                st.error("Maximum 20 files per batch.")
            else:
                uploads = []
                for f in batch_files:
                    uploads.append((f.name, f.read(), f.type or "application/octet-stream"))

                progress = st.progress(0, text="Processing batch…")
                t0 = time.time()
                try:
                    results = run_batch_ocr(
                        uploads=uploads,
                        task=task,
                        doc_type=doc_type,
                        max_size=max_size,
                    )
                    elapsed = time.time() - t0
                    progress.progress(1.0, text=f"Done — {len(results)} documents in {elapsed:.1f}s")

                    if "history" not in st.session_state:
                        st.session_state.history = []
                    st.session_state.history = results + st.session_state.history

                    st.success(f"Processed {len(results)} document(s) in {elapsed:.1f}s")

                    for result in results:
                        with st.expander(f"📄 {result['filename']} ({result['total_pages']} page(s))", expanded=False):
                            display_result(result, show_page_selector=False)

                except requests.HTTPError as e:
                    st.error(f"Server error: {e.response.status_code} — {e.response.text}")
                except requests.ConnectionError:
                    st.error(f"Cannot connect to backend at {BACKEND_URL}.")
                except Exception as e:
                    st.error(f"Unexpected error: {e}")


# ─── History ─────────────────────────────────────────────────────────────────
with tab_history:
    st.header("OCR History")
    st.caption("Documents processed in this session.")

    history: list[dict] = st.session_state.get("history", [])

    if not history:
        st.info("No documents processed yet. Use the Single Document or Batch tabs.")
    else:
        col_clear, _ = st.columns([1, 4])
        with col_clear:
            if st.button("Clear history"):
                st.session_state.history = []
                st.rerun()

        for i, result in enumerate(history):
            label = f"📄 {result['filename']}  —  {result['total_pages']} page(s)  |  {result.get('total_tokens', '?')} tokens"
            with st.expander(label, expanded=(i == 0)):
                display_result(result)
