from __future__ import annotations

import io
from pathlib import Path

from PIL import Image


SUPPORTED_IMAGE_TYPES = {
    "image/jpeg", "image/jpg", "image/png", "image/tiff",
    "image/bmp", "image/webp", "image/gif",
}
SUPPORTED_PDF_TYPE = "application/pdf"


def is_pdf(content_type: str, filename: str) -> bool:
    if content_type == SUPPORTED_PDF_TYPE:
        return True
    return Path(filename).suffix.lower() == ".pdf"


def is_image(content_type: str, filename: str) -> bool:
    if content_type in SUPPORTED_IMAGE_TYPES:
        return True
    return Path(filename).suffix.lower() in {
        ".jpg", ".jpeg", ".png", ".tiff", ".tif", ".bmp", ".webp", ".gif"
    }


def load_images_from_bytes(data: bytes, content_type: str, filename: str) -> list[Image.Image]:
    """Return a list of PIL Images. PDFs become one image per page."""
    if is_pdf(content_type, filename):
        return _pdf_to_images(data)
    img = Image.open(io.BytesIO(data)).convert("RGB")
    return [img]


def _pdf_to_images(data: bytes) -> list[Image.Image]:
    try:
        import pypdfium2 as pdfium  # type: ignore

        pdf = pdfium.PdfDocument(data)
        images = []
        for i in range(len(pdf)):
            page = pdf[i]
            bitmap = page.render(scale=2.0)  # 144 DPI
            images.append(bitmap.to_pil().convert("RGB"))
        return images
    except ImportError:
        pass

    try:
        from pdf2image import convert_from_bytes  # type: ignore

        return [img.convert("RGB") for img in convert_from_bytes(data, dpi=150)]
    except ImportError:
        pass

    raise RuntimeError(
        "PDF support requires either 'pypdfium2' or 'pdf2image'. "
        "Install one: pip install pypdfium2"
    )


def resize_for_inference(image: Image.Image, max_size: int) -> Image.Image:
    """Resize image so the longest side is at most max_size, preserving aspect ratio."""
    w, h = image.size
    longest = max(w, h)
    if longest <= max_size:
        return image
    scale = max_size / longest
    new_w, new_h = int(w * scale), int(h * scale)
    return image.resize((new_w, new_h), Image.LANCZOS)


def image_to_bytes(image: Image.Image, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    return buf.getvalue()
