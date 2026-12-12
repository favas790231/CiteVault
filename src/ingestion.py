import re
from pathlib import Path
import pymupdf
from rapidocr_onnxruntime import RapidOCR

_ocr_engine: RapidOCR | None = None


def _get_ocr_engine() -> RapidOCR:
    """Lazy-load RapidOCR on ONNX Runtime only when an image-bearing PDF page is encountered."""
    global _ocr_engine
    if _ocr_engine is None:
        _ocr_engine = RapidOCR()
    return _ocr_engine


def clean_text(text: str) -> str:
    """Normalize whitespace and strip noisy control characters while keeping structure."""
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_page_text(page: pymupdf.Page) -> str:
    """Extract embedded text via PyMuPDF and run ONNX OCR if the page has embedded images or low text."""
    raw_text = clean_text(page.get_text("text"))
    has_images = len(page.get_images(full=True)) > 0

    if len(raw_text) >= 150 and not has_images:
        return raw_text

    pix = page.get_pixmap(dpi=200)
    img_bytes = pix.tobytes("png")
    ocr = _get_ocr_engine()
    result, _ = ocr(img_bytes)

    if not result:
        return raw_text

    ocr_lines = [line[1] for line in result if line and len(line) > 1]
    ocr_text = clean_text("\n".join(ocr_lines))
    return ocr_text if len(ocr_text) > len(raw_text) else raw_text


def chunk_text(text: str, chunk_size: int = 750, overlap: int = 120) -> list[str]:
    """Split text into overlapping character chunks respecting word boundaries."""
    if not text:
        return []

    chunks: list[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            split_idx = text.rfind(" ", start + int(chunk_size * 0.6), end)
            if split_idx != -1:
                end = split_idx

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break
        start = max(end - overlap, start + 1)

    return chunks


def ingest_pdf(pdf_path: str, chunk_size: int = 750, overlap: int = 120) -> list[dict]:
    """Extract text (with automatic ONNX OCR fallback) and return metadata-tagged chunks."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    doc = pymupdf.open(path)
    all_chunks: list[dict] = []

    for page_idx in range(len(doc)):
        page = doc[page_idx]
        page_num = page_idx + 1
        page_text = extract_page_text(page)
        if not page_text:
            continue

        page_chunks = chunk_text(page_text, chunk_size=chunk_size, overlap=overlap)
        for c_idx, c_text in enumerate(page_chunks):
            all_chunks.append({
                "chunk_id": f"{path.stem}_p{page_num}_c{c_idx}",
                "text": c_text,
                "metadata": {
                    "source": path.name,
                    "page": page_num,
                    "chunk_index": c_idx,
                },
            })

    doc.close()
    return all_chunks