import re
from pathlib import Path
import fitz  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter


def clean_text(text: str) -> str:
    """Normalize excessive whitespace and newlines while keeping paragraph breaks."""
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def load_pdf_pages(pdf_path: str) -> list[dict]:
    """Extract text and page-level metadata from a single PDF file."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found at: {pdf_path}")

    doc = fitz.open(path)
    pages = []

    for page_index in range(len(doc)):
        raw_text = doc[page_index].get_text("text")
        cleaned = clean_text(raw_text)

        if len(cleaned) < 30:
            continue

        pages.append({
            "text": cleaned,
            "metadata": {
                "source": path.name,
                "page": page_index + 1,
            },
        })

    doc.close()
    return pages


def chunk_pages(
    pages: list[dict],
    chunk_size: int = 600,
    chunk_overlap: int = 100,
) -> list[dict]:
    """Split extracted pages into overlapping chunks while preserving citations."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    for page_item in pages:
        split_texts = splitter.split_text(page_item["text"])
        for idx, chunk_text in enumerate(split_texts):
            chunks.append({
                "chunk_id": f"{page_item['metadata']['source']}_p{page_item['metadata']['page']}_c{idx}",
                "text": chunk_text,
                "metadata": {
                    **page_item["metadata"],
                    "chunk_index": idx,
                },
            })

    return chunks


def ingest_pdf(pdf_path: str, chunk_size: int = 600, chunk_overlap: int = 100) -> list[dict]:
    """Full ingestion pipeline for a single PDF."""
    pages = load_pdf_pages(pdf_path)
    return chunk_pages(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)


if __name__ == "__main__":
    sample_files = list(Path("data").glob("*.pdf"))
    if not sample_files:
        print("Place at least one PDF file inside the 'data/' folder and run again.")
    else:
        test_pdf = str(sample_files[0])
        extracted_chunks = ingest_pdf(test_pdf)
        print(f"Loaded '{sample_files[0].name}' -> Generated {len(extracted_chunks)} chunks.\n")
        for sample in extracted_chunks[:3]:
            print(f"--- {sample['chunk_id']} | Metadata: {sample['metadata']} ---")
            print(sample["text"])
            print()