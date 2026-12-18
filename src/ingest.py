"""Extract text from a PDF and inspect its first chunk."""

import argparse
import sys
from pathlib import Path
from typing import BinaryIO

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from pypdf.errors import PdfReadError


DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 150
SAMPLE_PDF = Path(__file__).resolve().parents[1] / "data" / "sample.pdf"


def load_and_chunk_pdf(
    file_path: str | Path,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """Return passages with their source and original PDF page metadata."""
    path = Path(file_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    with path.open("rb") as pdf_file:
        return chunk_pdf(
            pdf_file,
            source=str(path),
            source_name=path.name,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )


def chunk_pdf(
    pdf_file: BinaryIO,
    *,
    source: str,
    source_name: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """Extract page-aware chunks from an open PDF stream."""
    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("Chunk overlap must be non-negative and smaller than the chunk size.")

    pages: list[Document] = []
    reader = PdfReader(pdf_file)
    page_labels = reader.page_labels
    for index, page in enumerate(reader.pages):
        text = page.extract_text().strip()
        if text:
            pages.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": source,
                        "source_name": source_name,
                        "source_type": "pdf",
                        "page": index,
                        "page_label": page_labels[index],
                    },
                )
            )

    if not pages:
        raise ValueError("The PDF has no extractable text. Use a text-based PDF or run OCR first.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(pages)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", nargs="?", type=Path, default=SAMPLE_PDF, help="Defaults to data/sample.pdf")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE, help="Maximum characters per chunk")
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP, help="Target overlap in characters")
    args = parser.parse_args()

    try:
        chunks = load_and_chunk_pdf(
            args.pdf,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
        )
    except (OSError, PdfReadError, ValueError) as error:
        print(f"Could not ingest PDF: {error}", file=sys.stderr)
        return 1

    first_chunk = chunks[0]
    print(f"Total chunks: {len(chunks)}")
    print(f"First chunk ({len(first_chunk.page_content)} characters):")
    print(first_chunk.page_content)
    print("Metadata:")
    for key in ("source_name", "source_type", "page", "page_label"):
        print(f"  {key}: {first_chunk.metadata[key]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
