"""Index PDF chunks and search them by meaning with local Chroma and Ollama."""

import argparse
import sys
from functools import cache
from hashlib import sha256
from pathlib import Path
from threading import Lock
from uuid import uuid4

import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb.errors import ChromaError
from httpx import RequestError
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from ollama import ResponseError
from pypdf.errors import PdfReadError

from src.config import load_settings
from src.ingest import SAMPLE_PDF, load_and_chunk_pdf


DB_PATH = Path(__file__).resolve().parents[1] / "chroma_db"
DEFAULT_RESULT_LIMIT = 4
_CLIENT_LOCK = Lock()


@cache
def _ephemeral_client():
    return chromadb.EphemeralClient(settings=ChromaSettings(anonymized_telemetry=False))


def get_vector_store(*, ephemeral: bool = False) -> Chroma:
    """Open the CLI index or create a private in-memory collection."""
    settings = load_settings()
    embeddings = OllamaEmbeddings(
        model=settings.embedding_model,
        base_url=settings.ollama_base_url,
        client_kwargs={"timeout": 120.0},
    )
    model_id = sha256(settings.embedding_model.encode("utf-8")).hexdigest()[:16]
    name = f"crag_session_{uuid4().hex}" if ephemeral else f"crag_documents_{model_id}"
    client = None
    if ephemeral:
        with _CLIENT_LOCK:
            client = _ephemeral_client()
    return Chroma(
        collection_name=name,
        embedding_function=embeddings,
        persist_directory=None if ephemeral else str(DB_PATH),
        client_settings=ChromaSettings(anonymized_telemetry=False),
        client=client,
        collection_configuration={"hnsw": {"space": "cosine"}},
    )


def add_documents(chunks: list[Document], *, store: Chroma | None = None) -> int:
    """Index the complete set of chunks from one PDF, replacing its older chunks."""
    if not chunks:
        raise ValueError("There are no chunks to index.")

    source = chunks[0].metadata.get("source")
    if not isinstance(source, str) or not source:
        raise ValueError("Pass chunks with a PDF source path in their metadata.")
    if any(chunk.metadata.get("source") != source for chunk in chunks):
        raise ValueError("Pass all the chunks from one PDF with source metadata.")

    store = store if store is not None else get_vector_store()
    previous_ids = store.get(where={"source": source}, include=[])["ids"]
    source_id = sha256(source.encode("utf-8")).hexdigest()
    ids = [f"{source_id}-{position}" for position in range(len(chunks))]

    # Stable IDs let Chroma update existing positions without duplicating them.
    store.add_documents(chunks, ids=ids)
    stale_ids = sorted(set(previous_ids) - set(ids))
    if stale_ids:
        store.delete(ids=stale_ids)

    return len(ids)


def search_documents(
    question: str, k: int = DEFAULT_RESULT_LIMIT, *, store: Chroma | None = None
) -> list[Document]:
    """Return up to k passages ordered by similarity to the question."""
    question = question.strip()
    if not question:
        raise ValueError("Provide a non-empty question.")
    if k < 1:
        raise ValueError("The result limit must be greater than zero.")

    store = store if store is not None else get_vector_store()
    if not store.get(limit=1, include=[])["ids"]:
        return []

    return store.similarity_search(question, k=k)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    index = commands.add_parser("index", help="Index a PDF, or the sample PDF by default")
    index.add_argument("pdf", nargs="?", type=Path, default=SAMPLE_PDF)

    search = commands.add_parser("search", help="Find PDF passages related to a question")
    search.add_argument("question")
    search.add_argument("--limit", type=int, default=DEFAULT_RESULT_LIMIT)
    args = parser.parse_args()

    try:
        if args.command == "index":
            chunks = load_and_chunk_pdf(args.pdf)
            count = add_documents(chunks)
            print(f"Indexed {count} chunks from {args.pdf.name} in {DB_PATH}.")
            return 0

        results = search_documents(args.question, k=args.limit)
    except (ConnectionError, RequestError, ResponseError) as error:
        print(f"Ollama embedding request failed: {error}", file=sys.stderr)
        print("Check that Ollama is running and EMBEDDING_MODEL is installed.", file=sys.stderr)
        return 1
    except (ChromaError, OSError, PdfReadError, ValueError) as error:
        print(f"Could not {args.command}: {error}", file=sys.stderr)
        return 1

    if not results:
        print("No passages indexed for this embedding model. Run the index command first.")
        return 0

    for rank, document in enumerate(results, start=1):
        source = document.metadata["source_name"]
        page = document.metadata["page_label"]
        print(f"{rank}. {source}, page {page}")
        print(document.page_content[:300], end="\n\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
