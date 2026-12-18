"""Streamlit interface for the local CRAG workflow."""

from collections import Counter
from hashlib import sha256
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory

import streamlit as st
from chromadb.errors import ChromaError
from httpx import RequestError
from ollama import ResponseError
from pypdf.errors import PdfReadError

from src.config import load_settings
from src.graph import RAGState, rag_graph
from src.ingest import load_and_chunk_pdf
from src.vector_store import add_documents, get_vector_store
from src.verify import cited_passage_ids


UPLOADS_DIR = Path(__file__).resolve().parent / "data" / "uploads"
OLLAMA_ERRORS = (ConnectionError, RequestError, ResponseError)


def index_uploaded_pdf(filename: str, content: bytes) -> tuple[str, int]:
    """Validate an upload, save it locally, and index its passages."""
    name = PureWindowsPath(filename).name.strip()
    if not name or Path(name).suffix.lower() != ".pdf" or not content:
        raise ValueError("Choose a non-empty PDF file.")

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    fingerprint = sha256(name.encode("utf-8") + b"\x00" + content).hexdigest()
    destination = UPLOADS_DIR / f"{fingerprint}.pdf"
    with TemporaryDirectory(dir=UPLOADS_DIR) as temporary_dir:
        candidate = Path(temporary_dir) / "upload.pdf"
        candidate.write_bytes(content)
        chunks = load_and_chunk_pdf(candidate)
        candidate.replace(destination)

    for chunk in chunks:
        chunk.metadata.update(source=str(destination), source_name=name)

    return name, add_documents(chunks)


def render_sidebar() -> None:
    """Show the PDF uploader and the persistent library."""
    with st.sidebar:
        st.header("Knowledge base")
        uploaded = st.file_uploader("Upload a PDF", type=["pdf"], help="Choose a PDF with selectable text.")
        if st.button("Index PDF", type="primary", disabled=uploaded is None) and uploaded is not None:
            try:
                with st.spinner("Reading and indexing the PDF…"):
                    name, count = index_uploaded_pdf(uploaded.name, uploaded.getvalue())
                st.success(f"Indexed {name} ({count} chunks).")
            except OLLAMA_ERRORS:
                st.error("Indexing requires Ollama and the configured embedding model. Start Ollama and try again.")
            except (ChromaError, OSError, PdfReadError, ValueError) as error:
                st.error(f"Could not index this PDF. {error}")

        st.subheader("Indexed PDFs")
        try:
            metadata = get_vector_store().get(include=["metadatas"])["metadatas"] or []
        except (ChromaError, OSError, ValueError) as error:
            st.error(f"Could not open the local index. {error}")
        else:
            files = Counter(
                (entry["source"], entry["source_name"])
                for entry in metadata
                if entry and entry.get("source_type") == "pdf"
            )
            if files:
                for (_, name), count in sorted(files.items(), key=lambda item: item[0][1].casefold()):
                    label = "chunk" if count == 1 else "chunks"
                    st.text(f"{name} · {count} {label}")
            else:
                st.caption("Upload and index a PDF to start your library.")

        if (load_settings().tavily_api_key or "").strip():
            st.caption("Web fallback sends your question to Tavily when PDF evidence is insufficient.")
        else:
            st.caption("Set TAVILY_API_KEY in .env to enable web fallback.")


def render_answer(result: RAGState) -> None:
    """Render a verified answer or refusal with its source and route details."""
    route = result["route"]
    if route == "refuse":
        st.badge("Insufficient verified evidence", color="orange")
    else:
        label = "Verified · PDF evidence" if route == "pdf" else "Verified · Web fallback"
        st.badge(label, color="green" if route == "pdf" else "blue")

    st.markdown(result["answer"])
    if route != "refuse":
        st.markdown("**Cited sources**")
        cited = cited_passage_ids(result["answer"])
        for number, passage in enumerate(result["evidence"], start=1):
            if str(number) not in cited:
                continue
            metadata = passage.metadata
            if metadata["source_type"] == "web":
                st.link_button(f"[{number}] {metadata['source_name']}", metadata["source"])
            else:
                st.text(f"[{number}] {metadata['source_name']} · Page {metadata['page_label']}")

    with st.expander("Workflow details"):
        st.text(f"PDF passages retrieved: {len(result['passages'])}")
        if "web_passages" in result:
            st.text(result["web_status"])
        st.text(f"Evidence items approved: {len(result['evidence'])}")
        st.text(f"Generation attempts: {result['attempts']}")
        if result.get("verification_issue"):
            st.text(result["verification_issue"])


def main() -> None:
    st.set_page_config(page_title="CRAG Assistant", page_icon="📚")
    render_sidebar()

    st.title("CRAG Assistant")
    st.caption("Ask one question at a time about your indexed PDFs.")
    turns: list[tuple[str, RAGState]] = st.session_state.setdefault("turns", [])
    for question, result in turns:
        with st.chat_message("user"):
            st.text(question)
        with st.chat_message("assistant"):
            render_answer(result)

    question = (st.chat_input("Ask about your PDFs…") or "").strip()
    if not question:
        return

    with st.chat_message("user"):
        st.text(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Finding evidence and checking the answer…"):
                result = rag_graph.invoke({"question": question})
        except OLLAMA_ERRORS:
            st.error("Start Ollama and check that the configured chat and embedding models are installed.")
        except (ChromaError, OSError, ValueError) as error:
            st.error(f"Could not answer this question. {error}")
        else:
            turns.append((question, result))
            render_answer(result)


if __name__ == "__main__":
    main()
