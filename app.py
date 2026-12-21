"""Streamlit interface for the local CRAG workflow."""

from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PureWindowsPath

import streamlit as st
from chromadb.errors import ChromaError
from httpx import RequestError, TimeoutException
from langchain_chroma import Chroma
from ollama import ResponseError
from pypdf.errors import PdfReadError

from src.config import load_settings
from src.graph import RAGContext, RAGState, rag_graph
from src.ingest import chunk_pdf
from src.multipart import PDF_SPECIFIC, split_questions
from src.query_repair import repair_question
from src.vector_store import add_documents, get_vector_store
from src.verify import cited_passage_ids
from src.web_search import search_web


OLLAMA_ERRORS = (ConnectionError, RequestError, ResponseError)


@st.cache_resource(scope="session", on_release=lambda store: store.delete_collection())
def get_session_store() -> Chroma:
    return get_vector_store(ephemeral=True)


def index_uploaded_pdf(filename: str, content: bytes, store: Chroma) -> tuple[str, int]:
    """Validate an upload and index its passages in the current session."""
    name = PureWindowsPath(filename).name.strip()
    if not name or Path(name).suffix.lower() != ".pdf" or not content:
        raise ValueError("Choose a non-empty PDF file.")

    fingerprint = sha256(name.encode("utf-8") + b"\x00" + content).hexdigest()
    chunks = chunk_pdf(BytesIO(content), source=f"upload:{fingerprint}", source_name=name)
    return name, add_documents(chunks, store=store)


def render_sidebar(store: Chroma) -> bool:
    """Show the uploader and report whether this session has PDF evidence."""
    has_documents = False
    with st.sidebar:
        st.header("Knowledge base")
        uploaded = st.file_uploader("Upload a PDF", type=["pdf"], help="Choose a PDF with selectable text.")
        if st.button("Index PDF", type="primary", disabled=uploaded is None) and uploaded is not None:
            try:
                with st.spinner("Reading and indexing the PDF…"):
                    name, count = index_uploaded_pdf(uploaded.name, uploaded.getvalue(), store)
                st.success(f"Indexed {name} ({count} chunks).")
            except OLLAMA_ERRORS:
                st.error("Indexing requires Ollama and the configured embedding model. Start Ollama and try again.")
            except (ChromaError, OSError, PdfReadError, ValueError) as error:
                st.error(f"Could not index this PDF. {error}")

        st.subheader("Indexed PDFs")
        try:
            metadata = store.get(include=["metadatas"])["metadatas"] or []
        except (ChromaError, OSError, ValueError) as error:
            st.error(f"Could not open the local index. {error}")
        else:
            files = Counter(
                (entry["source"], entry["source_name"])
                for entry in metadata
                if entry and entry.get("source_type") == "pdf"
            )
            if files:
                has_documents = True
                for (_, name), count in sorted(files.items(), key=lambda item: item[0][1].casefold()):
                    label = "chunk" if count == 1 else "chunks"
                    st.text(f"{name} · {count} {label}")
            else:
                st.caption("Upload and index a PDF to start your library.")

        if (load_settings().tavily_api_key or "").strip():
            st.caption("When a general question lacks a verified PDF answer, web fallback can send the question to Tavily.")
        else:
            st.caption("Set TAVILY_API_KEY in .env to enable web fallback.")
    return has_documents


def render_answer(result: RAGState) -> None:
    """Render a verified answer or refusal with its source and route details."""
    route = result["route"]
    if route == "refuse":
        st.badge("Insufficient verified evidence", color="orange")
    else:
        label = {
            "pdf": "Verified · PDF evidence",
            "web": "Verified · Web fallback",
            "mixed": "Verified · PDF and web evidence",
        }[route]
        st.badge(label, color="green" if route == "pdf" else "blue")
        if part_routes := result.get("part_routes"):
            st.caption(f"Answered {sum(part != 'refuse' for part in part_routes)} of {len(part_routes)} questions.")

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
    elif web_passages := result.get("web_passages"):
        with st.expander("Web search excerpts", expanded=True):
            for passage in web_passages:
                st.link_button(passage.metadata["source_name"], passage.metadata["source"])
                excerpt = " ".join(passage.page_content.split())
                st.text(excerpt[:400] + ("…" if len(excerpt) > 400 else ""))

    with st.expander("Workflow details"):
        if corrected := result.get("corrected_question"):
            st.text(f"Interpreted question: {corrected}")
        st.text(f"PDF passages retrieved: {len(result['passages'])}")
        if status := result.get("web_status"):
            st.text(status)
        st.text(f"Evidence items approved: {len(result['evidence'])}")
        st.text(f"Generation attempts: {result['attempts']}")
        if result.get("verification_issue"):
            st.text(result["verification_issue"])


def finish_timed_out_request(result: RAGState, store: Chroma) -> None:
    """Keep direct web results available if Ollama cannot complete a general question."""
    result.update(answer="Ollama timed out before it could verify an answer.", route="refuse", evidence=[])
    result.setdefault("passages", [])
    result.setdefault("attempts", 0)
    question = result["question"]
    if "web_status" in result or PDF_SPECIFIC.search(question) or len(split_questions(question)) > 1:
        return
    corrected = result.get("corrected_question", question)
    if not result.get("repair_checked"):
        try:
            corrected = repair_question(question, store=store)
        except ChromaError:
            pass
    if corrected != question:
        result["corrected_question"] = corrected
    passages, status = search_web(corrected)
    result.update(web_passages=passages, web_status=status)


def main() -> None:
    st.set_page_config(page_title="CRAG Assistant", page_icon="📚")
    try:
        store = get_session_store()
    except (ChromaError, OSError, ValueError) as error:
        st.error(f"Could not start the session index. {error}")
        return
    has_documents = render_sidebar(store)

    st.title("CRAG Assistant")
    st.caption("Ask about your indexed PDFs. Put separate questions in a numbered or bulleted list.")
    turns: list[tuple[str, RAGState]] = st.session_state.setdefault("turns", [])
    for question, result in turns:
        with st.chat_message("user"):
            st.text(question)
        with st.chat_message("assistant"):
            render_answer(result)

    prompt = "Ask about your PDFs…" if has_documents else "Index a PDF to start chatting"
    question = (st.chat_input(prompt, disabled=not has_documents) or "").strip()
    if not question:
        return

    with st.chat_message("user"):
        st.text(question)
    with st.chat_message("assistant"):
        result: RAGState = {"question": question}
        try:
            with st.spinner("Finding evidence and checking the answer…"):
                for update in rag_graph.stream(result, context=RAGContext(store=store), stream_mode="updates"):
                    for changes in update.values():
                        result.update(changes)
        except (TimeoutException, TimeoutError):
            finish_timed_out_request(result, store)
        except OLLAMA_ERRORS:
            st.error("Start Ollama and check that the configured chat and embedding models are installed.")
            return
        except (ChromaError, OSError, ValueError) as error:
            st.error(f"Could not answer this question. {error}")
            return
        turns.append((question, result))
        render_answer(result)


if __name__ == "__main__":
    main()
