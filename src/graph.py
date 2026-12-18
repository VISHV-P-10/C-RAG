"""Retrieve, generate, and verify an answer with PDF or Tavily evidence."""

import argparse
import sys
from dataclasses import dataclass
from typing import Literal

from chromadb.errors import ChromaError
from httpx import RequestError
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from ollama import ResponseError
from typing_extensions import NotRequired, TypedDict

from src.baseline import generate_answer, print_answer
from src.grader import collect_pdf_page_evidence, grade_evidence
from src.vector_store import DEFAULT_RESULT_LIMIT, search_documents
from src.verify import verify_answer
from src.web_search import search_web


UNVERIFIED_ANSWER = "I couldn't verify that answer from the available sources."
MAX_GENERATION_ATTEMPTS = 2


@dataclass(frozen=True)
class RAGContext:
    store: Chroma | None = None
    allow_web: bool = True


class RAGState(TypedDict):
    question: str
    limit: NotRequired[int]
    passages: NotRequired[list[Document]]
    web_passages: NotRequired[list[Document]]
    web_status: NotRequired[str]
    evidence: NotRequired[list[Document]]
    route: NotRequired[str]
    answer: NotRequired[str]
    draft: NotRequired[str]
    attempts: NotRequired[int]
    verification_issue: NotRequired[str | None]


def retrieve(state: RAGState, runtime: Runtime[RAGContext]) -> dict[str, list[Document] | int | None]:
    """Add the closest PDF passages and initialize the attempt counter."""
    limit = state.get("limit", DEFAULT_RESULT_LIMIT)
    store = runtime.context.store if runtime.context is not None else None
    if store is None:
        passages = search_documents(state["question"], k=limit)
    else:
        passages = search_documents(state["question"], k=limit, store=store)
    return {"passages": passages, "attempts": 0, "verification_issue": None}


def grade_pdf(state: RAGState) -> dict[str, list[Document]]:
    """Approve the retrieved PDF page evidence if it supports an answer."""
    passages = state["passages"]
    approved = grade_evidence(state["question"], passages)
    return {"evidence": collect_pdf_page_evidence(passages, approved)}


def route_after_pdf_grade(state: RAGState) -> Literal["generate", "web_search"]:
    return "generate" if state["evidence"] else "web_search"


def web_search(state: RAGState, runtime: Runtime[RAGContext]) -> dict[str, list[Document] | str]:
    """Fetch web candidates from Tavily."""
    if runtime.context is not None and not runtime.context.allow_web:
        return {"web_passages": [], "web_status": "Web search was disabled for this run."}
    passages, status = search_web(state["question"])
    return {"web_passages": passages, "web_status": status}


def grade_web(state: RAGState) -> dict[str, list[Document]]:
    """Approve the web passages if they support an answer together."""
    return {"evidence": grade_evidence(state["question"], state["web_passages"])}


def route_after_web_grade(state: RAGState) -> Literal["generate", "refuse"]:
    return "generate" if state["evidence"] else "refuse"


def generate(state: RAGState) -> dict[str, str | int]:
    """Draft an answer and count the attempt."""
    return {
        "draft": generate_answer(
            state["question"],
            state["evidence"],
            verification_feedback=state["verification_issue"],
        ),
        "attempts": state["attempts"] + 1,
    }


def verify(state: RAGState) -> dict[str, str | None]:
    """Publish the draft as the answer if both checks pass."""
    evidence = state["evidence"]
    issue = verify_answer(state["question"], state["draft"], evidence)
    if issue is not None:
        return {"draft": "", "verification_issue": issue}
    return {
        "draft": "",
        "verification_issue": None,
        "answer": state["draft"],
        "route": evidence[0].metadata["source_type"],
    }


def route_after_verification(state: RAGState) -> Literal["__end__", "generate", "refuse"]:
    if state["verification_issue"] is None:
        return END
    return "generate" if state["attempts"] < MAX_GENERATION_ATTEMPTS else "refuse"


def refuse(_state: RAGState) -> dict[str, str]:
    """Return a refusal when the workflow cannot produce a supported answer."""
    return {"answer": UNVERIFIED_ANSWER, "route": "refuse"}


workflow = StateGraph(RAGState, context_schema=RAGContext)
workflow.add_node("retrieve", retrieve)
workflow.add_node("grade_pdf", grade_pdf)
workflow.add_node("web_search", web_search)
workflow.add_node("grade_web", grade_web)
workflow.add_node("generate", generate)
workflow.add_node("verify", verify)
workflow.add_node("refuse", refuse)
workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "grade_pdf")
workflow.add_conditional_edges("grade_pdf", route_after_pdf_grade)
workflow.add_edge("web_search", "grade_web")
workflow.add_conditional_edges("grade_web", route_after_web_grade)
workflow.add_edge("generate", "verify")
workflow.add_conditional_edges("verify", route_after_verification)
workflow.add_edge("refuse", END)
rag_graph = workflow.compile()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", help="Question to answer using indexed PDFs")
    parser.add_argument("--limit", type=int, default=DEFAULT_RESULT_LIMIT, help="Maximum PDF passages to retrieve")
    args = parser.parse_args()

    state: RAGState = {"question": args.question.strip(), "limit": args.limit}
    try:
        for updates in rag_graph.stream(state, stream_mode="updates"):
            for node, changes in updates.items():
                state.update(changes)
                print(f"{node}: updated {', '.join(changes)}", flush=True)
                if node == "verify" and changes["verification_issue"]:
                    print(f"  {changes['verification_issue']}", flush=True)
    except (ConnectionError, RequestError, ResponseError) as error:
        print(f"Ollama request failed: {error}", file=sys.stderr)
        print("Check that Ollama is running and both configured models are installed.", file=sys.stderr)
        return 1
    except (ChromaError, OSError, ValueError) as error:
        print(f"Could not run the workflow: {error}", file=sys.stderr)
        return 1

    print(f"\nRoute: {state['route']}")
    if state.get("web_status"):
        print(state["web_status"])
    if state["route"] != "refuse":
        print(f"Verification passed after {state['attempts']} generation attempt(s).")
    print()
    print_answer(state["answer"], state["evidence"] if state["route"] != "refuse" else [])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
