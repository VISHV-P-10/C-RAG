"""Answer with graded PDF evidence, falling back to Tavily when needed."""

import argparse
import sys
from typing import Literal

from chromadb.errors import ChromaError
from httpx import RequestError
from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph
from ollama import ResponseError
from typing_extensions import NotRequired, TypedDict

from src.baseline import generate_answer, print_answer
from src.grader import grade_evidence
from src.vector_store import DEFAULT_RESULT_LIMIT, search_documents
from src.web_search import search_web


UNVERIFIED_ANSWER = "I couldn't verify that answer from the available sources."


class RAGState(TypedDict):
    question: str
    limit: NotRequired[int]
    passages: NotRequired[list[Document]]
    web_passages: NotRequired[list[Document]]
    web_status: NotRequired[str]
    evidence: NotRequired[list[Document]]
    route: NotRequired[str]
    answer: NotRequired[str]


def retrieve(state: RAGState) -> dict[str, list[Document]]:
    """Add the closest PDF passages to the graph state."""
    passages = search_documents(state["question"], k=state.get("limit", DEFAULT_RESULT_LIMIT))
    return {"passages": passages}


def grade_pdf(state: RAGState) -> dict[str, list[Document]]:
    """Approve the PDF passages if they support an answer together."""
    return {"evidence": grade_evidence(state["question"], state["passages"])}


def route_after_pdf_grade(state: RAGState) -> Literal["generate", "web_search"]:
    return "generate" if state["evidence"] else "web_search"


def web_search(state: RAGState) -> dict[str, list[Document] | str]:
    """Fetch web candidates from Tavily."""
    passages, status = search_web(state["question"])
    return {"web_passages": passages, "web_status": status}


def grade_web(state: RAGState) -> dict[str, list[Document]]:
    """Approve the web passages if they support an answer together."""
    return {"evidence": grade_evidence(state["question"], state["web_passages"])}


def route_after_web_grade(state: RAGState) -> Literal["generate", "refuse"]:
    return "generate" if state["evidence"] else "refuse"


def generate(state: RAGState) -> dict[str, str]:
    """Generate an answer using the approved evidence."""
    evidence = state["evidence"]
    return {
        "answer": generate_answer(state["question"], evidence),
        "route": evidence[0].metadata["source_type"],
    }


def refuse(_state: RAGState) -> dict[str, str]:
    """Return a refusal when neither source supplies enough evidence."""
    return {"answer": UNVERIFIED_ANSWER, "route": "refuse"}


workflow = StateGraph(RAGState)
workflow.add_node("retrieve", retrieve)
workflow.add_node("grade_pdf", grade_pdf)
workflow.add_node("web_search", web_search)
workflow.add_node("grade_web", grade_web)
workflow.add_node("generate", generate)
workflow.add_node("refuse", refuse)
workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "grade_pdf")
workflow.add_conditional_edges("grade_pdf", route_after_pdf_grade)
workflow.add_edge("web_search", "grade_web")
workflow.add_conditional_edges("grade_web", route_after_web_grade)
workflow.add_edge("generate", END)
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
    print()
    print_answer(state["answer"], state["evidence"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
