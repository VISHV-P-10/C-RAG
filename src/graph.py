"""Run PDF retrieval and answer generation as a LangGraph workflow."""

import argparse
import sys

from chromadb.errors import ChromaError
from httpx import RequestError
from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph
from ollama import ResponseError
from typing_extensions import NotRequired, TypedDict

from src.baseline import generate_answer, print_answer
from src.vector_store import DEFAULT_RESULT_LIMIT, search_documents


class RAGState(TypedDict):
    question: str
    limit: NotRequired[int]
    passages: NotRequired[list[Document]]
    answer: NotRequired[str]


def retrieve(state: RAGState) -> dict[str, list[Document]]:
    """Add the closest PDF passages to the graph state."""
    passages = search_documents(state["question"], k=state.get("limit", DEFAULT_RESULT_LIMIT))
    return {"passages": passages}


def generate(state: RAGState) -> dict[str, str]:
    """Add an answer based on the retrieved passages to the graph state."""
    return {"answer": generate_answer(state["question"], state["passages"])}


workflow = StateGraph(RAGState)
workflow.add_node("retrieve", retrieve)
workflow.add_node("generate", generate)
workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", END)
rag_graph = workflow.compile()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", help="Question to answer using indexed PDFs")
    parser.add_argument("--limit", type=int, default=DEFAULT_RESULT_LIMIT, help="Maximum passages to retrieve")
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

    print()
    print_answer(state["answer"], state["passages"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
