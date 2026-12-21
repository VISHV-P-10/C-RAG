"""Retrieve, generate, and verify an answer with PDF or Tavily evidence."""

import argparse
import sys
from dataclasses import dataclass
from time import perf_counter
from typing import Literal

from chromadb.errors import ChromaError
from httpx import RequestError, TimeoutException
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from ollama import ResponseError
from typing_extensions import NotRequired, TypedDict

from src.baseline import generate_answer, print_answer
from src.grader import collect_pdf_page_evidence, grade_evidence
from src.multipart import PDF_SPECIFIC, PartAnswer, combine_answers, split_questions
from src.query_repair import repair_question
from src.vector_store import DEFAULT_RESULT_LIMIT, expand_pdf_passages, search_documents
from src.verify import cited_passage_ids, verify_answer
from src.web_search import search_web


UNVERIFIED_ANSWER = "I couldn't verify that answer from the available sources."
MISSING_PDF_ANSWER = "The retrieved PDF passages did not specify this detail."
TIMED_OUT_ANSWER = "This question timed out. You can ask it again on its own."
MAX_GENERATION_ATTEMPTS = 2


@dataclass(frozen=True)
class RAGContext:
    store: Chroma | None = None
    allow_web: bool = True
    capture_drafts: bool = False


class EvaluationDraft(TypedDict):
    answer: str
    route: str
    evidence: list[Document]
    seconds: float


class RAGState(TypedDict):
    question: str
    corrected_question: NotRequired[str]
    repair_checked: NotRequired[bool]
    limit: NotRequired[int]
    passages: NotRequired[list[Document]]
    web_passages: NotRequired[list[Document]]
    web_status: NotRequired[str]
    evidence: NotRequired[list[Document]]
    route: NotRequired[str]
    answer: NotRequired[str]
    draft: NotRequired[str]
    attempts: NotRequired[int]
    attempt_start: NotRequired[int]
    verification_issue: NotRequired[str | None]
    recovered_multiple_pages: NotRequired[bool]
    part_routes: NotRequired[list[str]]
    evaluation_draft: NotRequired[EvaluationDraft]


def effective_question(state: RAGState) -> str:
    return state.get("corrected_question", state["question"])


def retrieve(state: RAGState, runtime: Runtime[RAGContext]) -> dict[str, list[Document] | int | bool | None]:
    """Add the closest PDF passages and initialize the attempt counter."""
    limit = state.get("limit", DEFAULT_RESULT_LIMIT)
    store = runtime.context.store if runtime.context is not None else None
    if store is None:
        passages = search_documents(effective_question(state), k=limit)
    else:
        passages = search_documents(effective_question(state), k=limit, store=store)
    attempts = state.get("attempts", 0)
    return {
        "passages": passages, "attempts": attempts, "attempt_start": attempts,
        "verification_issue": None, "recovered_multiple_pages": False,
    }


def grade_pdf(state: RAGState) -> dict[str, list[Document]]:
    """Approve the retrieved PDF page evidence if it supports an answer."""
    passages = state["passages"]
    approved = grade_evidence(effective_question(state), passages)
    return {"evidence": collect_pdf_page_evidence(passages, approved)}


def route_after_pdf_grade(state: RAGState) -> Literal["generate", "broaden_pdf", "repair_query", "web_search"]:
    if state["evidence"]:
        return "generate"
    if len(state["passages"]) == state.get("limit", DEFAULT_RESULT_LIMIT):
        return "broaden_pdf"
    return route_to_fallback(state)


def broaden_pdf(state: RAGState, runtime: Runtime[RAGContext]) -> dict[str, list[Document] | bool]:
    """Check a wider set of PDF pages once before falling back to the web."""
    initial = state["passages"]
    store = runtime.context.store if runtime.context is not None else None
    passages = expand_pdf_passages(effective_question(state), initial, store=store)
    if len(passages) == len(initial):
        return {}
    evidence = grade_pdf({"question": effective_question(state), "passages": passages})["evidence"]
    return {"passages": passages, "evidence": evidence, "recovered_multiple_pages": len(evidence) > 1}


def route_to_fallback(state: RAGState) -> Literal["repair_query", "web_search"]:
    return "repair_query" if state["passages"] and not state.get("repair_checked") else "web_search"


def route_after_broaden_pdf(state: RAGState) -> Literal["generate", "repair_query", "web_search"]:
    return "generate" if state["evidence"] else route_to_fallback(state)


def repair_query(state: RAGState, runtime: Runtime[RAGContext]) -> dict[str, str | bool]:
    """Try a local typo repair once before using external search."""
    store = runtime.context.store if runtime.context is not None else None
    try:
        corrected = repair_question(state["question"], store=store)
    except ChromaError:
        return {"repair_checked": True}
    if corrected == state["question"]:
        return {"repair_checked": True}
    return {"repair_checked": True, "corrected_question": corrected}


def can_search_web(state: RAGState, runtime: Runtime[RAGContext]) -> bool:
    return not PDF_SPECIFIC.search(state["question"]) and (runtime.context is None or runtime.context.allow_web)


def route_after_repair(state: RAGState, runtime: Runtime[RAGContext]) -> Literal["retrieve", "web_search", "refuse"]:
    if "corrected_question" in state:
        return "retrieve"
    return "refuse" if state["evidence"] and not can_search_web(state, runtime) else "web_search"


def web_search(state: RAGState, runtime: Runtime[RAGContext]) -> dict[str, list[Document] | str | int | bool | None]:
    """Fetch web candidates from Tavily."""
    if PDF_SPECIFIC.search(state["question"]):
        return {"web_passages": [], "web_status": "Web search was skipped for this PDF-specific question."}
    if runtime.context is not None and not runtime.context.allow_web:
        return {"web_passages": [], "web_status": "Web search was disabled for this run."}
    passages, status = search_web(effective_question(state))
    return {
        "web_passages": passages, "web_status": status, "attempt_start": state["attempts"],
        "verification_issue": None, "recovered_multiple_pages": False,
    }


def grade_web(state: RAGState) -> dict[str, list[Document]]:
    """Approve the web passages if they support an answer together."""
    return {"evidence": grade_evidence(effective_question(state), state["web_passages"])}


def route_after_web_grade(state: RAGState) -> Literal["generate", "refuse"]:
    return "generate" if state["evidence"] else "refuse"


def generate(state: RAGState) -> dict[str, str | int]:
    """Draft an answer and count the attempt."""
    return {
        "draft": generate_answer(
            effective_question(state),
            state["evidence"],
            verification_feedback=state["verification_issue"],
            complete_answer=True,
            explain_cross_page_evidence=state.get("recovered_multiple_pages", False),
        ),
        "attempts": state["attempts"] + 1,
    }


def verify(state: RAGState) -> dict[str, str | None]:
    """Publish the draft as the answer if both checks pass."""
    evidence = state["evidence"]
    if len(evidence) > 1 and evidence[0].metadata.get("source_type") == "pdf":
        cited = cited_passage_ids(state["draft"])
        missing = [f"[{number}]" for number in range(1, len(evidence) + 1) if str(number) not in cited]
        if missing:
            return {
                "draft": "",
                "verification_issue": "Explain how the facts connect and include these missing citations: " + ", ".join(missing),
            }
    issue = verify_answer(effective_question(state), state["draft"], evidence)
    if issue is not None:
        return {"draft": "", "verification_issue": issue}
    return {
        "draft": "",
        "verification_issue": None,
        "answer": state["draft"],
        "route": evidence[0].metadata["source_type"],
    }


def route_after_verification(
    state: RAGState, runtime: Runtime[RAGContext],
) -> Literal["__end__", "generate", "repair_query", "web_search", "refuse"]:
    if state["verification_issue"] is None:
        return END
    if state["attempts"] - state["attempt_start"] < MAX_GENERATION_ATTEMPTS:
        return "generate"
    if state["evidence"][0].metadata.get("source_type") == "pdf":
        if not state.get("repair_checked") and state["passages"]:
            return "repair_query"
        if can_search_web(state, runtime):
            return "web_search"
    return "refuse"


def refuse(state: RAGState) -> dict[str, str]:
    """Return a refusal when the workflow cannot produce a supported answer."""
    answer = UNVERIFIED_ANSWER
    if not state.get("evidence") and PDF_SPECIFIC.search(state["question"]):
        answer = MISSING_PDF_ANSWER
    return {"answer": answer, "route": "refuse"}


def entry_point(state: RAGState) -> Literal["retrieve", "multipart"]:
    return "multipart" if len(split_questions(state["question"])) > 1 else "retrieve"


def answer_multipart(state: RAGState, runtime: Runtime[RAGContext]) -> dict:
    """Run the single-question graph for each item and combine verified outputs."""
    context = runtime.context or RAGContext()
    results = []
    drafts = []
    draft_seconds = 0.0
    retrieved: list[Document] = []
    web_statuses = []
    attempts = 0

    for question in split_questions(state["question"]):
        part_state: RAGState = {"question": question, "limit": state.get("limit", DEFAULT_RESULT_LIMIT)}
        beginning = perf_counter()
        draft = None
        try:
            for update in single_rag_graph.stream(part_state, context=context, stream_mode="updates"):
                for node, changes in update.items():
                    part_state.update(changes)
                    if context.capture_drafts and node == "generate" and draft is None:
                        evidence = part_state["evidence"]
                        draft = PartAnswer(part_state["draft"], evidence[0].metadata["source_type"], evidence)
                        draft_seconds += perf_counter() - beginning
        except (TimeoutException, TimeoutError):
            part_state.update(answer=TIMED_OUT_ANSWER, route="refuse", evidence=[])

        answer = part_state["answer"]
        if answer == UNVERIFIED_ANSWER and not part_state["evidence"] and not context.allow_web:
            answer = MISSING_PDF_ANSWER
        result = PartAnswer(answer, part_state["route"], part_state["evidence"])
        results.append(result)
        if context.capture_drafts:
            if draft is None:
                draft_seconds += perf_counter() - beginning
            drafts.append(draft or result)
        for passage in part_state.get("passages", []):
            if passage not in retrieved:
                retrieved.append(passage)
        if status := part_state.get("web_status"):
            web_statuses.append(f"Question {len(results)} · {status}")
        attempts += part_state.get("attempts", 0)

    combined = combine_answers(results, UNVERIFIED_ANSWER)
    updates = {
        "answer": combined.answer, "route": combined.route, "evidence": combined.evidence,
        "passages": retrieved, "part_routes": [part.route for part in results], "attempts": attempts,
    }
    if web_statuses:
        updates["web_status"] = "\n".join(web_statuses)
    if context.capture_drafts:
        combined_draft = combine_answers(drafts, UNVERIFIED_ANSWER)
        updates["evaluation_draft"] = {
            "answer": combined_draft.answer, "route": combined_draft.route,
            "evidence": combined_draft.evidence, "seconds": draft_seconds,
        }
    return updates


def build_workflow(*, multipart: bool = False):
    workflow = StateGraph(RAGState, context_schema=RAGContext)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_pdf", grade_pdf)
    workflow.add_node("broaden_pdf", broaden_pdf)
    workflow.add_node("repair_query", repair_query)
    workflow.add_node("web_search", web_search)
    workflow.add_node("grade_web", grade_web)
    workflow.add_node("generate", generate)
    workflow.add_node("verify", verify)
    workflow.add_node("refuse", refuse)
    if multipart:
        workflow.add_node("multipart", answer_multipart)
        workflow.add_conditional_edges(START, entry_point)
        workflow.add_edge("multipart", END)
    else:
        workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "grade_pdf")
    workflow.add_conditional_edges("grade_pdf", route_after_pdf_grade)
    workflow.add_conditional_edges("broaden_pdf", route_after_broaden_pdf)
    workflow.add_conditional_edges("repair_query", route_after_repair)
    workflow.add_edge("web_search", "grade_web")
    workflow.add_conditional_edges("grade_web", route_after_web_grade)
    workflow.add_edge("generate", "verify")
    workflow.add_conditional_edges("verify", route_after_verification)
    workflow.add_edge("refuse", END)
    return workflow.compile()


single_rag_graph = build_workflow()
rag_graph = build_workflow(multipart=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", help="Question to answer using indexed PDFs")
    parser.add_argument("--limit", type=int, default=DEFAULT_RESULT_LIMIT, help="Number of PDF passages to retrieve initially")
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
    if part_routes := state.get("part_routes"):
        answered = sum(route != "refuse" for route in part_routes)
        print(f"Verified {answered} of {len(part_routes)} questions.")
    elif state["route"] != "refuse":
        print(f"Verification passed after {state['attempts']} generation attempt(s).")
    print()
    print_answer(state["answer"], state["evidence"] if state["route"] != "refuse" else [])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
