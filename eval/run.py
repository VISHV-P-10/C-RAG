"""Compare the baseline, the first corrective draft, and the verified answer."""

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Literal

from chromadb.errors import ChromaError
from httpx import RequestError
from langchain_core.documents import Document
from ollama import ResponseError
from pydantic import BaseModel, ConfigDict, Field
from pypdf.errors import PdfReadError

from src.baseline import INSUFFICIENT_EVIDENCE, baseline_rag
from src.config import load_settings
from src.graph import RAGContext, RAGState, rag_graph
from src.ingest import SAMPLE_PDF, load_and_chunk_pdf
from src.vector_store import DEFAULT_RESULT_LIMIT, add_documents, get_vector_store
from src.verify import citations_valid, cited_passage_ids


DEFAULT_QUESTIONS = Path(__file__).with_name("questions.json")


class PDFCitation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filename: str
    page: str


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    category: str
    question: str
    expected_route: Literal["pdf", "web", "mixed", "refuse"]
    answer_terms: list[list[str]] = Field(default_factory=list)
    evidence_phrases: list[str] = Field(default_factory=list)
    cited_pages: list[str] = Field(default_factory=list)
    cited_pdf_pages: list[PDFCitation] = Field(default_factory=list)


@dataclass
class AnswerRun:
    answer: str
    route: str
    retrieved: list[Document]
    evidence: list[Document]
    seconds: float
    web_fallback_entered: bool = False


def normalize(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold()))


def contains(text: str, phrase: str) -> bool:
    return f" {normalize(phrase)} " in f" {normalize(text)} "


def score(case: Case, variant: str, run: AnswerRun) -> dict:
    cited = cited_passage_ids(run.answer)
    sources = [
        {"id": number, "name": passage.metadata["source_name"],
         "page": passage.metadata.get("page_label"),
         "url": passage.metadata["source"] if passage.metadata.get("source_type") == "web" else None}
        for number, passage in enumerate(run.evidence, start=1)
        if run.route != "refuse" and str(number) in cited
    ]
    evidence_hits = [
        any(contains(passage.page_content, phrase) for passage in run.retrieved)
        for phrase in case.evidence_phrases
    ]
    coverage = (
        all(any(contains(run.answer, term) for term in group) for group in case.answer_terms)
        if case.answer_terms else None
    )
    pdf_pages = {(source["name"], source["page"]) for source in sources if source["url"] is None}
    required_pdf_pages = {(citation.filename, citation.page) for citation in case.cited_pdf_pages}
    pages_cited = None
    if required_pdf_pages or case.cited_pages:
        pages_cited = required_pdf_pages.issubset(pdf_pages) and set(case.cited_pages).issubset(
            {page for _, page in pdf_pages}
        )
    return {
        "id": case.id,
        "category": case.category,
        "question": case.question,
        "variant": variant,
        "expected_route": case.expected_route,
        "route": run.route,
        "route_match": run.route == case.expected_route,
        "refusal_match": (run.route == "refuse") == (case.expected_route == "refuse"),
        "retrieved_any_evidence": any(evidence_hits) if evidence_hits else None,
        "retrieved_all_evidence": all(evidence_hits) if evidence_hits else None,
        "expected_term_coverage": coverage,
        "citation_ids_valid": citations_valid(run.answer, len(run.evidence)) if run.route != "refuse" else None,
        "expected_pages_cited": pages_cited,
        "seconds": round(run.seconds, 3),
        "web_fallback_entered": run.web_fallback_entered,
        "answer": run.answer,
        "cited_sources": sources,
    }


def run_case(case: Case, context: RAGContext, limit: int) -> list[dict]:
    start = perf_counter()
    answer, passages = baseline_rag(case.question, k=limit, store=context.store)
    route = "refuse" if answer == INSUFFICIENT_EVIDENCE else "pdf"
    baseline = AnswerRun(answer, route, passages, passages, perf_counter() - start)

    start = perf_counter()
    state: RAGState = {"question": case.question, "limit": limit}
    draft = None
    for update in rag_graph.stream(state, context=context, stream_mode="updates"):
        for node, changes in update.items():
            state.update(changes)
            if node == "generate" and draft is None:
                evidence = state["evidence"]
                draft = AnswerRun(
                    state["draft"], evidence[0].metadata["source_type"], state["passages"],
                    evidence, perf_counter() - start, "web_status" in state,
                )

    final = AnswerRun(
        state["answer"], state["route"], state["passages"], state["evidence"],
        perf_counter() - start, "web_status" in state,
    )
    if initial := state.get("evaluation_draft"):
        draft = AnswerRun(
            initial["answer"], initial["route"], state["passages"], initial["evidence"],
            initial["seconds"], "web_status" in state,
        )
    verified = score(case, "verified_crag", final)
    if "part_routes" in state:
        verified["part_routes"] = state["part_routes"]
    return [
        score(case, "baseline", baseline),
        score(case, "corrective_first_draft", draft or final),
        verified,
    ]


def summarize(rows: list[dict]) -> dict:
    fields = (
        "route_match", "refusal_match", "retrieved_any_evidence", "retrieved_all_evidence",
        "expected_term_coverage", "citation_ids_valid", "expected_pages_cited",
    )
    summary = {}
    for variant in ("baseline", "corrective_first_draft", "verified_crag"):
        results = [row for row in rows if row["variant"] == variant]
        metrics = {}
        for field in fields:
            included = [row[field] for row in results if row[field] is not None]
            metrics[field] = {"passed": sum(included), "total": len(included)}
        metrics["mean_seconds"] = round(mean(row["seconds"] for row in results), 3)
        metrics["web_fallbacks"] = sum(row["web_fallback_entered"] for row in results)
        summary[variant] = metrics
    return summary


def bind_pdf_citations(case: Case, pdf_names: list[str]) -> Case:
    """Resolve legacy page-only expectations against a single input PDF."""
    if any(citation.filename not in pdf_names for citation in case.cited_pdf_pages):
        raise ValueError(f"Case {case.id} cites a PDF that was not supplied.")
    if not case.cited_pages:
        return case
    if len(pdf_names) != 1:
        raise ValueError(f"Case {case.id} must name each expected PDF in cited_pdf_pages when multiple files are supplied.")
    citations = case.cited_pdf_pages + [PDFCitation(filename=pdf_names[0], page=page) for page in case.cited_pages]
    return case.model_copy(update={"cited_pages": [], "cited_pdf_pages": citations})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, action="append", help="Input PDF (repeat for multiple files)")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--case", action="append", help="Select a case ID (repeat for multiple cases)")
    parser.add_argument("--limit", type=int, default=DEFAULT_RESULT_LIMIT, help="PDF retrieval limit")
    parser.add_argument("--web", action="store_true", help="Enable live Tavily and include web cases")
    parser.add_argument("--output", type=Path, help="Write the report as JSON")
    args = parser.parse_args()

    if args.limit < 1:
        parser.error("--limit must be greater than zero")

    settings = load_settings()
    if args.web and not (settings.tavily_api_key or "").strip():
        parser.error("--web requires TAVILY_API_KEY")

    store = None
    try:
        cases = [Case.model_validate(case) for case in json.loads(args.questions.read_text(encoding="utf-8"))]
        case_ids = {case.id for case in cases}
        if len(case_ids) != len(cases):
            raise ValueError("Question IDs must be unique")
        if args.case:
            if unknown := set(args.case) - case_ids:
                raise ValueError(f"Unknown cases: {', '.join(sorted(unknown))}")
            cases = [case for case in cases if case.id in args.case]
        if not args.web:
            if args.case and any(case.expected_route in {"web", "mixed"} for case in cases):
                raise ValueError("Selected web cases require --web")
            cases = [case for case in cases if case.expected_route not in {"web", "mixed"}]
        if not cases:
            raise ValueError("No evaluation cases were selected")

        pdfs = args.pdf or [SAMPLE_PDF]
        pdf_names = [pdf.expanduser().resolve().name for pdf in pdfs]
        if len(set(pdf_names)) != len(pdf_names):
            raise ValueError("Use distinct filenames for evaluation PDFs.")
        cases = [bind_pdf_citations(case, pdf_names) for case in cases]

        store = get_vector_store(ephemeral=True)
        count = sum(add_documents(load_and_chunk_pdf(pdf), store=store) for pdf in pdfs)
        context = RAGContext(store=store, allow_web=args.web, capture_drafts=True)
        rows = []
        for case in cases:
            print(f"Evaluating {case.id}: {case.question}", file=sys.stderr, flush=True)
            rows.extend(run_case(case, context, args.limit))

        report = {
            "pdf": pdf_names[0] if len(pdf_names) == 1 else None,
            "pdfs": pdf_names,
            "question_file": args.questions.name,
            "case_count": len(cases),
            "indexed_chunks": count,
            "retrieval_limit": args.limit,
            "chat_model": settings.llm_model,
            "embedding_model": settings.embedding_model,
            "web_enabled": args.web,
            "summary": summarize(rows),
            "results": rows,
        }
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(json.dumps(report["summary"], indent=2))
            print(f"Saved report to {args.output}.")
        else:
            print(json.dumps(report, indent=2))
    except (ChromaError, ConnectionError, RequestError, ResponseError, OSError, PdfReadError, ValueError) as error:
        print(f"Could not complete the evaluation. {error}", file=sys.stderr)
        return 1
    finally:
        if store is not None:
            store.delete_collection()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
