import json
from unittest import TestCase
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from app import index_uploaded_pdf
from eval.run import DEFAULT_QUESTIONS, AnswerRun, Case, contains, score
from src.graph import RAGContext, rag_graph
from src.ingest import SAMPLE_PDF, load_and_chunk_pdf
from src.vector_store import get_vector_store, search_documents


class UploadIsolationTests(TestCase):
    def test_an_upload_is_visible_only_in_its_session_index(self):
        embeddings = DeterministicFakeEmbedding(size=8)
        with patch("src.vector_store.OllamaEmbeddings", return_value=embeddings):
            first = get_vector_store(ephemeral=True)
            second = get_vector_store(ephemeral=True)
        self.addCleanup(first.delete_collection)
        self.addCleanup(second.delete_collection)
        document = SAMPLE_PDF.read_bytes()

        self.assertEqual(first.get(include=[])["ids"], [])
        self.assertEqual(second.get(include=[])["ids"], [])
        name, count = index_uploaded_pdf("../customer.pdf", document, first)
        self.assertEqual(name, "customer.pdf")
        self.assertGreater(count, 0)
        self.assertEqual(index_uploaded_pdf(name, document, first), (name, count))
        self.assertEqual(len(first.get(include=[])["ids"]), count)
        self.assertEqual(search_documents("regression", k=1, store=first)[0].metadata["source_name"], name)

        with patch("src.graph.search_web") as search_web:
            result = rag_graph.invoke(
                {"question": "What does regression predict?"},
                context=RAGContext(store=second, allow_web=False),
            )
        self.assertEqual(result["passages"], [])
        self.assertEqual(result["route"], "refuse")
        search_web.assert_not_called()


class EvaluationTests(TestCase):
    def test_sample_questions_reference_existing_passages(self):
        cases = [Case.model_validate(case) for case in json.loads(DEFAULT_QUESTIONS.read_text(encoding="utf-8"))]
        passages = load_and_chunk_pdf(SAMPLE_PDF)
        self.assertEqual(len({case.id for case in cases}), 30)
        for case in cases:
            for phrase in case.evidence_phrases:
                with self.subTest(case=case.id, phrase=phrase):
                    self.assertTrue(any(contains(passage.page_content, phrase) for passage in passages))

    def test_scoring_tracks_retrieval_answer_and_citation_separately(self):
        passage = Document(
            page_content="Regression predicts a number.",
            metadata={"source_type": "pdf", "source_name": "customer.pdf", "page_label": "2"},
        )
        case = Case(
            id="regression", category="pdf", question="What does regression predict?",
            expected_route="pdf", answer_terms=[["number", "numeric"]],
            evidence_phrases=["regression predicts a number"], cited_pages=["2"],
        )
        result = score(case, "verified_crag", AnswerRun("It predicts a number [9].", "pdf", [passage], [passage], 1.0))

        self.assertTrue(result["retrieved_any_evidence"])
        self.assertTrue(result["expected_term_coverage"])
        self.assertFalse(result["citation_ids_valid"])
        self.assertFalse(result["expected_pages_cited"])
