import json
from unittest import TestCase
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from app import finish_timed_out_request, index_uploaded_pdf
from eval.run import DEFAULT_QUESTIONS, AnswerRun, Case, PDFCitation, bind_pdf_citations, contains, score
from src.baseline import format_passages
from src.graph import RAGContext, rag_graph
from src.ingest import SAMPLE_PDF, load_and_chunk_pdf
from src.vector_store import BatchedOllamaEmbeddings, get_vector_store, search_documents


class UploadIsolationTests(TestCase):
    def test_general_query_timeout_returns_repaired_web_search_excerpts(self):
        result = {"question": "exaplmplesof the iop"}
        passage = Document(page_content="Example Corp went public.")
        with (
            patch("app.repair_question", return_value="examples of the IPO"),
            patch("app.search_web", return_value=([passage], "Web results found.")) as web,
        ):
            finish_timed_out_request(result, None)

        web.assert_called_once_with("examples of the IPO")
        self.assertEqual(result["web_passages"], [passage])
        self.assertEqual(result["route"], "refuse")
        self.assertIn("timed out", result["answer"])

    def test_pdf_only_timeout_does_not_send_the_query_to_tavily(self):
        result = {"question": "What examples are in my PDF?"}
        with patch("app.search_web") as web:
            finish_timed_out_request(result, None)

        web.assert_not_called()
        self.assertEqual(result["route"], "refuse")

    def test_embedding_large_uploads_preserves_vector_order_across_batches(self):
        embeddings = BatchedOllamaEmbeddings(model="test")
        with (
            patch("src.vector_store.EMBEDDING_BATCH_SIZE", 2),
            patch("src.vector_store.OllamaEmbeddings.embed_documents", side_effect=[[[1.0], [2.0]], [[3.0]]]) as embed,
        ):
            vectors = embeddings.embed_documents(["first", "second", "third"])

        self.assertEqual(vectors, [[1.0], [2.0], [3.0]])
        self.assertEqual([call.args[0] for call in embed.call_args_list], [["first", "second"], ["third"]])

    def test_retrieval_limits_named_questions_to_the_requested_files(self):
        with patch("src.vector_store.BatchedOllamaEmbeddings", return_value=DeterministicFakeEmbedding(size=8)):
            store = get_vector_store(ephemeral=True)
        self.addCleanup(store.delete_collection)
        document = SAMPLE_PDF.read_bytes()
        for filename in ("field guide.pdf", "guide.pdf"):
            index_uploaded_pdf(filename, document, store)

        one_file = search_documents("According to FIELD GUIDE.PDF, what is regression?", store=store)
        self.assertTrue(one_file)
        self.assertEqual({passage.metadata["source_name"] for passage in one_file}, {"field guide.pdf"})
        both_files = search_documents("Compare field guide.pdf with guide.pdf.", k=20, store=store)
        self.assertEqual({passage.metadata["source_name"] for passage in both_files}, {"field guide.pdf", "guide.pdf"})

    def test_an_upload_is_visible_only_in_its_session_index(self):
        embeddings = DeterministicFakeEmbedding(size=8)
        with patch("src.vector_store.BatchedOllamaEmbeddings", return_value=embeddings):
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
    def test_citations_distinguish_the_same_page_number_in_different_pdfs(self):
        first = Document(
            page_content="The desk opens at 9 a.m.",
            metadata={"source_type": "pdf", "source_name": "weekday.pdf", "page_label": "1"},
        )
        second = Document(
            page_content="The desk opens at 11 a.m.",
            metadata={"source_type": "pdf", "source_name": "weekend.pdf", "page_label": "1"},
        )
        case = Case(
            id="hours", category="pdf", question="When does the desk open according to weekday.pdf?",
            expected_route="pdf", cited_pdf_pages=[PDFCitation(filename="weekday.pdf", page="1")],
        )
        both = [first, second]
        wrong = score(case, "verified_crag", AnswerRun("It opens at 11 a.m. [2].", "pdf", both, both, 1.0))
        right = score(case, "verified_crag", AnswerRun("It opens at 9 a.m. [1].", "pdf", both, both, 1.0))

        self.assertFalse(wrong["expected_pages_cited"])
        self.assertTrue(right["expected_pages_cited"])
        self.assertIn("[1]\nSource: 'weekday.pdf', page '1'", format_passages(both))
        self.assertIn("[2]\nSource: 'weekend.pdf', page '1'", format_passages(both))

    def test_legacy_page_expectations_bind_to_the_input_filename(self):
        case = Case(id="test", category="pdf", question="What does this PDF say?", expected_route="pdf", cited_pages=["1"])
        bound = bind_pdf_citations(case, ["test.pdf"])

        self.assertEqual(bound.cited_pdf_pages, [PDFCitation(filename="test.pdf", page="1")])
        with self.assertRaisesRegex(ValueError, "must name each expected PDF"):
            bind_pdf_citations(case, ["test.pdf", "other.pdf"])

    def test_sample_questions_reference_existing_passages(self):
        cases = [Case.model_validate(case) for case in json.loads(DEFAULT_QUESTIONS.read_text(encoding="utf-8"))]
        passages = load_and_chunk_pdf(SAMPLE_PDF)
        self.assertTrue(cases)
        self.assertEqual(len({case.id for case in cases}), len(cases))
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
