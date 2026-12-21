from unittest import TestCase
from unittest.mock import patch

from langchain_core.documents import Document

from src.grader import EvidenceGrade, QuestionPart, collect_pdf_page_evidence, grade_evidence
from src.graph import grade_pdf, rag_graph


QUESTION = "Why reserve a holdout test set, and why scale features before grouping by distance?"
PASSAGES = [
    Document(
        page_content="Put features on comparable scales so one feature cannot dominate distance.",
        metadata={"page_label": "2"},
    ),
    Document(page_content="A workflow can use training, validation, and test sets."),
    Document(
        page_content="Reserve the test set for measuring performance on unseen examples.",
        metadata={"page_label": "1"},
    ),
]


class EvidenceCoverageTests(TestCase):
    def test_graph_recovers_a_required_second_page_before_web_fallback(self):
        def pdf_page(text, page):
            return Document(page_content=text, metadata={"source": "handbook", "source_type": "pdf", "page": page})

        permit = pdf_page("The permit requires attending the safety briefing.", 0)
        same_page = pdf_page("Permit application records are kept on file.", 0)
        shoes = pdf_page("The safety briefing requires closed-toe shoes.", 5)
        question = "What should I wear to satisfy the permit requirements?"
        with (
            patch("src.graph.search_documents", return_value=[permit]),
            patch("src.vector_store.search_documents", return_value=[permit, same_page, shoes]),
            patch("src.graph.grade_evidence", side_effect=[[], [permit, shoes]]) as grade,
            patch("src.graph.generate_answer", side_effect=[
                "Wear closed-toe shoes [2].",
                "The permit requires the briefing [1], which requires closed-toe shoes [2].",
            ]) as generate,
            patch("src.graph.verify_answer", return_value=None) as verify,
            patch("src.graph.search_web") as web,
        ):
            result = rag_graph.invoke({"question": question, "limit": 1})

        self.assertEqual(grade.call_args.args, (question, [permit, shoes, same_page]))
        self.assertEqual([passage.metadata["page"] for passage in result["evidence"]], [0, 5])
        self.assertEqual(result["attempts"], 2)
        self.assertTrue(generate.call_args_list[0].kwargs["explain_cross_page_evidence"])
        self.assertIn("missing citations: [1]", generate.call_args_list[1].kwargs["verification_feedback"])
        self.assertEqual(verify.call_args.args[2], result["evidence"])
        self.assertEqual(verify.call_count, 1)
        self.assertEqual(result["route"], "pdf")
        web.assert_not_called()

    def test_groups_retrieved_context_only_from_approved_pages(self):
        first = Document(page_content="Topic introduction.", metadata={"source": "a.pdf", "page": 0})
        second = Document(page_content="The relevant fact.", metadata={"source": "a.pdf", "page": 0})
        next_page = Document(page_content="Another topic.", metadata={"source": "a.pdf", "page": 1})
        other_pdf = Document(page_content="Different PDF.", metadata={"source": "b.pdf", "page": 0})

        grouped = collect_pdf_page_evidence([first, next_page, other_pdf, second], [first, other_pdf])

        self.assertEqual(grouped[0].page_content, "Topic introduction.\n\nThe relevant fact.")
        self.assertEqual(grouped[0].metadata, first.metadata)
        self.assertEqual(grouped[1:], [other_pdf])

    @patch("src.graph.grade_evidence")
    def test_graph_grades_chunks_before_collecting_context_from_approved_pages(self, grade):
        first = Document(page_content="Topic introduction.", metadata={"source": "a.pdf", "page": 0})
        second = Document(page_content="Supporting explanation.", metadata={"source": "a.pdf", "page": 0})
        unused = Document(page_content="Unrelated page.", metadata={"source": "a.pdf", "page": 1})
        passages = [first, unused, second]
        grade.return_value = [first]

        evidence = grade_pdf({"question": QUESTION, "passages": passages})["evidence"]

        grade.assert_called_once_with(QUESTION, passages)
        self.assertEqual(len(evidence), 1)
        self.assertEqual(evidence[0].page_content, "Topic introduction.\n\nSupporting explanation.")

    @patch("src.grader.create_chat_model")
    def test_combines_passages_from_two_pages_in_retrieval_order(self, create_model):
        grade = EvidenceGrade(parts=[
            QuestionPart(requirement="Why reserve the test set?", passage_ids=[3]),
            QuestionPart(requirement="Why scale features?", passage_ids=[1]),
        ])
        create_model.return_value.with_structured_output.return_value.invoke.return_value = {"parsed": grade}

        self.assertEqual(grade_evidence(QUESTION, PASSAGES), [PASSAGES[0], PASSAGES[2]])

    @patch("src.grader.create_chat_model")
    def test_refuses_to_approve_coverage_with_an_unsupported_or_invalid_part(self, create_model):
        invoke = create_model.return_value.with_structured_output.return_value.invoke
        for ids in ([], [0], [4], [1, 9]):
            with self.subTest(ids=ids):
                grade = EvidenceGrade(parts=[
                    QuestionPart(requirement="Why reserve the test set?", passage_ids=[3]),
                    QuestionPart(requirement="Why scale features?", passage_ids=ids),
                ])
                invoke.return_value = {"parsed": grade}
                self.assertEqual(grade_evidence(QUESTION, PASSAGES), [])

    @patch("src.grader.create_chat_model")
    def test_refuses_an_empty_or_unreadable_grade(self, create_model):
        invoke = create_model.return_value.with_structured_output.return_value.invoke
        for grade in (None, EvidenceGrade(parts=[])):
            with self.subTest(grade=grade):
                invoke.return_value = {"parsed": grade}
                self.assertEqual(grade_evidence(QUESTION, PASSAGES), [])
