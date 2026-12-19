from unittest import TestCase
from unittest.mock import patch

from langchain_core.documents import Document

from src.graph import UNVERIFIED_ANSWER, rag_graph
from src.verify import GroundingGrade, citations_valid, verify_answer


PASSAGE = Document(
    page_content="Supervised learning uses labeled examples.",
    metadata={"source_type": "pdf"},
)
QUESTION = "What kind of examples does supervised learning use?"
SUPPORTED = "Supervised learning uses labeled examples [1]."


class CitationTests(TestCase):
    def test_citation_syntax_and_evidence_bounds(self):
        cases = {
            "Facts [1].": True,
            "Facts [1, 2] and [2].": True,
            "Facts [1][2].": True,
            "Facts.": False,
            "Facts [0].": False,
            "Facts [1, 3].": False,
            "Facts [1,].": False,
            "Facts [1] and [2.": False,
        }
        for answer, expected in cases.items():
            with self.subTest(answer=answer):
                self.assertEqual(citations_valid(answer, passage_count=2), expected)

    @patch("src.verify.create_chat_model")
    def test_invalid_citation_skips_the_model(self, create_model):
        self.assertIsNotNone(verify_answer(QUESTION, "Claims [2].", [PASSAGE]))
        create_model.assert_not_called()

    @patch("src.verify.create_chat_model")
    def test_verifier_requires_a_parsed_approval(self, create_model):
        invoke = create_model.return_value.with_structured_output.return_value.invoke
        for grade in (None, GroundingGrade(grounded=False), GroundingGrade(grounded=True)):
            with self.subTest(grade=grade):
                invoke.return_value = {"parsed": grade}
                expected = grade is not None and grade.grounded
                self.assertEqual(verify_answer(QUESTION, SUPPORTED, [PASSAGE]) is None, expected)


class RetryTests(TestCase):
    def test_web_route_verifies_the_same_passages_used_to_generate(self):
        web_passages = [Document(page_content=PASSAGE.page_content, metadata={"source_type": "web"})]
        with (
            patch("src.graph.search_documents", return_value=[PASSAGE]),
            patch("src.graph.grade_evidence", side_effect=[[], web_passages]),
            patch("src.graph.search_web", return_value=(web_passages, "Web results received.")),
            patch("src.graph.generate_answer", return_value=SUPPORTED) as generate,
            patch("src.graph.verify_answer", return_value=None) as verify,
        ):
            result = rag_graph.invoke({"question": QUESTION})
        self.assertEqual(result["route"], "web")
        self.assertEqual(result["attempts"], 1)
        generate.assert_called_once_with(QUESTION, web_passages, verification_feedback=None, complete_answer=True)
        verify.assert_called_once_with(QUESTION, SUPPORTED, web_passages)

    def test_retry_uses_the_same_evidence_and_refuses_after_two_failures(self):
        for corrected, expected_route in ((SUPPORTED, "pdf"), ("Still unsupported [99].", "refuse")):
            with (
                self.subTest(expected_route=expected_route),
                patch("src.graph.search_documents", return_value=[PASSAGE]) as retrieve,
                patch("src.graph.grade_evidence", return_value=[PASSAGE]),
                patch("src.graph.search_web") as search_web,
                patch(
                    "src.graph.generate_answer", side_effect=["Invalid citation [99].", corrected]
                ) as generate,
                patch("src.verify.create_chat_model") as verifier,
            ):
                invoke = verifier.return_value.with_structured_output.return_value.invoke
                invoke.return_value = {"parsed": GroundingGrade(grounded=True)}
                result = rag_graph.invoke({"question": QUESTION})
                self.assertEqual(result["route"], expected_route)
                self.assertEqual(result["answer"], corrected if expected_route == "pdf" else UNVERIFIED_ANSWER)
                self.assertEqual(result["attempts"], 2)
                self.assertEqual(result["draft"], "")
                retrieve.assert_called_once()
                search_web.assert_not_called()
                first, retry = generate.call_args_list
                self.assertIs(first.args[1], retry.args[1])
                self.assertIsNone(first.kwargs["verification_feedback"])
                self.assertTrue(retry.kwargs["verification_feedback"])
