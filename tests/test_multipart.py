from unittest import TestCase
from unittest.mock import patch

from httpx import ReadTimeout
from langchain_core.documents import Document

from src.graph import RAGContext, TIMED_OUT_ANSWER, rag_graph
from src.multipart import split_questions
from src.verify import GroundingGrade, verify_answer


CLASSIFICATION = Document(
    page_content="Classification predicts a category, such as spam or legitimate.",
    metadata={"source_type": "pdf", "source_name": "sample.pdf", "page_label": "1"},
)
REGRESSION = Document(
    page_content="Regression predicts a number, such as a home's sale price.",
    metadata={"source_type": "pdf", "source_name": "sample.pdf", "page_label": "2"},
)
WEB = Document(
    page_content="Canberra is the capital of Australia.",
    metadata={"source_type": "web", "source_name": "Test source", "source": "https://example.org/capital"},
)


class MultipartTests(TestCase):
    def test_single_pdf_question_never_sends_missing_detail_to_tavily(self):
        for question in ("According to my PDF, what was the sample size?", "What was the sample size in study.pdf?"):
            with (
                self.subTest(question=question),
                patch("src.graph.search_documents", return_value=[]),
                patch("src.graph.search_web") as web,
            ):
                result = rag_graph.invoke({"question": question}, context=RAGContext(allow_web=True))

                self.assertEqual(result["route"], "refuse")
                self.assertIn("PDF passages did not specify", result["answer"])
                web.assert_not_called()

    def test_verifier_timeout_keeps_previous_answers_and_runs_later_questions(self):
        question = "1. What does classification predict? 2. What is the training set? 3. What does regression predict?"
        for capture_drafts in (False, True):
            with (
                self.subTest(capture_drafts=capture_drafts),
                patch("src.graph.search_documents", side_effect=[[CLASSIFICATION], [CLASSIFICATION], [REGRESSION]]),
                patch("src.graph.grade_evidence", side_effect=lambda _question, passages: passages),
                patch("src.graph.generate_answer", side_effect=["A category [1].", "Unverified [1].", "A number [1]."]),
                patch("src.graph.verify_answer", side_effect=[None, ReadTimeout("verifier timeout"), None]),
            ):
                result = rag_graph.invoke({"question": question}, context=RAGContext(capture_drafts=capture_drafts))

                self.assertEqual(result["part_routes"], ["pdf", "refuse", "pdf"])
                self.assertEqual(result["answer"], f"1. A category [1].\n\n2. {TIMED_OUT_ANSWER}\n\n3. A number [2].")
                self.assertEqual(result["evidence"], [CLASSIFICATION, REGRESSION])
                self.assertEqual(result["attempts"], 3)
                if capture_drafts:
                    self.assertIn("Unverified", result["evaluation_draft"]["answer"])

    def test_timeout_before_retrieval_keeps_retry_messages_when_every_item_times_out(self):
        with patch("src.graph.search_documents", side_effect=ReadTimeout("embedding timeout")):
            result = rag_graph.invoke({"question": "What is classification? What is regression?"})

        self.assertEqual(result["route"], "refuse")
        self.assertEqual(result["part_routes"], ["refuse", "refuse"])
        self.assertEqual(result["answer"], f"1. {TIMED_OUT_ANSWER}\n\n2. {TIMED_OUT_ANSWER}")
        self.assertEqual(result["attempts"], 0)

    def test_numbered_items_keep_their_requested_examples(self):
        self.assertEqual(
            split_questions("1. What does classification predict? Use the spam filter example. 2. What does regression predict?"),
            ["What does classification predict? Use the spam filter example.", "What does regression predict?"],
        )
        self.assertEqual(split_questions("What is recall and how is it used?"), ["What is recall", "how is it used?"])
        self.assertEqual(split_questions("What do training and test sets do?"), ["What do training and test sets do?"])
        self.assertEqual(
            split_questions("What is classification? Give an example. What is regression?"),
            ["What is classification? Give an example.", "What is regression?"],
        )

    def test_each_answer_gets_a_global_citation_and_an_individual_check(self):
        with (
            patch("src.graph.search_documents", side_effect=[[CLASSIFICATION], [REGRESSION]]),
            patch("src.graph.grade_evidence", side_effect=lambda question, passages: passages),
            patch("src.graph.generate_answer", side_effect=["Spam or legitimate [1].", "A home's sale price [1]."]),
            patch("src.graph.verify_answer", return_value=None) as verify,
        ):
            result = rag_graph.invoke({"question": "1. What does classification predict? 2. What does regression predict?"})

        self.assertEqual(result["answer"], "1. Spam or legitimate [1].\n\n2. A home's sale price [2].")
        self.assertEqual(result["evidence"], [CLASSIFICATION, REGRESSION])
        self.assertEqual(result["part_routes"], ["pdf", "pdf"])
        self.assertEqual([call.args[2] for call in verify.call_args_list], [[CLASSIFICATION], [REGRESSION]])
        self.assertNotIn("evaluation_draft", result)

    def test_list_preamble_applies_to_each_question(self):
        prefix = "Using the PDF, answer these questions:"
        questions = ["What does classification predict?", "How many emails trained the spam filter?"]
        expected = [f"{prefix}\n{question}" for question in questions]
        self.assertEqual(split_questions(f"{prefix}\n- {questions[0]}\n- {questions[1]}"), expected)
        self.assertEqual(split_questions(f"{prefix} 1. {questions[0]} 2. {questions[1]}"), expected)
        self.assertEqual(split_questions("Compare sections 1. Training and 2. Testing."), ["Compare sections 1. Training and 2. Testing."])

    def test_bulleted_prompt_keeps_the_supported_answer_and_shared_pdf_scope(self):
        with (
            patch("src.graph.search_documents", side_effect=[[CLASSIFICATION], []]),
            patch("src.graph.grade_evidence", side_effect=lambda question, passages: passages),
            patch("src.graph.generate_answer", return_value="A category [1]."),
            patch("src.graph.verify_answer", return_value=None),
            patch("src.graph.search_web") as web,
        ):
            result = rag_graph.invoke({"question": (
                "Using the PDF, answer these questions:\n"
                "- What does classification predict?\n- How many emails trained the spam filter?"
            )})

        self.assertEqual(result["part_routes"], ["pdf", "refuse"])
        self.assertIn("1. A category [1].", result["answer"])
        self.assertIn("2. The retrieved PDF passages did not specify", result["answer"])
        web.assert_not_called()

    def test_missing_pdf_detail_preserves_the_verified_answer(self):
        with (
            patch("src.graph.search_documents", side_effect=[[CLASSIFICATION], []]),
            patch("src.graph.grade_evidence", side_effect=lambda question, passages: passages),
            patch("src.graph.generate_answer", return_value="A category [1]."),
            patch("src.graph.verify_answer", return_value=None),
            patch("src.graph.search_web") as web,
        ):
            result = rag_graph.invoke({"question": "1. What does classification predict? 2. How many emails were used in the PDF?"})

        self.assertEqual(result["part_routes"], ["pdf", "refuse"])
        self.assertIn("1. A category [1].", result["answer"])
        self.assertIn("2. The retrieved PDF passages did not specify", result["answer"])
        web.assert_not_called()

    def test_only_the_uncovered_question_uses_web_and_only_the_failed_answer_retries(self):
        web_question = "What is the capital of Australia?"
        with (
            patch("src.graph.search_documents", side_effect=[[CLASSIFICATION], []]),
            patch("src.graph.grade_evidence", side_effect=lambda question, passages: passages),
            patch("src.graph.search_web", return_value=([WEB], "Tavily returned 1 passage.")) as web,
            patch(
                "src.graph.generate_answer", side_effect=["A category [1].", "Spam or legitimate [1].", "Canberra [1]."]
            ) as generate,
            patch("src.graph.verify_answer", side_effect=["Give the spam filter example.", None, None]),
        ):
            result = rag_graph.invoke(
                {"question": f"What does classification predict? {web_question}"},
                context=RAGContext(capture_drafts=True),
            )

        web.assert_called_once_with(web_question)
        self.assertEqual(result["route"], "mixed")
        self.assertEqual(result["answer"], "1. Spam or legitimate [1].\n\n2. Canberra [2].")
        self.assertEqual(result["attempts"], 3)
        self.assertEqual(generate.call_args_list[1].kwargs["verification_feedback"], "Give the spam filter example.")
        self.assertIsNone(generate.call_args_list[2].kwargs["verification_feedback"])
        self.assertEqual(result["evaluation_draft"]["answer"], "1. A category [1].\n\n2. Canberra [2].")

    @patch("src.verify.create_chat_model")
    def test_verifier_returns_the_missing_example_as_retry_feedback(self, model):
        model.return_value.with_structured_output.return_value.invoke.return_value = {
            "parsed": GroundingGrade(grounded=False, issues=["The spam filter example is missing."])
        }
        self.assertEqual(
            verify_answer("What does classification predict? Give an example.", "A category [1].", [CLASSIFICATION]),
            "The spam filter example is missing.",
        )
