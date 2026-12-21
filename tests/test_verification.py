from unittest import TestCase
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from src.baseline import generate_answer
from src.graph import RAGContext, UNVERIFIED_ANSWER, rag_graph
from src.query_repair import repair_text
from src.verify import GroundingGrade, citations_valid, verify_answer


PASSAGE = Document(
    page_content="Supervised learning uses labeled examples.",
    metadata={"source_type": "pdf"},
)
QUESTION = "What kind of examples does supervised learning use?"
SUPPORTED = "Supervised learning uses labeled examples [1]."


class CitationTests(TestCase):
    @patch("src.verify.create_chat_model")
    def test_web_verifier_checks_cited_passages_without_renumbering_them(self, model):
        sources = [
            Document(page_content="Unused example", metadata={"source_type": "web"}),
            Document(page_content="Example Corp went public.", metadata={"source_type": "web"}),
        ]
        invoke = model.return_value.with_structured_output.return_value.invoke
        invoke.return_value = {"parsed": GroundingGrade(grounded=True)}

        self.assertIsNone(verify_answer("examples of IPOs", "Example Corp [2].", sources))
        system, request = invoke.call_args.args[0]
        self.assertIn("without a specific count", system[1])
        self.assertIn("[2]\nExample Corp", request[1])
        self.assertNotIn("Unused example", request[1])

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
    def test_approved_web_passages_use_a_cited_answer_prompt(self):
        web = Document(page_content="Example Corp went public in 2010.", metadata={"source_type": "web"})
        with patch("src.baseline.create_chat_model") as model:
            invoke = model.return_value.invoke
            invoke.return_value = AIMessage(content="Example Corp [1].")
            answer = generate_answer("examples of IPOs", [web], complete_answer=True)

        self.assertEqual(answer, "Example Corp [1].")
        system, request = invoke.call_args.args[0]
        self.assertIn("Cite the numbered source", system[1])
        self.assertNotIn("couldn't answer", system[1])
        self.assertIn("[1]\nExample Corp", request[1])

    def test_web_route_verifies_the_same_passages_used_to_generate(self):
        web_passages = [Document(page_content=PASSAGE.page_content, metadata={"source_type": "web"})]
        with (
            patch("src.graph.search_documents", return_value=[PASSAGE]),
            patch("src.graph.grade_evidence", side_effect=[[], web_passages]),
            patch("src.graph.repair_question", return_value=QUESTION),
            patch("src.graph.search_web", return_value=(web_passages, "Web results received.")),
            patch("src.graph.generate_answer", return_value=SUPPORTED) as generate,
            patch("src.graph.verify_answer", return_value=None) as verify,
        ):
            result = rag_graph.invoke({"question": QUESTION})
        self.assertEqual(result["route"], "web")
        self.assertEqual(result["attempts"], 1)
        generate.assert_called_once_with(
            QUESTION, web_passages, verification_feedback=None, complete_answer=True, explain_cross_page_evidence=False,
        )
        verify.assert_called_once_with(QUESTION, SUPPORTED, web_passages)

    def test_retry_uses_the_same_evidence_and_refuses_after_two_failures(self):
        for corrected, expected_route in ((SUPPORTED, "pdf"), ("Still unsupported [99].", "refuse")):
            with (
                self.subTest(expected_route=expected_route),
                patch("src.graph.search_documents", return_value=[PASSAGE]) as retrieve,
                patch("src.graph.grade_evidence", return_value=[PASSAGE]),
                patch("src.graph.repair_question", return_value=QUESTION),
                patch("src.graph.search_web") as search_web,
                patch(
                    "src.graph.generate_answer", side_effect=["Invalid citation [99].", corrected]
                ) as generate,
                patch("src.verify.create_chat_model") as verifier,
            ):
                invoke = verifier.return_value.with_structured_output.return_value.invoke
                invoke.return_value = {"parsed": GroundingGrade(grounded=True)}
                result = rag_graph.invoke({"question": QUESTION}, context=RAGContext(allow_web=False))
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

    def test_failed_pdf_verification_gives_web_its_own_retry(self):
        web_passages = [Document(page_content=PASSAGE.page_content, metadata={"source_type": "web"})]
        with (
            patch("src.graph.search_documents", return_value=[PASSAGE]),
            patch("src.graph.grade_evidence", side_effect=lambda _question, passages: passages),
            patch("src.graph.repair_question", return_value=QUESTION) as repair,
            patch("src.graph.search_web", return_value=(web_passages, "Web results received.")) as web,
            patch("src.graph.generate_answer", side_effect=["Draft [99].", "Draft [99].", "Draft [99].", SUPPORTED]) as generate,
            patch("src.verify.create_chat_model") as model,
        ):
            model.return_value.with_structured_output.return_value.invoke.return_value = {"parsed": GroundingGrade(grounded=True)}
            result = rag_graph.invoke({"question": QUESTION})

        self.assertEqual(result["route"], "web")
        self.assertEqual(result["attempts"], 4)
        self.assertEqual(result["answer"], SUPPORTED)
        repair.assert_called_once()
        web.assert_called_once_with(QUESTION)
        self.assertIsNone(generate.call_args_list[2].kwargs["verification_feedback"])

    def test_repaired_query_is_retried_against_the_pdf_before_web(self):
        original = "exaplmplesof the iop"
        corrected = "examples of the IPO"
        with (
            patch("src.graph.search_documents", side_effect=[[PASSAGE], [PASSAGE]]) as search,
            patch("src.graph.grade_evidence", side_effect=[[], [PASSAGE]]),
            patch("src.graph.repair_question", return_value=corrected) as repair,
            patch("src.graph.search_web") as web,
            patch("src.graph.generate_answer", return_value=SUPPORTED),
            patch("src.graph.verify_answer", return_value=None) as verify,
        ):
            result = rag_graph.invoke({"question": original})

        self.assertEqual(result["route"], "pdf")
        self.assertEqual(result["question"], original)
        self.assertEqual(result["corrected_question"], corrected)
        self.assertEqual([call.args[0] for call in search.call_args_list], [original, corrected])
        verify.assert_called_once_with(corrected, SUPPORTED, [PASSAGE])
        repair.assert_called_once()
        web.assert_not_called()

    def test_repaired_query_reaches_web_when_pdf_still_lacks_evidence(self):
        corrected = "examples of the IPO"
        with (
            patch("src.graph.search_documents", return_value=[PASSAGE]),
            patch("src.graph.grade_evidence", return_value=[]),
            patch("src.graph.repair_question", return_value=corrected) as repair,
            patch("src.graph.search_web", return_value=([], "No sources found.")) as web,
        ):
            result = rag_graph.invoke({"question": "exaplmplesof the iop"})

        self.assertEqual(result["route"], "refuse")
        repair.assert_called_once()
        web.assert_called_once_with(corrected)

    def test_repairs_joined_words_and_a_corpus_acronym_without_guessing_acronyms(self):
        docs = ["Examples of IPOs. IPO proceeds. An IPO is an initial public offering."]
        self.assertEqual(repair_text("exaplmplesof the iop", docs), "examples of the IPO")
        self.assertEqual(repair_text("What is IOP?", docs), "What is IOP?")
        self.assertEqual(repair_text("exaplmplesof the iop", docs + ["IOP is a term used here."]), "examples of the iop")
        self.assertEqual(repair_text("Examples in iop.pdf", docs), "Examples in iop.pdf")
