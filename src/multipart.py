"""Separate questions and assemble individually checked answers."""

import re
from dataclasses import dataclass

from langchain_core.documents import Document

from src.verify import CITATIONS


INTERROGATIVE = r"(?:what|which|who|whom|whose|when|where|why|how|is|are|was|were|do|does|did|can|could|should|will)\b"
NUMBERED_ITEM = re.compile(r"(?<!\S)([1-9]\d*)[.)]\s+")
NEXT_QUESTION = re.compile(rf"(?<=[?.!])\s+(?={INTERROGATIVE})", re.IGNORECASE)
JOINED_QUESTION = re.compile(rf"(?:,\s*|\s+)and\s+(?={INTERROGATIVE})", re.IGNORECASE)
PDF_SPECIFIC = re.compile(r"\b(?:the|this|my|uploaded)\s+(?:pdf|document|passages?)\b", re.IGNORECASE)


@dataclass
class PartAnswer:
    answer: str
    route: str
    evidence: list[Document]


def split_questions(prompt: str) -> list[str]:
    """Split explicit lists and independent questions while keeping each item's instructions."""
    prompt = prompt.strip()
    matches = list(NUMBERED_ITEM.finditer(prompt))
    if (
        len(matches) > 1
        and matches[0].start() == 0
        and [item.group(1) for item in matches] == [str(i) for i in range(1, len(matches) + 1)]
    ):
        boundaries = [item.start() for item in matches[1:]] + [len(prompt)]
        questions = [prompt[item.end():end].strip() for item, end in zip(matches, boundaries)]
        if all(questions):
            return questions

    questions = NEXT_QUESTION.split(prompt)
    if len(questions) > 1 and all("?" in item for item in questions[:-1]):
        return questions

    if re.match(INTERROGATIVE, prompt, re.IGNORECASE) and prompt.endswith("?"):
        return JOINED_QUESTION.split(prompt)
    return [prompt]


def combine_answers(parts: list[PartAnswer], refusal: str) -> PartAnswer:
    """Keep each answer in order and map its local citation IDs to the combined list."""
    routes = {part.route for part in parts if part.route != "refuse"}
    if not routes:
        return PartAnswer(refusal, "refuse", [])

    lines = []
    evidence: list[Document] = []
    for number, part in enumerate(parts, start=1):
        ids = {}
        if part.route != "refuse":
            for old_id, passage in enumerate(part.evidence, start=1):
                if passage not in evidence:
                    evidence.append(passage)
                ids[str(old_id)] = str(evidence.index(passage) + 1)
        text = CITATIONS.sub(
            lambda match: "[" + ", ".join(ids.get(item.strip(), "0") for item in match[1].split(",")) + "]",
            part.answer,
        )
        lines.append(f"{number}. " + text.replace("\n", "\n   "))

    route = next(iter(routes)) if len(routes) == 1 else "mixed"
    return PartAnswer("\n\n".join(lines), route, evidence)
