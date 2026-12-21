"""Repair a few common query typos using the indexed PDF vocabulary."""

import re
from collections import Counter
from difflib import SequenceMatcher, get_close_matches

from langchain_chroma import Chroma

from src.vector_store import get_vector_store


WORD = re.compile(r"\b[A-Za-z]+\b")
QUERY_TOKEN = re.compile(r"\b[\w.-]+\.pdf\b|\b[A-Za-z]+\b", re.IGNORECASE)
JOINED_SUFFIXES = ("from", "with", "for", "the", "of", "to", "in")


def repair_text(question: str, documents: list[str]) -> str:
    """Repair joined words or an unambiguous transposition into an indexed acronym."""
    counts = Counter(token for document in documents for token in WORD.findall(document))
    vocabulary = {token.lower() for token in counts}
    acronyms = {
        token.lower(): token for token, count in counts.items()
        if 3 <= len(token) <= 5 and token.isupper() and count >= 2
    }

    def repair_token(match: re.Match[str]) -> str:
        token = match.group()
        if not token.isascii() or not token.isalpha() or not token.islower() or token in vocabulary:
            return token

        if 3 <= len(token) <= 5:
            swaps = {token[:i] + token[i:i + 2][::-1] + token[i + 2:] for i in range(len(token) - 1)}
            matches = swaps & acronyms.keys()
            if len(matches) == 1:
                return acronyms[next(iter(matches))]

        for suffix in JOINED_SUFFIXES:
            if not token.endswith(suffix):
                continue
            prefix = token[:-len(suffix)]
            if len(prefix) < 4:
                continue
            if prefix in vocabulary:
                return f"{prefix} {suffix}"
            if len(prefix) >= 6:
                candidates = [word for word in vocabulary if word.startswith(prefix[0]) and abs(len(word) - len(prefix)) <= 2]
                matches = get_close_matches(prefix, candidates, n=2, cutoff=0.84)
                ratios = [SequenceMatcher(None, prefix, word).ratio() for word in matches]
                if len(matches) == 1 or (len(matches) == 2 and ratios[0] - ratios[1] >= 0.04):
                    return f"{matches[0]} {suffix}"
        return token

    return QUERY_TOKEN.sub(repair_token, question)


def repair_question(question: str, *, store: Chroma | None = None) -> str:
    """Use only the current collection to disambiguate likely typing errors."""
    collection = store if store is not None else get_vector_store()
    documents = collection.get(include=["documents"])["documents"] or []
    return repair_text(question, documents)
