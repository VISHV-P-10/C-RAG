"""Build the local chat model and run the Day 1 smoke prompt."""

import argparse
import sys

from httpx import ConnectError, RequestError
from langchain_ollama import ChatOllama
from ollama import ResponseError

from src.config import Settings, load_settings


DEFAULT_PROMPT = "Explain retrieval-augmented generation in simple words."


def create_chat_model(settings: Settings | None = None) -> ChatOllama:
    """Create the Ollama client for generation and later grading steps."""
    settings = settings if settings is not None else load_settings()
    return ChatOllama(
        model=settings.llm_model,
        base_url=settings.ollama_base_url,
        temperature=0,
        client_kwargs={"timeout": 120.0},
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="?", default=DEFAULT_PROMPT)
    args = parser.parse_args()
    if not args.prompt.strip():
        parser.error("provide a non-empty prompt")

    settings = load_settings()
    try:
        answer = create_chat_model(settings).invoke(args.prompt).text.strip()
    except (ConnectionError, ConnectError):
        print(
            f"Could not reach Ollama at {settings.ollama_base_url}. Start Ollama and retry.",
            file=sys.stderr,
        )
        return 1
    except RequestError as error:
        print(
            f"Ollama request failed ({type(error).__name__}). Check the server and retry.",
            file=sys.stderr,
        )
        return 1
    except ResponseError as error:
        print(f"Ollama returned an error: {error}", file=sys.stderr)
        if error.status_code == 404:
            print(
                f"Check that the model is installed with `ollama pull {settings.llm_model}`.",
                file=sys.stderr,
            )
        return 1

    if not answer:
        print("Ollama returned an empty answer. Try another prompt.", file=sys.stderr)
        return 1

    print(answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
