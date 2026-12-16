"""Settings shared by the CRAG components."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    ollama_base_url: str
    llm_model: str
    embedding_model: str
    tavily_api_key: str | None = field(default=None, repr=False)


def load_settings() -> Settings:
    """Load project defaults, with environment variables taking precedence."""
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    return Settings(
        ollama_base_url=os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434",
        llm_model=os.getenv("LLM_MODEL") or "qwen2.5:3b",
        embedding_model=os.getenv("EMBEDDING_MODEL") or "nomic-embed-text",
        tavily_api_key=os.getenv("TAVILY_API_KEY") or None,
    )
