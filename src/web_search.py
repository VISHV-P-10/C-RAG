"""Retrieve web passages and their source URLs from Tavily."""

import httpx
from langchain_core.documents import Document

from src.config import load_settings


TAVILY_URL = "https://api.tavily.com/search"
MAX_WEB_RESULTS = 4


def search_web(question: str) -> tuple[list[Document], str]:
    """Return citable passages and a short status message for the graph."""
    api_key = (load_settings().tavily_api_key or "").strip()
    if not api_key:
        return [], "Set TAVILY_API_KEY in .env to enable web search."

    try:
        response = httpx.post(
            TAVILY_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            json={"query": question, "search_depth": "basic", "max_results": MAX_WEB_RESULTS},
            timeout=20.0,
        )
        response.raise_for_status()
        results = response.json()["results"]
    except httpx.HTTPStatusError as error:
        return [], f"Tavily returned HTTP {error.response.status_code}."
    except (httpx.RequestError, OSError):
        return [], "The Tavily request failed."
    except (KeyError, TypeError, ValueError):
        return [], "Tavily returned an unreadable response."

    if not isinstance(results, list):
        return [], "Tavily returned an unreadable response."

    passages = []
    for result in results[:MAX_WEB_RESULTS]:
        if not isinstance(result, dict):
            continue
        content, url = result.get("content"), result.get("url")
        if not isinstance(content, str) or not content.strip():
            continue
        if not isinstance(url, str) or not url.startswith(("https://", "http://")):
            continue
        title = result.get("title")
        name = title.strip() if isinstance(title, str) and title.strip() else url
        passages.append(
            Document(
                page_content=content.strip(),
                metadata={"source_type": "web", "source": url, "source_name": name},
            )
        )

    return passages, f"Tavily returned {len(passages)} citable passages."
