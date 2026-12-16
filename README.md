# Self-Evaluating CRAG

Corrective retrieval-augmented generation (CRAG) checks whether retrieved passages answer a question before using them. The planned system will retrieve PDF passages, grade them for relevance and sufficiency, and search Tavily when PDF evidence falls short. It will generate an answer with citations, verify it against the passages it received, and allow one regeneration before refusing an unsupported answer.

## Day 1 — Run a local model

`src/config.py` loads settings from environment variables and an optional project-root `.env`. `src/llm.py` uses LangChain's `ChatOllama` client to send a prompt to Ollama's local HTTP API and print the returned text. Day 1 installs only the Python packages needed for this check. Later milestones will add dependencies alongside the features that use them.

### Setup on Windows

Install Python 3.11 or newer and [Ollama](https://docs.ollama.com/windows), then start Ollama. Run these commands in PowerShell from the repository root. If you use Conda, run `python -m venv .venv` with your preferred Python activated in place of the `py` command.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
.\.venv\Scripts\python.exe -m src.llm
```

The smoke check prints a short explanation of retrieval-augmented generation. `qwen2.5:3b` generates the response. `nomic-embed-text` will be used for vector retrieval in Day 3 and is optional for this command. The Tavily API key can stay blank until Day 6.

Try a custom prompt or temporarily select a chat model already shown by `ollama list`.

```powershell
.\.venv\Scripts\python.exe -m src.llm "Explain RAG in one sentence."
$env:LLM_MODEL = 'gemma:2b'
.\.venv\Scripts\python.exe -m src.llm
Remove-Item Env:LLM_MODEL
```

If the client cannot connect, open Ollama and retry. For a missing model, run `ollama list` and check that `LLM_MODEL` matches an installed tag. Keep credentials in the ignored `.env` file.

## Architecture roadmap

```mermaid
flowchart TD
    PDF[Text-based PDFs] --> Ingest[Extract and chunk pages]
    Ingest --> Chroma[Embed and index in ChromaDB]
    Question[User question] --> Retrieve[Retrieve PDF evidence]
    Chroma --> Retrieve
    Retrieve --> Grade{Sufficient PDF evidence?}
    Grade -->|Yes| Generate[Generate from evidence with citations]
    Grade -->|No| Web{Sufficient Tavily evidence?}
    Web -->|Yes| Generate
    Web -->|No| Refuse[Return a refusal]
    Generate --> Check{Answer grounded and citations valid?}
    Check -->|Yes| Answer[Return answer and sources]
    Check -->|First failure| Generate
    Check -->|Second failure| Refuse
```

Day 2 will extract and chunk text-based PDFs while preserving page information. Day 3 will add embeddings and ChromaDB, and Day 4 will establish a basic RAG baseline. Days 5–7 will add LangGraph routing, Tavily fallback, and answer verification. Days 8–10 cover the Streamlit interface, evaluation, and deployment.
