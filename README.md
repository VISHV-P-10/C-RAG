# Self-Evaluating CRAG

Corrective retrieval-augmented generation (CRAG) checks whether retrieved passages answer a question before using them. Upload a PDF to get answers with page citations, or enable Tavily for web fallback. The app checks each draft against its cited evidence and gives a failed part one retry.

Start with the [self-hosted Docker demo](#day-10--self-host-with-docker) or the [native Streamlit setup](#day-8--streamlit-interface).

## Day 1 — Run a local model

`src/config.py` loads settings from environment variables and an optional project-root `.env`. `src/llm.py` uses LangChain's `ChatOllama` client to send a prompt to Ollama's local HTTP API and print the returned text.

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

## Day 2 — Extract and chunk PDFs

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.ingest
.\.venv\Scripts\python.exe -m src.ingest "path\to\document.pdf" --chunk-size 400 --chunk-overlap 150
```

With no PDF argument, the command uses `data/sample.pdf`. It prints a chunk count, the first passage, and its source and page metadata. Use a PDF with selectable text. Image-only scans need OCR first. Ingestion runs locally and requires no model or API key.

`main()` in `src/ingest.py` reads the CLI options and calls `load_and_chunk_pdf()`. That function uses `pypdf` to extract text and creates a LangChain `Document` for each page with text. It then calls `RecursiveCharacterTextSplitter.split_documents()` to turn those pages into smaller passages. Each passage keeps its original filename, zero-based page index, and PDF page label for later citations.

The default maximum chunk size is 800 characters and the target overlap is 150 characters within a page. Overlap can preserve context around a split. Try 400, 800, and 1200 characters with the same overlap and compare what fits in the first passage. Day 3 will use the returned documents to build the vector index.

On the sample PDF, the 400, 800, and 1200 character settings produced 8, 4, and 3 chunks respectively. At 800 characters, the first passage ends partway through the explanation of training, validation, and test sets. These counts depend on both the page lengths and where the splitter finds line breaks.

## Day 3 — Semantic search with ChromaDB

Start Ollama and run these commands from the project root.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull nomic-embed-text
.\.venv\Scripts\python.exe -m src.vector_store index
.\.venv\Scripts\python.exe -m src.vector_store search "What is supervised learning?" --limit 2
```

The `index` command uses `data/sample.pdf` by default. Pass a PDF path after `index` to add another document. `main()` calls `load_and_chunk_pdf()` in `src/ingest.py`, then passes the chunks to `add_documents()` in `src/vector_store.py`. Chroma calls `OllamaEmbeddings` to turn the text into numerical vectors and saves them with the passage text and page metadata in the ignored `chroma_db/` directory. Re-indexing the same path updates its passages.

The `search` command calls `search_documents()`. Chroma embeds the question with the same model and ranks passages by cosine distance. The terminal prints each match's PDF, page label, and text preview. `get_vector_store()` uses `load_settings()` in `src/config.py` for the Ollama URL and `EMBEDDING_MODEL`. Each embedding model has its own collection, so index the PDFs again after switching models.

Try asking what kind of model learns from examples with known answers. Search can return a passage even when the exact wording differs. It returns the closest passages in the index, so a result can still be insufficient for answering the question. Day 4 passes these results to the chat model, and Day 6 will grade their relevance.

## Day 4 — Basic RAG baseline

With Ollama running and the sample indexed, try one question the PDF can answer and one it cannot.

```powershell
.\.venv\Scripts\python.exe -m src.baseline "What is supervised learning?"
.\.venv\Scripts\python.exe -m src.baseline "What is the capital of Australia?"
```

`main()` in `src/baseline.py` passes the question to `baseline_rag()`. That function calls `search_documents()` in `src/vector_store.py` to retrieve PDF passages. It numbers the excerpts and calls `create_chat_model()` in `src/llm.py`. The chat model receives the question, the excerpts, and instructions to cite supporting passage IDs or decline if the evidence is insufficient.

The baseline returns the answer and the retrieved passages. The CLI lists the passages supplied to the model so you can trace a citation such as `[1]` back to the PDF and page. Two passage IDs can point to the same page. The baseline relies on the model to follow the prompt. Relevance grading, web fallback, and answer verification are later milestones.

In a local smoke run with `qwen2.5:3b` and the default four passages, the first question produced a supervised learning definition with citation `[1]` to page 1. For the Australia question, the model replied that the PDF passages did not provide enough evidence, even though Chroma returned four passages.

## Day 5 — Run the baseline as a LangGraph workflow

With Ollama running and the sample indexed, run the graph from the project root.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.graph "What is supervised learning?"
```

Day 5 introduced `START → retrieve → generate → END`. `main()` in `src/graph.py` starts the graph with a question and result limit. A node is a function that reads the current state and returns the fields it changes. Edges tell LangGraph which node runs next. Day 6 adds the decision between retrieval and generation.

| Step | Calls across files | State update |
| --- | --- | --- |
| `retrieve()` | `graph.py` calls `vector_store.py` → `search_documents()`. The vector store gets the Ollama settings from `config.py`. | Adds `passages` from ChromaDB. |
| `generate()` | `graph.py` calls `baseline.py` → `generate_answer()`. That helper calls `llm.py` → `create_chat_model()`, which gets its settings from `config.py`. | Adds `answer` based on the passages. |

The CLI streams the node updates and then calls `print_answer()` in `baseline.py` to show the answer and passage IDs. In Python, `rag_graph.invoke({"question": "What is supervised learning?"})` returns the final state. The Day 4 command uses the same prompt and retrieval functions, which gives us a baseline for comparing later routing changes.

## Day 6 — Correct retrieval with Tavily fallback

Put your Tavily key in the ignored `.env` file as `TAVILY_API_KEY`. Run these examples with Ollama running and the sample PDF indexed.

```powershell
.\.venv\Scripts\python.exe -m src.graph "What is supervised learning?"
.\.venv\Scripts\python.exe -m src.graph "What is the capital of Australia?"
```

The graph prints each node that ran and the final route. The supervised learning question should use the PDF. The Australia question should trigger web search. If Tavily is unavailable or the web passages are insufficient, the graph declines to answer. The question is sent to Tavily on the web route. PDF passage text stays in the local workflow.

| Step | Calls across files | State update |
| --- | --- | --- |
| Retrieve | `graph.py` calls `search_documents()` in `vector_store.py`. | Adds candidate PDF passages. |
| Grade PDF | `graph.py` calls `grade_evidence()` in `grader.py`. The grader uses the Ollama model from `llm.py`. | Sets `evidence` to the approved passages when they can answer the question. |
| Search and grade web | `graph.py` calls `search_web()` in `web_search.py`, which reads the Tavily key from `config.py` and calls the Search API. The next node calls the same grader on the web passages. | Adds web candidates and updates `evidence`. |
| Generate or decline | `graph.py` calls `generate_answer()` in `baseline.py` when it has evidence, or uses its refusal node. | Sets the answer and the route. |

Generation uses the approved passages and numbers them in the order shown in the source list. PDF entries show a filename and page label, and web entries show a title and URL. Relevance grading checks the passages before generation. Day 7 will check the answer against the evidence after generation.

For a question with several parts, the grader maps each part to the retrieved passages that support it. Once all parts are covered, the graph gathers the retrieved excerpts from each selected PDF page into a single citable item. That preserves nearby context when a relevant explanation is split across chunks. An unsupported part still triggers the fallback route.

In a live run with `--limit 2`, the first example used page 1 of `sample.pdf`. The Australia example used Tavily and answered Canberra with web citations. Running that example without a configured key exercised the refusal route.

## Day 7 — Verify answers and citations

```powershell
.\.venv\Scripts\python.exe -m src.graph "What is supervised learning?" --limit 2
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

After `generate()` writes a draft, `verify()` in `src/graph.py` calls `verify_answer()` in `src/verify.py`. It checks the citation IDs against the exact ordered list of passages passed to the generator. If the IDs are valid, it asks the local chat model to check that the draft answers the question and that each material claim follows from its cited passages.

| Technology | Role in Day 7 |
| --- | --- |
| Python `re` | Reads IDs such as `[1]` and `[1, 2]` and rejects missing, malformed, or out-of-range citations. |
| LangChain `ChatOllama` and local Ollama | Run a separate verification prompt with the configured `LLM_MODEL`, which defaults to `qwen2.5:3b`. |
| Pydantic `GroundingGrade` | Validates the structured boolean verdict returned by the model. |
| LangGraph `StateGraph` | Routes an approved answer to the end, retries the first failed draft with the same passages, or declines after two total attempts. |
| Python `unittest` | Tests citation IDs, failed verifier output, retry success, and refusal after a second failure. |

The graph publishes a draft as the answer only after both checks pass. The citation check is deterministic. The grounding verdict is model-based and can still make mistakes, which is why Day 9 includes evaluation against reviewed examples.

## Day 8 — Streamlit interface

Start Ollama, then run the app from the project root.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Choose a text-based PDF in the sidebar and select **Index PDF**. The app starts with an empty Chroma collection for each browser session and enables chat after the first upload. The sidebar lists this session's PDFs and chunk counts. Uploaded PDF bytes are parsed in memory. Streamlit releases the collection with the session, so upload the PDF again in a new session. Re-indexing the same name and contents in one session updates the existing entries.

Ask a single question or number separate questions in one message. The chat shows how many questions were answered, their citations, and the evidence route. Expand **Workflow details** to see candidate counts, Tavily status when web fallback ran, and generation attempts.

| Action | Calls across files |
| --- | --- |
| Index PDF | `app.py` calls `chunk_pdf()` in `src/ingest.py`, then `add_documents()` with the browser session's collection. |
| Ask a question | `app.py` passes that same collection to `rag_graph.invoke()` in `src/graph.py` and renders the final state. |

## Day 9 — Evaluate the workflow

The 30 cases in `eval/questions.json` cover direct PDF answers, web questions, refusals, multipart and partially answerable prompts, and conflicting instructions. `data/sample.pdf` is the fixture for these cases. The evaluator builds a fresh collection for each run and uses the same indexed text and models for all comparisons.

```powershell
.\.venv\Scripts\python.exe -m eval.run --case pdf-regression --case multi-two-examples --case multi-missing-spam-count --output results/day9-smoke.json
.\.venv\Scripts\python.exe -m eval.run --output results/day9-offline.json
.\.venv\Scripts\python.exe -m eval.run --web --output results/day9-with-web.json
```

The offline command excludes cases that require a web answer and turns off Tavily for the run. `--web` enables live Tavily with the configured key. To evaluate your own material, use `--pdf` and `--questions` together and store any private report under `results/private/`.

Partial-answer cases now expect the supported PDF answer and an explicit missing-evidence response for the other part. The original smoke report keeps its historical whole-prompt refusal expectation.

The report compares three outputs. **Baseline** is the Day 4 answer. **Corrective first draft** is the first generated answer with graded evidence, captured before verification. **Verified CRAG** is the final result. The report records routing, refusals, retrieval evidence coverage, expected answer terms, citation IDs, cited pages, duration, and how often the web fallback node ran. Use the exact answers and citations in the report for a manual grounding review. Expected-term checks are a regression signal for the chosen questions.

### Three-case local smoke run

The smoke run used `qwen2.5:3b`, `nomic-embed-text`, four retrieved chunks, and web search disabled. The [report](results/day9-smoke.json) contains all nine outputs.

| Check | Baseline | Corrective first draft | Verified CRAG |
| --- | --- | --- | --- |
| Expected routes under the current policy | 2/3 | 3/3 | 3/3 |
| Required answer terms in answerable cases | 1/2 | 1/2 | 1/2 |
| Valid citation IDs among answers returned | 2/3 | 2/2 | 2/2 |

All three variants answered the regression question. All three omitted the requested examples in the two-part classification and regression prompt. In the mixed case, the baseline answered the supported part and reported the missing email count. The corrective workflow refused the whole prompt. These findings come from three cases in the 30-case suite.

### Multipart answers

The graph identifies numbered items and independent questions, runs retrieval and verification for each item, and assembles the verified answers with a shared citation list. A failed item gets one rewrite with targeted feedback. A missing detail from an explicitly referenced PDF gets an individual evidence message. Questions eligible for web fallback use it individually. The evaluation captures the first draft of each item before verification and reports the final route for each part.

```powershell
.\.venv\Scripts\python.exe -m eval.run --case multi-two-examples --case multi-three-questions --case multi-missing-spam-count --output results/quality-smoke.json
```

In the [multipart smoke run](results/quality-smoke.json), verified CRAG met the expected answer-term, page-citation, and citation-ID checks in all three cases. It included both requested examples, cited both PDF pages for the cross-page questions, and returned the supported answer with a separate missing-detail note in the mixed case. Manual review found one overstatement about scaling guaranteeing equal feature contributions. The PDF supports preventing domination by larger scales. The verified multipart run averaged 312 seconds per prompt on the local CPU, compared with 54 seconds for the baseline on the same prompts.

## Day 10 — Self-host with Docker

With Docker running, start the stack from the repository root.

```powershell
docker compose up --build -d
docker compose ps -a
```

Open [localhost:8502](http://127.0.0.1:8502), choose a text-based PDF, and select **Index PDF**. Then ask a question whose answer is in that document and check the page shown under **Cited sources**. A fresh tab starts with an empty library. The container image includes the application code and Streamlit configuration. `data/sample.pdf` is used by the evaluation suite in the repo.

Compose starts Ollama, waits for it to respond, and pulls the chat and embedding models before starting Streamlit. The first startup downloads the models into a named volume. Ollama stays on the Compose network, and Streamlit listens on the host loopback address. Set `CRAG_PORT` to choose another local browser port. If you enable Tavily, put `TAVILY_API_KEY` in your local `.env`. Compose reads it at startup.

```powershell
docker compose logs models
docker compose logs app
docker compose down
```

`docker compose down` stops the demo and retains downloaded model weights. Uploaded PDFs are indexed in memory for the browser session. The CPU-only setup can take several minutes on multipart prompts. See the [measured evaluation](results/quality-smoke.json) for an example and its grounding limitation.

On Docker Desktop, you can also reuse Ollama running on your machine. Make sure the two models from the native setup are installed, then run the Streamlit container on its own.

```powershell
docker build -t crag-app .
docker run --rm --name crag-preview -p 127.0.0.1:8502:8501 -e OLLAMA_BASE_URL=http://host.docker.internal:11434 crag-app
```

For a public deployment, run the app on a host with access to Ollama and keep the Ollama endpoint private, with HTTPS and access controls at the app entry point.

## Architecture

```mermaid
flowchart TD
    PDF[Text-based PDFs] --> Ingest[Extract and chunk pages]
    Ingest --> Chroma[Embed and index in ChromaDB]
    Question[User question] --> Parts[Identify independent questions]
    Parts --> Retrieve[Retrieve PDF evidence for each question]
    Chroma --> Retrieve
    Retrieve --> Grade{Sufficient PDF evidence?}
    Grade -->|Yes| Generate[Generate from evidence with citations]
    Grade -->|No| Web{Sufficient Tavily evidence?}
    Web -->|Yes| Generate
    Web -->|No| Refuse[Return a refusal]
    Generate --> Check{Answer grounded and citations valid?}
    Check -->|Yes| Answer[Assemble verified parts and sources]
    Check -->|First failure| Generate
    Check -->|Second failure| Refuse
```
