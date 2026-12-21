# Self-Evaluating CRAG

Self-Evaluating CRAG is a local-first PDF question-answering app built around corrective retrieval-augmented generation. Upload a text-based PDF, ask a question, and get an answer with citations to the source file and page. The app checks whether its evidence is sufficient, verifies each draft, and returns a refusal when it cannot support an answer.

[Quickstart](#quickstart) · [Testing guide](#testing-guide) · [Architecture](#architecture) · [Evaluation](#evaluation) · [Docker](#docker)

## Features

- Index multiple PDFs in an isolated Streamlit session. Mention an indexed filename to restrict retrieval to that file.
- Answer questions that draw on several pages. An insufficient first pass can trigger a wider PDF search.
- Handle numbered or bulleted questions separately. A missing fact or an Ollama timeout in one item leaves the other verified answers available.
- Inspect PDF citations by filename and page, or open the original URL for web citations.
- Repair some joined words and transposed acronyms using the indexed vocabulary. The app retries the PDFs with the corrected question.
- Optionally search the web with Tavily when an eligible general question lacks a verified PDF answer. Questions recognized as PDF-specific skip Tavily.
- Show available web excerpts and links when an eligible request reaches Tavily but the local model cannot verify an answer.

## Quickstart

Install Python 3.12 and start Ollama on your machine. Pull the chat and embedding models once, then run Streamlit from the repository root.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

### macOS or Linux

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
python -m streamlit run app.py --server.address 127.0.0.1
```

Open [localhost:8501](http://localhost:8501), select a PDF in the sidebar, and click **Index PDF**. The app starts with an empty library. Use the [testing guide](#testing-guide) to check answers against the bundled sample.

## Testing guide

Upload [`data/sample.pdf`](data/sample.pdf) in a fresh session and click **Index PDF**. Confirm the sidebar lists `sample.pdf` and chat becomes available. Keep the PDF open so you can compare each answer with its source.

| Check | Prompt | Expected answer and evidence |
| --- | --- | --- |
| Direct PDF lookup | “What is supervised learning?” | A model learns from examples with known answers or labels. The response shows **Verified · PDF evidence** and cites `sample.pdf`, page 1. |
| Cross-page synthesis | “Contrast the role of labels in supervised and unsupervised learning, giving one example from the PDF for each approach.” | Supervised learning uses labeled data, such as spam and legitimate emails. Unsupervised learning looks for patterns without target labels, such as grouping books by borrowing patterns. Both pages 1 and 2 appear under **Cited sources**. |
| Multipart prompt with a missing detail | Send the three-question prompt below as one message. | The app explains that classification predicts a category and that feature scaling helps prevent raw units from dominating distance calculations. It reports the email count as unspecified. Expect **Answered 2 of 3** and citations to pages 1 and 2 for the supported parts. |
| Optional web fallback | With Tavily configured, ask “What is the capital of Australia?” | A verified web answer says **Canberra** and links to a supporting web source. If the app shows **Web search excerpts** after a timeout or failed verification, the web retrieval check passed and the generated-answer check is still open. |

```text
Using the PDF, answer these questions:
- What does classification predict?
- Why scale features before clustering?
- How many emails were used to train the spam filter?
```

Check three things for every answer you plan to demonstrate.

1. The response contains the requested facts or clearly identifies a missing detail.
2. Each numbered citation resolves to the correct file and page or web URL, and that source supports the adjacent claim.
3. The route matches the request. **Workflow details** shows the retrieved and approved passage counts, attempts, and web status when available. The multipart prompt above stays within the PDF workflow.

For an optional typo test, index a text-based stock-market PDF whose extracted text contains `examples` and repeated mentions of `IPO`. Ask `exaplmplesof the iop`. If the initial PDF answer fails, check **Workflow details** for an interpretation like `examples of the IPO`. Check any generated examples against their cited sources. This correction depends on the indexed vocabulary.

For a recorded run, open the [cross-page and multipart report](results/cross-page-multipart.json). It contains the actual responses, page citations, and per-question routes. Use the [evaluation commands](#evaluation) to rerun the fixture checks.

## Configuration

Defaults work with local Ollama and PDF-only operation. Copy [`.env.example`](.env.example) to `.env` if you want to set project-specific values. Existing environment variables take precedence.

| Variable | Default | Purpose |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama endpoint for chat and embeddings |
| `LLM_MODEL` | `qwen2.5:3b` | Model used for evidence grading, answer generation, and verification |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Model used to embed PDF passages and questions in the same vector space |
| `TAVILY_API_KEY` | Unset | Enables the optional Tavily search route |

Keep credentials in the ignored `.env` file. Web fallback sends the eligible question to Tavily. The app processes PDF text and embeddings through the configured Ollama endpoint. Keep that endpoint local when working with private documents.

## Architecture

```mermaid
flowchart TD
    PDF["Upload a text-based PDF"] --> Ingest["Extract page text and chunk it"]
    Ingest --> Embed["Embed with Ollama"]
    Embed --> Store["Index passages and page metadata in ChromaDB"]
    Prompt["Ask one or more questions"] --> Split["Identify separate questions"]
    Split --> Retrieve["Retrieve and grade PDF evidence per question"]
    Store --> Retrieve
    Retrieve --> Enough{"Enough PDF evidence?"}
    Enough -->|Yes| Draft["Generate a cited draft"]
    Enough -->|No| Wider["Try one wider PDF search when candidates may remain"]
    Wider -->|Enough evidence| Draft
    Wider -->|Still insufficient| Repair["Check for a local typo repair once"]
    Repair -->|Corrected| Retrieve
    Repair -->|Unchanged or already tried| CanWeb{"Is web fallback eligible?"}
    CanWeb -->|Yes| Web["Search Tavily and grade the results"]
    CanWeb -->|No| Refuse["Record insufficient evidence"]
    Web -->|Enough evidence| Draft
    Web -->|Insufficient evidence| Refuse
    Draft --> Verify["Check citation IDs and evidence grounding"]
    Verify -->|Pass| Answer["Assemble answers and citations"]
    Verify -->|First failure| Draft
    Verify -->|PDF retries exhausted| Repair
    Verify -->|Web retries exhausted| Refuse
    Refuse --> Answer
```

1. **Ingest and index.** `pypdf` extracts selectable text. LangChain splits each page into chunks of up to 800 characters with a target overlap of 150 characters. Each chunk retains its filename, page index, and displayed page label. Ollama embeds chunks in batches of up to 32, and ChromaDB stores the vectors, text, and metadata together.
2. **Retrieve and correct.** ChromaDB ranks passages by cosine distance and returns up to four initially by default. If a full first result set fails grading, the graph can add up to four excerpts, favoring pages absent from the initial results. A structured evidence grade requires support for each requested detail. The graph groups retrieved excerpts from each approved PDF page into one citable item. After insufficient evidence or failed PDF verification, a local typo repair can trigger one more PDF search with the corrected question.
3. **Generate and verify.** The chat model gets the question and numbered evidence. Python checks citation IDs, including coverage of the selected pages when several PDF pages are approved. The model then checks whether the draft answers the question and whether its claims are grounded in the cited passages. Each evidence path allows one revision with feedback. Eligible questions can use Tavily if PDF verification fails. The app declines if it still cannot verify an answer.
4. **Assemble.** LangGraph runs each recognized question separately. The final answer keeps the input order and remaps local citation numbers to one combined source list.

The browser app uses an in-memory Chroma collection per session. The command-line tools use a separate persistent index under `chroma_db/`. Re-index the CLI documents after changing the embedding model.

## Command-line tools

These examples use the Windows virtual environment. On macOS or Linux, use `python` after activating `.venv`.

```powershell
.\.venv\Scripts\python.exe -m src.llm "Explain RAG in one sentence."
.\.venv\Scripts\python.exe -m src.ingest data/sample.pdf
.\.venv\Scripts\python.exe -m src.vector_store index data/sample.pdf
.\.venv\Scripts\python.exe -m src.vector_store search "What is supervised learning?" --limit 2
.\.venv\Scripts\python.exe -m src.baseline "What is supervised learning?"
.\.venv\Scripts\python.exe -m src.graph "What is supervised learning?"
```

`src.baseline` runs retrieval and generation for comparison. `src.graph` streams the corrective workflow and reports the final route, answer, and evidence.

## Evaluation

Run the automated tests and a targeted end-to-end evaluation from the repository root.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m eval.run --case cross-page-synthesis --case multipart-with-preface
```

[The evaluation fixture](eval/questions.json) contains 32 cases covering direct PDF questions, cross-page reasoning, multipart prompts, missing information, web fallback, and conflicting instructions. The evaluator builds a fresh index and compares the retrieval-and-generation baseline, the first corrective draft, and the verified CRAG answer. Reports track route, retrieval coverage, expected answer terms, valid citation IDs, expected pages, and latency. Expected-term checks are regression signals. Review the actual answers and evidence to judge grounding.

Run `python -m eval.run` for all offline cases. Use `--web` with a configured Tavily key to include live web cases. For custom evaluation, pass `--questions` and one or more `--pdf` arguments. In a multi-file case, declare citation expectations with `filename` and `page` entries under `cited_pdf_pages`. Use `--output` to write a JSON report and put reports containing private material under `results/private/`.

### Measured results

| Evaluation | Result |
| --- | --- |
| [Cross-page and multipart comparison](results/cross-page-multipart.json) | Two reproduced failures passed after correction. The cross-page prerequisite answer cited pages 1 and 6. The multipart case preserved both supported answers and flagged the missing detail. A third case passed before and after the changes. |
| [Multipart smoke test](results/quality-smoke.json) | Verified CRAG passed the expected answer-term and page checks on three cases. This local CPU run averaged about 312 seconds per prompt for verified CRAG and 54 seconds for the baseline. Manual review found one overstatement about what feature scaling guarantees. |

Treat these numbers as fixture-specific regression results.

## Docker

Run the stack from the repository root with Docker and Compose available.

```sh
docker compose up --build -d
docker compose ps -a
```

Open [localhost:8502](http://localhost:8502). Compose starts Ollama, waits for it to become reachable, and pulls the models into a named volume before starting Streamlit. Ollama stays on the Compose network. Streamlit binds to the host loopback address. Set `CRAG_PORT` to choose a different port. Use `docker compose down` to stop the services while keeping downloaded model weights.

The app image runs as a non-root user and exposes a Streamlit health check. Its build context excludes credentials and user documents. On Docker Desktop, you can also run only the app container against Ollama on your machine.

```powershell
docker build -t crag-app .
docker run --rm --name crag-preview -p 127.0.0.1:8502:8501 -e OLLAMA_BASE_URL=http://host.docker.internal:11434 crag-app
```

The standalone app image was smoke-tested with a real PDF upload, local Ollama, and citation rendering. The full Compose configuration was validated separately. For a public deployment, put HTTPS and access controls at the app entry point, set resource limits for uploads and requests, and keep Ollama private.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Ollama connection or missing-model error | Start Ollama, run `ollama list`, and check both configured model tags and `OLLAMA_BASE_URL`. |
| Chat opens with an empty library | Upload a PDF and click **Index PDF** in that browser session. CLI indexing fills the separate persistent collection. |
| The Compose app is still waiting | Run `docker compose ps -a` and `docker compose logs models` to see whether the model downloads have completed. |

## Limitations

- Image-only scanned PDFs need OCR first. Complex page layouts can affect extracted text.
- The grader and verifier use the same configured chat model with different prompts. They can reject a supported answer or miss an unsupported claim. One longer-PDF stress test retrieved both pages needed for an inference and still returned a refusal.
- Multipart questions run sequentially and can take several minutes on CPU. Browser libraries and conversation display are scoped to the current session. Each new question is evaluated independently of the displayed chat history.
- The multipart parser recognizes common lists and question patterns. Use numbered or bulleted lists for distinct requests.

## Repository map

| Path | Responsibility |
| --- | --- |
| [`app.py`](app.py) | Streamlit upload, session index, chat, and source rendering |
| [`src/ingest.py`](src/ingest.py) and [`src/vector_store.py`](src/vector_store.py) | Page extraction, chunking, embeddings, and retrieval |
| [`src/graph.py`](src/graph.py) and [`src/multipart.py`](src/multipart.py) | Graph routing, retry policy, and multipart answer assembly |
| [`src/grader.py`](src/grader.py), [`src/baseline.py`](src/baseline.py), and [`src/verify.py`](src/verify.py) | Evidence selection, answer generation, and grounding |
| [`src/llm.py`](src/llm.py), [`src/config.py`](src/config.py), and [`src/web_search.py`](src/web_search.py) | Model client, settings, and optional web search |
| [`eval/`](eval/) and [`tests/`](tests/) | Evaluation runner, fixtures, and automated regression tests |
| [`Dockerfile`](Dockerfile) and [`compose.yaml`](compose.yaml) | Container build and local service orchestration |
