# Folio • Local document intelligence

![Folio compare view](ScreenShots/folio-compare.png)

## Windows verification

The offline TF-IDF/extractive mode was tested on Windows with sample documents and a scanned PDF.

On 100 synthetic questions: answer correctness 85%, citation accuracy 81.82%, recall@5 84.09%, abstention accuracy 91.67%, and median engine time about 0.27 ms. These fixture-based figures do not establish real-world performance.

pytest: 32 passed, 1 failed and 2 skipped. Windows Security blocked the publisher-unverified FAISS DLL on this machine; the native FAISS path was not verified here.

## Overview

Upload PDF or UTF-8 text files, select the sources to search, and inspect the physical page behind each result. Folio runs on one computer. No sign-up, hosted model, CDN, package manager or internet connection is required at runtime with the core dependencies present.

## Updating an existing Windows copy

Stop the running local server. Back up the existing project, including its `data` directory. Extract the new ZIP into a separate staging folder. Copy the source files inside its `document-intelligence` directory over the same relative paths in the existing project. Keep your existing `data`, `.venv`, configuration and `node_modules`. Avoid a mirror or clean operation. No database migration, reset or re-upload is needed. Restart the server and refresh the browser. Keep the Windows screenshot separate.

## Windows quick start

1. Clone or download the repository into a folder, then replace the example path below with your actual project path.
2. Open PowerShell in that directory and run the checks below. If you use a virtual environment, activate your existing environment first. The included batch launcher also recognizes a project-local `.venv`.

```powershell
Set-Location 'C:\Projects\Folio\document-intelligence'
python run.py --check
python run.py
```

3. Open [http://127.0.0.1:8765](http://127.0.0.1:8765). Keep the terminal open. Press Ctrl+C there to stop. You can also double-click `start.cmd` to run the server. If PowerShell scripts are enabled, `.\Check-Prerequisites.ps1` lists optional tools. All scripts use existing software only.
4. If a prerequisite is missing, stop and review the list below. The ZIP contains source code and manifests, no Python distribution, installed libraries, images for Docker, language models, or installer. Nothing auto-installs or fetches a model.

### Required and optional components

| Component | Purpose |
| --- | --- |
| Python 3.12 with packages in `requirements.txt` | FastAPI, Uvicorn, multipart uploads, PyMuPDF, NumPy, scikit-learn, Pydantic. The manifest records the tested versions. SQLite comes with standard Python. |
| Tesseract with English language data | Needed for image-only scans. Text extraction still works without it. |
| httpx | Runs the API tests with Python's built-in unittest runner. |
| pytest | Alternative test runner. See `requirements-test.txt`. |
| React and ReactDOM 18.3.1 | Optional local UMD renderer, detected at startup under `node_modules` using the layout in `package.json`. The same components use the built-in browser DOM adapter otherwise. No frontend build required. |
| psycopg 3 and a local PostgreSQL server | Optional database via `requirements-postgres.txt`. Compose configuration below. |
| Local Ollama server and an existing local model | Optional cited claim generation in Ask mode. Defaults to extractive retrieval. |

## Try it in two minutes

- Click **Try sample documents**. Two fictional, two-page course briefs are created locally. Click the send arrow. Compare should show **12 October** and **18 March**, both on page 2. Click a source badge to open the original page and highlighted extracted text.
- Choose **Ask** and enter `What is the report price?` to see an unavailable answer. Then ask `How many words should the report contain?`.
- Select **Summarize** for the key passages from each file. Use **Practice** to turn key passages into fill-in-the-blank questions. Expand each question to reveal its answer. Select 1–8 items per source. Short documents may yield fewer.
- Upload your own files using the sidebar or drag and drop. A new batch starts a new conversation with just those documents selected. Use the checkboxes to change scope. The filename opens page 1. On mobile, open the menu at upper left.
- Compare accepts two or more files. Leave the topic empty for a side-by-side overview or type a topic such as `report deadline`. Exact shared passages and differing numerical values are flagged when present. A missing match in one source is shown separately.
- Return to saved threads from **Conversations**. Each turn retains its document selection. Ask self-contained questions. The history persists, but the retriever does not resolve references such as “what about it?” across turns.

## Extraction and citations

Physical PDF pages are numbered from 1 in file order, including blank and cover pages. A printed page label can differ. Text files use form-feed characters as page boundaries and otherwise count as one page. Citations include the source ID, filename, page number, method and whitespace-normalized excerpt. Preview uses a rendered PNG of the original PDF page, with extracted text below. OCR may misread digits and columns. Check the original before relying on a result.

Tesseract runs via stdin/stdout with a 35-second timeout per page. Automatic OCR checks pages without usable text and image pages with little text. For mixed scans, select **Force OCR on next upload**. If recognition fails, existing text is retained where possible. Inspect extraction notes in the sidebar. Completely unreadable files are rejected.

The server, OCR process and preflight share one resolver. The first choice is an explicit `TESSERACT_CMD` (invalid overrides are reported missing). Next comes PATH. On Windows it then checks per-user `%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe`, `%LOCALAPPDATA%\Tesseract-OCR\tesseract.exe`, corresponding Tesseract folders, WinGet Links and Program Files. If LOCALAPPDATA is unavailable it derives the local folder from USERPROFILE. No machine or user PATH changes are made. Run `python run.py --check` to see the detected executable. For a portable copy, specify the executable directly before launching in the same shell. Use languages for which you already have trained data.

```powershell
$env:TESSERACT_CMD = 'C:\Program Files\Tesseract-OCR\tesseract.exe'
$env:OCR_LANG = 'eng'
python run.py
```

Limits per batch are 8 files, 15 MiB per file and 50 MiB total HTTP request including multipart overhead. Each file is limited to 100 pages and 800,000 extracted characters. A query supports up to 8 files, 1.6 million characters and 50,000 passages. Uploads are atomic. Unlock encrypted PDFs first. OCR on long scans may take several minutes.

## Retrieval and generation

**Default** • TF-IDF retrieval and offline extractive answers. No model is used. **Optional** • FAISS retrieval with a local feature hash or Ollama embeddings, with separately selectable Ollama generation. The footer shows the configuration. Each new answer records the backend actually used. Old history remains readable.

| PowerShell setting | Effect |
| --- | --- |
| `$env:FOLIO_RETRIEVER='tfidf'` | Sparse word vectors with cosine ranking, the default. |
| `$env:FOLIO_RETRIEVER='faiss'` | Native CPU `IndexFlatIP` over normalized float32 vectors. Without an embedding tag this uses a 1,024-dimensional signed word hash, which is lexical. |
| `$env:FOLIO_EMBED_MODEL='YOUR_LOCAL_EMBED_TAG'` | With FAISS, use the local Ollama batch embedding endpoint for passages and queries. |
| `$env:FOLIO_MIN_COSINE='0.50'` | Semantic minimum cosine similarity in [0,1]. This starting point needs calibration for each embedding model. |
| `$env:FOLIO_OLLAMA_MODEL='YOUR_LOCAL_CHAT_TAG'` | Generate cited claims from the top five Ask results. Works with either retriever. |

Use exact locally available tags from `ollama list`. For example, a locally installed `nomic-embed-text` embedding model and `llama3.2:3b` instruction model could be tried. These are examples, not tested recommendations. They serve different roles. Do not use a cloud-backed tag. Keep Ollama in local-only mode. Folio only calls loopback `127.0.0.1:11434`, bypasses proxies, rejects redirects, and has no model pull endpoint. Generation needs `POST /api/generate` with nonstreaming JSON format support. Embeddings need `POST /api/embed` with array input and an `embeddings` array response. The Python Ollama package is unnecessary.

### Optional setup on Windows

Stop Folio before changing settings. Use the Python interpreter associated with the working environment. If the project uses `.venv`, activate it or substitute `.\.venv\Scripts\python.exe` for `python` below. No script installs packages automatically.

- Check `python run.py --check` and `python -m pip show faiss-cpu`. The first command imports FAISS when requested, but does not verify an Ollama server or model. Python reports the resolved Tesseract executable.
- FAISS requires a compatible native CPU wheel for your Python, architecture and NumPy. See `requirements-faiss.txt`. The core versions record this Linux test environment. Keep a working Windows environment intact. If you decide to provision a separate environment later, the manifests are pip requirements files. With already supplied compatible wheels, the offline installation form is `python -m pip install --no-index --find-links C:\wheelhouse -r requirements-faiss.txt`. This command changes that environment. Run it only if you intend to install the dependencies. The optional FAISS and database versions have not been validated here.
- Use the settings below only when both models already exist and the local Ollama service is running. Omit both model settings for native FAISS hash search with offline extractive answers.

```powershell
$env:FOLIO_RETRIEVER = 'faiss'
$env:FOLIO_EMBED_MODEL = 'YOUR_LOCAL_EMBED_TAG'
$env:FOLIO_OLLAMA_MODEL = 'YOUR_LOCAL_CHAT_TAG'
python run.py --check
python run.py
```

To reset to offline defaults in this shell, stop Folio and run:

```powershell
Remove-Item Env:FOLIO_EMBED_MODEL,Env:FOLIO_OLLAMA_MODEL,Env:FOLIO_RETRIEVER,Env:FOLIO_MIN_COSINE -ErrorAction SilentlyContinue
python run.py
```

### What happens during a query

1. Each passage carries its document ID, physical page, extraction method and original whitespace-normalized text. Pages never merge. SQLite or PostgreSQL saves text and original documents. The two most recent selection indexes live in process memory. Indexes rebuild after restart. One FAISS selection has a 256 MiB vector cap, excluding temporary buffers and the sparse fallback. Indexing sends passage batches of up to 32 to the configured local encoder.
2. The application merges results across the selected files. Each FAISS shard has its own row map. Lexical retrieval ignores question framing, keeps content words and numbers, and normalizes examples like "Unit IV", "Unit 4" and "4th unit". For unit questions, a matching unit and requested attributes must occur in the same passage, even with semantic retrieval. Generic wording alone cannot select an unrelated unit. If the scan misreads a number, or the heading and the relevant body are far apart, inspect the page. No fuzzy remapping of unit numbers is attempted.
3. Ask sends up to five admitted passages to the configured generator in one call. The model writes short claims with evidence IDs and verbatim supporting excerpts. Folio checks the JSON shape, IDs, exact substrings and numeric support, then resolves the source and physical page from the server's retrieval rows. Each claim's citation opens the page. This checks provenance and some errors. It cannot guarantee that a paraphrase follows logically from the excerpt. A valid empty claim list means an abstention. Without evidence Folio skips generation.
4. In the interactive app a missing FAISS library or failed encoder gives an explicit TF-IDF fallback notice. If a configured generator fails or returns invalid references, the result is labelled `extractive-fallback` and shows passages. A valid model abstention remains unanswered. Restart after restoring a failed encoder because an index fallback may be cached.
5. Summaries use TF-IDF centrality and duplicate suppression. Practice creates fill-in-the-blank prompts. Compare aligns passages per file and flags shared wording and numeric differences. Compare and Practice use the selected retriever for a topic, and deterministic summaries when the topic is blank. Generation is confined to Ask.

## Reproducible 100-question evaluation

See [benchmark/README.md](benchmark/README.md) for fixtures, scoring, and limitations. [The included baseline](benchmark/results/tfidf.json) is an actual offline TF-IDF run with 100 case-level traces. The runner uses the same Ask engine as the web application. It never opens the user's database. It stops on a requested backend failure and never reports a silent fallback as an integration result.

```powershell
python -m benchmark.run --output benchmark/runs/offline.json
python -m benchmark.run --retriever faiss --output benchmark/runs/hash.json
python -m benchmark.run --retriever faiss --embedding YOUR_LOCAL_EMBED_TAG --model YOUR_LOCAL_CHAT_TAG --output benchmark/runs/rag.json
```

Use a new output filename each time. Only the first command requires just the core packages. A standalone generation comparison can use `--model YOUR_LOCAL_CHAT_TAG` with the default TF-IDF retriever.

## Storage and privacy

The default file is `data/folio.sqlite3`. No database is included. Stop the server before copying it for backup. Data is stored in plain form. Use a private folder. Anyone with access to this machine's local service can read documents. This is a single-user application with no login. Keep it on loopback, use trusted files and do not expose the port. Removing a document deletes its original, extracted pages and any turns referencing it, including comparisons. Removing a thread leaves documents intact. Deletion does not securely erase backups or database free space.

### Optional PostgreSQL and Docker

Use a separate, empty local database. Set `FOLIO_DATABASE_URL` before launch. The schema is created automatically. Switching storage does not migrate existing records. Only loopback hosts without URL query parameters are accepted.

```powershell
$env:FOLIO_DATABASE_URL = 'postgresql://folio:YOUR_URL_ENCODED_PASSWORD@127.0.0.1:55432/folio'
python run.py
```

`compose.yaml` defines only a local PostgreSQL 16 service on 127.0.0.1 port 55432 with a persistent volume. The app runs on the host so it can use the host OCR executable. Compose is optional. It requires Docker Compose v2, a pre-existing `postgres:16` image and the `FOLIO_DB_PASSWORD` environment variable. Pulls are disabled. Start the service only if you choose to use it, using `docker compose up -d --pull never db`. Wait for healthy status, then use the matching password in the URL. Stop with `docker compose stop db`. Remove `FOLIO_DATABASE_URL` to return to SQLite.

## Tests

From the project directory with existing dependencies:

```powershell
python -m unittest discover -v
# Alternative if pytest is available
python -m pytest -q
# Optional UI logic and real loopback HTTP check, requires Node 20+
python tests/ui_smoke.py
```

Tests use temporary SQLite databases and synthetic PDFs. The real image-only test skips when Tesseract is missing. The Node test uses a minimal DOM test double, exercises UI handlers and starts a temporary local server. It does not test browser layout or React rendering. It stops the server on exit.

### What was actually tested

- Python unittest and the Node smoke test ran on Linux using a temporary database. Real Tesseract 5.5.0 and synthetic image-only PDFs exercised OCR, including a natural Unit IV question. Windows per-user discovery uses simulated paths and a patched platform check. PowerShell and Windows execution were unavailable here.
- `tests/test_rag.py` labels the NumPy index substitute, mocked HTTP results and simulated Windows path checks. These cover routing, scope, citations, unsupported questions, fallback visibility and strict failure. They do not exercise native FAISS or actual model inference.
- The native hash integration runs automatically with `faiss-cpu`. To exercise local inference, set the model tags as above, start your existing local Ollama service, set `$env:FOLIO_LIVE_TESTS='1'` and run `python -m unittest tests.test_rag.RealIntegrations -v`. The embedding test needs both FAISS and an embedding model. The generation test needs a chat model. Read the skipped-test messages. Neither live service was available for this release.
- The optional React renderer, visual browser layout, PostgreSQL, Docker Compose and pytest runner were not tested in this environment. No installed dependencies, application data, screenshots or model files are shipped.

## Code map

| Path | Responsibility |
| --- | --- |
| `app/main.py` | HTTP routes, input validation, local request guard and selection cache |
| `app/documents.py` | PDF and TXT extraction, OCR, page previews and sample documents |
| `app/engine.py` | Sparse vector store, retrieval, comparisons, quiz generation and answer orchestration |
| `app/retrieval.py` | Native FAISS shards, feature hashing and dense search |
| `app/local_ai.py` | Loopback model requests and claim validation |
| `app/ocr.py` | Portable Tesseract discovery |
| `benchmark/` | Static fixtures, evaluation, scoring details and baseline results |
| `app/storage.py` | SQLite/PostgreSQL transactions and conversation persistence |
| `web/` | Browser components, responsive styling and local artwork |
| `tests/` | API, OCR, grounding, persistence and UI logic tests |

API schema is available at `/openapi.json`. Upload uses multipart `files` fields on `POST /api/upload`. Submit JSON such as `{"documents":["ID_FROM_UPLOAD"],"mode":"ask","question":"What is the deadline?"}` to `POST /api/query`. Reuse the returned `thread` value for later turns. Use `GET /api/pages/{doc}/{num}` for the original evidence text and append `?image=true` for a PDF page preview.
