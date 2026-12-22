# Academic Rules Assistant

Question-answering portal for the KL University Y25 B.Tech (Artificial Intelligence and Data Science) academic regulations. Every answer is grounded strictly in `data/KLH_Document.pdf`, cites section names and printed page numbers from chunk metadata, and displays the cited PDF page alongside the exact passage used.

## Architecture

- Backend: Python 3.11, FastAPI, Uvicorn (`app/main.py`)
- Frontend: Static HTML, CSS, and plain JavaScript (`web/`) with no build step
- PDF parsing: PyMuPDF for layout-ordered text and page PNGs, `pdfplumber` for multi-column text tables
- Rasterized tables: Gemini vision extraction (`app/ingest.py`), cached in `data/cache/` and saved in `data/tables/`
- Retrieval: Hybrid search combining local `BAAI/bge-small-en-v1.5` ONNX embeddings via `fastembed` in ChromaDB (top 12) and `rank_bm25` (top 12), merged with Reciprocal Rank Fusion (top 8) plus immediate same-section neighbour expansion (`app/retrieve.py`)
- Answering: Gemini (`LLM_MODEL`, default `gemini-3.5-flash-lite`) at `temperature=0` returning structured JSON validated against retrieved chunk IDs (`app/answer.py`)

See [DESIGN_NOTE.md](DESIGN_NOTE.md) for chunking, retrieval, and prompt design details.

## Project Layout

```text
app/
  ingest.py        PDF parsing, vision table extraction, chunking, indexing
  retrieve.py      ChromaDB + BM25 hybrid search with RRF and neighbour expansion
  answer.py        Gemini JSON generation, chunk-ID checks, metadata citations
  main.py          FastAPI endpoints and static portal hosting
web/
  index.html       Single-screen Q&A and source-page layout
  styles.css       Palette, typography, responsive desktop/phone rules
  app.js           Safe DOM rendering, API calls, source/page switching
data/
  KLH_Document.pdf Source regulations (28 PDF pages, printed pp. 2-29)
  tables/          Verified Markdown extracted from image tables (PDF pp. 4, 15)
eval.py            Automated evaluation suite (main, unseen, reworded, conflicts)
DESIGN_NOTE.md     One-page design note
requirements.txt   Pinned Python dependencies
.env.example       Environment variable template
```

## Setup

Prerequisites: Python 3.11 and a Gemini API key from Google AI Studio.

1. Clone the repository and enter the folder:

```powershell
git clone https://github.com/djaysharma007/RAG-Academic-Rules-Assistant.git
cd RAG-Academic-Rules-Assistant
```

2. Create and activate a virtual environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

(On macOS/Linux: `python3.11 -m venv .venv && source .venv/bin/activate`.)

3. Install dependencies:

```powershell
pip install -r requirements.txt
```

4. Create `.env` from `.env.example` and add your Gemini API key:

```powershell
Copy-Item .env.example .env
```

Set `GEMINI_API_KEY` in `.env` (never commit `.env`). `LLM_MODEL` defaults to `gemini-3.5-flash-lite`.

5. Build the local vector and BM25 indexes (downloads the ONNX `BAAI/bge-small-en-v1.5` model into `data/cache/fastembed` on first run):

```powershell
python -m app.ingest
```

The verified table Markdown files in `data/tables/` (`page_4.md` and `page_15.md`) are reused automatically so repeated ingests do not spend Gemini quota. To re-run the Gemini vision extraction on those PDF pages, pass `--refresh-tables`:

```powershell
python -m app.ingest --refresh-tables
```

## Run the Demo Portal

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in a browser. The first startup loads the cached `BAAI/bge-small-en-v1.5` ONNX model into memory (a few seconds).

## Deploy on Render (Free Web Service, 512 MB RAM)

This repository includes `.python-version` (`3.11.9`) and `render.yaml` configured for Render's free Python web service:

1. Push the `render-deploy` branch to GitHub.
2. In Render, choose **New -> Blueprint** (to load `render.yaml`) or **New -> Web Service** connected to `djaysharma007/RAG-Academic-Rules-Assistant`:
   - **Branch:** `render-deploy`
   - **Runtime:** Python
   - **Plan:** Free (512 MB RAM)
   - **Build Command:** `pip install -r requirements.txt && python -m app.ingest`
   - **Start Command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
   - **Health Check Path:** `/api/health`
3. Add these environment variables in the Render dashboard (never commit them):
   - `PYTHON_VERSION`: `3.11.9`
   - `FASTEMBED_CACHE_PATH`: `data/cache/fastembed`
   - `GEMINI_API_KEY`: your Gemini API key
   - `LLM_MODEL`: `gemini-3.5-flash-lite` (or another Gemini model available on your key)

Running `python -m app.ingest` inside the build command builds `data/chroma/`, `data/bm25.pkl`, and `data/chunks.json` using the committed `data/tables/page_4.md` and `data/tables/page_15.md` files (no Gemini API calls during build) and caches the ONNX `BAAI/bge-small-en-v1.5` model inside `data/cache/fastembed` so it remains available at runtime. Keep a single Uvicorn worker (the default) to stay comfortably within 512 MB RAM.

## API Endpoints

- `POST /api/ask`: Accepts `{"question": "..."}` (1-500 characters). Returns `{answerable, answer, conflict_note, sources: [{section, printed_pages, pdf_pages, passage}]}`. Returns HTTP 503 with the busy retry message if the LLM fails after two retries with backoff.
- `GET /api/page/{pdf_page}`: Returns a cached PNG rendering of PDF page `1` to `28`.
- `GET /api/health`: Returns `{status, index_size, model, total_pages}`.

## Evaluation

Run the full evaluation suite (10 test queries, 8 unseen/out-of-scope checks, 6 reworded queries for queries 2, 7, and 9, and 3 document-conflict checks):

```powershell
python eval.py --suite all --delay 6.0
```

Subsets can be run with `--suite main`, `--suite unseen`, `--suite reworded`, `--suite conflicts`, or `--ids Q01 Q02`. Reports are saved under `data/cache/` (gitignored).

## Choices Beyond the PRD

- Verified vision table outputs (`data/tables/page_4.md` and `data/tables/page_15.md`) are committed while raw vision caches (`data/cache/`), rendered page PNGs (`data/cache/pages/`), ChromaDB (`data/chroma/`), `data/chunks.json`, `data/bm25.pkl`, `.env`, and the PRD are gitignored.
- PDF page 4 triggered Gemini's `RECITATION` filter on full-page verbatim Markdown transcription, so `app/ingest.py` clips single-image pages to the image bounding box and falls back to a cell-by-cell prompt (`Row -> Column = Value`) converted into Markdown.
- Standard grammatical stopwords (excluding negations and comparison prepositions) are removed before BM25 tokenization.
- The structured JSON schema orders an internal `checked_notes` field (stripped before returning to clients) ahead of `used_chunk_ids`, `conflict_note`, `answerable`, and `answer` so `gemini-3.5-flash-lite` checks passage details, numeric bounds, and conflicts before drafting its answer.
- Any accidental raw chunk ID references (such as `c007`) in model text are replaced server-side with `Section (p. X)` metadata.
- Sources that cross a page break show page-switcher buttons (`p. 21 (PDF 20)`, `p. 22 (PDF 21)`) in the source panel.
- `GET /api/health` includes `total_pages` in addition to `index_size` and `model`.
- Rendered PDF pages for `GET /api/page/{pdf_page}` are generated lazily at 150 DPI and cached on disk under `data/cache/pages/`.
