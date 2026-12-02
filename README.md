# HR Policy RAG Bot

A strict, evidence-grounded HR policy assistant. It only answers using the 5–6 policy PDFs placed in `data/policies`.

## Features

- PyMuPDF PDF parsing with page and section metadata
- Content-aware section chunking with 10–15% overlap
- FAISS dense vector search
- BM25 keyword search with reciprocal-rank-fusion
- Similarity threshold and explicit unavailable-policy response
- FastAPI API and responsive plain HTML/CSS/JavaScript UI
- Optional OpenAI or Azure OpenAI answer generation

## Setup

1. Install Python 3.10 or later.
2. Create and activate a virtual environment.
3. Run `pip install -r requirements.txt`.
4. Copy `.env.example` to `.env`.
5. Place 5–6 HR PDF files in `data/policies`.
6. Build the index: `python -m app.indexer`
7. Start the app: `python -m app.main`

Open `http://127.0.0.1:8000`.

## LLM modes

Set `LLM_PROVIDER=none` to use extractive answers directly from policy passages. Set `LLM_PROVIDER=openai` or `azure_openai` to generate a concise answer only from supplied passages. No answer is generated when evidence fails the relevance threshold.

## API

- `GET /api/health`
- `POST /api/ask` — JSON body `{"question":"..."}`
- `POST /api/ask/stream` — JSON body `{"question":"..."}`; streams answer events using Server-Sent Events (`metadata`, `token`, `usage`, and `done`)
- `POST /api/reindex`

Each policy question writes a human-readable retrieval report and answer summary to the server terminal. Reports include ranked chunks, vector/BM25 ranks and scores, filter decisions, selected chunks, source metadata, full chunk text, timings, and token usage. On supported terminals, green marks chunks selected for the answer and passed checks, yellow marks retrieved-but-unused chunks, red marks failed or rejected checks, cyan marks retrieval details, blue marks source/score data, and purple marks answer/token details. Colors are automatically omitted when output is redirected, `NO_COLOR` is set, or the terminal does not support color. Since logs contain the question and indexed policy text, treat and retain them as internal data.
