# 📰 News RAG

A Retrieval-Augmented Generation (RAG) application over 2024 news headlines. It compares answers **with RAG** (grounded in retrieved news articles) vs **without RAG** (LLM alone), using Groq LLM and HuggingFace sentence-transformers embeddings.

## Features

- **Streamlit UI** (`app.py`) — side-by-side comparison of RAG vs non-RAG answers
- **FastAPI REST API** (`src/api/main.py`) — `/health`, `/retrieve`, `/chat` endpoints
- **Semantic retrieval** — cosine similarity over sentence-transformers embeddings
- **Configurable** — prompt template, top-k, LLM model, embedding model via `.env`
- **Docker-ready** — multi-expose (7860 UI + 8000 API), HF Spaces compatible

## Project Structure

```
Project/
├── app.py                      # Streamlit UI (run: streamlit run app.py)
├── Dockerfile                  # Container definition (HF Spaces / docker)
├── pyproject.toml              # Python project metadata
├── .env                        # Environment variables (API keys, models)
├── .gitignore
├── .dockerignore
├── data/
│   └── news_data.csv           # 2024 news headlines dataset
└── src/
    ├── __init__.py
    ├── api/
    │   ├── __init__.py
    │   └── main.py             # FastAPI app
    ├── config/
    │   ├── __init__.py
    │   └── config.py           # Pydantic settings (.env-driven)
    ├── data/
    │   ├── __init__.py
    │   └── loader.py           # CSV loading + date cleaning
    ├── embedding/
    │   ├── __init__.py
    │   └── build_embedding.py  # Sentence-transformers embeddings
    ├── rag/
    │   ├── __init__.py
    │   ├── pipeline.py         # RAG orchestration
    │   ├── llm.py              # Groq chat completion
    │   ├── prompt.py           # Prompt template + formatting
    │   └── retriever.py        # Cosine-similarity top-k retrieval
    └── schemas/
        ├── __init__.py
        ├── news.py             # NewsArticle pydantic model
        └── rag.py              # RAGRequest / RAGResponse pydantic models
```

## Quick Start

### 1. Create a virtual environment

```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -e .
```

> The project uses `pyproject.toml`. Install with `-e .` for an editable install.  
> If you prefer a requirements file, generate one:
> ```bash
> pip freeze > requirements.txt
> ```

### 3. Configure environment

Edit the `.env` file and add your **Groq API key**:

```env
GROQ_API_KEY='your_groq_api_key_here'
LLM_MODEL='Qwen/Qwen3.5-9B'
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
```

Get a free API key at [https://console.groq.com](https://console.groq.com).

### 4. Run the Streamlit UI

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

### 5. Run the FastAPI API

```bash
uvicorn src.api.main:app --reload
```

API docs: http://localhost:8000/docs  
Health check: http://localhost:8000/health

## Available Endpoints (FastAPI)

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | API status + document count |
| POST | `/retrieve` | Retrieve top-k relevant news articles |
| POST | `/chat` | Get RAG answer (with or without retrieval) |

### Example `/chat` request body

```json
{
  "query": "How is global warming progressing in 2024?",
  "top_k": 5,
  "use_rag": true,
  "prompt_template": null
}
```

## Build Embeddings Manually (optional)

Embeddings are built automatically on first run. To build them ahead of time:

```bash
python -m src.embedding.build_embedding
```

Use `--force` to rebuild:

```bash
python -m src.embedding.build_embedding --force
```

## Run with Docker

### Build the image

```bash
docker build -t news-rag .
```

### Run the container

```bash
docker run --rm -p 7860:7860 -p 8000:8000 --env-file .env news-rag
```

- Streamlit UI: http://localhost:7860
- FastAPI docs: http://localhost:8000/docs

## Hugging Face Spaces (Docker SDK)

1. Create a new Space on [Hugging Face](https://huggingface.co/spaces) with SDK **Docker**.
2. Add secret `GROQ_API_KEY` in Settings → Secrets.
3. Push your code:

```bash
git remote add space https://huggingface.co/spaces/<your-username>/<your-space>
git push space main
```

The container exposes ports 7860 (UI) and 8000 (API). HF Spaces will route traffic to port 7860.

## Configuration Reference

| Variable | Default | Description |
|----------|---------|-------------|
| `GROQ_API_KEY` | (required) | Groq API key |
| `LLM_MODEL` | `Qwen/Qwen3.5-9B` | Groq chat model |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Sentence-transformers embedding model |

## Requirements

- Python >= 3.12
- Groq API key (free tier available)

### Key dependencies

- `fastapi`, `uvicorn` — REST API
- `streamlit` — Web UI
- `groq` — LLM client
- `sentence-transformers` — Embeddings
- `pydantic`, `pydantic-settings` — Configuration & schemas
- `numpy` — Vector math
- `python-dateutil` — Date parsing

## License

This project is part of the RAG - Coursera Module 1 coursework.
