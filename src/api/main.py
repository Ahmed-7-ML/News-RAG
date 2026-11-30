"""Optional REST API around the same pipeline.   Run: uvicorn src.api.main:app --reload"""
from fastapi import FastAPI, HTTPException

from src.rag import pipeline
from src.rag.llm import LLMError
from src.schemas.news import NewsArticle
from src.schemas.rag import RAGRequest, RAGResponse

app = FastAPI(title="News RAG API")


@app.get("/health")
def health():
    return {"status": "ok", "n_documents": len(pipeline.get_news_data())}


@app.post("/retrieve", response_model=list[NewsArticle])
def retrieve_documents(req: RAGRequest):
    return pipeline.get_relevant_data(req.query, req.top_k)


@app.post("/chat", response_model=RAGResponse)
def chat(req: RAGRequest):
    try:
        return pipeline.llm_call(req)
    except LLMError as e:
        raise HTTPException(status_code=502, detail=str(e))
