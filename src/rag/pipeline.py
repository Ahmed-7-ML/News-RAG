from functools import lru_cache
import numpy as np

from src.config.config import get_settings
from src.data.loader import load_news
from src.embedding.build_embedding import build_embeddings
from src.rag.llm import generate
from src.rag.prompt import build_prompt, format_relevant_data
from src.rag.retriever import retrieve
from src.schemas.news import NewsArticle
from src.schemas.rag import RAGRequest, RAGResponse


@lru_cache
def get_news_data() -> list[NewsArticle]:  # NEWS_DATA in the notebook
    return load_news(get_settings().data_path)


@lru_cache
def get_embeddings() -> np.ndarray:  # EMBEDDINGS in the notebook
    return build_embeddings()  # loads the .npy file, or builds it if it's missing


def query_news(indices: list[int]) -> list[NewsArticle]:
    news = get_news_data()
    return [news[i] for i in indices]


# Exercise 1
def get_relevant_data(query: str, top_k: int = 5) -> list[NewsArticle]:
    return query_news(retrieve(query, get_embeddings(), top_k))


def generate_final_prompt(req: RAGRequest) -> tuple[str, list[NewsArticle]]:
    if not req.use_rag:
        return req.query, []
    sources = get_relevant_data(req.query, req.top_k)
    return build_prompt(req.query, format_relevant_data(sources), req.prompt_template), sources


def llm_call(req: RAGRequest) -> RAGResponse:
    prompt, sources = generate_final_prompt(req)
    return RAGResponse(answer=generate(prompt), prompt=prompt, sources=sources)
