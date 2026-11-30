"""Central configuration. Every value can be overridden via env vars or a .env file."""
from functools import lru_cache
from pathlib import Path
# from typing import Literal, Optional

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[2]

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file='.env', env_file_encoding='utf-8', extra='ignore')
    app_name: str = "News RAG"
    
    # Data Paths
    data_path: Path = BASE_DIR / "data" / "news_data.csv"
    # embedding_path: Path = BASE_DIR / "data"/ "embeddings.npy"
    doc_max_chars: int = 493

    # Embeddings: "local" = sentence-transformers
    embedding_model: str = "BAAI/bge-base-en-v1.5"

    # LLM (Groq API)
    groq_api_key: SecretStr = SecretStr("")
    llm_model: str = "Qwen/Qwen3.5-9B"
    llm_max_tokens: int = 500
    llm_timeout: int = 60

@lru_cache
def get_settings() -> Settings:
    return Settings()
