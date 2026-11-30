from typing import Optional
from pydantic import BaseModel, Field, field_validator
from src.schemas.news import NewsArticle

class RAGRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(5, ge=1, le=20)
    use_rag: bool = True
    # must contain {query} and {documents}
    prompt_template: Optional[str] = None

    @field_validator("prompt_template")
    @classmethod
    def check_template(cls, v):
        if v is None or not v.strip():
            return None
        if "{query}" not in v or "{documents}" not in v:
            raise ValueError("prompt_template must contain {query} and {documents}")
        return v

class RAGResponse(BaseModel):
    answer: str
    prompt: str
    sources: list[NewsArticle] = []
