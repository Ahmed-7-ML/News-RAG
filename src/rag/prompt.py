from typing import Optional
from src.schemas.news import NewsArticle

DEFAULT_PROMPT = (
    "Answer the user query below. There will be provided additional information for you to compose your answer. "
    "The relevant information provided is from 2024 and it should be added as your overall knowledge to answer "
    "the query, you should not rely only on this information to answer the query, but add it to your overall "
    "knowledge.\n"
    "Query: {query}\n"
    "2024 News: {documents}"
)


def format_relevant_data(relevant_data: list[NewsArticle]) -> str:
    """One block per article: title, description, date and URL."""
    return "\n".join(
        f"Title: {d.title}, Description: {d.description}, Published at: {d.published_at}\nURL: {d.url}"
        for d in relevant_data
    )


def build_prompt(query: str, documents: str, template: Optional[str] = None) -> str:
    return (template or DEFAULT_PROMPT).replace("{query}", query).replace("{documents}", documents)
