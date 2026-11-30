"""
Load & Clean News Artciles Data.
"""
import csv
from pathlib import Path
from dateutil import parser as date_parser
from schemas.news import NewsArticle

def format_date(date_string: str) -> str:
    """
        '2024-04-25 18:24:04+00' -> '2024-04-25'
    """
    if not date_string:
        return ""
    return date_parser.parse(date_string).strftime("%Y-%m-%d")

def load_news(path: Path) -> list[NewsArticle]:
    """
        Read the CSV File Path Return Cleaned File
    """
    articles: list[NewsArticle] = []
    with open(path, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            row['published_at'] = format_date(row.get('published_at', ''))
            row['updated_at'] = format_date(row.get('updated_at', ''))
            articles.append(NewsArticle(**row))
        return articles

def articles_to_text(article: NewsArticle, max_chars: int = 493) -> str:
    """
        Text that gets embedded for each article (title + description, truncated)
    """
    parts = [article.title, article.description]
    return " ".join(p for p in parts if p).strip()[:max_chars]
