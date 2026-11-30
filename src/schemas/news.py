from pydantic import BaseModel

class NewsArticle(BaseModel):
    guid: str
    title: str
    description: str = ""
    venue: str = ""
    url: str
    published_at: str
    updated_at: str = ""
