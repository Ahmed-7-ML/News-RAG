"""Turn text into vectors with a HuggingFace model, and save/load the document vectors.

Build them once:   python -m src.embedding.build_embedding
(They are also built automatically the first time the app starts, if the file is missing.)
"""
import sys
from functools import lru_cache

import numpy as np

from src.config.config import get_settings
from src.data.loader import article_to_text, load_news


@lru_cache
def get_model():
    # imported here so tests don't need it
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(get_settings().embedding_model)


def embed_texts(texts: list[str]) -> np.ndarray:
    """Return normalized vectors, shape (len(texts), dim). Normalized => dot product = cosine similarity."""
    vectors = get_model().encode(texts, batch_size=32, normalize_embeddings=True)
    return np.asarray(vectors, dtype=np.float32)


def build_embeddings(force: bool = False) -> np.ndarray:
    s = get_settings()
    if s.embeddings_path.exists() and not force:
        return np.load(s.embeddings_path)
    articles = load_news(s.data_path)
    print(f"Embedding {len(articles)} articles with {s.embedding_model} ...")
    vectors = embed_texts([article_to_text(a, s.doc_max_chars)
                          for a in articles])
    np.save(s.embeddings_path, vectors)
    print(f"Saved {vectors.shape} to {s.embeddings_path}")
    return vectors


if __name__ == "__main__":
    build_embeddings(force="--force" in sys.argv)
