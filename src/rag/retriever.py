import numpy as np
from src.embedding.build_embedding import embed_texts

def retrieve(query: str, embeddings: np.ndarray, top_k: int = 5) -> list[int]:
    """Indices of the top_k documents most similar to the query."""
    query_vector = embed_texts([query])[0]
    # cosine similarity (vectors are normalized)
    scores = embeddings @ query_vector
    return np.argsort(-scores)[:top_k].tolist()
