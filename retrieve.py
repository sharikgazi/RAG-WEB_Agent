from typing import Dict, List

import math

from config import EMBEDDING_MODEL, client


def create_query_embedding(query: str) -> List[float]:
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=query,
    )
    return response.data[0].embedding


def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    norm_a = math.sqrt(sum(a * a for a in vec1))
    norm_b = math.sqrt(sum(b * b for b in vec2))
    if norm_a == 0 or norm_b == 0:
        return 0
    return dot_product / (norm_a * norm_b)


def retrieve_chunks(
    query: str,
    vector_store: List[Dict],
    top_k: int = 4,
) -> List[Dict]:
    if not vector_store:
        return []

    query_embedding = create_query_embedding(query)
    scored_chunks = []

    for item in vector_store:
        score = cosine_similarity(query_embedding, item["embedding"])
        scored_chunks.append({**item, "score": score})

    ranked_chunks = sorted(scored_chunks, key=lambda x: x["score"], reverse=True)
    return ranked_chunks[:top_k]
