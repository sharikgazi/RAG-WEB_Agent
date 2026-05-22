from typing import Dict, List


def extract_citations(retrieved_chunks: List[Dict]) -> List[Dict]:
    citations = []
    for index, chunk in enumerate(retrieved_chunks, start=1):
        citations.append({
            "source_id": index,
            "text": chunk["text"][:200],
            "source": chunk.get("source", "unknown"),
            "doc_id": chunk.get("doc_id", "unknown"),
            "score": round(chunk.get("score", 0.0), 4),
        })
    return citations


def format_citations(citations: List[Dict]) -> str:
    if not citations:
        return "No citations available."

    formatted = []
    for citation in citations:
        formatted.append(
            f"[Source {citation['source_id']}] "
            f"{citation.get('source')} (doc: {citation.get('doc_id')}, "
            f"score: {citation.get('score')}) — {citation['text']}"
        )
    return "\n\n".join(formatted)
