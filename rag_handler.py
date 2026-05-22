from typing import Dict, List, Optional

from answer import generate_answer, generate_chat_response
from citations import extract_citations, format_citations
from retrieve import retrieve_chunks
from vector_store import VectorStoreManager


class RAGHandler:
    def __init__(self, vector_store: VectorStoreManager):
        self.vector_store = vector_store

    def process_query(
        self,
        refined_query: str,
        conversation_context: str = "",
        scope: str = "all",
        upload_id: Optional[str] = None,
    ) -> Dict:
        vectors = self.vector_store.scoped_vectors(scope=scope, upload_id=upload_id)
        retrieved_chunks = retrieve_chunks(query=refined_query, vector_store=vectors)

        if retrieved_chunks:
            answer = generate_answer(
                query=refined_query,
                retrieved_chunks=retrieved_chunks,
                conversation_context=conversation_context,
            )
            citations = format_citations(extract_citations(retrieved_chunks))
        else:
            completion = generate_chat_response(
                query=refined_query,
                conversation_context=conversation_context,
            )
            answer = completion.choices[0].message.content
            citations = "No document chunks retrieved — general knowledge response."

        return {
            "answer": answer,
            "citations": citations,
            "chunks_used": len(retrieved_chunks),
        }
