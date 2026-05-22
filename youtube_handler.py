from typing import Dict, List

from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    NoTranscriptFound,
    TranscriptsDisabled,
    VideoUnavailable,
)

from answer import generate_answer, generate_answer_from_context
from citations import extract_citations, format_citations
from ingest import create_embeddings
from retrieve import retrieve_chunks


_transcript_cache: Dict[str, List[Dict]] = {}
_api_instance = YouTubeTranscriptApi()


def fetch_transcript(video_id: str) -> str:
    """
    Supports youtube-transcript-api v1.x (fetch) and older get_transcript().
    """
    try:
        fetched = _api_instance.fetch(video_id)
        if hasattr(fetched, "snippets"):
            return "\n".join(snippet.text for snippet in fetched.snippets)
        raw = fetched.to_raw_data()
        return "\n".join(item["text"] for item in raw)
    except AttributeError:
        pass
    except (NoTranscriptFound, TranscriptsDisabled, VideoUnavailable) as error:
        raise ValueError(f"Could not fetch transcript: {error}") from error

    # Legacy API fallback
    try:
        entries = YouTubeTranscriptApi.get_transcript(video_id)
        return "\n".join(item["text"] for item in entries)
    except AttributeError as error:
        raise ValueError(
            "YouTube transcript API is incompatible. "
            "Run: pip install -U youtube-transcript-api"
        ) from error
    except (NoTranscriptFound, TranscriptsDisabled, VideoUnavailable) as error:
        raise ValueError(f"Could not fetch transcript: {error}") from error


def chunk_transcript(text: str, chunk_size: int = 400, overlap: int = 80) -> List[str]:
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        start += chunk_size - overlap
    return chunks or [text]


def build_transcript_vector_store(video_id: str) -> List[Dict]:
    if video_id in _transcript_cache:
        return _transcript_cache[video_id]

    transcript = fetch_transcript(video_id)
    if not transcript.strip():
        raise ValueError("Transcript is empty for this video.")

    chunks = chunk_transcript(transcript)
    embeddings = create_embeddings(chunks)

    vector_store = []
    for index, (chunk, emb) in enumerate(zip(chunks, embeddings)):
        vector_store.append({
            "text": chunk,
            "embedding": emb,
            "source": f"youtube:{video_id}",
            "doc_id": video_id,
            "chunk_index": index,
        })

    _transcript_cache[video_id] = vector_store
    return vector_store


def process_youtube_query(
    video_id: str,
    refined_query: str,
    conversation_context: str = "",
) -> Dict:
    """RAG-style retrieval on YouTube transcript chunks."""
    vector_store = build_transcript_vector_store(video_id)
    retrieved = retrieve_chunks(refined_query, vector_store, top_k=4)

    if retrieved:
        answer = generate_answer_from_context(
            query=refined_query,
            context_chunks=retrieved,
            conversation_context=conversation_context,
            source_label="YouTube video transcript (summarize from transcript only)",
        )
        citations = format_citations(extract_citations(retrieved))
    else:
        answer = generate_answer_from_context(
            query=refined_query,
            context_chunks=[{"text": vector_store[0]["text"], "source": f"youtube:{video_id}"}],
            conversation_context=conversation_context,
            source_label="YouTube transcript",
        )
        citations = f"[YouTube {video_id}] {vector_store[0]['text'][:200]}"

    return {
        "answer": answer,
        "citations": citations,
        "video_id": video_id,
        "chunks_used": len(retrieved),
    }
