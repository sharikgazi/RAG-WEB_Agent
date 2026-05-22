# ACME Enterprise Policy & Compliance Assistant

Round 1 take-home: document RAG, YouTube Q&A, web search, multi-turn memory, routing, telemetry, and a runnable FastAPI backend.

## Architecture

```mermaid
flowchart TD
    User --> UI[Streamlit / FastAPI]
    UI --> RE[Routing Engine]
    RE --> RAG[rag_handler]
    RE --> YT[youtube_handler]
    RAG --> VS[Vector Store]
    YT --> TR[Transcript RAG]
    RAG --> Score[Scoring]
    YT --> Score
    Score -->|score < 70%| Retry[Refine query max 3x]
    Retry --> RE
    Score --> Mem[Structured JSON Memory]
```

**Query flow:** understand intent → refine query → pick handler → answer → score → retry up to 3 times if score &lt; 70% → store headline/summary for follow-ups.

## Project layout

| File | Role |
|------|------|
| `ingest.py` | PDF/DOCX/TXT load, chunk, embed |
| `vector_store.py` | Corpus + per-upload indexes (no full re-index) |
| `retrieve.py` / `answer.py` | Similarity search + grounded answers |
| `routing_engine.py` | Query understanding, refinement, handler selection |
| `scoring.py` | Confidence score + labels (70+/50+/below 50) |
| `structured_memory.py` | Lightweight JSON memory for follow-ups |
| `youtube_handler.py` | Transcript chunk + embed + RAG retrieval |
| `web_handler.py` | OpenAI Responses API + `web_search` tool |
| `assistant.py` | Orchestrator with error fallback |
| `telemetry.py` | Tokens, latency, tools, stack traces |
| `main.py` | Deployable API |

## Setup

```bash
cd /Users/achintyamishra/Documents/Celebal_Technology
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Set `OPENAI_API_KEY` in `touch.env` (or `.env`).

## Run

```bash
# Streamlit UI (recommended for walkthrough)
streamlit run streamlit_app.py

# CLI demo
python demo.py

# API for panel walkthrough
uvicorn main:app --reload --port 8000
```

### Example API calls

```bash
# Health
curl http://127.0.0.1:8000/health

# Policy RAG
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"Can we share customer data with a vendor?"}'

# Mid-conversation upload (separate index)
curl -X POST http://127.0.0.1:8000/upload \
  -F "session_id=YOUR_SESSION_ID" \
  -F "file=@./Sample data protection policy.pdf"

# YouTube
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id":"YOUR_SESSION_ID","message":"https://youtu.be/VIDEO_ID what are the key compliance points?"}'
```

Telemetry JSON files are written under `data/telemetry/`.

## Design choices (for panel)

1. **Single orchestrator** (`ComplianceAssistant`) instead of many agents — easier to defend, still modular.
2. **LLM router** instead of keyword rules — handles follow-ups and ambiguous queries.
3. **Separate upload index** — satisfies “upload mid-conversation without re-indexing corpus”.
4. **SQLite memory** — short-term per-session history for multi-turn prompts.
5. **In-memory + JSON persistence** — avoids ChromaDB install issues seen in the notebook; FAISS can be added later.

## Assessment checklist

- [x] Document RAG with citations (PDF, DOCX, TXT)
- [x] Mid-conversation document upload
- [x] YouTube Q&A
- [x] Web search with sources
- [x] Multi-turn conversation memory
- [x] General chat without retrieval when appropriate
- [x] Error resilience (graceful fallback)
- [x] Telemetry per request
- [x] Runnable API deployment
