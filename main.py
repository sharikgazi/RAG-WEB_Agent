import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, UploadFile
from pydantic import BaseModel

from assistant import ComplianceAssistant
from config import PROJECT_ROOT

DEFAULT_CORPUS = PROJECT_ROOT / "Sample data protection policy.pdf"

app = FastAPI(
    title="ACME Compliance Assistant",
    description="Enterprise Policy & Compliance Assistant — Round 1 assessment",
    version="1.0.0",
)

assistant = ComplianceAssistant(
    corpus_paths=[str(DEFAULT_CORPUS)] if DEFAULT_CORPUS.exists() else None
)


class ChatRequest(BaseModel):
    session_id: Optional[str] = None
    message: str
    forced_handler: Optional[str] = None  # auto | rag_handler | youtube_handler | web_handler


class ChatResponse(BaseModel):
    session_id: str
    base_query: str
    selected_handler: str
    routing_mode: str = "auto"
    user_selected_handler: str = "auto"
    is_followup: bool
    refined_queries: dict
    attempts: list
    final_answer: str
    final_score_percentage: int
    final_score_label: str
    headline_summary: str
    memory_object: dict
    citations: str = ""
    telemetry: dict = {}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ingest")
def ingest_corpus(file_path: str):
    return assistant.ingest_corpus(file_path)


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    session_id = request.session_id or str(uuid.uuid4())
    result = assistant.chat(
        session_id=session_id,
        query=request.message,
        forced_handler=request.forced_handler,
    )
    return ChatResponse(
        session_id=result["session_id"],
        base_query=result.get("base_query", request.message),
        selected_handler=result.get("selected_handler", "rag_handler"),
        routing_mode=result.get("routing_mode", "auto"),
        user_selected_handler=result.get("user_selected_handler", "auto"),
        is_followup=result.get("is_followup", False),
        refined_queries=result.get("refined_queries", {}),
        attempts=result.get("attempts", []),
        final_answer=result.get("final_answer", ""),
        final_score_percentage=result.get("final_score_percentage", 0),
        final_score_label=result.get("final_score_label", ""),
        headline_summary=result.get("headline_summary", ""),
        memory_object=result.get("memory_object", {}),
        citations=result.get("citations", ""),
        telemetry=result.get("telemetry", {}),
    )


@app.post("/upload")
async def upload_document(
    session_id: str = Form(...),
    file: UploadFile = File(...),
):
    temp_path = Path("data/uploads") / f"tmp_{file.filename}"
    temp_path.write_bytes(await file.read())
    result = assistant.upload_document(session_id=session_id, file_path=str(temp_path))
    result["session_id"] = session_id
    return result
