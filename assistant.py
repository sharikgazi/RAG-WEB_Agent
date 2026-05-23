import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import DATA_DIR, UPLOAD_DIR
from memory import ConversationMemory
from rag_handler import RAGHandler
from routing_engine import build_memory_object, plan_query, refine_for_retry
from scoring import score_answer, score_label
from structured_memory import StructuredMemory
from telemetry import TelemetryLogger
from vector_store import VectorStoreManager
from web_handler import process_web_query
from youtube_handler import process_youtube_query

MAX_ATTEMPTS = 3
SCORE_THRESHOLD = 70


class ComplianceAssistant:
    def __init__(self, corpus_paths: Optional[list] = None):
        persist_path = DATA_DIR / "vector_store.json"
        self.vector_store = VectorStoreManager(persist_path=persist_path)
        self.telemetry = TelemetryLogger()
        self.sessions: Dict[str, ConversationMemory] = {}
        self.structured_sessions: Dict[str, StructuredMemory] = {}
        self.active_uploads: Dict[str, Optional[str]] = {}

        if corpus_paths:
            for path in corpus_paths:
                if Path(path).exists() and not self.vector_store.corpus:
                    self.vector_store.ingest_corpus_file(path)

    def _get_memory(self, session_id: str) -> ConversationMemory:
        if session_id not in self.sessions:
            self.sessions[session_id] = ConversationMemory(session_id=session_id)
            self.active_uploads[session_id] = None
        return self.sessions[session_id]

    def _get_structured_memory(self, session_id: str) -> StructuredMemory:
        if session_id not in self.structured_sessions:
            self.structured_sessions[session_id] = StructuredMemory(session_id=session_id)
        return self.structured_sessions[session_id]

    def ingest_corpus(self, file_path: str, doc_id: Optional[str] = None) -> Dict:
        count = self.vector_store.ingest_corpus_file(file_path, doc_id=doc_id)
        return {"chunks_indexed": count, "file": file_path}

    def upload_document(self, session_id: str, file_path: str) -> Dict:
        upload_id = str(uuid.uuid4())
        saved_path = UPLOAD_DIR / f"{session_id}_{upload_id}{Path(file_path).suffix}"
        saved_path.write_bytes(Path(file_path).read_bytes())
        count = self.vector_store.ingest_upload(str(saved_path), upload_id)
        self.active_uploads[session_id] = upload_id
        return {"upload_id": upload_id, "chunks_indexed": count}

    def _run_handler(
        self,
        handler: str,
        refined_query: str,
        routing: Dict[str, Any],
        session_id: str,
        conversation_context: str,
    ) -> Dict:
        upload_id = self.active_uploads.get(session_id)

        if handler == "youtube_handler":
            video_id = routing.get("youtube_id")
            if not video_id:
                raise ValueError("youtube_handler selected but no video id found.")
            return process_youtube_query(
                video_id=video_id,
                refined_query=refined_query,
                conversation_context=conversation_context,
            )

        if handler == "web_handler":
            return process_web_query(
                refined_query=refined_query,
                conversation_context=conversation_context,
                base_query=routing.get("base_query"),
            )

        scope = routing.get("scope", "all")
        if scope == "upload" and upload_id:
            scope = "upload"
        elif upload_id and not self.vector_store.corpus:
            scope = "upload"

        return RAGHandler(self.vector_store).process_query(
            refined_query=refined_query,
            conversation_context=conversation_context,
            scope=scope,
            upload_id=upload_id,
        )

    def chat(
        self,
        session_id: str,
        query: str,
        forced_handler: Optional[str] = None,
    ) -> Dict[str, Any]:
        start = time.perf_counter()
        chat_memory = self._get_memory(session_id)
        structured = self._get_structured_memory(session_id)
        telemetry = self.telemetry.start(session_id=session_id)

        response: Dict[str, Any] = {}
        attempts: List[Dict[str, Any]] = []
        refined_queries: Dict[str, str] = {}

        try:
            memory_context = structured.build_lightweight_context()
            routing = plan_query(
                user_query=query,
                memory_context=memory_context,
                chat_history=chat_memory.get_history(),
                active_upload_id=self.active_uploads.get(session_id),
                forced_handler=forced_handler,
            )

            base_query = routing["base_query"]
            handler = routing["selected_handler"]
            telemetry.route = handler  # set early so errors report correct handler

            if handler == "youtube_handler" and not routing.get("youtube_id"):
                raise ValueError(
                    "YouTube handler selected but no URL found. "
                    "Paste a YouTube link (youtube.com/watch?v=... or youtu.be/...)."
                )

            refined_queries["refined_query_gen_1"] = routing["refined_query_gen_1"]
            current_refined = routing["refined_query_gen_1"]
            conversation_context = memory_context
            if chat_memory.get_history():
                conversation_context = (
                    f"{memory_context}\n\nRecent chat:\n{chat_memory.build_context()}"
                )

            best_attempt: Optional[Dict[str, Any]] = None

            for attempt_number in range(1, MAX_ATTEMPTS + 1):
                self.telemetry.record_tool(telemetry, f"{handler}_attempt_{attempt_number}")

                handler_result = self._run_handler(
                    handler=handler,
                    refined_query=current_refined,
                    routing=routing,
                    session_id=session_id,
                    conversation_context=conversation_context,
                )

                answer = handler_result.get("answer", "")
                citations = handler_result.get("citations", "")
                score_result = score_answer(
                    base_query=base_query,
                    refined_query=current_refined,
                    answer=answer,
                    handler=handler,
                    citations=citations,
                )

                attempt_payload = {
                    "attempt_number": attempt_number,
                    "query_used": current_refined,
                    "answer": answer,
                    "score_percentage": score_result["score_percentage"],
                    "score_label": score_result["score_label"],
                }
                attempts.append(attempt_payload)

                if (
                    best_attempt is None
                    or attempt_payload["score_percentage"] > best_attempt["score_percentage"]
                ):
                    best_attempt = attempt_payload

                if score_result["score_percentage"] >= SCORE_THRESHOLD:
                    break

                if attempt_number < MAX_ATTEMPTS:
                    next_gen = attempt_number + 1
                    improved = refine_for_retry(
                        base_query=base_query,
                        attempt_number=next_gen,
                        previous_refined_query=current_refined,
                        previous_answer=answer,
                        previous_score=score_result["score_percentage"],
                        memory_context=memory_context,
                    )
                    refined_queries[f"refined_query_gen_{next_gen}"] = improved
                    current_refined = improved

            final = best_attempt or attempts[-1]
            memory_object = build_memory_object(
                base_query=base_query,
                final_answer=final["answer"],
                handler=handler,
            )

            structured.add_interaction(
                base_query=base_query,
                refined_query=final["query_used"],
                final_answer=final["answer"],
                handler=handler,
                score_percentage=final["score_percentage"],
                memory_object=memory_object,
            )

            chat_memory.add_message("user", query)
            chat_memory.add_message("assistant", final["answer"])

            response = {
                "base_query": base_query,
                "selected_handler": handler,
                "routing_mode": routing.get("routing_mode", "auto"),
                "user_selected_handler": routing.get("user_selected_handler", "auto"),
                "auto_detected_handler": routing.get("auto_detected_handler"),
                "is_followup": routing.get("is_followup", False),
                "refined_queries": refined_queries,
                "attempts": attempts,
                "final_answer": final["answer"],
                "final_score_percentage": final["score_percentage"],
                "final_score_label": final["score_label"],
                "headline_summary": memory_object.get("headline", ""),
                "memory_object": memory_object,
                "citations": handler_result.get("citations", ""),
                "route": handler.replace("_handler", ""),
                "answer": final["answer"],
                "telemetry": {},
                "session_id": session_id,
            }
            telemetry.status = "ok"

        except Exception as error:
            self.telemetry.record_error(telemetry, error)
            failed_handler = telemetry.route or "unknown_handler"
            fallback = (
                f"Handler `{failed_handler}` failed: {error}\n\n"
                "Tips:\n"
                "- YouTube: use a video with captions and include the full URL.\n"
                "- Web: set WEB_SEARCH_MODEL=gpt-4o in touch.env.\n"
                "- Documents: index files in the library or attach a document to the chat.\n"
                "- Retry or rephrase your question."
            )
            chat_memory.add_message("user", query)
            chat_memory.add_message("assistant", fallback)
            response = {
                "base_query": query,
                "selected_handler": failed_handler,
                "is_followup": False,
                "refined_queries": refined_queries,
                "attempts": attempts,
                "final_answer": fallback,
                "final_score_percentage": 0,
                "final_score_label": score_label(0),
                "headline_summary": f"Error in {failed_handler}",
                "memory_object": {
                    "headline": "Error",
                    "summary": str(error),
                    "handler_used": failed_handler,
                    "important_context": [],
                },
                "citations": "",
                "route": "error",
                "answer": fallback,
                "error": str(error),
                "session_id": session_id,
            }

        response["telemetry"] = self.telemetry.finish(telemetry, start)
        return response
