"""
ACME Compliance Assistant — Streamlit UI
Run: streamlit run streamlit_app.py
"""

import uuid
from pathlib import Path

import streamlit as st

from assistant import ComplianceAssistant
from config import OPENAI_API_KEY, PROJECT_ROOT, UPLOAD_DIR
from scoring import score_label

DEFAULT_CORPUS = PROJECT_ROOT / "Sample data protection policy.pdf"
ALLOWED_TYPES = ["pdf", "docx", "txt"]

HANDLER_OPTIONS = {
    "auto": "🤖 Auto (detect from query)",
    "rag_handler": "📄 Documents (RAG)",
    "youtube_handler": "▶️ YouTube",
    "web_handler": "🌐 Web Research",
}

HANDLER_PLACEHOLDERS = {
    "auto": "Ask anything — handler is chosen automatically…",
    "rag_handler": "Ask about uploaded documents or policy corpus…",
    "youtube_handler": "Paste YouTube URL + your question…",
    "web_handler": "Ask for latest news, amendments, live regulatory updates…",
}


def init_session_state() -> None:
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "assistant" not in st.session_state:
        corpus_paths = [str(DEFAULT_CORPUS)] if DEFAULT_CORPUS.exists() else []
        st.session_state.assistant = ComplianceAssistant(corpus_paths=corpus_paths)
    if "last_upload_id" not in st.session_state:
        st.session_state.last_upload_id = None
    if "handler_mode" not in st.session_state:
        st.session_state.handler_mode = "auto"


def score_badge(percentage: float) -> str:
    label = score_label(percentage)
    if percentage >= 70:
        icon = "🟢"
    elif percentage >= 50:
        icon = "🟡"
    else:
        icon = "🔴"
    return f"{icon} **{percentage}%** — {label}"


def handler_badge(handler: str) -> str:
    mapping = {
        "rag_handler": "🟢 RAG Handler",
        "youtube_handler": "🔴 YouTube Handler",
        "web_handler": "🔵 Web Handler (OpenAI web_search)",
    }
    return mapping.get(handler, handler)


def save_uploaded_file(uploaded_file, prefix: str) -> Path:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    path = UPLOAD_DIR / f"{prefix}_{uploaded_file.name}"
    path.write_bytes(uploaded_file.getvalue())
    return path


def render_handler_tabs() -> str:
    """Four tabs: Auto + 3 handlers. Returns active handler_mode key."""
    tab_auto, tab_rag, tab_youtube, tab_web = st.tabs(
        ["🤖 Auto", "📄 RAG", "▶️ YouTube", "🌐 Web"]
    )

    with tab_auto:
        st.markdown(
            "**Auto mode** — the engine picks the handler from your question:\n"
            "- Policy / uploaded files → RAG\n"
            "- YouTube URL → YouTube\n"
            "- Latest news / amendments → Web"
        )
        if st.button("Use Auto mode", key="btn_auto", use_container_width=True):
            st.session_state.handler_mode = "auto"

    with tab_rag:
        st.markdown(
            "**RAG handler** — questions about ingested PDF/DOCX/TXT and session uploads."
        )
        if st.button("Use RAG handler", key="btn_rag", use_container_width=True):
            st.session_state.handler_mode = "rag_handler"

    with tab_youtube:
        st.markdown(
            "**YouTube handler** — paste a video URL; transcript is chunked and searched."
        )
        if st.button("Use YouTube handler", key="btn_youtube", use_container_width=True):
            st.session_state.handler_mode = "youtube_handler"

    with tab_web:
        st.markdown(
            "**Web handler** — live search via OpenAI `web_search` (20–60s)."
        )
        if st.button("Use Web handler", key="btn_web", use_container_width=True):
            st.session_state.handler_mode = "web_handler"

    mode = st.session_state.handler_mode
    label = HANDLER_OPTIONS.get(mode, mode)
    st.info(f"**Active handler:** {label}")
    return mode


def render_assistant_meta(result: dict) -> None:
    handler = result.get("selected_handler", "")
    routing_mode = result.get("routing_mode", "auto")

    if routing_mode == "manual":
        st.caption(f"🎛️ **Manual** — you selected `{result.get('user_selected_handler')}`")
    else:
        detected = result.get("auto_detected_handler") or handler
        st.caption(f"🤖 **Auto-detected** → `{detected}`")

    st.caption(handler_badge(handler))
    st.caption(score_badge(result.get("final_score_percentage", 0)))

    if result.get("headline_summary"):
        st.info(f"**{result['headline_summary']}**")

    if result.get("is_followup"):
        st.caption("↩️ Follow-up question detected")

    with st.expander("Refined queries"):
        st.json(result.get("refined_queries", {}))

    with st.expander("Attempts (scoring + retry loop)"):
        for attempt in result.get("attempts", []):
            st.markdown(
                f"**Attempt {attempt['attempt_number']}** — "
                f"{attempt['score_percentage']}% ({attempt['score_label']})"
            )
            st.caption(f"Query used: {attempt['query_used']}")
            st.markdown(attempt["answer"][:600] + ("..." if len(attempt["answer"]) > 600 else ""))
            st.divider()

    citations = result.get("citations", "")
    if citations and "No document" not in citations:
        with st.expander("Citations"):
            st.markdown(citations)

    with st.expander("Structured memory"):
        st.json(result.get("memory_object", {}))

    with st.expander("Full JSON response"):
        st.json({
            k: v
            for k, v in result.items()
            if k not in ("answer", "telemetry")
        })

    if result.get("telemetry"):
        with st.expander("Telemetry"):
            st.json(result["telemetry"])

    if result.get("error"):
        st.error(result["error"])


def render_sidebar() -> None:
    assistant: ComplianceAssistant = st.session_state.assistant

    with st.sidebar:
        st.header("Session")
        st.caption(f"ID: `{st.session_state.session_id[:8]}...`")

        if st.button("New conversation", use_container_width=True):
            old_id = st.session_state.session_id
            assistant.active_uploads.pop(old_id, None)
            if old_id in assistant.structured_sessions:
                assistant.structured_sessions[old_id].clear()
                del assistant.structured_sessions[old_id]
            st.session_state.session_id = str(uuid.uuid4())
            st.session_state.messages = []
            st.session_state.last_upload_id = None
            st.rerun()

        st.divider()
        st.subheader("Corpus (policy library)")

        corpus_file = st.file_uploader("Ingest into corpus", type=ALLOWED_TYPES, key="corpus_uploader")
        if st.button("Index corpus file", use_container_width=True, disabled=corpus_file is None):
            path = save_uploaded_file(corpus_file, "corpus")
            with st.spinner("Indexing corpus..."):
                result = assistant.ingest_corpus(str(path))
            st.success(f"Indexed {result['chunks_indexed']} chunks")
            st.rerun()

        if DEFAULT_CORPUS.exists():
            if len(assistant.vector_store.corpus) == 0 and st.button(
                "Load sample policy PDF", use_container_width=True
            ):
                with st.spinner("Loading sample..."):
                    result = assistant.ingest_corpus(str(DEFAULT_CORPUS))
                st.success(f"Loaded {result['chunks_indexed']} chunks")
                st.rerun()
            st.metric("Corpus chunks", len(assistant.vector_store.corpus))

        st.divider()
        st.subheader("Mid-conversation upload")

        session_file = st.file_uploader("Upload for this chat", type=ALLOWED_TYPES, key="session_uploader")
        if st.button("Attach to session", use_container_width=True, disabled=session_file is None):
            path = save_uploaded_file(session_file, st.session_state.session_id[:8])
            with st.spinner("Indexing upload..."):
                result = assistant.upload_document(
                    session_id=st.session_state.session_id,
                    file_path=str(path),
                )
            st.session_state.last_upload_id = result["upload_id"]
            st.success(f"Attached {session_file.name} — {result['chunks_indexed']} chunks")


def render_chat(handler_mode: str) -> None:
    assistant: ComplianceAssistant = st.session_state.assistant
    forced = None if handler_mode == "auto" else handler_mode

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("result"):
                render_assistant_meta(message["result"])

    placeholder = HANDLER_PLACEHOLDERS.get(handler_mode, HANDLER_PLACEHOLDERS["auto"])
    if prompt := st.chat_input(placeholder):
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            mode_label = "Auto-detect" if handler_mode == "auto" else handler_mode
            handler_hint = "web/YouTube may take 20–60 seconds"
            with st.spinner(
                f"[{mode_label}] Routing → handler → scoring (up to 3 attempts). {handler_hint}..."
            ):
                result = assistant.chat(
                    session_id=st.session_state.session_id,
                    query=prompt,
                    forced_handler=forced,
                )

            answer = result.get("final_answer") or result.get("answer") or ""
            if not answer.strip():
                st.warning("Empty response from handler. Check error details below.")
                answer = "No answer returned. See error/telemetry below."

            if result.get("error"):
                st.error(f"Handler error: {result['error']}")

            st.markdown(answer)
            render_assistant_meta(result)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "result": result,
        })


def main() -> None:
    st.set_page_config(
        page_title="Compliance Assistant",
        page_icon="⚖️",
        layout="wide",
    )

    init_session_state()

    st.title("⚖️ Compliance Assistant")
    st.markdown(
        "Use **handler tabs** to force RAG / YouTube / Web, or stay on **Auto** "
        "to let the engine detect the right handler from your question."
    )

    if not OPENAI_API_KEY:
        st.error("Set `OPENAI_API_KEY` in `touch.env` or `.env`.")
        st.stop()

    render_sidebar()
    handler_mode = render_handler_tabs()
    render_chat(handler_mode)


if __name__ == "__main__":
    main()
