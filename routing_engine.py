import json
from typing import Any, Dict, List, Optional

from config import CHAT_MODEL, client, organization_context
from router import extract_youtube_id


ROUTING_SYSTEM = f"""
You are an intelligent Query Routing and Refinement Engine for an enterprise knowledge platform.{organization_context()}

Handlers (choose exactly one):
- "rag_handler": uploaded files, internal documents, guidelines, and indexed corpus; follow-ups about prior document answers
- "youtube_handler": YouTube URL present or question needs video transcript knowledge
- "web_handler": current or external information not available in uploaded documents

Tasks:
1. Understand the user's query using history and memory headlines.
2. Detect: new question | follow-up | context continuation.
3. Produce base_query (user intent in plain words).
4. Produce refined_query_gen_1 (detailed, retrieval-optimized, standalone question).
5. Select selected_handler.

Rules:
- If YouTube URL in query or recent history about a video, use youtube_handler.
- If query needs live or external web information (latest updates, news, announcements), use web_handler.
- If query references uploaded file / "this document" / prior document answer, use rag_handler with scope "upload" when upload is active.
- Otherwise use rag_handler for questions answerable from uploaded organizational documents.
- For follow-ups ("explain more", "what about this", "compare previous"), rewrite refined_query_gen_1 to include missing context from memory.
- Keep refined query concise but semantically complete.

Return JSON only:
{{
  "base_query": "",
  "selected_handler": "rag_handler|youtube_handler|web_handler",
  "is_followup": false,
  "refined_query_gen_1": "",
  "scope": "all|upload|corpus",
  "youtube_id": "",
  "intent": "new|followup|continuation"
}}
"""


VALID_HANDLERS = ("rag_handler", "youtube_handler", "web_handler")


def plan_query(
    user_query: str,
    memory_context: str,
    chat_history: List[Dict[str, str]],
    active_upload_id: Optional[str] = None,
    forced_handler: Optional[str] = None,
) -> Dict[str, Any]:
    """
    forced_handler: None or 'auto' for auto-detect; else manual override.
    """
    if forced_handler and forced_handler != "auto":
        routing = refine_query_for_handler(
            user_query=user_query,
            handler=forced_handler,
            memory_context=memory_context,
            chat_history=chat_history,
            active_upload_id=active_upload_id,
        )
        routing["routing_mode"] = "manual"
        routing["user_selected_handler"] = forced_handler
        return routing

    routing = understand_and_route(
        user_query=user_query,
        memory_context=memory_context,
        chat_history=chat_history,
        active_upload_id=active_upload_id,
    )
    routing["routing_mode"] = "auto"
    routing["user_selected_handler"] = "auto"
    routing["auto_detected_handler"] = routing["selected_handler"]
    return routing


def refine_query_for_handler(
    user_query: str,
    handler: str,
    memory_context: str,
    chat_history: List[Dict[str, str]],
    active_upload_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Refine query for a manually selected handler (no auto handler switch)."""
    if handler not in VALID_HANDLERS:
        handler = "rag_handler"

    youtube_id = extract_youtube_id(user_query)
    if not youtube_id:
        for item in reversed(chat_history):
            youtube_id = extract_youtube_id(item.get("content", ""))
            if youtube_id:
                break

    if handler == "youtube_handler" and youtube_id:
        return _youtube_routing(user_query, youtube_id, memory_context, chat_history)

    history_text = "\n".join(
        f"{m['role']}: {m['content'][:400]}" for m in chat_history[-8:]
    )

    handler_hints = {
        "rag_handler": "Focus on uploaded documents and the indexed document library.",
        "youtube_handler": "Focus on YouTube video transcript content. User should include a URL.",
        "web_handler": "Focus on live web search for current/external regulatory news.",
    }

    prompt = f"""
Refine the user query for handler: {handler}
{handler_hints.get(handler, "")}

Memory:
{memory_context or "None"}

Recent chat:
{history_text or "None"}

Active upload id: {active_upload_id or "None"}
Detected youtube_id: {youtube_id or "None"}

User query:
{user_query}

Return JSON only:
{{
  "base_query": "<user intent>",
  "refined_query_gen_1": "<optimized standalone query>",
  "is_followup": true|false,
  "scope": "all|upload|corpus",
  "intent": "new|followup|continuation"
}}
"""

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt.strip()}],
        temperature=0,
        response_format={"type": "json_object"},
    )

    try:
        payload = json.loads(response.choices[0].message.content)
    except (json.JSONDecodeError, TypeError):
        payload = {}

    scope = payload.get("scope", "all")
    if active_upload_id and _refers_to_upload(user_query):
        scope = "upload"

    return {
        "base_query": payload.get("base_query", user_query),
        "selected_handler": handler,
        "is_followup": bool(payload.get("is_followup", False)),
        "refined_query_gen_1": payload.get("refined_query_gen_1", user_query),
        "scope": scope,
        "youtube_id": youtube_id,
        "intent": payload.get("intent", "new"),
    }


def understand_and_route(
    user_query: str,
    memory_context: str,
    chat_history: List[Dict[str, str]],
    active_upload_id: Optional[str] = None,
) -> Dict[str, Any]:
    youtube_id = extract_youtube_id(user_query)
    if not youtube_id:
        for item in reversed(chat_history):
            youtube_id = extract_youtube_id(item.get("content", ""))
            if youtube_id:
                break

    # Hard route: URL in query always goes to YouTube handler
    if youtube_id:
        return _youtube_routing(user_query, youtube_id, memory_context, chat_history)

    history_text = "\n".join(
        f"{m['role']}: {m['content'][:400]}" for m in chat_history[-8:]
    )

    user_prompt = f"""
Structured memory (headlines + summaries):
{memory_context or "None"}

Recent chat:
{history_text or "None"}

Active session upload id: {active_upload_id or "None"}
Detected youtube_id: {youtube_id or "None"}

Current user query:
{user_query}
"""

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": ROUTING_SYSTEM.strip()},
            {"role": "user", "content": user_prompt.strip()},
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )

    payload: Dict[str, Any] = {}
    try:
        payload = json.loads(response.choices[0].message.content)
    except (json.JSONDecodeError, TypeError):
        payload = {}

    handler = payload.get("selected_handler", "rag_handler")
    valid_handlers = ("rag_handler", "youtube_handler", "web_handler")
    if handler not in valid_handlers:
        if youtube_id:
            handler = "youtube_handler"
        elif _needs_web_search(user_query):
            handler = "web_handler"
        else:
            handler = "rag_handler"

    if active_upload_id and _refers_to_upload(user_query):
        payload["scope"] = "upload"
        handler = "rag_handler"

    return {
        "base_query": payload.get("base_query", user_query),
        "selected_handler": handler,
        "is_followup": bool(payload.get("is_followup", False)),
        "refined_query_gen_1": payload.get("refined_query_gen_1", user_query),
        "scope": payload.get("scope", "all"),
        "youtube_id": youtube_id or payload.get("youtube_id"),
        "intent": payload.get("intent", "new"),
    }


def refine_for_retry(
    base_query: str,
    attempt_number: int,
    previous_refined_query: str,
    previous_answer: str,
    previous_score: float,
    memory_context: str,
) -> str:
    gen_key = f"refined_query_gen_{attempt_number}"
    prompt = f"""
Improve the refined query for attempt {attempt_number} (max 3).
Previous refined query scored {previous_score}% and needs better retrieval, web search terms, or clarity.

Base query: {base_query}
Previous refined query: {previous_refined_query}
Previous answer: {previous_answer[:1200]}
Memory context:
{memory_context or "None"}

Return JSON only:
{{"{gen_key}": "<improved standalone refined query>"}}
"""

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt.strip()}],
        temperature=0.2,
        response_format={"type": "json_object"},
    )

    try:
        payload = json.loads(response.choices[0].message.content)
        return payload.get(gen_key, previous_refined_query)
    except (json.JSONDecodeError, TypeError):
        return previous_refined_query


def build_memory_object(
    base_query: str,
    final_answer: str,
    handler: str,
    important_context: Optional[List[str]] = None,
) -> Dict[str, Any]:
    prompt = f"""
Create a lightweight memory object for future follow-ups. Keep it concise.

Base query: {base_query}
Handler: {handler}
Answer snippet: {final_answer[:800]}

Return JSON only:
{{
  "headline": "<5-10 word user-friendly headline>",
  "summary": "<1-2 sentence summary>",
  "important_context": ["<key fact 1>", "<key fact 2>"]
}}
"""

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt.strip()}],
        temperature=0,
        response_format={"type": "json_object"},
    )

    try:
        payload = json.loads(response.choices[0].message.content)
        return {
            "headline": payload.get("headline", base_query[:60]),
            "summary": payload.get("summary", final_answer[:200]),
            "handler_used": handler,
            "important_context": payload.get("important_context", important_context or []),
        }
    except (json.JSONDecodeError, TypeError):
        return {
            "headline": base_query[:60],
            "summary": final_answer[:200],
            "handler_used": handler,
            "important_context": important_context or [],
        }


def _youtube_routing(
    user_query: str,
    youtube_id: str,
    memory_context: str,
    chat_history: List[Dict[str, str]],
) -> Dict[str, Any]:
    """Fast-path routing when a YouTube URL is detected."""
    history_text = "\n".join(
        f"{m['role']}: {m['content'][:300]}" for m in chat_history[-4:]
    )
    prompt = f"""
A YouTube URL was detected (video_id={youtube_id}).

Memory:
{memory_context or "None"}

Recent chat:
{history_text or "None"}

User query:
{user_query}

Return JSON only:
{{
  "base_query": "<user intent>",
  "refined_query_gen_1": "<standalone question optimized for transcript search>",
  "is_followup": true|false,
  "intent": "new|followup|continuation"
}}
"""
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt.strip()}],
        temperature=0,
        response_format={"type": "json_object"},
    )
    try:
        payload = json.loads(response.choices[0].message.content)
    except (json.JSONDecodeError, TypeError):
        payload = {}

    return {
        "base_query": payload.get("base_query", user_query),
        "selected_handler": "youtube_handler",
        "is_followup": bool(payload.get("is_followup", False)),
        "refined_query_gen_1": payload.get("refined_query_gen_1", user_query),
        "scope": "youtube",
        "youtube_id": youtube_id,
        "intent": payload.get("intent", "new"),
    }


def _needs_web_search(query: str) -> bool:
    markers = (
        "latest",
        "yesterday",
        "today",
        "recent",
        "news",
        "amendment",
        "announced",
        "announcement",
        "circular",
        "regulation",
        "current",
        "live",
        "web",
    )
    lowered = query.lower()
    return any(marker in lowered for marker in markers)


def _refers_to_upload(query: str) -> bool:
    markers = (
        "this document",
        "uploaded file",
        "the file i uploaded",
        "this pdf",
        "this doc",
        "attached file",
    )
    lowered = query.lower()
    return any(marker in lowered for marker in markers)
