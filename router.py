import json
import re
from typing import Dict, List, Optional

from config import CHAT_MODEL, client
from memory import ConversationMemory


YOUTUBE_URL_PATTERN = re.compile(
    r"(https?://)?(www\.)?(youtube\.com/watch\?v=|youtu\.be/)([\w-]{6,})"
)


def extract_youtube_id(text: str) -> Optional[str]:
    match = YOUTUBE_URL_PATTERN.search(text)
    return match.group(4) if match else None


def route_query(
    query: str,
    memory: ConversationMemory,
    active_upload_id: Optional[str] = None,
) -> Dict[str, str]:
    youtube_id = extract_youtube_id(query)
    if youtube_id:
        return {"route": "youtube", "youtube_id": youtube_id}

    history = memory.get_history()[-6:]
    history_text = "\n".join(
        f"{item['role']}: {item['content']}" for item in history
    )

    system_prompt = """
You are an intent router for ACME Industries' compliance assistant.
Choose exactly one route:
- rag: questions about internal policies, uploaded documents, retention, vendors, HR records, ISO, DPDP internal policy text
- youtube: user wants to analyze a YouTube video (URL may be in history)
- web: needs current/external/live regulatory news (latest amendment, yesterday's circular, SEBI announcement)
- chat: greetings, general explanations, or questions not needing retrieval or web

Return JSON only: {"route":"...", "reason":"..."}
If user uploaded a document in this session and asks about "this document" or "the file", use rag.
"""

    user_prompt = f"""
Conversation history:
{history_text or "None"}

Active upload in session: {active_upload_id or "None"}

User query:
{query}
"""

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": system_prompt.strip()},
            {"role": "user", "content": user_prompt.strip()},
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )

    payload: Dict = {}
    try:
        payload = json.loads(response.choices[0].message.content)
        route = payload.get("route", "chat")
    except (json.JSONDecodeError, TypeError):
        route = "chat"

    if route not in {"rag", "youtube", "web", "chat"}:
        route = "chat"

    result = {"route": route, "reason": payload.get("reason", "")}
    if route == "youtube" and not youtube_id:
        for item in reversed(history):
            youtube_id = extract_youtube_id(item.get("content", ""))
            if youtube_id:
                result["youtube_id"] = youtube_id
                break

    if active_upload_id and _refers_to_upload(query):
        result["route"] = "rag"
        result["scope"] = "upload"

    return result


def _refers_to_upload(query: str) -> bool:
    markers = (
        "this document",
        "uploaded file",
        "the file i uploaded",
        "this pdf",
        "this doc",
    )
    lowered = query.lower()
    return any(marker in lowered for marker in markers)
