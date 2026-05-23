"""Web handler using OpenAI Responses API with web_search."""

from typing import Any, Dict, List, Optional

from config import WEB_SEARCH_MODEL, client, organization_context


def _extract_sources(response: Any) -> List[Dict[str, str]]:
    sources: List[Dict[str, str]] = []

    for item in getattr(response, "output", []) or []:
        content_list = getattr(item, "content", None) or []
        for block in content_list:
            annotations = getattr(block, "annotations", None) or []
            for annotation in annotations:
                if getattr(annotation, "type", "") == "url_citation":
                    url = getattr(annotation, "url", "") or ""
                    title = getattr(annotation, "title", "") or url
                    sources.append({"title": title, "url": url})

    seen = set()
    unique = []
    for source in sources:
        if source["url"] and source["url"] not in seen:
            seen.add(source["url"])
            unique.append(source)
    return unique


def _extract_answer_text(response: Any) -> str:
    answer = getattr(response, "output_text", None) or ""
    if answer.strip():
        return answer.strip()

    texts = []
    for item in getattr(response, "output", []) or []:
        for block in getattr(item, "content", []) or []:
            text = getattr(block, "text", None)
            if text and str(text).strip():
                texts.append(str(text).strip())
    return "\n\n".join(texts)


def _format_citations(sources: List[Dict[str, str]]) -> str:
    if not sources:
        return "[Web] Sources retrieved via OpenAI web search (inline in answer)."
    return "\n".join(
        f"[Web] {source.get('title', 'Source')} - {source.get('url', '')}"
        for source in sources
    )


def process_web_query(
    refined_query: str,
    conversation_context: str = "",
    base_query: Optional[str] = None,
) -> Dict[str, Any]:
    prompt_parts = [
        "You are an enterprise research assistant.",
        f"Use live web search to answer with accurate, current information.{organization_context()}",
        "Cite sources clearly in the answer.",
    ]

    if conversation_context:
        prompt_parts.append(f"\nConversation context:\n{conversation_context}")

    if base_query and base_query != refined_query:
        prompt_parts.append(f"\nOriginal user question:\n{base_query}")

    prompt_parts.append(f"\nSearch and answer this question:\n{refined_query}")

    input_text = "\n".join(prompt_parts)

    try:
        response = client.responses.create(
            model=WEB_SEARCH_MODEL,
            tools=[{"type": "web_search"}],
            input=input_text,
        )
    except Exception as error:
        raise RuntimeError(
            f"Web search failed (model={WEB_SEARCH_MODEL}). "
            f"Set WEB_SEARCH_MODEL=gpt-4o in touch.env if needed. Error: {error}"
        ) from error

    answer = _extract_answer_text(response)
    if not answer:
        raise RuntimeError(
            f"Web search returned empty output (model={WEB_SEARCH_MODEL}). "
            "Try WEB_SEARCH_MODEL=gpt-4o in touch.env."
        )

    sources = _extract_sources(response)
    citations = _format_citations(sources)

    return {
        "answer": answer,
        "citations": citations,
        "sources": sources,
        "model": WEB_SEARCH_MODEL,
    }
