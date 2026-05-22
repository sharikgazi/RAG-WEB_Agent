"""Backward-compatible import — use web_handler.process_web_query."""

from web_handler import process_web_query

__all__ = ["process_web_query"]


def answer_with_web(query: str, conversation_context: str = "") -> dict:
    return process_web_query(
        refined_query=query,
        conversation_context=conversation_context,
    )
