from typing import Dict, List, Optional

from config import CHAT_MODEL, client, organization_context


def build_context(chunks: List[Dict]) -> str:
    parts = []
    for index, chunk in enumerate(chunks, start=1):
        source = chunk.get("source", "unknown")
        parts.append(f"[{index}] ({source})\n{chunk['text']}")
    return "\n\n".join(parts)


def generate_answer_from_context(
    query: str,
    context_chunks: List[Dict],
    conversation_context: str = "",
    source_label: str = "provided context",
) -> str:
    context = build_context(context_chunks)

    strict_fallback = "I could not find this in the available sources."
    grounding_rule = (
        f"Use only the {source_label} below. "
        f"If the answer is not supported, say: \"{strict_fallback}\""
    )
    if "YouTube" in source_label or "transcript" in source_label.lower():
        grounding_rule = (
            f"Use only the {source_label} below. "
            "Summarize and explain clearly from the transcript even if informal."
        )

    prompt = f"""
You are an enterprise knowledge assistant.{organization_context()}

{grounding_rule}

Conversation so far:
{conversation_context or "None"}

Context:
{context}

Question:
{query}
"""

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {
                "role": "system",
                "content": "Answer accurately with citations like [1], [2] when referencing context.",
            },
            {"role": "user", "content": prompt.strip()},
        ],
        temperature=0,
    )

    return response.choices[0].message.content


def generate_answer(
    query: str,
    retrieved_chunks: List[Dict],
    conversation_context: str = "",
) -> str:
    return generate_answer_from_context(
        query=query,
        context_chunks=retrieved_chunks,
        conversation_context=conversation_context,
        source_label="retrieved organizational documents",
    )


def generate_chat_response(
    query: str,
    conversation_context: str = "",
):
    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful enterprise assistant. "
                "Answer general questions clearly. Do not invent details not supported by context."
            ),
        },
    ]

    if conversation_context:
        messages.append(
            {
                "role": "user",
                "content": f"Conversation:\n{conversation_context}\n\nLatest question:\n{query}",
            }
        )
    else:
        messages.append({"role": "user", "content": query})

    return client.chat.completions.create(
        model=CHAT_MODEL,
        messages=messages,
        temperature=0.3,
    )
