import json
from typing import Dict, Optional

from config import CHAT_MODEL, client


def score_label(percentage: float) -> str:
    if percentage >= 70:
        return "Highly Correct"
    if percentage >= 50:
        return "Partially Correct"
    return "Low Confidence"


def score_answer(
    base_query: str,
    refined_query: str,
    answer: str,
    handler: str,
    citations: str = "",
) -> Dict:
    prompt = f"""
You are an answer quality evaluator for an enterprise knowledge assistant.

Score how well the answer addresses the user question using available context.

Handler used: {handler}
Base query: {base_query}
Refined query: {refined_query}
Answer: {answer}
Citations/context available: {citations[:1500] if citations else "None"}

Return JSON only:
{{
  "score_percentage": <integer 0-100>,
  "reason": "<short reason>"
}}

Scoring guide:
- 70-100: Highly Correct (complete, accurate, well grounded)
- 50-69: Partially Correct (some gaps or weak grounding)
- Below 50: Low Confidence (missing, wrong, or not grounded)
"""

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt.strip()}],
        temperature=0,
        response_format={"type": "json_object"},
    )

    try:
        payload = json.loads(response.choices[0].message.content)
        percentage = int(payload.get("score_percentage", 50))
    except (json.JSONDecodeError, TypeError, ValueError):
        percentage = 50

    percentage = max(0, min(100, percentage))
    return {
        "score_percentage": percentage,
        "score_label": score_label(percentage),
        "reason": payload.get("reason", "") if isinstance(payload, dict) else "",
    }
