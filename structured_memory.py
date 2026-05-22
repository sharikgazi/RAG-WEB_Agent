import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import DATA_DIR


class StructuredMemory:
    """Lightweight JSON memory for follow-ups: headlines + summaries only."""

    def __init__(self, session_id: str, max_entries: int = 8):
        self.session_id = session_id
        self.max_entries = max_entries
        self.store_path = DATA_DIR / "structured_memory" / f"{session_id}.json"
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        self.entries: List[Dict[str, Any]] = self._load()

    def _load(self) -> List[Dict[str, Any]]:
        if not self.store_path.exists():
            return []
        return json.loads(self.store_path.read_text(encoding="utf-8"))

    def _save(self) -> None:
        self.store_path.write_text(
            json.dumps(self.entries, indent=2),
            encoding="utf-8",
        )

    def get_entries(self) -> List[Dict[str, Any]]:
        return self.entries

    def add_interaction(
        self,
        base_query: str,
        refined_query: str,
        final_answer: str,
        handler: str,
        score_percentage: float,
        memory_object: Dict[str, Any],
    ) -> None:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "base_query": base_query,
            "refined_query": refined_query,
            "final_answer": final_answer[:500],
            "handler": handler,
            "score_percentage": score_percentage,
            "headline": memory_object.get("headline", ""),
            "summary": memory_object.get("summary", ""),
            "important_context": memory_object.get("important_context", []),
        }
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries = self.entries[-self.max_entries :]
        self._save()

    def build_lightweight_context(self) -> str:
        if not self.entries:
            return ""

        lines = []
        for index, entry in enumerate(self.entries[-5:], start=1):
            lines.append(
                f"[{index}] Headline: {entry.get('headline', '')}\n"
                f"    Summary: {entry.get('summary', '')}\n"
                f"    Handler: {entry.get('handler')} | Score: {entry.get('score_percentage')}%\n"
                f"    Previous Q: {entry.get('base_query', '')}\n"
                f"    Previous A (snippet): {entry.get('final_answer', '')[:200]}"
            )
        return "\n\n".join(lines)

    def clear(self) -> None:
        self.entries = []
        if self.store_path.exists():
            self.store_path.unlink()
