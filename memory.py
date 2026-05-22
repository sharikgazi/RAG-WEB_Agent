import sqlite3
from datetime import datetime, timezone
from typing import Dict, List, Optional

from config import DATA_DIR


class ConversationMemory:
    def __init__(
        self,
        session_id: str,
        max_history: int = 12,
        db_path: Optional[str] = None,
    ):
        self.session_id = session_id
        self.max_history = max_history
        self.history: List[Dict[str, str]] = []
        self.db_path = db_path or str(DATA_DIR / "chat_memory.db")
        self._init_db()
        self._load_recent()

    def _init_db(self) -> None:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT,
                role TEXT,
                message TEXT,
                timestamp TEXT
            )
            """
        )
        conn.commit()
        conn.close()

    def _load_recent(self) -> None:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT role, message FROM conversations
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (self.session_id, self.max_history),
        )
        rows = list(reversed(cursor.fetchall()))
        conn.close()
        self.history = [{"role": role, "content": message} for role, message in rows]

    def add_message(self, role: str, content: str) -> None:
        self.history.append({"role": role, "content": content})
        if len(self.history) > self.max_history:
            self.history.pop(0)

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO conversations (session_id, role, message, timestamp)
            VALUES (?, ?, ?, ?)
            """,
            (
                self.session_id,
                role,
                content,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        conn.commit()
        conn.close()

    def get_history(self) -> List[Dict]:
        return self.history

    def build_context(self) -> str:
        if not self.history:
            return ""
        return "\n".join(
            f"{item['role']}: {item['content']}" for item in self.history
        )

    def clear_memory(self) -> None:
        self.history = []
