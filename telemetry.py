import json
import time
import traceback
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import TELEMETRY_DIR


@dataclass
class RequestTelemetry:
    request_id: str
    session_id: str
    route: str
    started_at: str
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    tool_calls: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    status: str = "ok"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class TelemetryLogger:
    def __init__(self, log_dir: Path = TELEMETRY_DIR):
        self.log_dir = log_dir

    def start(self, session_id: str, route: str = "pending") -> RequestTelemetry:
        return RequestTelemetry(
            request_id=str(uuid.uuid4()),
            session_id=session_id,
            route=route,
            started_at=datetime.now(timezone.utc).isoformat(),
        )

    def record_tool(self, telemetry: RequestTelemetry, tool_name: str) -> None:
        telemetry.tool_calls.append(tool_name)

    def record_tokens(self, telemetry: RequestTelemetry, usage: Optional[Any]) -> None:
        if not usage:
            return
        telemetry.prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
        telemetry.completion_tokens = getattr(usage, "completion_tokens", 0) or 0
        telemetry.total_tokens = getattr(usage, "total_tokens", 0) or (
            telemetry.prompt_tokens + telemetry.completion_tokens
        )

    def record_error(self, telemetry: RequestTelemetry, error: Exception) -> None:
        telemetry.status = "error"
        telemetry.errors.append(
            "".join(traceback.format_exception(type(error), error, error.__traceback__))
        )

    def finish(self, telemetry: RequestTelemetry, start_time: float) -> Dict[str, Any]:
        telemetry.latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        payload = telemetry.to_dict()
        log_file = self.log_dir / f"{telemetry.request_id}.json"
        log_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload
