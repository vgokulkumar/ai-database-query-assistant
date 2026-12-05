"""Query history and execution statistics manager."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class HistoryEntry:
    id: str
    timestamp: str
    question: str
    sql: str
    intent: str
    intent_source: str
    status: str  # success, empty, error, clarification, pending_confirmation
    row_count: int
    execution_time_ms: float
    nl_response: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class QueryHistory:
    """Maintains query history and summary statistics with optional JSON persistence."""

    def __init__(self, persist_path: Path | None = None, max_entries: int = 100) -> None:
        self._persist_path = persist_path
        self._max_entries = max_entries
        self._entries: list[HistoryEntry] = []
        if self._persist_path and self._persist_path.exists():
            self._load()

    def _load(self) -> None:
        if not self._persist_path:
            return
        try:
            raw = json.loads(self._persist_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                self._entries = [HistoryEntry(**item) for item in raw[-self._max_entries :]]
        except (OSError, ValueError, TypeError):
            self._entries = []

    def _save(self) -> None:
        if not self._persist_path:
            return
        try:
            self._persist_path.parent.mkdir(parents=True, exist_ok=True)
            payload = [e.to_dict() for e in self._entries[-self._max_entries :]]
            self._persist_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError:
            pass

    def add(
        self,
        question: str,
        sql: str,
        intent: str,
        intent_source: str,
        status: str,
        row_count: int = 0,
        execution_time_ms: float = 0.0,
        nl_response: str = "",
    ) -> HistoryEntry:
        entry = HistoryEntry(
            id=uuid.uuid4().hex[:10],
            timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            question=question,
            sql=sql,
            intent=intent,
            intent_source=intent_source,
            status=status,
            row_count=row_count,
            execution_time_ms=round(execution_time_ms, 2),
            nl_response=nl_response,
        )
        self._entries.insert(0, entry)
        if len(self._entries) > self._max_entries:
            self._entries = self._entries[: self._max_entries]
        self._save()
        return entry

    def list_entries(self) -> list[dict[str, Any]]:
        return [e.to_dict() for e in self._entries]

    def clear(self) -> None:
        self._entries.clear()
        self._save()

    def stats(self) -> dict[str, Any]:
        total = len(self._entries)
        successful = sum(1 for e in self._entries if e.status in {"success", "empty"})
        failed = sum(1 for e in self._entries if e.status == "error")
        clarifications = sum(1 for e in self._entries if e.status == "clarification")
        times = [e.execution_time_ms for e in self._entries if e.execution_time_ms > 0]
        avg_ms = round(sum(times) / len(times), 2) if times else 0.0
        return {
            "total_queries": total,
            "successful_queries": successful,
            "failed_queries": failed,
            "clarifications": clarifications,
            "avg_execution_time_ms": avg_ms,
        }
