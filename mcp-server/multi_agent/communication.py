"""
Inter-Agent Communication Layer:
- Typed message passing
- Pub/Sub Event Bus
- Dependency-aware Priority Task Queue
- Shared context & artifact propagation helpers
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List


@dataclass
class AgentMessage:
    sender: str
    recipient: str
    topic: str
    payload: Dict[str, Any] = field(default_factory=dict)
    correlation_id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class EventBus:
    """In-process publish/subscribe event bus recording workflow events chronologically."""

    def __init__(self, initial_events: List[Dict[str, Any]] | None = None) -> None:
        self._subscribers: Dict[str, List[Callable[[Dict[str, Any]], None]]] = {}
        self.events: List[Dict[str, Any]] = list(initial_events or [])

    def subscribe(self, topic: str, handler: Callable[[Dict[str, Any]], None]) -> None:
        self._subscribers.setdefault(topic, []).append(handler)

    def publish(self, topic: str, sender: str, data: Dict[str, Any] | None = None) -> Dict[str, Any]:
        evt = {
            "event_id": uuid.uuid4().hex[:10],
            "topic": topic,
            "sender": sender,
            "data": data or {},
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self.events.append(evt)
        for handler in self._subscribers.get(topic, []) + self._subscribers.get("*", []):
            try:
                handler(evt)
            except Exception:
                pass
        return evt


class DependencyTaskQueue:
    """Resolves DAG task dependencies and yields ready tasks in dependency order."""

    def __init__(self, tasks: List[Dict[str, Any]]) -> None:
        self.tasks = tasks
        self._by_id = {t["task_id"]: t for t in tasks}

    def next_ready_task(self) -> Dict[str, Any] | None:
        for task in self.tasks:
            if task.get("status") != "pending":
                continue
            deps = task.get("depends_on") or []
            deps_satisfied = all(
                (self._by_id.get(d, {}).get("status") in {"completed", "skipped"})
                for d in deps
            )
            if deps_satisfied:
                return task
        return None

    def has_blocked_deadlock(self) -> bool:
        pending = [t for t in self.tasks if t.get("status") == "pending"]
        if not pending:
            return False
        if self.next_ready_task() is not None:
            return False
        # Deadlocked if a pending task depends on a failed or missing task
        return True
