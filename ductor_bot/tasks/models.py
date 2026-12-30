"""Data models for the background task system."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, cast

from ductor_bot.cli.types import ModelSelectionOrigin

# #79: allowed priority levels for background tasks. The scheduler gives
# ``interactive`` a concurrency-cap bypass so user-facing follow-ups stay
# responsive while heavy ``batch`` work runs. ``background`` is the default
# and behaves exactly as before. Unknown values coerce to ``background``.
TASK_PRIORITIES: tuple[str, ...] = ("interactive", "background", "batch")
_DEFAULT_PRIORITY: str = "background"


def normalise_priority(value: str | None) -> str:
    """Return a valid priority or the default (``background``)."""
    if value and value in TASK_PRIORITIES:
        return value
    return _DEFAULT_PRIORITY


@dataclass(slots=True)
class TaskSubmit:
    """Input for creating a background task."""

    chat_id: int
    prompt: str
    message_id: int
    thread_id: int | None
    parent_agent: str
    name: str = ""
    provider_override: str = ""
    model_override: str = ""
    thinking_override: str = ""
    priority: str = _DEFAULT_PRIORITY
    user_id: int | None = None
    transport: str = "tg"
    model_selection_origin: ModelSelectionOrigin | None = None
    context_window: int | None = None
    inherit_context: bool = False
    context_signature: str = ""
    preferred_model: str = ""
    automatic_model: bool = False


@dataclass(slots=True)
class TaskEntry:
    """Persisted task metadata."""

    task_id: str
    chat_id: int
    parent_agent: str
    name: str
    prompt_preview: str
    provider: str
    model: str
    status: str  # running/recovering/interrupted/blocked/done/failed/cancelled/waiting
    session_id: str = ""
    created_at: float = field(default_factory=time.time)
    completed_at: float = 0.0
    elapsed_seconds: float = 0.0
    error: str = ""
    result_preview: str = ""
    question_count: int = 0
    num_turns: int = 0
    last_question: str = ""
    original_prompt: str = ""
    thinking: str = ""
    tasks_dir: str = ""  # Agent's tasks directory (for per-agent folder resolution)
    thread_id: int | None = None  # Forum topic ID (for routing results back to topic)
    priority: str = _DEFAULT_PRIORITY  # #79: interactive | background | batch
    user_id: int | None = None
    transport: str = "tg"
    model_selection_origin: ModelSelectionOrigin = "user"
    context_window: int | None = None
    inherit_context: bool = False
    context_signature: str = ""
    preferred_model: str = ""
    automatic_model: bool = False
    interrupted: bool = False
    previous_session_id: str = ""
    binding_history: tuple[dict[str, str], ...] = ()

    run_id: str = ""  # One delivery identity per manual turn; stable across recovery.
    process_pid: int = 0  # -1 means launch was reserved but never checkpointed.
    pending_result: dict[str, Any] | None = None
    recovery_count: int = 0
    cancel_requested: bool = False

    def to_dict(self) -> dict[str, object]:
        d: dict[str, object] = {
            "task_id": self.task_id,
            "run_id": self.run_id,
            "process_pid": self.process_pid,
            "pending_result": self.pending_result,
            "recovery_count": self.recovery_count,
            "cancel_requested": self.cancel_requested,
            "chat_id": self.chat_id,
            "parent_agent": self.parent_agent,
            "name": self.name,
            "prompt_preview": self.prompt_preview,
            # #90: original_prompt MUST round-trip so that a restart mid-task
            # preserves the full prompt for resume/retry and for the parent
            # agent's "Original task: <prompt>" injection. prompt_preview
            # (80 chars) alone is too short.
            "original_prompt": self.original_prompt,
            "provider": self.provider,
            "model": self.model,
            "status": self.status,
            "session_id": self.session_id,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
            "elapsed_seconds": self.elapsed_seconds,
            "error": self.error,
            "result_preview": self.result_preview,
            "question_count": self.question_count,
            "num_turns": self.num_turns,
            "last_question": self.last_question,
            "thinking": self.thinking,
            "tasks_dir": self.tasks_dir,
            "priority": self.priority,
            "user_id": self.user_id,
            "transport": self.transport,
            "model_selection_origin": self.model_selection_origin,
            "context_window": self.context_window,
            "inherit_context": self.inherit_context,
            "context_signature": self.context_signature,
            "preferred_model": self.preferred_model,
            "automatic_model": self.automatic_model,
            "interrupted": self.interrupted,
            "previous_session_id": self.previous_session_id,
            "binding_history": list(self.binding_history),
        }
        if self.thread_id is not None:
            d["thread_id"] = self.thread_id
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TaskEntry:
        origin = d.get("model_selection_origin", "user")
        if origin not in {"user", "policy", "infrastructure"}:
            origin = "user"
        # Before v0.20.1 even a restart could be persisted as a plain failure.
        # Only an explicit false records a known pre-dispatch refusal.
        interrupted = d.get("interrupted")
        if not isinstance(interrupted, bool):
            interrupted = d.get("status") in ("failed", "cancelled")
        return cls(
            task_id=d["task_id"],
            run_id=d.get("run_id", ""),
            process_pid=d.get(
                "process_pid",
                -1 if d.get("status", "running") in {"running", "recovering", "interrupted"} else 0,
            ),
            pending_result=d.get("pending_result"),
            recovery_count=d.get("recovery_count", 0),
            cancel_requested=d.get("cancel_requested", False),
            chat_id=d["chat_id"],
            parent_agent=d.get("parent_agent", "main"),
            name=d.get("name", ""),
            prompt_preview=d.get("prompt_preview", ""),
            provider=d.get("provider", ""),
            model=d.get("model", ""),
            status=d.get("status", "running"),
            session_id=d.get("session_id", ""),
            created_at=d.get("created_at", 0.0),
            completed_at=d.get("completed_at", 0.0),
            elapsed_seconds=d.get("elapsed_seconds", 0.0),
            error=d.get("error", ""),
            result_preview=d.get("result_preview", ""),
            question_count=d.get("question_count", 0),
            num_turns=d.get("num_turns", 0),
            last_question=d.get("last_question", ""),
            # #90: .get(..., "") default preserves backward-compat for tasks.json
            # files written before the original_prompt field was persisted.
            original_prompt=d.get("original_prompt", ""),
            thinking=d.get("thinking", ""),
            tasks_dir=d.get("tasks_dir", ""),
            thread_id=d.get("thread_id"),
            priority=normalise_priority(d.get("priority")),
            user_id=d.get("user_id"),
            transport=d.get("transport") or "",
            model_selection_origin=cast("ModelSelectionOrigin", origin),
            context_window=d.get("context_window"),
            inherit_context=bool(d.get("inherit_context", False)),
            context_signature=str(d.get("context_signature", "")),
            preferred_model=str(d.get("preferred_model", "")),
            automatic_model=d.get("automatic_model", origin == "policy") is not False,
            binding_history=tuple(d.get("binding_history", [])),
            interrupted=interrupted,
            previous_session_id=str(d.get("previous_session_id", "")),
        )


@dataclass(slots=True)
class TaskInFlight:
    """In-memory tracking for a running task."""

    entry: TaskEntry
    asyncio_task: asyncio.Task[None] | None = field(default=None, repr=False)
    has_pending_question: bool = False
    routed: bool = False


@dataclass(slots=True)
class TaskResult:
    """Outcome delivered to parent agent after task completion."""

    task_id: str
    chat_id: int
    parent_agent: str
    name: str
    prompt_preview: str
    result_text: str
    status: str  # "done" | "failed" | "cancelled" | "timeout"
    elapsed_seconds: float
    provider: str
    model: str
    session_id: str = ""
    error: str = ""
    task_folder: str = ""
    delivery_id: str = ""
    original_prompt: str = ""
    thread_id: int | None = None
    user_id: int | None = None
    transport: str = ""
    allow_injection: bool = True
    notification_chat_id: int = 0
