"""Data models for background task tracking."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from ductor_bot.cli.types import ModelSelectionOrigin


@dataclass(slots=True)
class BackgroundSubmit:
    """Input for submitting a background task."""

    chat_id: int
    prompt: str
    message_id: int
    thread_id: int | None
    user_id: int | None = None
    reasoning_effort_override: str = ""
    model_selection_origin: ModelSelectionOrigin = "user"
    session_name: str = ""
    resume_session_id: str = ""
    provider_override: str = ""
    model_override: str = ""
    context_window: int | None = None
    inherit_topic_context: bool = False
    preferred_model: str = ""
    automatic_model: bool = False
    context_signature: str = ""


@dataclass(slots=True)
class BackgroundTask:
    """In-flight background task metadata."""

    task_id: str
    chat_id: int
    prompt: str
    message_id: int
    thread_id: int | None
    user_id: int | None
    reasoning_effort: str
    model_selection_origin: ModelSelectionOrigin
    provider: str
    model: str
    submitted_at: float
    context_window: int | None = None
    inherit_topic_context: bool = False
    preferred_model: str = ""
    automatic_model: bool = False
    context_signature: str = ""
    asyncio_task: asyncio.Task[None] | None = field(default=None, repr=False)
    session_name: str = ""
    resume_session_id: str = ""


@dataclass(slots=True)
class BackgroundResult:
    """Outcome delivered after a background task completes."""

    task_id: str
    chat_id: int
    message_id: int
    thread_id: int | None
    prompt_preview: str
    result_text: str
    status: str
    elapsed_seconds: float
    provider: str
    model: str
    session_name: str = ""
    session_id: str = ""
