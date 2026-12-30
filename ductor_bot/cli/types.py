"""Shared types for the CLI layer."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from ductor_bot.cli.timeout_controller import TimeoutController


_TASK_LABEL_PREFIX = "task:"

ModelSelectionOrigin = Literal["user", "policy", "infrastructure"]


def task_id_from_label(process_label: str) -> str:
    """Extract the task id from a ``task:<id>`` process label.

    Background tasks are the only requests labelled with this prefix
    (see ``TaskHub._run`` and ``ProcessRegistry.kill_for_task``).
    Returns an empty string for non-task labels.
    """
    if process_label.startswith(_TASK_LABEL_PREFIX):
        return process_label[len(_TASK_LABEL_PREFIX) :]
    return ""


class CLIResponse(BaseModel):
    """Response from a CLI call -- provider-agnostic."""

    session_id: str | None = None
    result: str = ""
    is_error: bool = False
    returncode: int | None = None
    stderr: str = ""
    timed_out: bool = False
    duration_ms: float | None = None
    duration_api_ms: float | None = None
    num_turns: int | None = None
    total_cost_usd: float | None = None
    usage: dict[str, Any] = Field(default_factory=dict)
    model_usage: dict[str, Any] = Field(default_factory=dict)

    @property
    def input_tokens(self) -> int:
        """Total input tokens (includes cache reads/writes)."""
        return int(self.usage.get("input_tokens", 0))

    @property
    def output_tokens(self) -> int:
        """Total output tokens."""
        return int(self.usage.get("output_tokens", 0))

    @property
    def total_tokens(self) -> int:
        """Combined input + output tokens for context tracking."""
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True, slots=True)
class AgentRequest:
    """Immutable specification for a CLI call."""

    prompt: str
    system_prompt: str | None = None
    append_system_prompt: str | None = None
    model_override: str | None = None
    provider_override: str | None = None
    reasoning_effort_override: str | None = None
    context_window_override: int | None = None
    inherit_topic_context: bool = False
    # Defaults to the least-trusted origin: callers that pass a model/provider
    # override must opt in explicitly when the target came from policy or from
    # persisted infrastructure state rather than from the user.
    model_selection_origin: ModelSelectionOrigin = "user"
    chat_id: int = 0
    topic_id: int | None = None
    user_id: int | None = None
    transport: str = "tg"
    process_label: str = "main"
    resume_session: str | None = None
    continue_session: bool = False
    timeout_seconds: float | None = None
    timeout_controller: TimeoutController | None = None
    model_notice: str = ""
    # A replacement must remain authorized for the original preference too.
    preferred_model: str = ""
    automatic_model: bool = False
    context_signature: str = ""
    interactive: bool = False
    on_session_id: Callable[[str], None] | None = None
    on_process_start: Callable[[int], None] | None = None
    on_execution_target: Callable[[str, str, str], None] | None = None


@dataclass(frozen=True, slots=True)
class AgentResponse:
    """Immutable result from a CLI call."""

    result: str
    returncode: int | None = None
    session_id: str | None = None
    is_error: bool = False
    cost_usd: float = 0.0
    total_tokens: int = 0
    input_tokens: int = 0
    num_turns: int = 0
    timed_out: bool = False
    duration_ms: float | None = None
    stream_fallback: bool = False
