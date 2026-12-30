"""Strict on-disk task schema validation before migration or destructive cleanup."""

from __future__ import annotations

import math
from dataclasses import MISSING, fields
from pathlib import Path
from typing import Any

from ductor_bot.tasks.delivery import checkpoint_path, validate_component
from ductor_bot.tasks.models import TASK_PRIORITIES, TaskEntry, TaskResult

_INTEGER_FIELDS = {"notification_chat_id", "chat_id", "process_pid", "question_count", "num_turns", "recovery_count"}
_NUMBER_FIELDS = {"created_at", "completed_at", "elapsed_seconds"}
_NULLABLE_IDS = {"thread_id", "user_id"}
_STATUSES = {
    "running",
    "recovering",
    "interrupted",
    "blocked",
    "done",
    "failed",
    "cancelled",
    "waiting",
}


def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject duplicate JSON keys instead of silently discarding durable fields."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate task registry field: {key}")
        result[key] = value
    return result


def _valid_numeric_field(name: str, value: object) -> bool:
    if name in _INTEGER_FIELDS:
        return type(value) is int and -(2**63) <= value < 2 ** (64 if name == "chat_id" else 63)
    if name in _NUMBER_FIELDS:
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and 0 <= value <= 253402300799
            and math.isfinite(value)
        )
    if name in _NULLABLE_IDS:
        return value is None or (type(value) is int and -(2**63) <= value < 2**63)
    return value is None or (type(value) is int and 0 < value < 2**63)


_NUMERIC_FIELDS = _INTEGER_FIELDS | _NUMBER_FIELDS | _NULLABLE_IDS | {"context_window"}


def _valid_field(name: str, value: object) -> bool:
    if name in _NUMERIC_FIELDS:
        return _valid_numeric_field(name, value)
    if name in {"cancel_requested", "inherit_context", "automatic_model", "interrupted", "allow_injection"}:
        return type(value) is bool
    if name == "binding_history":
        return isinstance(value, list) and all(
            isinstance(item, dict)
            and set(item) in (
                {"model", "provider", "session_id"},
                {"model", "provider", "session_id", "context"},
            )
            and all(type(field) is str for field in item.values()) for item in value
        )
    if name == "pending_result":
        return value is None or type(value) is dict
    return type(value) is str


def _validate_record(raw: object, model: type[TaskEntry | TaskResult]) -> dict[str, Any]:
    names = {f.name for f in fields(model)}
    required = (
        {"task_id", "chat_id"}
        if model is TaskEntry
        else {f.name for f in fields(model) if f.default is MISSING}
    )
    if not isinstance(raw, dict) or not required <= raw.keys() or raw.keys() - names:
        raise ValueError("Corrupt task record fields; refusing to overwrite")
    for name, value in raw.items():
        if not _valid_field(name, value):
            raise ValueError(f"Invalid task field type/value: {name}")
    task_id = raw["task_id"]
    if not task_id.strip() or task_id in {".", ".."} or any(c in task_id for c in "/\\\0"):
        raise ValueError("Invalid task_id; refusing to overwrite")
    statuses = (
        _STATUSES if model is TaskEntry else {"done", "failed", "cancelled", "waiting", "timeout"}
    )
    if "status" in raw and raw["status"] not in statuses:
        raise ValueError("Unknown task status; refusing to overwrite")
    if "priority" in raw and raw["priority"] not in TASK_PRIORITIES:
        raise ValueError("Unknown task priority; refusing to overwrite")
    if "model_selection_origin" in raw and raw["model_selection_origin"] not in {
        "user",
        "policy",
        "infrastructure",
    }:
        raise ValueError("Unknown model selection origin; refusing to overwrite")
    for name in ("question_count", "num_turns", "recovery_count", "process_pid"):
        if name in raw and raw[name] < (-1 if name == "process_pid" else 0):
            raise ValueError(f"Invalid task counter/identity: {name}")
    return raw


def validate_registry(data: object, tasks_dir: Path | None = None) -> list[dict[str, Any]]:
    """Validate the entire snapshot before accepting even its first entry.

    Both versions retain historical defaults for omitted optional entry fields.
    Unknown fields fail closed rather than disappearing on the next v2 save.
    """
    if not isinstance(data, dict) or set(data) not in ({"tasks"}, {"schema_version", "tasks"}):
        raise ValueError("Missing/unknown task registry fields; refusing to overwrite")
    if "schema_version" in data and (
        type(data["schema_version"]) is not int or data["schema_version"] not in (1, 2)
    ):
        raise ValueError("Unsupported task registry schema; refusing to overwrite")
    if not isinstance(data["tasks"], list):
        raise TypeError("Task registry tasks must be a list; refusing to overwrite")
    entries: list[dict[str, Any]] = []
    seen: set[str] = set()
    for value in data["tasks"]:
        raw = _validate_record(value, TaskEntry)
        if raw["task_id"] in seen:
            raise ValueError("Duplicate task_id; refusing to overwrite")
        seen.add(raw["task_id"])
        if raw.get("pending_result") is not None:
            _validate_pending(raw, tasks_dir)
        entries.append(raw)
    return entries


def _validate_pending(raw: dict[str, Any], tasks_dir: Path | None) -> None:
    result = _validate_record(raw["pending_result"], TaskResult)
    validate_component(result.get("delivery_id", ""))
    entry = TaskEntry.from_dict(raw)
    for key in (
        "task_id",
        "chat_id",
        "parent_agent",
        "provider",
        "model",
        "transport",
        "thread_id",
        "session_id",
    ):
        default = None if key == "thread_id" else "tg" if key == "transport" else ""
        if result.get(key, default) != getattr(entry, key):
            raise ValueError("Pending result identity mismatch; refusing to overwrite")
    if not entry.run_id or result["delivery_id"] != f"task-{entry.task_id}-{entry.run_id}":
        raise ValueError("Pending result run identity mismatch")
    folder = Path(result.get("task_folder", ""))
    expected = Path(entry.tasks_dir) if entry.tasks_dir else tasks_dir
    if expected is not None and folder != expected / entry.task_id:
        raise ValueError("Pending result task folder mismatch")
    checkpoint_path(str(folder), entry.task_id, result["delivery_id"])
