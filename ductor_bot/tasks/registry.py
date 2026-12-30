"""Task registry: persistent CRUD for background tasks."""

from __future__ import annotations

import json
import logging
import secrets
import shutil
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from ductor_bot.cli.types import ModelSelectionOrigin
from ductor_bot.config import AUTO_MODEL_SELECTOR
from ductor_bot.tasks.models import TaskEntry, TaskSubmit, normalise_priority
from ductor_bot.tasks.ownership import RegistryOwner, durable_save
from ductor_bot.tasks.validation import unique_object, validate_registry

logger = logging.getLogger(__name__)

_PROMPT_PREVIEW_LEN = 80
_RESULT_PREVIEW_LEN = 200
_FINISHED_STATUSES = frozenset({"done", "failed", "cancelled"})


class TaskRegistry:
    """Persistent registry for background task metadata.

    Follows the same atomic-JSON pattern as ``NamedSessionRegistry``.
    Loading is read-only; the owning TaskHub performs restart recovery.
    """

    def __init__(self, registry_path: Path, tasks_dir: Path) -> None:
        self._path = registry_path
        self._tasks_dir = tasks_dir
        self._entries: dict[str, TaskEntry] = {}
        self._owner: RegistryOwner | None = None
        self._needs_migration = False
        self._load()

    def _load(self) -> None:
        # A failed reload poisons mutations even if a caller catches the error.
        # Keep the previous cache intact for diagnostics; never expose a partial load.
        self._loaded = False
        try:
            text = self._path.read_text(encoding="utf-8")
        except FileNotFoundError:
            if self._entries:
                raise ValueError("Task registry disappeared; refusing to overwrite") from None
            self._loaded = True
            return
        except (OSError, UnicodeError) as exc:
            raise ValueError("Unreadable task registry; refusing to overwrite") from exc
        try:
            data = json.loads(text, object_pairs_hook=unique_object)
            records = validate_registry(data, self._tasks_dir)
            needs_migration = data.get("schema_version", 1) == 1
            entries = {raw["task_id"]: TaskEntry.from_dict(raw) for raw in records}
        except (ValueError, KeyError, TypeError, OverflowError, RecursionError) as exc:
            raise ValueError(
                "Corrupt task registry schema or entries; refusing to overwrite"
            ) from exc
        self._entries = entries
        self._needs_migration = needs_migration
        self._loaded = True

    def _require_owner(self) -> None:
        if not self._loaded:
            raise ValueError("Task registry load failed; mutations and cleanup are disabled")
        if self._owner is None:
            raise RuntimeError("Task registry has no write owner")
        self._owner.assert_owned()

    def acquire_owner(self) -> None:
        """Fence concurrent hubs before reload or any mutation."""
        if self._owner is not None:
            self._owner.assert_owned()
            return
        owner = RegistryOwner(self._path.with_suffix(".owner.lock"))
        try:
            self._load()
            self._owner = owner
            if self._needs_migration:
                self._persist()
                self._needs_migration = False
        except BaseException:
            self._owner = None
            owner.close()
            raise

    def release_owner(self) -> None:
        owner, self._owner = self._owner, None
        if owner is not None:
            owner.close()

    def cleanup_orphans(self) -> int:
        """Remove orphaned entries and folders so nothing is left dangling.

        Called at startup and periodically.  Returns total items removed.
        """
        return self._cleanup_orphans()

    def _cleanup_orphans(self) -> int:  # noqa: C901 -- preserve active and undelivered records
        self._require_owner()
        removed = 0

        # 1. Registry entry without folder → drop entry
        for task_id in list(self._entries):
            entry = self._entries[task_id]
            if entry.status not in _FINISHED_STATUSES or entry.pending_result is not None:
                continue
            if not self.task_folder(task_id).is_dir():
                logger.info("Removing orphan registry entry %s (no folder)", task_id)
                del self._entries[task_id]
                removed += 1

        # 2. Folder without registry entry → delete folder
        #    Scan the default tasks_dir AND any per-agent tasks_dirs from entries.
        known = set(self._entries)
        scan_dirs: set[Path] = {self._tasks_dir}
        for entry in self._entries.values():
            if entry.tasks_dir:
                scan_dirs.add(Path(entry.tasks_dir))

        for tasks_dir in scan_dirs:
            if not tasks_dir.is_dir():
                continue
            for child in tasks_dir.iterdir():
                if child.is_dir() and child.name not in known:
                    logger.info("Removing orphan task folder %s (no registry entry)", child.name)
                    self._require_owner()
                    shutil.rmtree(child, ignore_errors=True)
                    self._require_owner()
                    removed += 1

        if removed:
            self._persist()
        return removed

    def _persist(self) -> None:
        self._require_owner()
        data: dict[str, Any] = {
            "schema_version": 2,
            "tasks": [e.to_dict() for e in self._entries.values()],
        }
        validate_registry(data, self._tasks_dir)
        try:
            durable_save(self._path, data, fence=self._require_owner)
        except BaseException:
            # Publication may have happened, or a new owner may have committed.
            # Never overwrite canonical state or return to a writable old cache.
            if self._owner is not None:
                self._owner.close()
            try:
                self._load()  # diagnostic reconciliation only; no write authority
            except (ValueError, OSError):
                self._entries = {}
            finally:
                self._loaded = False
            raise

    def bind_execution(  # noqa: PLR0913  -- one complete persisted identity
        self,
        task_id: str,
        *,
        provider: str,
        model: str,
        thinking: str,
        model_selection_origin: ModelSelectionOrigin,
        context_window: int | None,
        context_signature: str,
        inherit_context: bool,
        session_id: str,
        status: str,
        preferred_model: str = "",
        automatic_model: bool = False,
    ) -> TaskEntry:
        """Durably commit one complete task execution identity in a single save."""
        self._require_owner()
        current = self._entries.get(task_id)
        if current is None:
            raise ValueError(f"Task '{task_id}' not found")
        if not provider or not model or model == AUTO_MODEL_SELECTOR:
            raise ValueError("Task execution requires a concrete provider/model")
        if model_selection_origin not in {"user", "policy", "infrastructure"}:
            raise ValueError("Invalid task model selection origin")
        if session_id and (
            not current.session_id
            or session_id != current.session_id
            or provider != current.provider
            or model != current.model
            or context_window != current.context_window
            or context_signature != current.context_signature
            or inherit_context != current.inherit_context
        ):
            raise ValueError(
                "Task session ID is not attributed to the requested execution identity"
            )
        bound = replace(
            current,
            provider=provider,
            model=model,
            thinking=thinking,
            model_selection_origin=model_selection_origin,
            context_window=context_window,
            context_signature=context_signature,
            inherit_context=inherit_context,
            session_id=session_id,
            preferred_model=preferred_model,
            automatic_model=automatic_model,
            binding_history=current.binding_history
            + (
                (
                    {
                        "model": current.model,
                        "provider": current.provider,
                        "session_id": current.session_id,
                        "context": current.context_signature,
                    },
                )
                if not session_id and current.session_id
                else ()
            ),
            previous_session_id=(
                current.session_id
                if not session_id and current.session_id
                else current.previous_session_id
            ),
            status=status,
        )
        validate_registry({"schema_version": 2, "tasks": [bound.to_dict()]}, self._tasks_dir)
        self._entries[task_id] = bound
        self._persist()
        return bound

    def create(  # noqa: PLR0913  -- task entry fields have natural multi-arity
        self,
        submit: TaskSubmit,
        provider: str,
        model: str,
        *,
        thinking: str = "",
        tasks_dir: Path | None = None,
        priority: str = "",
    ) -> TaskEntry:
        """Create a new task entry and persist it.

        *tasks_dir* overrides the default tasks directory (for per-agent isolation).
        *priority* is coerced via ``normalise_priority`` (unknown ⇒ background).
        """
        self._require_owner()
        task_id = secrets.token_hex(4)
        resolved_dir = tasks_dir or self._tasks_dir
        entry = TaskEntry(
            task_id=task_id,
            chat_id=submit.chat_id,
            parent_agent=submit.parent_agent,
            name=submit.name or task_id,
            prompt_preview=submit.prompt[:_PROMPT_PREVIEW_LEN],
            provider=provider,
            model=model,
            status="running",
            run_id=secrets.token_hex(16),
            original_prompt=submit.prompt,
            thinking=thinking,
            tasks_dir=str(resolved_dir),
            thread_id=submit.thread_id,
            priority=normalise_priority(priority or submit.priority),
            # A private Telegram input identifies its sender. Legacy records without
            # this attribution could instead contain a synthesized notification DM.
            user_id=submit.user_id
            if submit.user_id is not None
            else (
                submit.chat_id
                if submit.transport == "tg" and type(submit.chat_id) is int and submit.chat_id > 0
                else None
            ),
            transport=submit.transport,
            model_selection_origin=submit.model_selection_origin or "infrastructure",
            context_window=submit.context_window,
            inherit_context=submit.inherit_context,
            context_signature=submit.context_signature,
            preferred_model=submit.preferred_model,
            automatic_model=submit.automatic_model,
        )
        self._entries[task_id] = entry

        # Create task folder with TASKMEMORY.md and rule files
        folder = self.task_folder(task_id)
        self._require_owner()
        folder.mkdir(parents=True, exist_ok=True)
        self._require_owner()
        _seed_task_folder(folder, entry, submit.prompt, provider, model)

        self._persist()
        logger.info("Task created id=%s name='%s' provider=%s", task_id, entry.name, provider)
        return entry

    def get(self, task_id: str) -> TaskEntry | None:
        return self._entries.get(task_id)

    def find_by_name(self, chat_id: int, name: str) -> TaskEntry | None:
        """Find a task by name within a chat."""
        lower = name.lower()
        for entry in self._entries.values():
            if entry.chat_id == chat_id and entry.name.lower() == lower:
                return entry
        return None

    def list_active(self, chat_id: int | None = None) -> list[TaskEntry]:
        """Return tasks with status 'running'."""
        entries = [
            e
            for e in self._entries.values()
            if e.status in {"running", "recovering", "interrupted"}
        ]
        if chat_id is not None:
            entries = [e for e in entries if e.chat_id == chat_id]
        return sorted(entries, key=lambda e: e.created_at)

    def list_all(
        self,
        chat_id: int | None = None,
        parent_agent: str | None = None,
    ) -> list[TaskEntry]:
        """Return all tasks (active + completed)."""
        entries = list(self._entries.values())
        if chat_id is not None:
            entries = [e for e in entries if e.chat_id == chat_id]
        if parent_agent is not None:
            entries = [e for e in entries if e.parent_agent == parent_agent]
        return sorted(entries, key=lambda e: e.created_at, reverse=True)

    def update_status(self, task_id: str, status: str, **kwargs: object) -> None:
        """Update a task's status and optional fields."""
        self._require_owner()
        entry = self._entries.get(task_id)
        if entry is None:
            return
        proposed = entry.to_dict()
        proposed["status"] = status
        proposed.update(kwargs)
        if status == "interrupted":
            proposed["interrupted"] = True
        incoming = kwargs.get("session_id")
        if incoming and entry.session_id and incoming != entry.session_id:
            proposed["previous_session_id"] = entry.session_id
            proposed["binding_history"] = [
                *entry.binding_history,
                {"model": entry.model, "provider": entry.provider, "session_id": entry.session_id},
            ]
        validate_registry({"schema_version": 2, "tasks": [proposed]}, self._tasks_dir)
        original = entry.to_dict()
        replacement = TaskEntry.from_dict(proposed)
        for key in entry.__dataclass_fields__:
            setattr(entry, key, getattr(replacement, key))
        try:
            self._persist()
        except BaseException:
            if self._loaded:
                restored = TaskEntry.from_dict(original)
                for key in entry.__dataclass_fields__:
                    setattr(entry, key, getattr(restored, key))
            raise

    def task_folder(self, task_id: str) -> Path:
        """Return the task's metadata folder.

        Uses the entry's stored ``tasks_dir`` when available (per-agent isolation),
        falling back to the registry-wide default.
        """
        entry = self._entries.get(task_id)
        if entry and entry.tasks_dir:
            return Path(entry.tasks_dir) / task_id
        return self._tasks_dir / task_id

    def taskmemory_path(self, task_id: str) -> Path:
        """Return the path to a task's TASKMEMORY.md."""
        return self.task_folder(task_id) / "TASKMEMORY.md"

    def cleanup_old(self, max_age_hours: int) -> int:
        """Remove completed/failed tasks older than *max_age_hours*."""
        cutoff = time.time() - max_age_hours * 3600
        to_remove: list[str] = []
        for task_id, entry in self._entries.items():
            if (
                entry.status in _FINISHED_STATUSES
                and entry.pending_result is None
                and entry.created_at < cutoff
            ):
                to_remove.append(task_id)
        return self._remove_entries(to_remove, "cleanup_old")

    def delete(self, task_id: str) -> bool:
        """Delete a single finished task (entry + folder).

        Only tasks with status done/failed/cancelled can be deleted.
        Returns ``True`` if deleted, ``False`` if not found or not deletable.
        """
        self._require_owner()
        entry = self._entries.get(task_id)
        if (
            entry is None
            or entry.status not in _FINISHED_STATUSES
            or entry.pending_result is not None
        ):
            return False
        self._remove_entries([task_id], "delete")
        return True

    def cleanup_finished(self, chat_id: int | None = None) -> int:
        """Remove all finished tasks (done/failed/cancelled) regardless of age."""
        to_remove: list[str] = []
        for task_id, entry in self._entries.items():
            if entry.status not in _FINISHED_STATUSES or entry.pending_result is not None:
                continue
            if chat_id is not None and entry.chat_id != chat_id:
                continue
            to_remove.append(task_id)
        return self._remove_entries(to_remove, "cleanup_finished")

    def _remove_entries(self, task_ids: list[str], label: str) -> int:
        """Delete entries and their folders from the registry."""
        self._require_owner()
        # Resolve folder paths before deleting entries (entries carry per-agent
        # tasks_dir overrides that task_folder() needs).
        folders = {tid: self.task_folder(tid) for tid in task_ids}
        for task_id in task_ids:
            del self._entries[task_id]
            folder = folders[task_id]
            if folder.is_dir():
                self._require_owner()
                shutil.rmtree(folder, ignore_errors=True)
                self._require_owner()
        if task_ids:
            self._persist()
            logger.info("%s removed %d task(s)", label, len(task_ids))
        return len(task_ids)


# -- Task folder seeding -------------------------------------------------------

_TASK_RULES = """\
# Task Agent Rules

You are a background task agent. You have NO direct user access.

## MANDATORY: Asking Questions

If you need ANY information to complete your task (missing details,
clarifications, user preferences), you MUST use this tool:

```bash
python3 tools/task_tools/ask_parent.py "your question here"
```

This forwards your question to the parent agent and returns immediately.
Do NOT write questions in your response — the user cannot see them.
After asking, finish your current work — you will be resumed with the answer.

## Other Tools (in `tools/task_tools/`)

- `python3 tools/task_tools/list_tasks.py` — List active tasks
- `python3 tools/task_tools/cancel_task.py TASK_ID` — Cancel a task
- `python3 tools/task_tools/delete_task.py TASK_ID` — Delete a finished task

## TASKMEMORY.md

Path: `{taskmemory_path}`

Under `## Progress` maintain exactly two lines starting with `Completed` and
`Next`. Describe verified actions and external effects on the first line and
the next safe step on the second. Use separate headings for other notes.
"""


def _seed_task_folder(
    folder: Path,
    entry: TaskEntry,
    prompt: str,
    provider: str,
    model: str,
) -> None:
    """Seed a task folder with TASKMEMORY.md and rule files."""
    taskmemory = folder / "TASKMEMORY.md"
    if not taskmemory.exists():
        taskmemory.write_text(
            f"# Task: {entry.name}\n\n"
            f"Created: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"Provider: {provider}/{model}\n\n"
            f"## Task Description\n\n"
            f"{prompt[:500]}\n\n"
            f"## Progress\n\n"
            f"_Update this section as you work._\n",
            encoding="utf-8",
        )

    # Deploy rule files for all providers
    rules_content = _TASK_RULES.format(taskmemory_path=taskmemory)
    for name in ("CLAUDE.md", "AGENTS.md", "GEMINI.md"):
        rules_path = folder / name
        rules_path.write_text(rules_content, encoding="utf-8")
