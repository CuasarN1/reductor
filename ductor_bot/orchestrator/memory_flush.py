"""Pre-compaction silent memory flush + LLM-driven compaction (#77, #80).

When the CLI emits ``CompactBoundaryEvent`` mid-stream, this helper runs a
silent follow-up turn that instructs the agent to APPEND durable facts to
``memory_system/MAINMEMORY.md`` so the post-compaction context retains what
the user just told us (#77). When the resulting file grows past
``trigger_lines``, a second silent turn chains in to rewrite the file
densely -- preserving recent entries verbatim and compressing older
clusters into one dense semantic entry each (#80).

Design notes:
- Boundary detection is additive: unsubscribed callers see no change.
- Dedup is in-memory (``dict[SessionKey, float]`` of monotonic timestamps).
  Process restart is a natural reset; a duplicate flush would cost at most
  one extra CLI call, never corrupt memory.
- Errors during flush or compaction are logged at WARNING and swallowed.
  Memory maintenance must never delay the user turn.
"""

from __future__ import annotations

import contextlib
import logging
import time
from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ductor_bot.cli.types import AgentRequest
from ductor_bot.errors import CLIError
from ductor_bot.model_policy import SelectedModelTarget
from ductor_bot.orchestrator.privacy import (
    GLOBAL_MEMORY_RELATIVE_PATH,
    apply_memory_scope_to_prompt,
)
from ductor_bot.workspace.loader import read_file

if TYPE_CHECKING:
    from ductor_bot.bus.lock_pool import LockPool
    from ductor_bot.cli.service import CLIService
    from ductor_bot.config import MemoryCompactionConfig, MemoryFlushConfig
    from ductor_bot.session import SessionKey
    from ductor_bot.session.manager import SessionData
    from ductor_bot.workspace.paths import DuctorPaths

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SilentTarget:
    target: SelectedModelTarget
    session_id: str | None
    window: int | None = None
    signature: str = ""


class MemoryFlusher:
    """Tracks pre-compaction boundary events and runs silent flush + compact turns."""

    def __init__(  # noqa: PLR0913
        self,
        config: MemoryFlushConfig,
        cli_service: CLIService,
        compaction_config: MemoryCompactionConfig,
        paths: DuctorPaths,
        *,
        lock_pool: LockPool | None = None,
        session_resolver: Callable[[SessionKey, SessionData], Awaitable[SilentTarget | None]]
        | None = None,
    ) -> None:
        self._config = config
        self._cli = cli_service
        self._compaction = compaction_config
        self._paths = paths
        self._lock_pool = lock_pool
        self._session_resolver = session_resolver
        self._boundary_seen: set[SessionKey] = set()
        self._last_flushed: dict[SessionKey, float] = {}

    def set_lock_pool(self, lock_pool: LockPool) -> None:
        """Attach the shared ``LockPool`` after construction (late wiring)."""
        self._lock_pool = lock_pool

    def _session_lock(self, key: SessionKey) -> AbstractAsyncContextManager[object]:
        """Return an async context manager for the per-session lock.

        Falls back to ``nullcontext`` when no ``LockPool`` is attached so
        ``MemoryFlusher`` remains usable unlocked (e.g. in unit tests).
        """
        if self._lock_pool is None:
            return contextlib.nullcontext()
        return self._lock_pool.get(key.lock_key)

    async def _current_session(self, key: SessionKey, snapshot: SessionData) -> SilentTarget | None:
        if self._session_resolver is None:
            return SilentTarget(
                SelectedModelTarget(snapshot.model, snapshot.provider), snapshot.session_id
            )
        return await self._session_resolver(key, snapshot)

    def mark_boundary(self, key: SessionKey) -> None:
        """Record that a CompactBoundaryEvent was seen for this session."""
        self._boundary_seen.add(key)
        logger.debug("Memory flush: boundary marked chat=%d", key.chat_id)

    def should_flush(self, key: SessionKey) -> bool:
        """True when a flush is due for this session key."""
        if key not in self._boundary_seen:
            return False
        last = self._last_flushed.get(key)
        if last is None:
            return True
        return (time.monotonic() - last) > self._config.dedup_seconds

    def should_compact(self, memory_path: str = GLOBAL_MEMORY_RELATIVE_PATH) -> bool:
        """True when compaction is enabled and MAINMEMORY.md exceeds threshold."""
        if not self._compaction.enabled:
            return False
        content = read_file(self._paths.workspace / memory_path) or ""
        line_count = len(content.splitlines())
        return line_count >= self._compaction.trigger_lines

    async def maybe_flush(
        self,
        key: SessionKey,
        session: SessionData,
        *,
        memory_path: str = GLOBAL_MEMORY_RELATIVE_PATH,
    ) -> None:
        """Run the silent flush turn if due, and compaction if file is large."""
        if not self.should_flush(key):
            return
        await self.flush(key, session, memory_path=memory_path)
        if self.should_compact(memory_path):
            await self.compact(key, session, memory_path=memory_path)

    async def flush(
        self,
        key: SessionKey,
        session: SessionData,
        *,
        memory_path: str = GLOBAL_MEMORY_RELATIVE_PATH,
    ) -> None:
        """Run a silent flush turn resuming the current session."""
        session_id = session.session_id
        if not session_id:
            logger.debug("Memory flush skipped chat=%d: no resume session_id", key.chat_id)
            self._boundary_seen.discard(key)
            return

        deferred = False
        try:
            async with self._session_lock(key):
                current = await self._current_session(key, session)
                if current is None or not current.session_id:
                    deferred = True
                    # A flush needs the original conversation. Compaction below
                    # can still run from the scoped memory file alone.
                    return
                request = AgentRequest(
                    prompt=apply_memory_scope_to_prompt(self._config.flush_prompt, memory_path),
                    model_override=current.target.model,
                    preferred_model=current.target.preferred_model,
                    automatic_model=current.target.automatic_model,
                    provider_override=current.target.provider,
                    reasoning_effort_override=current.target.reasoning_effort,
                    context_window_override=current.window,
                    context_signature=current.signature,
                    user_id=key.user_id,
                    model_selection_origin="infrastructure",
                    chat_id=key.chat_id,
                    topic_id=key.topic_id,
                    transport=key.transport,
                    resume_session=current.session_id,
                    process_label="memory_flush",
                )
                logger.info("Memory flush firing chat=%d session=%s", key.chat_id, session_id[:8])
                await self._cli.execute(request)
        except (CLIError, RuntimeError, OSError) as exc:
            logger.warning("Memory flush failed chat=%d type=%s", key.chat_id, type(exc).__name__)
        finally:
            if not deferred:
                self._last_flushed[key] = time.monotonic()
                self._boundary_seen.discard(key)

    async def compact(
        self,
        key: SessionKey,
        session: SessionData,
        *,
        memory_path: str = GLOBAL_MEMORY_RELATIVE_PATH,
    ) -> None:
        """Run a silent compaction turn resuming the current session."""
        session_id = session.session_id
        if not session_id:
            logger.debug(
                "Memory compaction skipped chat=%d: no resume session_id",
                key.chat_id,
            )
            return

        prompt = apply_memory_scope_to_prompt(self._render_compact_prompt(), memory_path)
        try:
            async with self._session_lock(key):
                current = await self._current_session(key, session)
                if current is None:
                    return
                request = AgentRequest(
                    prompt=prompt,
                    model_override=current.target.model,
                    preferred_model=current.target.preferred_model,
                    automatic_model=current.target.automatic_model,
                    provider_override=current.target.provider,
                    reasoning_effort_override=current.target.reasoning_effort,
                    context_window_override=current.window,
                    context_signature=current.signature,
                    user_id=key.user_id,
                    model_selection_origin="infrastructure",
                    chat_id=key.chat_id,
                    topic_id=key.topic_id,
                    transport=key.transport,
                    resume_session=current.session_id,
                    process_label="memory_compact",
                )
                logger.info(
                    "Memory compaction firing chat=%d session=%s",
                    key.chat_id,
                    session_id[:8],
                )
                await self._cli.execute(request)
        except (CLIError, RuntimeError, OSError) as exc:
            logger.warning(
                "Memory compaction failed chat=%d type=%s", key.chat_id, type(exc).__name__
            )

    def _render_compact_prompt(self) -> str:
        """Render the compaction prompt, falling back to the default on typo errors.

        A user-configured template with an unknown ``{placeholder}`` (e.g. a
        typo like ``{preserv_days}``) must never suppress the real user turn.
        """
        fmt_kwargs = {
            "target_lines": self._compaction.target_lines,
            "preserve_days": self._compaction.preserve_recency_days,
        }
        try:
            return self._compaction.prompt.format(**fmt_kwargs)
        except (KeyError, IndexError) as exc:
            # Import locally: MemoryCompactionConfig is TYPE_CHECKING-only at module scope.
            from ductor_bot.config import MemoryCompactionConfig

            logger.warning(
                "Memory compaction prompt template has invalid placeholder (%s); "
                "falling back to default template.",
                exc,
            )
            default_prompt = MemoryCompactionConfig.model_fields["prompt"].default
            assert isinstance(default_prompt, str)
            return default_prompt.format(**fmt_kwargs)
