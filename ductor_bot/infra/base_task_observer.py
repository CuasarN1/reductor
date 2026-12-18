"""Base class for task-executing observers (cron, webhook)."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

from ductor_bot.cli.param_resolver import TaskOverrides, resolve_cli_config
from ductor_bot.session import SessionKey

if TYPE_CHECKING:
    from ductor_bot.cli.codex_cache import CodexModelCache
    from ductor_bot.cli.param_resolver import TaskExecutionConfig
    from ductor_bot.config import AgentConfig
    from ductor_bot.infra.task_runner import TaskResult
    from ductor_bot.workspace.paths import DuctorPaths

logger = logging.getLogger(__name__)

TaskRouteCallback = Callable[
    [SessionKey, str, TaskOverrides],
    Awaitable[TaskOverrides],
]


class BaseTaskObserver:
    """Shared base for observers that execute one-shot CLI tasks.

    Provides:
    - Config and cache storage
    - ``resolve_execution_config()`` for building CLI execution configs
    - ``log_execution_result()`` for shared post-execution logging
    """

    def __init__(
        self,
        paths: DuctorPaths,
        config: AgentConfig,
        codex_cache: CodexModelCache,
    ) -> None:
        self._paths = paths
        self._config = config
        self._codex_cache = codex_cache
        self._route_execution: TaskRouteCallback | None = None

    def set_execution_router(self, callback: TaskRouteCallback) -> None:
        """Install the orchestrator-owned policy/router callback."""
        self._route_execution = callback

    async def route_execution_overrides(
        self,
        key: SessionKey,
        prompt: str,
        overrides: TaskOverrides,
    ) -> TaskOverrides:
        """Resolve unpinned work once; preserve explicit task configuration pins."""
        if self._route_execution is None:
            return overrides
        return await self._route_execution(key, prompt, overrides)

    def resolve_execution_config(
        self,
        task_overrides: TaskOverrides,
    ) -> TaskExecutionConfig:
        """Build a CLI execution config from current settings and overrides."""
        if task_overrides.bind is not None:
            return task_overrides.bind()
        return resolve_cli_config(
            self._config,
            self._codex_cache,
            task_overrides=task_overrides,
        )

    def log_execution_result(
        self,
        result: TaskResult,
        label: str,
        job_id: str,
    ) -> None:
        """Log common post-execution details (timeout, stderr)."""
        if result.execution is None:
            return
        if result.execution.timed_out:
            logger.warning(
                "%s %s timed out after %.0fs",
                label,
                job_id,
                self._config.cli_timeout,
            )
        if result.execution.stderr:
            logger.debug("%s stderr (%s) bytes=%d", label, job_id, len(result.execution.stderr))
