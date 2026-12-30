"""Core orchestrator: routes messages through command and conversation flows."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from ductor_bot.background import (
    BackgroundSubmit,
    BackgroundTask,
)
from ductor_bot.cli.process_registry import ProcessRegistry
from ductor_bot.cli.service import CLIService, CLIServiceConfig
from ductor_bot.cli.types import ModelSelectionOrigin
from ductor_bot.config import AUTO_MODEL_SELECTOR, AgentConfig
from ductor_bot.cron.manager import CronManager
from ductor_bot.errors import (
    CLIError,
    CronError,
    SessionError,
    StreamError,
    WebhookError,
    WorkspaceError,
)
from ductor_bot.i18n import t
from ductor_bot.infra.docker import DockerManager
from ductor_bot.infra.inflight import InflightTracker
from ductor_bot.model_policy import (
    SelectedModelTarget,
    can_switch_models,
    filter_allowed_reasoning_efforts,
    is_model_allowed,
    is_model_policy_admin,
    is_reasoning_effort_allowed,
    model_denied_text,
    model_policy_admin_user_ids,
    model_switch_denied_text,
    reasoning_denied_text,
    request_policy_denial,
    resolve_model_policy,
    subject_id_for_key,
)
from ductor_bot.model_policy import (
    select_model_target_for_prompt as select_heuristic_model_target,
)
from ductor_bot.model_router import RouterCandidate, classify_model_target
from ductor_bot.orchestrator.access_admin import (
    access_change_command_guidance_text,
    access_change_denied_text,
    cmd_access,
    is_access_config_change_request,
)
from ductor_bot.orchestrator.commands import (
    cmd_context,
    cmd_cron,
    cmd_diagnose,
    cmd_memory,
    cmd_model,
    cmd_reset,
    cmd_reset_current,
    cmd_sessions,
    cmd_status,
    cmd_tasks,
    cmd_upgrade,
)
from ductor_bot.orchestrator.directives import parse_directives
from ductor_bot.orchestrator.flows import (
    StreamingCallbacks,
    heartbeat_flow,
    named_session_flow,
    named_session_streaming,
    normal,
    normal_streaming,
)
from ductor_bot.orchestrator.hooks import (
    DELEGATION_BRIEF,
    DELEGATION_REMINDER,
    MAINMEMORY_REMINDER,
    MessageHookRegistry,
    build_memory_reflection_hook,
)
from ductor_bot.orchestrator.memory_flush import MemoryFlusher, SilentTarget
from ductor_bot.orchestrator.observers import ObserverManager
from ductor_bot.orchestrator.privacy import (
    can_access_global_memory,
    global_memory_denied_text,
    is_global_memory_disclosure_request,
)
from ductor_bot.orchestrator.providers import ProviderManager
from ductor_bot.orchestrator.registry import CommandRegistry, OrchestratorResult
from ductor_bot.security import detect_suspicious_patterns
from ductor_bot.session import SessionKey, SessionManager
from ductor_bot.session.manager import SessionData
from ductor_bot.session.named import NamedSessionRegistry
from ductor_bot.webhook.manager import WebhookManager
from ductor_bot.workspace.paths import DuctorPaths

if TYPE_CHECKING:
    from ductor_bot.background import BackgroundObserver
    from ductor_bot.bus.bus import MessageBus
    from ductor_bot.bus.lock_pool import LockPool
    from ductor_bot.cli.param_resolver import TaskOverrides
    from ductor_bot.config import ModelRegistry
    from ductor_bot.multiagent.bus import AsyncInterAgentResult
    from ductor_bot.multiagent.supervisor import AgentSupervisor
    from ductor_bot.session.named import NamedSession
    from ductor_bot.tasks.hub import TaskHub
    from ductor_bot.tasks.models import TaskSubmit

logger = logging.getLogger(__name__)


_TextCallback = Callable[[str], Awaitable[None]]
_SystemStatusCallback = Callable[[str | None], Awaitable[None]]
_ReasoningCallback = Callable[[str], Awaitable[None]]
_AccessUserResolver = Callable[[str], Awaitable[int | None]]
_AccessUserDescriber = Callable[[int], str | None]


@dataclass(slots=True)
class NamedSessionRequest:
    """Parameters for submitting a named background session."""

    message_id: int
    thread_id: int | None
    provider_override: str | None = None
    model_override: str | None = None
    user_id: int | None = None


@dataclass(slots=True)
class _MessageDispatch:
    """Normalized input for one orchestrator message routing pass."""

    key: SessionKey
    text: str
    cmd: str
    streaming: bool = False
    allow_recovery: bool = True
    on_text_delta: _TextCallback | None = None
    on_tool_activity: _TextCallback | None = None
    on_system_status: _SystemStatusCallback | None = None
    on_reasoning_delta: _ReasoningCallback | None = None

    def streaming_callbacks(self) -> StreamingCallbacks:
        """Bundle the streaming callbacks into a StreamingCallbacks instance."""
        return StreamingCallbacks(
            on_text_delta=self.on_text_delta,
            on_tool_activity=self.on_tool_activity,
            on_system_status=self.on_system_status,
            on_reasoning_delta=self.on_reasoning_delta,
        )


class Orchestrator:
    """Routes messages through command dispatch and conversation flows."""

    def __init__(
        self,
        config: AgentConfig,
        paths: DuctorPaths,
        *,
        docker_container: str = "",
        agent_name: str = "main",
        interagent_port: int = 8799,
    ) -> None:
        self._config = config
        self._paths: DuctorPaths = paths
        self._docker: DockerManager | None = None
        self._providers = ProviderManager(config)
        config.model_policy._codex_inventory = self._providers.codex_policy_inventory
        self._sessions = SessionManager(paths.sessions_path, config)
        self._named_sessions = NamedSessionRegistry(paths.named_sessions_path)
        self._process_registry = ProcessRegistry()
        self._lock_pool: LockPool | None = None
        self._cli_service = CLIService(
            config=CLIServiceConfig(
                working_dir=str(paths.workspace),
                default_model=config.model,
                provider=config.provider,
                max_turns=config.max_turns,
                max_budget_usd=config.max_budget_usd,
                permission_mode=config.permission_mode,
                reasoning_effort=config.reasoning_effort,
                gemini_api_key=config.gemini_api_key,
                docker_container=docker_container,
                claude_cli_parameters=tuple(config.cli_parameters.claude),
                codex_cli_parameters=tuple(config.cli_parameters.codex),
                codex_app_server="off" if config.docker.enabled else config.codex_app_server,
                gemini_cli_parameters=tuple(config.cli_parameters.gemini),
                antigravity_cli_parameters=tuple(config.cli_parameters.antigravity),
                agent_name=agent_name,
                interagent_port=interagent_port,
                transcribe_command=config.transcription.audio_command,
                video_transcribe_command=config.transcription.video_command,
                model_policy=config.model_policy,
                model_policy_admin_user_ids=model_policy_admin_user_ids(config),
            ),
            models=self._providers.models,
            available_providers=frozenset(),
            process_registry=self._process_registry,
        )
        self._cli_service.inventory_denial = self._providers.inventory_denial
        self._cron_manager = CronManager(jobs_path=paths.cron_jobs_path)
        self._webhook_manager = WebhookManager(hooks_path=paths.webhooks_path)
        self._observers = ObserverManager(config, paths)
        self._providers._codex_cache_fn = lambda: (
            self._observers.codex_cache_obs.get_cache() if self._observers.codex_cache_obs else None
        )
        self._providers.gemini_cache_fn = lambda: (
            self._observers.gemini_cache_obs.get_cache()
            if self._observers.gemini_cache_obs
            else None
        )

        async def _heartbeat_handler(
            chat_id: int,
            topic_id: int | None = None,
            prompt: str | None = None,
            ack_token: str | None = None,
        ) -> str | None:
            return await self.handle_heartbeat(
                SessionKey(chat_id=chat_id, topic_id=topic_id),
                prompt=prompt,
                ack_token=ack_token,
            )

        self._observers.heartbeat.set_heartbeat_handler(_heartbeat_handler)
        self._observers.heartbeat.set_busy_check(self.is_chat_busy)
        stale_max = config.cli_timeout * 2
        self._observers.heartbeat.set_stale_cleanup(
            lambda: self._process_registry.kill_stale(stale_max)
        )
        self._api_stop: Callable[[], Awaitable[None]] | None = None
        self._inflight_tracker = InflightTracker(paths.inflight_turns_path)
        self._memory_flusher: MemoryFlusher | None = (
            MemoryFlusher(
                config.memory_flush,
                self._cli_service,
                config.memory_compaction,
                paths,
                session_resolver=self.resolve_silent_session,
            )
            if config.memory_flush.enabled
            else None
        )
        self._hook_registry = MessageHookRegistry()
        self._hook_registry.register(MAINMEMORY_REMINDER)
        self._hook_registry.register(DELEGATION_BRIEF)
        self._hook_registry.register(DELEGATION_REMINDER)
        if config.memory_reflection.enabled:
            self._hook_registry.register(build_memory_reflection_hook(config.memory_reflection))
        self._supervisor: AgentSupervisor | None = None  # Set by AgentSupervisor after creation
        self._task_hub: TaskHub | None = None  # Set by supervisor or __main__.py
        self._access_user_resolver: _AccessUserResolver | None = None
        self._access_user_describer: _AccessUserDescriber | None = None
        self._command_registry = CommandRegistry()
        self._register_commands()

    @property
    def paths(self) -> DuctorPaths:
        """Public access to resolved workspace paths."""
        return self._paths

    @property
    def task_hub(self) -> TaskHub | None:
        """Public access to the task hub (None when tasks are disabled)."""
        return self._task_hub

    @property
    def config(self) -> AgentConfig:
        """Public access to the agent config."""
        return self._config

    @property
    def inflight_tracker(self) -> InflightTracker:
        """Public access to the inflight turn tracker."""
        return self._inflight_tracker

    @property
    def named_sessions(self) -> NamedSessionRegistry:
        """Public access to the named session registry."""
        return self._named_sessions

    @property
    def available_providers(self) -> frozenset[str]:
        """Public access to the set of authenticated providers."""
        return self._providers.available_providers

    @property
    def cli_service(self) -> CLIService:
        """Public access to the CLI service."""
        return self._cli_service

    @property
    def process_registry(self) -> ProcessRegistry:
        """Public access to the process registry."""
        return self._process_registry

    @property
    def bg_observer(self) -> BackgroundObserver | None:
        """Public access to the background observer."""
        return self._observers.background

    @property
    def supervisor(self) -> AgentSupervisor | None:
        """Public access to the agent supervisor."""
        return self._supervisor

    @supervisor.setter
    def supervisor(self, value: AgentSupervisor | None) -> None:
        self._supervisor = value

    def set_task_hub(self, hub: TaskHub) -> None:
        """Inject the task hub (called by supervisor or startup wiring)."""
        self._task_hub = hub
        hub.start_maintenance()

    async def resolve_silent_session(
        self, key: SessionKey, snapshot: SessionData
    ) -> SilentTarget | None:
        """Resolve auxiliary work without mutating the live conversation."""
        current = await self._sessions.get_active(key)
        if (
            current is None
            or not current.session_id
            or current.session_id != snapshot.session_id
            or current.provider != snapshot.provider
            or current.model != snapshot.model
        ):
            logger.info("Silent turn skipped: session target changed chat=%s", key.chat_id)
            return None
        try:
            target = self._providers.resolve_preference(
                SelectedModelTarget(
                    current.model,
                    current.provider,
                    preferred_model=current.preferred_model,
                    automatic_model=current.model_origin in ("policy", "automatic"),
                ),
                subject_id_for_key(key),
            )
        except ValueError:
            logger.warning("Auxiliary turn skipped: no permitted replacement")
            return None
        if request_policy_denial(
            self._config,
            subject_id_for_key(key),
            target.model,
            provider=target.provider,
            reasoning_effort=target.reasoning_effort or self._config.reasoning_effort,
        ):
            return None
        window = None
        compatible = current.model == target.model
        if target.provider == "codex" and compatible:
            from ductor_bot.orchestrator.context_window import resolve_context_window

            choice = current.applied_context.get("codex", "auto")
            cache = self._providers.codex_cache
            try:
                window = resolve_context_window(
                    choice, cache.get_model(target.model) if cache and cache.verified else None
                )
            except ValueError:
                return None
            previous = current.applied_context_effective.get("codex")
            signature = self.context_signature("codex", target.model, window)
            if previous and not signature.endswith(":unknown") and previous != signature:
                compatible = False
        return SilentTarget(
            target,
            current.session_id if compatible else None,
            window,
            self.context_signature(target.provider, target.model, window),
        )

    async def context_choice(self, key: SessionKey) -> str:
        if key.transport != "tg":
            return "auto"
        session = await self._sessions.get_active(key)
        return (
            session.context_choices.get(str(key.user_id or key.chat_id), "auto")
            if session
            else "auto"
        )

    async def topic_context_window(self, key: SessionKey, provider: str, model: str) -> int | None:
        """Resolve a validated topic choice for a new Codex request."""
        if key.transport != "tg" or provider != "codex":
            return None
        from ductor_bot.orchestrator.context_window import resolve_context_window

        session = await self._sessions.get_active(key)
        choice = (
            session.context_choices.get(str(key.user_id or key.chat_id), "auto")
            if session
            else "auto"
        )
        if choice == "auto":
            return None
        cache = self._providers.codex_cache
        model_info = cache.get_model(model) if cache and cache.verified else None
        if model_info is None or model_info.context_window is None:
            # Missing discovery metadata cannot invalidate a user's choice.
            if session and session.applied_context.get(provider) == choice:
                previous = session.applied_context_effective.get(provider, "")
                previous_model, _, value = previous.rpartition(":")
                if previous_model == model and value.isdecimal() and int(value) >= 8192:
                    return int(value)
            raise ValueError(t("context.unavailable"))
        try:
            return resolve_context_window(choice, model_info)
        except ValueError:
            logger.warning(
                "Stored context choice invalid after model refresh; resetting to auto "
                "provider=%s model=%s choice=%s",
                provider,
                model,
                choice,
            )
            await self._sessions.set_context_choice(key, "auto")
            return None

    def context_signature(self, provider: str, model: str, window: int | None) -> str:
        """Identity and effective size of a Codex context, including model default."""
        if provider != "codex":
            return ""
        cache = self._providers.codex_cache
        info = cache.get_model(model) if cache and cache.verified else None
        effective = window if window is not None else (info.context_window if info else None)
        return f"{model}:{effective if effective is not None else 'unknown'}"

    async def route_task_submit(
        self,
        submit: TaskSubmit,
        session_target: SelectedModelTarget | None,
    ) -> SelectedModelTarget:
        """Apply this agent's router and model policy to TaskHub work."""
        key = SessionKey(
            chat_id=submit.chat_id,
            topic_id=submit.thread_id,
            user_id=submit.user_id,
            transport=submit.transport,
        )
        selected = await self.resolve_policy_execution_target(
            key,
            submit.prompt,
            inherit_context=submit.inherit_context,
            provider_override=submit.provider_override or None,
            model_override=submit.model_override or None,
            reasoning_effort_override=submit.thinking_override or None,
            selection_origin=submit.model_selection_origin
            or (
                "user"
                if submit.provider_override or submit.model_override or submit.thinking_override
                else "infrastructure"
            ),
            session_target=session_target,
        )
        if submit.inherit_context and submit.user_id is not None:
            submit.context_window = await self.topic_context_window(
                key, selected.provider, selected.model
            )
        submit.context_signature = self.context_signature(
            selected.provider, selected.model, submit.context_window
        )
        return selected

    async def route_task_overrides(
        self,
        key: SessionKey,
        prompt: str,
        overrides: TaskOverrides,
    ) -> TaskOverrides:
        """Route cron/webhook execution while preserving their CLI parameters."""
        from ductor_bot.cli.param_resolver import (
            TaskExecutionConfig,
            TaskOverrides,
            assemble_execution_config,
        )

        selected = await self.resolve_policy_execution_target(
            key,
            prompt,
            inherit_context=False,
            provider_override=overrides.provider,
            model_override=overrides.model,
            reasoning_effort_override=overrides.reasoning_effort,
            selection_origin="infrastructure",
        )

        def bind() -> TaskExecutionConfig:
            # The dependency queue can outlive a cache refresh or policy reload.
            user_id = subject_id_for_key(key)
            if selected.preferred_model and not self._providers.has_verified_inventory(
                selected.provider
            ):
                raise ValueError(t("model.inventory_changed"))
            current = self._providers.resolve_preference(selected, user_id)
            if reason := self._providers.inventory_denial(
                current.provider,
                current.model,
                current.reasoning_effort or self._config.reasoning_effort,
                pending_preference=current.preferred_model,
                automatic_model=current.automatic_model,
            ):
                raise ValueError(reason)
            denial = request_policy_denial(
                self._config,
                user_id,
                current.model,
                provider=current.provider,
                reasoning_effort=current.reasoning_effort or self._config.reasoning_effort,
            )
            if denial:
                raise ValueError(denial)
            return assemble_execution_config(
                self._config,
                current.provider,
                current.model,
                (current.reasoning_effort or self._config.reasoning_effort)
                if current.provider == "codex"
                else "",
                overrides.cli_parameters,
            )

        return TaskOverrides(
            bind=bind,
            provider=selected.provider,
            model=selected.model,
            reasoning_effort=selected.reasoning_effort,
            cli_parameters=overrides.cli_parameters,
        )

    def set_access_user_resolver(self, resolver: _AccessUserResolver | None) -> None:
        """Inject a transport-specific username -> user id resolver for /access."""
        self._access_user_resolver = resolver

    def set_access_user_describer(self, describer: _AccessUserDescriber | None) -> None:
        """Inject a transport-specific user id -> display label resolver for /access."""
        self._access_user_describer = describer

    async def resolve_access_username(self, username: str) -> int | None:
        """Resolve a username for access commands when the transport supports it."""
        if self._access_user_resolver is None:
            return None
        return await self._access_user_resolver(username)

    def describe_access_user(self, user_id: int) -> str | None:
        """Return a human-readable access-list label for a user id, if known."""
        if self._access_user_describer is None:
            return None
        return self._access_user_describer(user_id)

    @classmethod
    async def create(
        cls,
        config: AgentConfig,
        *,
        agent_name: str = "main",
    ) -> Orchestrator:
        """Async factory: build Orchestrator.

        Workspace must already be initialized by the caller (``__main__.load_config``).
        """
        from ductor_bot.orchestrator.lifecycle import create_orchestrator

        return await create_orchestrator(config, agent_name=agent_name)

    @property
    def models(self) -> ModelRegistry:
        """Public access to the model registry (delegates to ProviderManager)."""
        return self._providers.models

    def automatic_default_target(self, key: SessionKey) -> SelectedModelTarget | None:
        """Choose a currently available, policy-approved model for a fresh session."""
        user_id = subject_id_for_key(key)
        provider = self._config.provider
        configured = self._config.model
        available = self._providers.available_models()
        by_model = {(item.provider, item.model): item for item in available}
        if configured != AUTO_MODEL_SELECTOR:
            pin = SelectedModelTarget(configured, self.models.provider_for(configured))
            try:
                return self._providers.resolve_preference(pin, user_id)
            except ValueError:
                return None
        preferred = [
            *((provider, name) for name in self._providers.preferred_models(provider)),
            *sorted(pair for pair in by_model if pair[0] == provider),
        ]
        for pair in preferred:
            item = by_model.get(pair)
            if item is None or not is_model_allowed(
                self._config, user_id, item.model, provider=item.provider
            ):
                continue
            effort = None
            if item.provider == "codex":
                efforts = filter_allowed_reasoning_efforts(
                    self._config, user_id, item.reasoning_efforts
                )
                if not efforts:
                    continue
                effort = (
                    self._config.reasoning_effort
                    if self._config.reasoning_effort in efforts
                    else efforts[0]
                )
            logger.info("Automatic execution target provider=%s model=%s", *pair)
            return SelectedModelTarget(item.model, item.provider, effort, automatic_model=True)
        return None

    async def select_execution_target(  # noqa: C901, PLR0912
        self,
        key: SessionKey,
        prompt: str,
        *,
        session_target: SelectedModelTarget | None = None,
    ) -> SelectedModelTarget | None:
        """Select an automatic execution target, with deterministic fallback.

        When a conversation already has execution history, ``session_target``
        pins routing to that provider/model.  The router may still tune Codex
        reasoning effort, but it cannot move a follow-up away from its context.
        """
        user_id = subject_id_for_key(key)
        pinned = session_target
        if pinned is None and self._config.model != AUTO_MODEL_SELECTOR:
            pinned = SelectedModelTarget(
                self._config.model, self.models.provider_for(self._config.model)
            )
        if pinned is not None:
            resolved = self._providers.resolve_preference(pinned, user_id)
            if (
                session_target is None
                or resolved.model != pinned.model
                or resolved.preferred_model
                or not self._providers.has_verified_inventory(pinned.provider)
            ):
                return resolved
            session_target = resolved
        fallback = session_target
        if fallback is None:
            fallback = select_heuristic_model_target(
                self._config,
                user_id,
                prompt,
                default_model=(
                    self.default_model_for_provider(self._config.provider)
                    if self._config.model == AUTO_MODEL_SELECTOR
                    else self._config.model
                ),
                provider_for=self.models.provider_for,
            )
        if fallback is None or not self._providers.is_available_model(
            fallback.provider,
            fallback.model,
            include_hidden=session_target is not None and not session_target.automatic_model,
        ):
            fallback = self.automatic_default_target(key)
        router = self._config.model_policy.router
        if not router.enabled:
            return self._providers.resolve_preference(fallback, user_id) if fallback else None

        candidates: list[RouterCandidate] = []
        for available in self._providers.available_models():
            if session_target is not None and (
                available.model != session_target.model
                or available.provider != session_target.provider
            ):
                continue
            if not is_model_allowed(
                self._config,
                user_id,
                available.model,
                provider=available.provider,
            ):
                continue
            efforts: tuple[str, ...] = ()
            if available.provider == "codex":
                efforts = filter_allowed_reasoning_efforts(
                    self._config,
                    user_id,
                    available.reasoning_efforts,
                )
                if not efforts:
                    continue
            candidates.append(
                RouterCandidate(
                    model=available.model,
                    provider=available.provider,
                    reasoning_efforts=efforts,
                    description=available.description,
                )
            )

        fallback = self._available_router_fallback(fallback, candidates)
        if session_target is not None and fallback is None:
            # Callers that permit policy-driven migration resolve it before classification.
            return session_target
        if len(candidates) == 1 and len(candidates[0].reasoning_efforts) <= 1:
            # There is no meaningful choice to classify. This is common for
            # pinned non-Codex resumes and tightly constrained user policies.
            only = candidates[0]
            return fallback or SelectedModelTarget(
                model=only.model,
                provider=only.provider,
                reasoning_effort=(only.reasoning_efforts[0] if only.reasoning_efforts else None),
            )
        router_target = self._providers.resolve_router_target(
            router.provider, router.candidates, router.model, router.reasoning_effort
        )
        if router_target is None:
            logger.warning("Model router inventory unavailable; using deterministic fallback")
            return fallback

        selected = await classify_model_target(
            self._cli_service,
            router,
            prompt,
            tuple(candidates),
            router_target=router_target,
            chat_id=key.chat_id,
            topic_id=key.topic_id,
            user_id=key.user_id,
            transport=key.transport,
        )
        # Discovery can change while the stateless classifier is running.
        choice = selected or fallback
        return self._providers.resolve_preference(choice, user_id) if choice else None

    async def _chat_policy_target(
        self, key: SessionKey, pinned: SelectedModelTarget | None, user_id: int
    ) -> SelectedModelTarget | None:
        """Apply the effective policy to new chats and previously saved targets."""
        provider = pinned.provider if pinned else self._config.provider
        if (
            provider == "codex"
            and key.transport == "tg"
            and not is_model_policy_admin(self._config, user_id)
        ):
            policy = resolve_model_policy(self._config.model_policy, user_id)
            if policy.reserve_model:
                return SelectedModelTarget(
                    policy.reserve_model, "codex", "medium", automatic_model=True
                )
            if policy.reserve_status == "empty":
                raise ValueError(t("model.reserve_exhausted"))
            if (
                policy.reserve_status == "ready"
                and not pinned
                and self._config.model != AUTO_MODEL_SELECTOR
            ):
                pinned = SelectedModelTarget(self._config.model, provider)
        if pinned and not is_model_allowed(
            self._config, user_id, pinned.preferred_model or pinned.model, provider=provider
        ):
            return await self._replace_disallowed_chat_pin(key, pinned, user_id)
        return None

    async def _replace_disallowed_chat_pin(
        self, key: SessionKey, pin: SelectedModelTarget, user_id: int
    ) -> SelectedModelTarget | None:
        """Choose an allowed Codex target after a saved chat pin loses local access."""
        from ductor_bot.orchestrator.context_window import resolve_context_window

        if pin.provider != "codex" or not self._providers.has_verified_inventory("codex"):
            return None
        context = await self.context_choice(key)
        if not self._providers.has_verified_inventory("codex"):
            return None
        cache = self._providers.codex_cache
        available = {
            model.model for model in self._providers.available_models() if model.provider == "codex"
        }
        for name in dict.fromkeys([*self._providers.preferred_models("codex"), *sorted(available)]):
            if name not in available or not is_model_allowed(
                self._config, user_id, name, provider="codex"
            ):
                continue
            try:
                resolve_context_window(context, cache.get_model(name) if cache else None)
                selected = self._providers.resolve_preference(
                    SelectedModelTarget(name, "codex", automatic_model=True), user_id
                )
            except ValueError:
                continue
            if selected.model == name and not selected.preferred_model:
                logger.info("Policy changed the saved chat target from %s to %s", pin.model, name)
                return selected
        return None

    def _validate_model_overrides(
        self,
        user_id: int | None,
        selection_origin: ModelSelectionOrigin,
        has_manual_override: bool,
        reasoning_effort_override: str | None,
    ) -> None:
        if (
            selection_origin == "user"
            and has_manual_override
            and not can_switch_models(self._config, user_id)
        ):
            raise ValueError(model_switch_denied_text())
        if reasoning_effort_override and not is_reasoning_effort_allowed(
            self._config, user_id, reasoning_effort_override
        ):
            raise ValueError(reasoning_denied_text(reasoning_effort_override))

    async def resolve_policy_execution_target(  # noqa: C901, PLR0913
        self,
        key: SessionKey,
        prompt: str,
        *,
        provider_override: str | None = None,
        model_override: str | None = None,
        reasoning_effort_override: str | None = None,
        selection_origin: ModelSelectionOrigin = "infrastructure",
        inherit_context: bool = True,
        session_target: SelectedModelTarget | None = None,
        replace_disallowed_chat_pin: bool = False,
    ) -> SelectedModelTarget:
        """Resolve one execution target and enforce the caller's model policy.

        Explicit infrastructure pins (cron configuration, persisted sessions,
        or an agent's task-tool choice) skip classification but still pass the
        model/reasoning allowlists.  Unpinned work is classified exactly once.
        Resume callers provide ``session_target``. Chat callers can also opt in
        to replacing a saved pin that the caller's policy no longer permits.
        """
        user_id = subject_id_for_key(key)
        has_explicit_target = bool(provider_override or model_override)
        has_manual_override = bool(provider_override or model_override or reasoning_effort_override)
        self._validate_model_overrides(
            user_id, selection_origin, has_manual_override, reasoning_effort_override
        )
        pinned = session_target
        if replace_disallowed_chat_pin and not has_manual_override and user_id is not None:
            candidate = await self._chat_policy_target(key, pinned, user_id)
            if candidate is not None:
                return candidate
        if has_explicit_target:
            model = model_override or AUTO_MODEL_SELECTOR
            provider = provider_override or (
                self._config.provider
                if model == AUTO_MODEL_SELECTOR
                else self.models.provider_for(model)
            )
            if model == AUTO_MODEL_SELECTOR:
                model = self.default_model_for_provider(provider) or next(
                    iter(
                        sorted(
                            i.model
                            for i in self._providers.available_models()
                            if i.provider == provider
                        )
                    ),
                    "",
                )
            if not model or self.models.provider_for(model) != provider:
                raise ValueError(t("model.pinned_unavailable", model=model or provider))
            pinned = SelectedModelTarget(
                model,
                provider,
                reasoning_effort_override,
                automatic_model=not model_override or model_override == AUTO_MODEL_SELECTOR,
            )

        # Apply the topic contract before choosing among substitutes.
        preference = pinned
        if not preference and self._config.model != AUTO_MODEL_SELECTOR:
            preference = SelectedModelTarget(
                self._config.model, self.models.provider_for(self._config.model)
            )
        if (
            inherit_context
            and preference
            and preference.provider == "codex"
            and self._providers.has_verified_inventory("codex")
            and not self._providers.is_available_model(
                "codex",
                preference.preferred_model or preference.model,
                include_hidden=not preference.automatic_model,
            )
        ):
            pinned = self._providers.resolve_preference(
                preference, user_id, context_choice=await self.context_choice(key)
            )

        selected: SelectedModelTarget | None
        if pinned and (reasoning_effort_override or pinned.provider != "codex"):
            selected = self._providers.resolve_preference(pinned, user_id)
        else:
            selected = await self.select_execution_target(key, prompt, session_target=pinned)
        if selected is None or not selected.model or selected.model == AUTO_MODEL_SELECTOR:
            raise ValueError(t("model.pinned_unavailable", model=self._config.model))
        selected = replace(
            selected, automatic_model=preference.automatic_model if preference else True
        )
        if selected.provider == "codex" and reasoning_effort_override:
            selected = self._providers.resolve_preference(
                replace(selected, reasoning_effort=reasoning_effort_override),
                user_id,
            )

        denial = request_policy_denial(
            self._config,
            user_id,
            selected.model,
            provider=selected.provider,
            reasoning_effort=selected.reasoning_effort or self._config.reasoning_effort,
        )
        if denial:
            raise ValueError(denial)
        return selected

    def _available_router_fallback(
        self,
        fallback: SelectedModelTarget | None,
        candidates: list[RouterCandidate],
    ) -> SelectedModelTarget | None:
        """Keep legacy fallback semantics while rejecting unavailable targets."""
        if fallback is None:
            return None
        candidate = next(
            (
                item
                for item in candidates
                if item.model == fallback.model and item.provider == fallback.provider
            ),
            candidates[0] if candidates else None,
        )
        if candidate is None:
            return None
        effort: str | None = None
        if candidate.provider == "codex":
            desired = fallback.reasoning_effort or self._config.reasoning_effort
            effort = (
                desired
                if desired in candidate.reasoning_efforts
                else candidate.reasoning_efforts[0]
            )
        return SelectedModelTarget(
            model=candidate.model,
            provider=candidate.provider,
            reasoning_effort=effort,
        )

    @property
    def gemini_api_key_mode(self) -> bool:
        """Return cached Gemini API-key mode status."""
        return self._providers.gemini_api_key_mode

    def refresh_gemini_api_key_mode(self) -> bool:
        """Force a fresh read of Gemini auth settings (bypasses the cache)."""
        return self._providers.refresh_gemini_api_key_mode()

    @property
    def active_provider_name(self) -> str:
        """Human-readable name for the active CLI provider."""
        return self._providers.active_provider_name

    async def handle_message(
        self, key: SessionKey, text: str, *, allow_recovery: bool = True
    ) -> OrchestratorResult:
        """Main entry point: route message to appropriate handler."""
        dispatch = _MessageDispatch(
            key=key, text=text, cmd=text.strip().lower(), allow_recovery=allow_recovery
        )
        return await self._handle_message_impl(dispatch)

    async def handle_message_streaming(  # noqa: PLR0913
        self,
        key: SessionKey,
        text: str,
        *,
        on_text_delta: _TextCallback | None = None,
        on_tool_activity: _TextCallback | None = None,
        on_system_status: _SystemStatusCallback | None = None,
        on_reasoning_delta: _ReasoningCallback | None = None,
    ) -> OrchestratorResult:
        """Main entry point with streaming support."""
        dispatch = _MessageDispatch(
            key=key,
            text=text,
            cmd=text.strip().lower(),
            streaming=True,
            on_text_delta=on_text_delta,
            on_tool_activity=on_tool_activity,
            on_system_status=on_system_status,
            on_reasoning_delta=on_reasoning_delta,
        )
        return await self._handle_message_impl(dispatch)

    async def _handle_message_impl(self, dispatch: _MessageDispatch) -> OrchestratorResult:
        self._process_registry.clear_abort(dispatch.key.chat_id)
        self._process_registry.clear_topic_abort(dispatch.key.chat_id, dispatch.key.topic_id)
        logger.info("Message received chars=%d", len(dispatch.text))

        patterns = detect_suspicious_patterns(dispatch.text)
        if patterns:
            logger.warning("Suspicious input patterns: %s", ", ".join(patterns))

        try:
            return await self._route_message(dispatch)
        except asyncio.CancelledError:
            raise
        except (CLIError, StreamError, SessionError, CronError, WebhookError, WorkspaceError):
            logger.exception("Domain error in handle_message")
            return OrchestratorResult(text="An internal error occurred. Please try again.")
        except (OSError, RuntimeError, ValueError, TypeError, KeyError):
            logger.exception("Unexpected error in handle_message")
            return OrchestratorResult(text="An internal error occurred. Please try again.")

    def text_denial(self, key: SessionKey, text: str) -> OrchestratorResult | None:
        """Apply the same access and memory guards to initial and in-flight input."""
        user_id = subject_id_for_key(key)
        if is_access_config_change_request(text):
            if is_model_policy_admin(self._config, user_id):
                return OrchestratorResult(text=access_change_command_guidance_text())
            return OrchestratorResult(text=access_change_denied_text())

        if is_global_memory_disclosure_request(text) and not can_access_global_memory(
            self._config,
            key,
        ):
            return OrchestratorResult(text=global_memory_denied_text())
        return None

    async def _route_message(  # noqa: C901, PLR0911, PLR0912
        self, dispatch: _MessageDispatch
    ) -> OrchestratorResult:
        result = await self._command_registry.dispatch(
            dispatch.cmd,
            self,
            dispatch.key,
            dispatch.text,
        )
        if result is not None:
            return result

        if denial := self.text_denial(dispatch.key, dispatch.text):
            return denial
        user_id = subject_id_for_key(dispatch.key)
        await self._ensure_docker()

        # _known_model_ids only covers Claude + Gemini IDs (refreshed on Gemini
        # cache updates).  Codex model IDs live in a separate dynamic cache, so
        # merge them in here before parsing so that directives like @gpt-5.4
        # route to the Codex provider instead of falling through to the default.
        known_ids = self._providers._known_model_ids
        codex_cache = self._providers._codex_cache_fn() if self._providers._codex_cache_fn else None
        if codex_cache is not None:
            known_ids = known_ids | frozenset(m.id for m in codex_cache.models)
        # A saved or configured ID remains a directive after retirement. Do not
        # reinterpret arbitrary mentions or prompt text as retirement signals.
        if dispatch.text.lstrip().startswith("@"):
            active = await self._sessions.get_active(dispatch.key)
            known_ids = known_ids | ({self._config.model} - {AUTO_MODEL_SELECTOR})
            if active:
                known_ids = known_ids | (
                    {active.model, active.preferred_model} - {"", AUTO_MODEL_SELECTOR}
                )
        directives = parse_directives(dispatch.text, known_ids)

        # Check if a leading @directive matches a named session
        if directives.raw_directives:
            first_key = next(iter(directives.raw_directives))
            ns = self._named_sessions.get(dispatch.key.chat_id, first_key)
            if ns is not None:
                session_prompt = directives.cleaned or dispatch.text
                if dispatch.streaming:
                    return await named_session_streaming(
                        self,
                        dispatch.key,
                        first_key,
                        session_prompt,
                        cbs=dispatch.streaming_callbacks(),
                    )
                return await named_session_flow(self, dispatch.key, first_key, session_prompt)

        if directives.is_directive_only and directives.has_model:
            model = directives.model or ""
            provider = self.models.provider_for(model)
            if not can_switch_models(self._config, user_id):
                return OrchestratorResult(text=model_switch_denied_text())
            if not self.is_model_allowed_for_user(user_id, model, provider=provider):
                return OrchestratorResult(text=model_denied_text(model))
            return OrchestratorResult(
                text=f"Next message will use: {directives.model}\n"
                f"(Send a message with @{directives.model} <text> to use it.)",
            )

        prompt_text = directives.cleaned or dispatch.text
        if directives.has_model and not can_switch_models(
            self._config, subject_id_for_key(dispatch.key)
        ):
            return OrchestratorResult(text=model_switch_denied_text())

        if dispatch.streaming:
            return await normal_streaming(
                self,
                dispatch.key,
                prompt_text,
                model_override=directives.model,
                cbs=dispatch.streaming_callbacks(),
            )

        return await normal(
            self,
            dispatch.key,
            prompt_text,
            model_override=directives.model,
            allow_recovery=dispatch.allow_recovery,
        )

    def _register_commands(self) -> None:
        reg = self._command_registry
        reg.register_async("/new", cmd_reset)
        reg.register_async("/reset", cmd_reset_current)
        reg.register_async("/reset ", cmd_reset_current)
        # /stop is handled entirely by the Middleware abort path (before the lock)
        # and never reaches the orchestrator command registry.
        reg.register_async("/status", cmd_status)
        reg.register_async("/model", cmd_model)
        reg.register_async("/model ", cmd_model)
        reg.register_async("/context", cmd_context)
        reg.register_async("/context ", cmd_context)
        reg.register_async("/memory", cmd_memory)
        reg.register_async("/cron", cmd_cron)
        reg.register_async("/diagnose", cmd_diagnose)
        reg.register_async("/upgrade", cmd_upgrade)
        reg.register_async("/sessions", cmd_sessions)
        reg.register_async("/tasks", cmd_tasks)
        reg.register_async("/access", cmd_access)
        reg.register_async("/access ", cmd_access)

    def register_multiagent_commands(self) -> None:
        """Register /agents, /agent_start, /agent_stop, /agent_restart commands.

        Called by the AgentSupervisor after setting ``_supervisor``.
        """
        from ductor_bot.multiagent.commands import (
            cmd_agent_restart,
            cmd_agent_start,
            cmd_agent_stop,
            cmd_agents,
        )

        reg = self._command_registry
        reg.register_async("/agents", cmd_agents)
        reg.register_async("/agent_start", cmd_agent_start)
        reg.register_async("/agent_start ", cmd_agent_start)
        reg.register_async("/agent_stop", cmd_agent_stop)
        reg.register_async("/agent_stop ", cmd_agent_stop)
        reg.register_async("/agent_restart", cmd_agent_restart)
        reg.register_async("/agent_restart ", cmd_agent_restart)
        logger.info("Multi-agent commands registered")

    async def reset_session(self, key: SessionKey) -> None:
        """Reset the session for a given key."""
        await self._sessions.reset_session(key)
        logger.info("Session reset")

    async def reset_current_provider_session(self, key: SessionKey) -> str:
        """Reset the bucket the user is currently on, keeping that provider active.

        Unlike ``reset_active_provider_session`` (``/new`` -> config default), this
        clears the *currently active* provider's bucket and stays on it.
        """
        active = await self._sessions.get_active(key)
        if active is None:
            model, provider = self.resolve_runtime_target(self._config.model)
        else:
            model, provider = active.model, active.provider
        await self._sessions.reset_provider_session(key, provider=provider, model=model)
        logger.info("Current provider session reset provider=%s model=%s", provider, model)
        return provider

    async def reset_active_provider_session(self, key: SessionKey) -> str:
        """Reset the active provider bucket to the config-default model.

        ``/new`` acts as a "factory reset" -- the bucket cleared is the one
        tied to ``config.model`` (resolved via provider mapping), not the
        bucket the user last switched to via ``/model``. This matches the
        behaviour users expect from a reset command (issue #82).
        """
        model, provider = self.resolve_runtime_target(self._config.model)
        await self._sessions.reset_provider_session(
            key,
            provider=provider,
            model=model,
            model_origin="automatic" if self._config.model == AUTO_MODEL_SELECTOR else "configured",
        )
        logger.info("Active provider session reset provider=%s model=%s", provider, model)
        return provider

    async def abort(self, chat_id: int, topic_id: int | None = None) -> int:
        """Kill active CLI processes for *chat_id* (optionally scoped to *topic_id*).

        When ``topic_id`` is provided (``/stop`` from a specific topic),
        only the foreground CLI processes registered under that
        ``(chat_id, topic_id)`` pair are killed. Background tasks and
        named sessions are left alone — they are not topic-tagged in
        the current model and have their own management surfaces
        (``/tasks``, ``/sessions``) so /stop should not double up.

        When ``topic_id`` is ``None`` (legacy callers / ``/stop_all``)
        the chat-wide sweep runs as before: every process for the chat
        plus every background task and named session.
        """
        if topic_id is not None:
            return await self._process_registry.kill_by_chat_topic(chat_id, topic_id)
        killed = await self._process_registry.kill_all(chat_id)
        if self._observers.background:
            killed += await self._observers.background.cancel_all(chat_id)
        self._named_sessions.end_all(chat_id)
        return killed

    def interrupt(self, chat_id: int) -> int:
        """Send SIGINT to active CLI processes for *chat_id*.

        Unlike :meth:`abort` this does not kill or unregister the processes.
        It sends a soft interrupt so the CLI can cancel the current tool
        execution (equivalent to pressing ESC in the terminal).
        """
        return self._process_registry.interrupt_all(chat_id)

    async def abort_all(self) -> int:
        """Kill all active CLI processes across all chats on this agent."""
        return await self._process_registry.kill_all_active()

    def resolve_runtime_target(self, requested_model: str | None = None) -> tuple[str, str]:
        """Resolve requested model to the effective ``(model, provider)`` pair."""
        return self._providers.resolve_runtime_target(requested_model)

    def wire_observers_to_bus(
        self,
        bus: MessageBus,
        *,
        wake_handler: Callable[[int, str], Awaitable[str | None]] | None = None,
        wake_targets: Callable[[], list[int]] | None = None,
    ) -> None:
        """Wire all observer result callbacks to the message bus."""
        self._observers.wire_to_bus(bus, wake_handler=wake_handler, wake_targets=wake_targets)
        bus.set_injector(self)
        self._lock_pool = bus.lock_pool
        # Share the bus lock pool with MemoryFlusher so silent flush / compact
        # turns serialize against concurrent user turns on the same SessionKey.
        if self._memory_flusher is not None:
            self._memory_flusher.set_lock_pool(bus.lock_pool)

    async def handle_heartbeat(
        self,
        key: SessionKey,
        *,
        prompt: str | None = None,
        ack_token: str | None = None,
    ) -> str | None:
        """Run a heartbeat turn in the main session. Returns alert text or None."""
        logger.debug("Heartbeat flow starting")
        if self._lock_pool is not None:
            lock = self._lock_pool.get(key.lock_key)
            async with lock:
                return await heartbeat_flow(self, key, prompt=prompt, ack_token=ack_token)
        return await heartbeat_flow(self, key, prompt=prompt, ack_token=ack_token)

    async def bind_named_followup(
        self,
        key: SessionKey,
        ns: NamedSession,
        text: str,
    ) -> NamedSession:
        if ns.transport != key.transport or (ns.user_id is not None and key.user_id != ns.user_id):
            raise ValueError(t("session.not_found", name=ns.name))
        selected = await self.resolve_policy_execution_target(
            key,
            text,
            session_target=SelectedModelTarget(
                ns.model,
                ns.provider,
                ns.reasoning_effort or None,
                ns.preferred_model,
                ns.automatic_model,
            ),
        )
        window = await self.topic_context_window(key, selected.provider, selected.model)
        signature = self.context_signature(selected.provider, selected.model, window)
        return self._named_sessions.bind_execution(ns, selected, window, signature, text)

    async def submit_named_session(
        self,
        chat_id: int,
        prompt: str,
        request: NamedSessionRequest,
    ) -> tuple[str, str]:
        """Submit a new named background session. Returns (task_id, session_name)."""
        if self._observers.background is None:
            msg = "Background observer not initialized"
            raise RuntimeError(msg)

        model_selection_origin: ModelSelectionOrigin = (
            "user" if request.provider_override or request.model_override else "infrastructure"
        )
        selected = await self.resolve_policy_execution_target(
            SessionKey(
                chat_id=chat_id,
                topic_id=request.thread_id,
                user_id=request.user_id,
                transport="tg",
            ),
            prompt,
            provider_override=request.provider_override,
            model_override=request.model_override,
            selection_origin=model_selection_origin,
        )
        if not request.provider_override and not request.model_override:
            model_selection_origin = "policy"

        context_window = await self.topic_context_window(
            SessionKey.telegram(chat_id, request.thread_id, request.user_id),
            selected.provider,
            selected.model,
        )
        ns = self._named_sessions.create(
            chat_id,
            selected.provider,
            selected.model,
            prompt,
            reasoning_effort=selected.reasoning_effort or "",
            preferred_model=selected.preferred_model,
            automatic_model=selected.automatic_model,
            user_id=request.user_id,
            context_window=context_window,
            context_signature=self.context_signature(
                selected.provider, selected.model, context_window
            ),
        )
        sub = BackgroundSubmit(
            chat_id=chat_id,
            prompt=prompt,
            message_id=request.message_id,
            thread_id=request.thread_id,
            user_id=request.user_id,
            reasoning_effort_override=selected.reasoning_effort or "",
            model_selection_origin=model_selection_origin,
            session_name=ns.name,
            context_signature=ns.context_signature,
            context_window=context_window,
            inherit_topic_context=True,
            provider_override=selected.provider,
            model_override=selected.model,
            preferred_model=selected.preferred_model,
            automatic_model=selected.automatic_model,
        )
        try:
            task_id = self._observers.background.submit(sub, None)
        except Exception:
            self._named_sessions.release(ns)
            raise
        return task_id, ns.name

    async def submit_named_followup_bg(  # noqa: PLR0913
        self,
        chat_id: int,
        session_name: str,
        prompt: str,
        message_id: int,
        thread_id: int | None,
        user_id: int | None = None,
    ) -> str:
        """Submit a background follow-up to an existing named session. Returns task_id."""
        if self._observers.background is None:
            msg = "Background observer not initialized"
            raise RuntimeError(msg)

        ns = self._named_sessions.get(chat_id, session_name)
        if ns is None:
            msg = f"Session '{session_name}' not found"
            raise ValueError(msg)
        if ns.status == "ended":
            msg = f"Session '{session_name}' has ended"
            raise ValueError(msg)
        if ns.status == "running":
            msg = f"Session '{session_name}' is still processing"
            raise ValueError(msg)
        effective_user_id = user_id if user_id is not None else ns.user_id
        ns = await self.bind_named_followup(
            SessionKey(
                chat_id=chat_id,
                topic_id=thread_id,
                user_id=effective_user_id,
                transport=ns.transport,
            ),
            ns,
            prompt,
        )
        sub = BackgroundSubmit(
            chat_id=chat_id,
            prompt=prompt,
            message_id=message_id,
            thread_id=thread_id,
            user_id=effective_user_id,
            reasoning_effort_override=ns.reasoning_effort,
            model_selection_origin="infrastructure",
            session_name=session_name,
            context_signature=ns.context_signature,
            context_window=ns.context_window,
            inherit_topic_context=True,
            resume_session_id=ns.session_id,
            provider_override=ns.provider,
            model_override=ns.model,
            preferred_model=ns.preferred_model,
            automatic_model=ns.automatic_model,
        )
        try:
            return self._observers.background.submit(sub, None)
        except Exception:
            self._named_sessions.release(ns)
            raise

    async def end_named_session(self, chat_id: int, name: str) -> bool:
        """Kill process and end a named session."""
        ns = self._named_sessions.get(chat_id, name)
        if ns is None:
            return False
        await self._process_registry.kill_by_label(chat_id, f"ns:{name}")
        self._process_registry.clear_label_abort(chat_id, f"ns:{name}")
        return self._named_sessions.end_session(chat_id, name)

    def is_known_model(self, candidate: str) -> bool:
        """Return True if *candidate* is a recognized model ID for any provider."""
        return self._providers.is_known_model(candidate)

    def default_model_for_provider(self, provider: str) -> str:
        """Return the default model ID for a provider, or empty string if unknown."""
        return self._providers.default_model_for_provider(provider)

    def resolve_session_directive(self, key: str) -> tuple[str, str] | None:
        """Resolve a ``@key`` directive to ``(provider, model)`` or ``None``."""
        return self._providers.resolve_session_directive(key)

    def is_model_allowed_for_user(
        self,
        user_id: int | None,
        model_id: str,
        *,
        provider: str = "",
    ) -> bool:
        """Return whether a model is allowed by the configured user policy."""
        from ductor_bot.model_policy import is_model_allowed

        return is_model_allowed(self._config, user_id, model_id, provider=provider)

    def get_named_session(self, chat_id: int, name: str) -> NamedSession | None:
        """Look up a named session."""
        return self._named_sessions.get(chat_id, name)

    def list_named_sessions(self, chat_id: int) -> list[NamedSession]:
        """List active named sessions for a chat."""
        return self._named_sessions.list_active(chat_id)

    async def list_topic_sessions(self, chat_id: int) -> list[SessionData]:
        """Return fresh topic sessions for *chat_id*."""
        all_sessions = await self._sessions.list_active_for_chat(chat_id)
        return [s for s in all_sessions if s.topic_id is not None]

    def active_background_tasks(self, chat_id: int | None = None) -> list[BackgroundTask]:
        """Return active background tasks, optionally filtered by chat_id."""
        if self._observers.background is None:
            return []
        return self._observers.background.active_tasks(chat_id)

    def is_chat_busy(self, chat_id: int, topic_id: int | None = None) -> bool:
        """Check if a chat has active CLI processes."""
        if self._process_registry.has_active(chat_id, topic_id):
            return True
        if self._lock_pool is None:
            return False
        if topic_id is not None:
            return self._lock_pool.is_locked((chat_id, topic_id))
        return self._lock_pool.any_locked_for_chat(chat_id)

    async def _ensure_docker(self) -> None:
        """Health-check Docker before CLI calls; auto-recover or fall back."""
        from ductor_bot.orchestrator.lifecycle import ensure_docker

        await ensure_docker(self)

    def set_config_hot_reload_handler(
        self,
        handler: Callable[[AgentConfig, dict[str, object]], None],
    ) -> None:
        """Register an external hot-reload callback (e.g. TelegramBot auth update)."""
        self._config_hot_reload_handler = handler

    def _on_config_hot_reload(self, config: AgentConfig, hot: dict[str, object]) -> None:
        """Apply hot-reloaded config fields to dependent services."""
        if "model_policy" in hot:
            config.model_policy._codex_inventory = self._providers.codex_policy_inventory
        if any(
            k in hot
            for k in (
                "model",
                "provider",
                "max_turns",
                "max_budget_usd",
                "permission_mode",
                "reasoning_effort",
                "cli_parameters",
                "codex_app_server",
                "model_policy",
                "allowed_user_ids",
            )
        ):
            self._cli_service.update_config(
                CLIServiceConfig(
                    working_dir=str(self._paths.workspace),
                    default_model=config.model,
                    provider=config.provider,
                    max_turns=config.max_turns,
                    max_budget_usd=config.max_budget_usd,
                    permission_mode=config.permission_mode,
                    reasoning_effort=config.reasoning_effort,
                    gemini_api_key=config.gemini_api_key,
                    docker_container=self._cli_service._config.docker_container,
                    claude_cli_parameters=tuple(config.cli_parameters.claude),
                    codex_cli_parameters=tuple(config.cli_parameters.codex),
                    codex_app_server="off" if config.docker.enabled else config.codex_app_server,
                    gemini_cli_parameters=tuple(config.cli_parameters.gemini),
                    antigravity_cli_parameters=tuple(config.cli_parameters.antigravity),
                    transcribe_command=config.transcription.audio_command,
                    video_transcribe_command=config.transcription.video_command,
                    model_policy=config.model_policy,
                    model_policy_admin_user_ids=model_policy_admin_user_ids(config),
                    agent_name=self._cli_service._config.agent_name,
                    interagent_port=self._cli_service._config.interagent_port,
                )
            )

        if "model" in hot:
            self._providers.refresh_known_model_ids()

        if "language" in hot:
            from ductor_bot.i18n import init as init_i18n

            init_i18n(config.language)

        if "heartbeat" in hot:
            hb = self._observers.heartbeat
            if config.heartbeat.enabled and not hb.running:
                task = asyncio.create_task(hb.start())
                task.add_done_callback(lambda _: None)
                logger.info("Heartbeat observer started via hot-reload")
            elif not config.heartbeat.enabled and hb.running:
                task = asyncio.create_task(hb.stop())
                task.add_done_callback(lambda _: None)
                logger.info("Heartbeat observer stopped via hot-reload")

        handler = getattr(self, "_config_hot_reload_handler", None)
        if handler is not None:
            handler(config, hot)

        logger.info("Hot-reload applied to orchestrator services")

    # -- Inter-agent communication ------------------------------------------

    async def handle_interagent_message(
        self,
        sender: str,
        message: str,
        *,
        new_session: bool = False,
    ) -> tuple[str, str, str]:
        """Process a message from another agent via the InterAgentBus."""
        from ductor_bot.orchestrator.injection import (
            handle_interagent_message as _handle_ia,
        )

        return await _handle_ia(self, sender, message, new_session=new_session)

    async def handle_async_interagent_result(
        self,
        result: AsyncInterAgentResult,
        *,
        chat_id: int = 0,
    ) -> str:
        """Inject an async inter-agent result into the current active session."""
        from ductor_bot.orchestrator.injection import (
            handle_async_interagent_result as _handle_async_ia,
        )

        return await _handle_async_ia(self, result, chat_id=chat_id)

    async def inject_prompt(  # noqa: PLR0913
        self,
        prompt: str,
        chat_id: int,
        label: str,
        *,
        topic_id: int | None = None,
        transport: str = "tg",
        user_id: int | None = None,
    ) -> str:
        """Execute *prompt* in the active session (fulfils ``SessionInjector`` protocol)."""
        from ductor_bot.orchestrator.injection import _inject_prompt

        return await _inject_prompt(
            self, prompt, chat_id, label, topic_id=topic_id, transport=transport, user_id=user_id
        )

    async def shutdown(self) -> None:
        """Cleanup on bot shutdown."""
        from ductor_bot.orchestrator.lifecycle import shutdown

        await shutdown(self)
