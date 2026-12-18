"""CLIService: unified gateway for ALL CLI calls in the project.

No retry/backoff, no circuit breaker, no dead letters.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from ductor_bot.cli.base import CLIConfig
from ductor_bot.cli.factory import create_cli
from ductor_bot.cli.stream_events import (
    AssistantTextDelta,
    CompactBoundaryEvent,
    ResultEvent,
    StreamEvent,
    SystemInitEvent,
    SystemStatusEvent,
    ThinkingEvent,
    ToolUseEvent,
)
from ductor_bot.cli.types import AgentRequest, AgentResponse, CLIResponse
from ductor_bot.config import AUTO_MODEL_SELECTOR, ModelPolicyConfig
from ductor_bot.errors import CLIError
from ductor_bot.model_policy import (
    model_switch_denied_text,
    request_policy_denial_for_policy,
    resolve_model_policy,
    subject_id_for_request,
)

if TYPE_CHECKING:
    from ductor_bot.cli.base import BaseCLI
    from ductor_bot.cli.process_registry import ProcessRegistry
    from ductor_bot.config import ModelRegistry

logger = logging.getLogger(__name__)

_CODEX_TRANSIENT_STREAM_MAX_ATTEMPTS = 2
_CODEX_TRANSIENT_STREAM_RETRY_DELAY_SECONDS = 1.0
_CODEX_TRANSIENT_STREAM_ERROR_MARKERS = (
    "stream disconnected before completion",
    "error decoding response body",
    "error sending request",
    "failed to connect to websocket",
    "tls handshake eof",
    "unexpected eof",
    "connection reset",
    "server disconnected",
    "proxy connection timed out",
    "network error",
    "http2 framing",
)
_CODEX_NON_TRANSIENT_ERROR_MARKERS = (
    "usage limit",
    "rate limit",
    "unauthorized",
    "forbidden",
    "invalid api key",
    "authentication",
    "quota",
)


class _StreamCallbacks:
    """Dispatch stream events to the appropriate callbacks."""

    def __init__(
        self,
        on_text: Callable[[str], Awaitable[None]] | None,
        on_tool: Callable[[str], Awaitable[None]] | None,
        on_status: Callable[[str | None], Awaitable[None]] | None,
        on_reasoning: Callable[[str], Awaitable[None]] | None = None,
        on_compact_boundary: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        self._on_text = on_text
        self._on_tool = on_tool
        self._on_status = on_status
        self._on_reasoning = on_reasoning
        self._on_compact_boundary = on_compact_boundary
        self.init_session_id: str | None = None
        self.saw_tool_activity = False

    async def dispatch(self, event: StreamEvent) -> tuple[str, ResultEvent | None]:  # noqa: C901
        """Handle one event. Returns (accumulated_text_chunk, result_or_none)."""
        if isinstance(event, SystemInitEvent) and event.session_id:
            self.init_session_id = event.session_id
            return "", None
        if isinstance(event, AssistantTextDelta) and event.text:
            if self._on_text is not None:
                await self._on_text(event.text)
            return event.text, None
        if isinstance(event, ThinkingEvent):
            if self._on_reasoning is not None and event.text:
                await self._on_reasoning(event.text)
            elif self._on_status is not None:
                await self._on_status("thinking")
        elif isinstance(event, ToolUseEvent):
            self.saw_tool_activity = True
            if self._on_tool is not None:
                await self._on_tool(event.tool_name)
        elif isinstance(event, SystemStatusEvent) and self._on_status is not None:
            await self._on_status(event.status)
        elif isinstance(event, CompactBoundaryEvent):
            await self._handle_compact_boundary(event)
        elif isinstance(event, ResultEvent):
            return "", event
        return "", None

    async def _handle_compact_boundary(self, event: CompactBoundaryEvent) -> None:
        """Log the boundary and fan out to the configured callbacks."""
        logger.info(
            "Context compacted (trigger=%s, pre_tokens=%d)",
            event.trigger,
            event.pre_tokens,
        )
        if self._on_compact_boundary is not None:
            await self._on_compact_boundary()
        if self._on_status is not None:
            await self._on_status(None)


@dataclass(frozen=True, slots=True)
class CLIServiceConfig:
    """Static wiring that CLIService needs from the orchestrator."""

    working_dir: str
    default_model: str
    provider: str
    max_turns: int | None
    max_budget_usd: float | None
    permission_mode: str
    reasoning_effort: str = "medium"
    gemini_api_key: str | None = None
    docker_container: str = ""
    claude_cli_parameters: tuple[str, ...] = ()
    codex_cli_parameters: tuple[str, ...] = ()
    gemini_cli_parameters: tuple[str, ...] = ()
    antigravity_cli_parameters: tuple[str, ...] = ()
    agent_name: str = "main"
    interagent_port: int = 8799
    # External transcription hooks (#66) — empty strings keep built-in strategies.
    transcribe_command: str = ""
    video_transcribe_command: str = ""
    model_policy: ModelPolicyConfig = field(default_factory=ModelPolicyConfig)
    model_policy_admin_user_ids: tuple[int, ...] = ()

    def cli_parameters_for_provider(self, provider: str) -> list[str]:
        """Return CLI parameters for the given provider."""
        if provider == "codex":
            return list(self.codex_cli_parameters)
        if provider == "gemini":
            return list(self.gemini_cli_parameters)
        if provider == "antigravity":
            return list(self.antigravity_cli_parameters)
        return list(self.claude_cli_parameters)


@dataclass(frozen=True, slots=True)
class _StreamAttemptResult:
    """Result of one streaming subprocess attempt."""

    accumulated_text: str
    callbacks: _StreamCallbacks
    result_event: ResultEvent | None
    stream_error: bool


class CLIService:
    """Single gateway for every CLI call in the project."""

    def __init__(
        self,
        *,
        config: CLIServiceConfig,
        models: ModelRegistry,
        available_providers: frozenset[str],
        process_registry: ProcessRegistry,
    ) -> None:
        self._config = config
        self._models = models
        self._available_providers = available_providers
        self.inventory_denial: Callable[[str, str], str | None] | None = None
        self._process_registry = process_registry

    def update_available_providers(self, providers: frozenset[str]) -> None:
        self._available_providers = providers

    def update_default_model(self, model: str) -> None:
        """Update the default model after /model switch."""
        self._config = replace(self._config, default_model=model)

    def update_reasoning_effort(self, effort: str) -> None:
        """Update the default reasoning effort after wizard selection."""
        self._config = replace(self._config, reasoning_effort=effort)

    def update_model_policy(
        self,
        policy: ModelPolicyConfig,
        *,
        admin_user_ids: tuple[int, ...] | None = None,
    ) -> None:
        """Update per-user model policy after access-management changes."""
        if admin_user_ids is None:
            self._config = replace(self._config, model_policy=policy)
        else:
            self._config = replace(
                self._config,
                model_policy=policy,
                model_policy_admin_user_ids=admin_user_ids,
            )

    def update_config(self, config: CLIServiceConfig) -> None:
        """Replace the full service config (used by config hot-reload)."""
        self._config = config

    def update_docker_container(self, container: str) -> None:
        """Switch Docker container (empty string = host execution)."""
        self._config = replace(self._config, docker_container=container)

    def _resolve_model(self, request: AgentRequest) -> str:
        """Resolve the effective model for logging and metadata."""
        if request.provider_override:
            return request.model_override or f"<{request.provider_override} default>"
        return request.model_override or self._config.default_model

    async def execute(self, request: AgentRequest) -> AgentResponse:
        """Execute a CLI call."""
        if denial := self._policy_denial(request):
            return AgentResponse(result=denial, is_error=True)

        cli = self._make_cli(request)
        logger.info(
            "CLI execute starting label=%s model=%s",
            request.process_label,
            self._resolve_model(request),
        )

        t0 = time.monotonic()
        response = await cli.send(
            prompt=request.prompt,
            resume_session=request.resume_session,
            continue_session=request.continue_session,
            timeout_seconds=request.timeout_seconds,
            timeout_controller=request.timeout_controller,
        )
        elapsed_ms = (time.monotonic() - t0) * 1000

        agent_resp = _cli_response_to_agent_response(response)
        self._log_call(request, agent_resp, elapsed_ms)
        return agent_resp

    async def execute_router(self, request: AgentRequest) -> AgentResponse:
        """Execute one policy-exempt, stateless classification request.

        This deliberately does not call :meth:`execute`: classifier traffic
        must never resume or create the user's execution-model session, and the
        configured router model is infrastructure rather than a user-selected
        execution target.
        """
        provider, _model = self.resolve_provider(request)
        if provider not in self._available_providers:
            return AgentResponse(
                result=f"Router provider '{provider}' is not authenticated.",
                is_error=True,
            )
        if self.inventory_denial and (reason := self.inventory_denial(provider, _model)):
            return AgentResponse(result=reason, is_error=True)
        if request.resume_session or request.continue_session:
            return AgentResponse(result="Router requests must be stateless.", is_error=True)

        cli = self._make_cli(request, router=True)
        logger.info("CLI router starting model=%s", self._resolve_model(request))
        t0 = time.monotonic()
        response = await cli.send(
            prompt=request.prompt,
            resume_session=None,
            continue_session=False,
            timeout_seconds=request.timeout_seconds,
            timeout_controller=None,
        )
        elapsed_ms = (time.monotonic() - t0) * 1000
        agent_resp = _cli_response_to_agent_response(response)
        self._log_call(request, agent_resp, elapsed_ms)
        return agent_resp

    async def execute_streaming(  # noqa: C901, PLR0913
        self,
        request: AgentRequest,
        on_text_delta: Callable[[str], Awaitable[None]] | None = None,
        on_tool_activity: Callable[[str], Awaitable[None]] | None = None,
        on_system_status: Callable[[str | None], Awaitable[None]] | None = None,
        on_reasoning_delta: Callable[[str], Awaitable[None]] | None = None,
        on_compact_boundary: Callable[[], Awaitable[None]] | None = None,
    ) -> AgentResponse:
        """Execute a streaming CLI call with automatic fallback to non-streaming."""
        provider, _model = self.resolve_provider(request)
        if denial := self._policy_denial(request):
            return AgentResponse(result=denial, is_error=True)

        cli = self._make_cli(request)
        logger.info(
            "CLI streaming starting label=%s model=%s",
            request.process_label,
            self._resolve_model(request),
        )

        attempt = 1
        while True:
            accumulated_text = ""
            result_event: ResultEvent | None = None
            stream_error = False

            callbacks = _StreamCallbacks(
                on_text_delta,
                on_tool_activity,
                on_system_status,
                on_reasoning_delta,
                on_compact_boundary,
            )

            try:
                async for event in cli.send_streaming(
                    prompt=request.prompt,
                    resume_session=request.resume_session,
                    continue_session=request.continue_session,
                    timeout_seconds=request.timeout_seconds,
                    timeout_controller=request.timeout_controller,
                ):
                    if self._request_was_aborted(request):
                        logger.info("Streaming aborted mid-stream chat=%d", request.chat_id)
                        break
                    text, result = await callbacks.dispatch(event)
                    accumulated_text += text
                    if result is not None:
                        result_event = result
            except asyncio.CancelledError:
                raise
            except (OSError, RuntimeError, ValueError, UnicodeDecodeError) as exc:
                logger.warning(
                    "Stream error label=%s type=%s", request.process_label, type(exc).__name__
                )
                stream_error = True

            attempt_result = _StreamAttemptResult(
                accumulated_text=accumulated_text,
                callbacks=callbacks,
                result_event=result_event,
                stream_error=stream_error,
            )
            if not self._should_retry_codex_stream(provider, request, attempt, attempt_result):
                break

            attempt += 1
            logger.warning(
                "Transient Codex stream error label=%s attempt=%d/%d; retrying",
                request.process_label,
                attempt,
                _CODEX_TRANSIENT_STREAM_MAX_ATTEMPTS,
            )
            await asyncio.sleep(_CODEX_TRANSIENT_STREAM_RETRY_DELAY_SECONDS)

        if stream_error or result_event is None:
            return await self._handle_stream_fallback(
                request,
                accumulated_text,
                stream_error=stream_error,
                init_session_id=callbacks.init_session_id,
            )

        # Carry forward session_id from SystemInitEvent when the ResultEvent
        # lacks one (e.g. timeout kill before final event).
        if not result_event.session_id and callbacks.init_session_id:
            result_event.session_id = callbacks.init_session_id

        # Detect timeout marker from executor.
        timed_out = (result_event.result or "").startswith("__TIMEOUT__")

        logger.info(
            "CLI streaming completed label=%s fallback=%s timed_out=%s",
            request.process_label,
            stream_error,
            timed_out,
        )
        cli_resp = CLIResponse(
            session_id=result_event.session_id,
            result="" if timed_out else (result_event.result or accumulated_text),
            is_error=result_event.is_error,
            timed_out=timed_out,
            returncode=result_event.returncode,
            duration_ms=result_event.duration_ms,
            duration_api_ms=result_event.duration_api_ms,
            total_cost_usd=result_event.total_cost_usd,
            usage=result_event.usage,
            model_usage=result_event.model_usage,
            num_turns=result_event.num_turns,
        )
        return _cli_response_to_agent_response(cli_resp)

    def _request_was_aborted(self, request: AgentRequest) -> bool:
        """Return whether the user aborted the request or its topic."""
        return self._process_registry.was_aborted(
            request.chat_id
        ) or self._process_registry.was_aborted_topic(request.chat_id, request.topic_id)

    def _should_retry_codex_stream(
        self,
        provider: str,
        request: AgentRequest,
        attempt: int,
        result: _StreamAttemptResult,
    ) -> bool:
        """Retry only safe transient Codex stream failures."""
        if request.preferred_model:
            return False
        if provider != "codex" or attempt >= _CODEX_TRANSIENT_STREAM_MAX_ATTEMPTS:
            return False
        if self._request_was_aborted(request):
            return False
        if result.stream_error or result.result_event is None or not result.result_event.is_error:
            return False
        if result.accumulated_text or result.callbacks.saw_tool_activity:
            return False
        return _is_transient_codex_stream_error(result.result_event.result)

    async def _handle_stream_fallback(
        self,
        request: AgentRequest,
        accumulated_text: str,
        *,
        stream_error: bool,
        init_session_id: str | None = None,
    ) -> AgentResponse:
        """Handle failed or incomplete streaming: use accumulated text or retry."""
        was_aborted = self._request_was_aborted(request)
        logger.info(
            "Stream fallback: aborted=%s accumulated=%d init_sid=%s",
            was_aborted,
            len(accumulated_text),
            (init_session_id or "?")[:8],
        )

        if was_aborted:
            return AgentResponse(result="")

        if accumulated_text and not stream_error:
            logger.info(
                "Stream completed without ResultEvent, using %d chars",
                len(accumulated_text),
            )
            return AgentResponse(result=accumulated_text, session_id=init_session_id)

        if request.preferred_model:
            from ductor_bot.i18n import t

            # A disconnected stream is not evidence that no work started.
            return AgentResponse(
                result=t("recovery.interrupted_body"), is_error=True, session_id=init_session_id
            )
        logger.warning(
            "Streaming failed error=%s accumulated=%d chars, retrying non-streaming",
            stream_error,
            len(accumulated_text),
        )
        resp = await self.execute(request)
        return AgentResponse(
            result=resp.result,
            returncode=resp.returncode,
            session_id=resp.session_id,
            is_error=resp.is_error,
            cost_usd=resp.cost_usd,
            total_tokens=resp.total_tokens,
            input_tokens=resp.input_tokens,
            timed_out=resp.timed_out,
            duration_ms=resp.duration_ms,
            stream_fallback=True,
        )

    def resolve_provider(self, request: AgentRequest) -> tuple[str, str]:
        """Return ``(provider, model)`` that would be used for *request*."""
        if request.provider_override:
            model = request.model_override or ""
            if model == AUTO_MODEL_SELECTOR:
                raise CLIError("Automatic model selector was not resolved before CLI execution")
            return request.provider_override, model
        model = request.model_override or self._config.default_model
        if model == AUTO_MODEL_SELECTOR:
            raise CLIError("Automatic model selector was not resolved before CLI execution")
        return self._models.provider_for(model), model

    def _make_cli(self, request: AgentRequest, *, router: bool = False) -> BaseCLI:
        """Create a BaseCLI instance for the given request."""
        provider, model = self.resolve_provider(request)

        return create_cli(
            CLIConfig(
                provider=provider,
                working_dir=self._config.working_dir,
                model=model,
                system_prompt=request.system_prompt,
                append_system_prompt=request.append_system_prompt,
                max_turns=1 if router else self._config.max_turns,
                max_budget_usd=None if router else self._config.max_budget_usd,
                disallowed_tools=["*"] if router else [],
                # Router input is untrusted user text.  Never inherit the main
                # agent's bypass mode or provider-specific CLI flags here:
                # Codex then runs read-only, Claude has every tool denied, and
                # Gemini/Antigravity cannot auto-approve tool calls.
                permission_mode="default" if router else self._config.permission_mode,
                reasoning_effort=request.reasoning_effort_override or self._config.reasoning_effort,
                context_window=request.context_window_override if not router else None,
                inherit_topic_context=request.inherit_topic_context if not router else False,
                gemini_api_key=self._config.gemini_api_key,
                docker_container=self._config.docker_container,
                process_registry=self._process_registry,
                chat_id=request.chat_id,
                topic_id=request.topic_id,
                user_id=request.user_id,
                transport=request.transport,
                process_label=request.process_label,
                cli_parameters=[] if router else self._config.cli_parameters_for_provider(provider),
                agent_name=self._config.agent_name,
                interagent_port=self._config.interagent_port,
                transcribe_command=self._config.transcribe_command,
                video_transcribe_command=self._config.video_transcribe_command,
            )
        )

    def _policy_denial(self, request: AgentRequest) -> str | None:
        """Return model-policy denial text for this request, if any."""
        provider, model = self.resolve_provider(request)
        if self.inventory_denial and (reason := self.inventory_denial(provider, model)):
            return reason
        user_id = subject_id_for_request(request.user_id, request.chat_id, request.transport)
        if user_id is not None and user_id in self._config.model_policy_admin_user_ids:
            return None
        resolved = resolve_model_policy(self._config.model_policy, user_id)
        if (
            resolved.enabled
            and not resolved.allow_model_switch
            and (request.model_override or request.provider_override)
            and request.model_selection_origin == "user"
        ):
            return model_switch_denied_text()
        targets = (request.preferred_model, model) if request.preferred_model else (model,)
        for candidate in targets:
            if denial := request_policy_denial_for_policy(
                self._config.model_policy,
                user_id,
                candidate,
                provider=provider,
                reasoning_effort=request.reasoning_effort_override or self._config.reasoning_effort,
            ):
                return denial
        return None

    def _log_call(self, request: AgentRequest, response: AgentResponse, elapsed_ms: float) -> None:
        status = "error" if response.is_error else "ok"
        logger.info(
            "CLI %s [%s] cost=$%.4f tokens=%d duration_ms=%.0f",
            request.process_label,
            status,
            response.cost_usd,
            response.total_tokens,
            elapsed_ms,
        )


def _is_transient_codex_stream_error(message: str) -> bool:
    """Return true for transport-like Codex stream failures worth one retry."""
    normalized = message.casefold()
    if any(marker in normalized for marker in _CODEX_NON_TRANSIENT_ERROR_MARKERS):
        return False
    return any(marker in normalized for marker in _CODEX_TRANSIENT_STREAM_ERROR_MARKERS)


def _cli_response_to_agent_response(
    resp: CLIResponse,
    *,
    stream_fallback: bool = False,
) -> AgentResponse:
    """Convert internal CLIResponse to public AgentResponse."""
    return AgentResponse(
        result=resp.result,
        returncode=resp.returncode,
        session_id=resp.session_id,
        is_error=resp.is_error,
        cost_usd=resp.total_cost_usd or 0.0,
        total_tokens=resp.total_tokens,
        input_tokens=resp.input_tokens,
        num_turns=resp.num_turns or 0,
        timed_out=resp.timed_out,
        duration_ms=resp.duration_ms,
        stream_fallback=stream_fallback,
    )
