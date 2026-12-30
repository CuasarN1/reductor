"""Core conversation flows: normal message handling with session management."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from ductor_bot.cli.timeout_controller import TimeoutConfig as TCConfig
from ductor_bot.cli.timeout_controller import TimeoutController
from ductor_bot.cli.types import AgentRequest, AgentResponse, ModelSelectionOrigin
from ductor_bot.config import AUTO_MODEL_SELECTOR, NULLISH_TEXT_VALUES, resolve_timeout
from ductor_bot.i18n import t
from ductor_bot.infra.inflight import InflightTurn
from ductor_bot.log_context import set_log_context
from ductor_bot.model_policy import (
    SelectedModelTarget,
    can_switch_models,
    is_model_allowed,
    model_switch_denied_text,
    request_policy_denial,
    subject_id_for_request,
)
from ductor_bot.orchestrator.hooks import HookContext
from ductor_bot.orchestrator.privacy import (
    apply_memory_scope_to_prompt,
    ensure_memory_scope,
    memory_scope_for_key,
    memory_scope_instruction,
)
from ductor_bot.orchestrator.registry import OrchestratorResult
from ductor_bot.session import SessionData, SessionKey
from ductor_bot.session.manager import PinnedModelUnavailableError
from ductor_bot.text.response_format import session_error_text, timeout_error_text
from ductor_bot.workspace.loader import read_file

if TYPE_CHECKING:
    from ductor_bot.orchestrator.core import Orchestrator

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class StreamingCallbacks:
    """Bundle of optional streaming callbacks passed through flow functions."""

    on_text_delta: Callable[[str], Awaitable[None]] | None = field(default=None)
    on_tool_activity: Callable[[str], Awaitable[None]] | None = field(default=None)
    on_system_status: Callable[[str | None], Awaitable[None]] | None = field(default=None)
    on_reasoning_delta: Callable[[str], Awaitable[None]] | None = field(default=None)


def _consume_background_result(task: asyncio.Task[None]) -> None:
    """Consume task cancellation so fire-and-forget tasks stay quiet."""
    with contextlib.suppress(asyncio.CancelledError):
        task.result()


def _schedule_memory_flush(orch: Orchestrator, key: SessionKey, session: SessionData) -> None:
    """Run memory maintenance after the current locked user turn can release."""
    flusher = orch._memory_flusher
    if flusher is None:
        return
    scope = memory_scope_for_key(orch.paths, orch._config, key)

    async def _run() -> None:
        try:
            await flusher.maybe_flush(key, session, memory_path=scope.relative_path)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Memory flush task failed chat=%d", key.chat_id)

    topic = "main" if key.topic_id is None else str(key.topic_id)
    task = asyncio.create_task(_run(), name=f"memory-flush:{key.chat_id}:{topic}")
    task.add_done_callback(_consume_background_result)


def _make_timeout_controller(orch: Orchestrator, kind: str) -> TimeoutController | None:
    """Create a TimeoutController when extended timeout features are configured."""
    cfg = orch._config.timeouts
    if not cfg.warning_intervals and not cfg.extend_on_activity:
        return None
    return TimeoutController(
        TCConfig(
            timeout_seconds=resolve_timeout(orch._config, kind),
            warning_intervals=cfg.warning_intervals,
            extend_on_activity=cfg.extend_on_activity,
            activity_extension=cfg.activity_extension,
            max_extensions=cfg.max_extensions,
        ),
    )


async def _prepare_normal(  # noqa: C901, PLR0912
    orch: Orchestrator,
    key: SessionKey,
    text: str,
    *,
    model_override: str | None = None,
) -> tuple[AgentRequest, SessionData]:
    """Shared setup for normal() and normal_streaming().

    Returns (request, session) so the caller can update the session after the CLI call.
    """
    model_selection_origin: ModelSelectionOrigin = (
        "user" if model_override is not None else "infrastructure"
    )
    active = await orch._sessions.get_active(key)
    has_execution_history = bool(
        active
        and any(
            bucket.session_id or bucket.message_count
            for bucket in active.provider_sessions.values()
        )
    )
    session_target = None
    if (
        model_override is None
        and active
        and active.model != AUTO_MODEL_SELECTOR
        and (
            has_execution_history
            or active.model_origin != "automatic"
            or active.preferred_model
            or (key.topic_id is not None and orch._config.model != AUTO_MODEL_SELECTOR)
        )
    ):
        session_target = SelectedModelTarget(
            active.model,
            active.provider,
            preferred_model=active.preferred_model,
            automatic_model=active.model_origin in ("policy", "automatic"),
        )
    selected = await orch.resolve_policy_execution_target(
        key,
        text,
        model_override=model_override,
        selection_origin=model_selection_origin,
        session_target=session_target,
        replace_disallowed_chat_pin=True,
    )
    req_model, req_provider = selected.model, selected.provider
    if model_override is None:
        model_selection_origin = "policy"
    reasoning_effort_override = selected.reasoning_effort
    policy_replaced_pin = bool(
        active
        and session_target
        and selected.automatic_model
        and not selected.preferred_model
        and selected.model != active.model
        and not is_model_allowed(
            orch._config,
            subject_id_for_request(key.user_id, key.chat_id, key.transport),
            active.preferred_model or active.model,
            provider=active.provider,
        )
    )
    persisted_origin: str | None = None
    if policy_replaced_pin:
        persisted_origin = "automatic"
    elif model_override is not None:
        persisted_origin = "automatic" if selected.automatic_model else "manual"
    elif session_target is not None and active:
        persisted_origin = active.model_origin
    elif active is None or (active.model_origin == "automatic" and not has_execution_history):
        if orch._config.model != AUTO_MODEL_SELECTOR:
            persisted_origin = "configured"
        elif orch._config.model_policy.router.enabled and selected is not None:
            persisted_origin = "policy"
        else:
            persisted_origin = "automatic"

    context_window = await orch.topic_context_window(key, req_provider, req_model)
    signature = orch.context_signature(req_provider, req_model, context_window)
    session, is_new = await orch._sessions.resolve_session(
        key,
        context_signature=signature,
        provider=req_provider,
        model=req_model,
        preferred_model=selected.preferred_model,
        model_origin=persisted_origin,
    )
    if session.session_id:
        set_log_context(session_id=session.session_id)
    logger.info(
        "Session resolved sid=%s new=%s msgs=%d",
        session.session_id[:8] if session.session_id else "<new>",
        is_new,
        session.message_count,
    )

    memory_scope = memory_scope_for_key(orch.paths, orch._config, key)
    await asyncio.to_thread(ensure_memory_scope, memory_scope)

    append_prompt = None
    if is_new:
        mainmemory = await asyncio.to_thread(read_file, memory_scope.path)
        if mainmemory and mainmemory.strip():
            append_prompt = mainmemory

        scope_instruction = memory_scope_instruction(memory_scope)
        if scope_instruction:
            append_prompt = (
                f"{append_prompt}\n\n{scope_instruction}" if append_prompt else scope_instruction
            )

        roster = _build_agent_roster(orch)
        if roster:
            append_prompt = f"{append_prompt}\n\n{roster}" if append_prompt else roster

    hook_ctx = HookContext(
        chat_id=key.chat_id,
        message_count=session.message_count,
        is_new_session=is_new,
        provider=req_provider,
        model=req_model,
        global_memory_allowed=memory_scope.is_global,
        memory_path=memory_scope.relative_path,
    )
    prompt = orch._hook_registry.apply(text, hook_ctx)

    timeout_secs = resolve_timeout(orch._config, "normal")
    request = AgentRequest(
        prompt=prompt,
        preferred_model=selected.preferred_model,
        automatic_model=selected.automatic_model,
        model_notice=(
            t(
                "model.replaced",
                old=active.model
                if active
                and (policy_replaced_pin or active.preferred_model == selected.preferred_model)
                else selected.preferred_model,
                new=req_model,
            )
            if (selected.preferred_model or policy_replaced_pin)
            and (
                not active
                or active.model != req_model
                or active.preferred_model != selected.preferred_model
            )
            else ""
        ),
        append_system_prompt=append_prompt,
        model_override=req_model,
        provider_override=req_provider,
        reasoning_effort_override=reasoning_effort_override,
        context_window_override=context_window,
        context_signature=signature,
        inherit_topic_context=key.transport == "tg",
        interactive=True,
        model_selection_origin=model_selection_origin,
        chat_id=key.chat_id,
        topic_id=key.topic_id,
        user_id=key.user_id,
        transport=key.transport,
        resume_session=None if is_new else session.session_id,
        timeout_seconds=timeout_secs,
        timeout_controller=_make_timeout_controller(orch, "normal"),
    )
    return request, session


async def _update_session(
    orch: Orchestrator, session: SessionData, response: AgentResponse
) -> None:
    """Store the real CLI session_id and update metrics."""
    if response.session_id and response.session_id != session.session_id:
        logger.info(
            "Session ID updated: %s -> %s",
            session.session_id[:8] if session.session_id else "<new>",
            response.session_id[:8],
        )
        session.session_id = response.session_id
    await orch._sessions.update_session(
        session, cost_usd=response.cost_usd, tokens=response.total_tokens
    )


async def _preserve_session_from_response(
    orch: Orchestrator,
    session: SessionData,
    response: AgentResponse,
    *,
    reason: str,
) -> None:
    """Persist a first response session id even when the turn ends early."""
    if response.session_id and not session.session_id:
        logger.debug("%s: preserving session_id %s for resume", reason, response.session_id[:8])
        session.session_id = response.session_id
    elif response.session_id and response.session_id != session.session_id:
        logger.debug(
            "%s: keeping existing session_id %s over response session_id %s",
            reason,
            session.session_id[:8],
            response.session_id[:8],
        )
    await orch._sessions.preserve_session_identity(session)


async def _reset_on_error(
    orch: Orchestrator,
    key: SessionKey,
    *,
    model_name: str,
    provider_name: str,
    cli_detail: str = "",
) -> OrchestratorResult:
    """Kill processes, preserve session, return user-facing error."""
    await orch._process_registry.kill_by_chat_topic(key.chat_id, key.topic_id)
    logger.warning("Session error preserved model=%s provider=%s", model_name, provider_name)
    return OrchestratorResult(
        text=session_error_text(model_name, cli_detail),
    )


async def _handle_timeout(
    orch: Orchestrator,
    key: SessionKey,
    session: SessionData,
    response: AgentResponse,
    request: AgentRequest,
) -> OrchestratorResult:
    """Preserve session after timeout and return a clear user-facing message.

    Unlike ``_reset_on_error``, this persists the session_id from the response
    so that the next user message can ``--resume`` the timed-out session.
    """
    model_name, _provider_name = _request_target(orch, request)
    await orch._process_registry.kill_by_chat_topic(key.chat_id, key.topic_id)

    # Partial responses cannot supersede the authoritative resumed identity.
    if response.session_id and not session.session_id:
        logger.info(
            "Timeout: preserving session_id %s for resume",
            response.session_id[:8],
        )
        session.session_id = response.session_id
    await orch._sessions.update_session(
        session, cost_usd=response.cost_usd, tokens=response.total_tokens
    )

    timeout_s = request.timeout_seconds or 0
    logger.warning("Session timed out after %.0fs model=%s", timeout_s, model_name)
    return OrchestratorResult(text=timeout_error_text(model_name, timeout_s))


def _sigkill_user_msg() -> str:
    return t("recovery.interrupted_body")


def _is_sigkill(response: AgentResponse) -> bool:
    """Return True when the response indicates SIGKILL termination."""
    return response.is_error and response.returncode == -getattr(signal, "SIGKILL", 9)


def _request_target(orch: Orchestrator, request: AgentRequest) -> tuple[str, str]:
    """Return the effective model/provider target of a prepared request."""
    model_name = request.model_override or orch._config.model
    provider_name = request.provider_override or orch.models.provider_for(model_name)
    return model_name, provider_name


def _model_policy_denial(orch: Orchestrator, request: AgentRequest) -> OrchestratorResult | None:
    """Return a user-facing denial when this request violates model policy."""
    model_name, provider_name = _request_target(orch, request)
    user_id = subject_id_for_request(request.user_id, request.chat_id, request.transport)
    denial = request_policy_denial(
        orch._config,
        user_id,
        model_name,
        provider=provider_name,
        reasoning_effort=request.reasoning_effort_override or orch._config.reasoning_effort,
    )
    return OrchestratorResult(text=denial) if denial else None


def _manual_model_override_denial(
    orch: Orchestrator,
    key: SessionKey,
    model_override: str | None,
) -> OrchestratorResult | None:
    """Return denial when a governed user tries a manual model override."""
    if model_override is None:
        return None
    user_id = subject_id_for_request(key.user_id, key.chat_id, key.transport)
    if can_switch_models(orch._config, user_id):
        return None
    return OrchestratorResult(text=model_switch_denied_text())


def _begin_inflight(
    orch: Orchestrator,
    request: AgentRequest,
    session: SessionData,
    *,
    is_recovery: bool = False,
) -> None:
    """Record an in-flight turn for crash recovery."""
    model_name, provider_name = _request_target(orch, request)
    orch._inflight_tracker.begin(
        InflightTurn(
            chat_id=request.chat_id,
            provider=provider_name,
            model=model_name,
            session_id=session.session_id or "",
            prompt_preview=request.prompt[:100],
            started_at=datetime.now(UTC).isoformat(),
            is_recovery=is_recovery,
            path="normal",
        )
    )


async def _gemini_missing_config_key_warning(
    orch: Orchestrator,
    request: AgentRequest,
) -> OrchestratorResult | None:
    """Warn when Gemini API-key mode is selected but Ductor config key is empty."""
    _model_name, provider_name = _request_target(orch, request)
    if provider_name != "gemini":
        return None

    api_key_mode = orch.gemini_api_key_mode
    if not api_key_mode:
        return None

    key = (orch._config.gemini_api_key or "").strip()
    if key and key.lower() not in NULLISH_TEXT_VALUES:
        return None

    # Before emitting the warning, re-read settings.json: the user may have
    # flipped auth mode (e.g. to oauth-personal) since the cache was seeded at
    # startup. This avoids forcing a ductor restart for a simple auth flip.
    if not orch.refresh_gemini_api_key_mode():
        return None

    return OrchestratorResult(text=t("gemini.missing_key"))


async def normal(  # noqa: C901, PLR0911, PLR0913
    orch: Orchestrator,
    key: SessionKey,
    text: str,
    *,
    model_override: str | None = None,
    is_recovery: bool = False,
    allow_recovery: bool = True,
) -> OrchestratorResult:
    """Handle normal conversation with session resume."""
    del allow_recovery  # Kept for transport compatibility. No CLI response authorizes replay.
    logger.info("Normal flow starting")
    if denial := _manual_model_override_denial(orch, key, model_override):
        return denial
    try:
        request, session = await _prepare_normal(orch, key, text, model_override=model_override)
    except ValueError as exc:
        return OrchestratorResult(text=str(exc))
    if denial := _model_policy_denial(orch, request):
        return denial
    warning = await _gemini_missing_config_key_warning(orch, request)
    if warning is not None:
        logger.warning("Gemini API-key mode without configured ductor key")
        return warning

    _begin_inflight(orch, request, session, is_recovery=is_recovery)
    try:
        response = await orch._cli_service.execute(request)
        _reg = orch._process_registry
        if (
            _reg.was_aborted(key.chat_id)
            or _reg.was_aborted_topic(key.chat_id, key.topic_id)
            or _reg.was_interrupted(key.chat_id)
        ):
            _reg.clear_interrupt(key.chat_id)
            await _preserve_session_from_response(orch, session, response, reason="abort")
            logger.info("Normal flow aborted/interrupted by user")
            return OrchestratorResult(text="")
        if response.timed_out:
            return await _handle_timeout(orch, key, session, response, request)
        if response.is_error:
            if _is_sigkill(response):
                logger.warning("recovery.sigkill chat=%s action=user-retry", key.chat_id)
                return OrchestratorResult(text=_sigkill_user_msg(), stream_fallback=True)
            model_name, provider_name = _request_target(orch, request)
            await _preserve_session_from_response(orch, session, response, reason="error")
            return await _reset_on_error(
                orch,
                key,
                model_name=model_name,
                provider_name=provider_name,
                cli_detail=response.result,
            )
        await _update_session(orch, session, response)
        logger.info("Normal flow completed")
        req_model, _prov = _request_target(orch, request)
        result = _finish_normal(
            response, session, orch._config.session_age_warning_hours, model_name=req_model
        )
        if request.model_notice:
            result.text = f"{request.model_notice}\n\n{result.text}"
        return result  # noqa: TRY300
    except PinnedModelUnavailableError as exc:
        return OrchestratorResult(text=str(exc))
    finally:
        orch._inflight_tracker.complete(key.chat_id)


async def normal_streaming(  # noqa: C901, PLR0911
    orch: Orchestrator,
    key: SessionKey,
    text: str,
    *,
    model_override: str | None = None,
    cbs: StreamingCallbacks | None = None,
) -> OrchestratorResult:
    """Handle normal conversation with streaming output."""
    logger.info("Streaming flow starting")
    if denial := _manual_model_override_denial(orch, key, model_override):
        return denial
    try:
        request, session = await _prepare_normal(orch, key, text, model_override=model_override)
    except ValueError as exc:
        return OrchestratorResult(text=str(exc))
    if denial := _model_policy_denial(orch, request):
        return denial
    warning = await _gemini_missing_config_key_warning(orch, request)
    if warning is not None:
        logger.warning("Gemini API-key mode without configured ductor key")
        return warning

    _begin_inflight(orch, request, session, is_recovery=False)
    try:
        cb = cbs or StreamingCallbacks()
        if request.model_notice and cb.on_text_delta:
            await cb.on_text_delta(f"{request.model_notice}\n\n")

        async def _on_compact() -> None:
            if orch._memory_flusher is not None:
                orch._memory_flusher.mark_boundary(key)

        response = await orch._cli_service.execute_streaming(
            request,
            on_text_delta=cb.on_text_delta,
            on_tool_activity=cb.on_tool_activity,
            on_system_status=cb.on_system_status,
            on_reasoning_delta=cb.on_reasoning_delta,
            on_compact_boundary=_on_compact if orch._memory_flusher is not None else None,
        )
        _reg = orch._process_registry
        if (
            _reg.was_aborted(key.chat_id)
            or _reg.was_aborted_topic(key.chat_id, key.topic_id)
            or _reg.was_interrupted(key.chat_id)
        ):
            _reg.clear_interrupt(key.chat_id)
            await _preserve_session_from_response(orch, session, response, reason="abort")
            logger.info("Streaming flow aborted/interrupted by user")
            return OrchestratorResult(text="")
        if response.timed_out:
            return await _handle_timeout(orch, key, session, response, request)
        if response.is_error:
            if _is_sigkill(response):
                logger.warning("recovery.sigkill chat=%s action=user-retry", key.chat_id)
                return OrchestratorResult(text=_sigkill_user_msg(), stream_fallback=True)
            model_name, provider_name = _request_target(orch, request)
            await _preserve_session_from_response(orch, session, response, reason="error")
            return await _reset_on_error(
                orch,
                key,
                model_name=model_name,
                provider_name=provider_name,
                cli_detail=response.result,
            )
        await _update_session(orch, session, response)
        _schedule_memory_flush(orch, key, session)
        logger.info("Streaming flow completed")
        req_model, _prov = _request_target(orch, request)
        result = _finish_normal(
            response, session, orch._config.session_age_warning_hours, model_name=req_model
        )
        if request.model_notice:
            result.text = f"{request.model_notice}\n\n{result.text}"
        return result  # noqa: TRY300
    except PinnedModelUnavailableError as exc:
        return OrchestratorResult(text=str(exc))
    finally:
        orch._inflight_tracker.complete(key.chat_id)


def _session_age_note(session: SessionData, warning_hours: int) -> str:
    """Return a short age warning if the session exceeds the configured threshold."""
    if warning_hours <= 0:
        return ""
    try:
        created = datetime.fromisoformat(session.created_at)
    except (ValueError, TypeError):
        return ""
    age_hours = (datetime.now(UTC) - created).total_seconds() / 3600
    if age_hours < warning_hours:
        return ""
    # Show once every 10 messages to avoid spam.
    if session.message_count % 10 != 0:
        return ""
    age_label = f"{int(age_hours)}h" if age_hours < 48 else f"{int(age_hours / 24)}d"
    return "\n\n---\n" + t("session.age_warning", age=age_label)


def _finish_normal(
    response: AgentResponse,
    session: SessionData | None = None,
    warning_hours: int = 0,
    *,
    model_name: str = "",
) -> OrchestratorResult:
    """Post-processing for normal() and normal_streaming()."""
    if response.is_error:
        if response.timed_out:
            return OrchestratorResult(text=t("timeout.generic"))
        if response.result.strip():
            return OrchestratorResult(text=t("error.generic", detail=response.result[:500]))
        return OrchestratorResult(text=t("error.check_logs"))

    # #84: tool-only turns (agent silently updates memory/files without
    # generating text) used to return an empty string here -- Telegram's
    # send_rich then silently dropped the empty message so the user saw
    # nothing. Substitute a neutral status line so every successful turn
    # produces visible output. Strategic memory redesign lives in Phase 4.
    text = response.result if response.result.strip() else t("session.empty_turn")
    if session:
        text += _session_age_note(session, warning_hours)

    return OrchestratorResult(
        text=text,
        stream_fallback=response.stream_fallback,
        model_name=model_name,
        total_tokens=response.total_tokens,
        input_tokens=response.input_tokens,
        cost_usd=response.cost_usd,
        duration_ms=response.duration_ms,
    )


# ---------------------------------------------------------------------------
# Dynamic agent roster
# ---------------------------------------------------------------------------


def _build_agent_roster(orch: Orchestrator) -> str:
    """Build a dynamic agent roster string from the supervisor's bus.

    Returns empty string if no supervisor or only one agent is online.
    """
    supervisor = orch._supervisor
    if supervisor is None:
        return ""

    bus = supervisor.bus
    if bus is None:
        return ""

    agents = bus.list_agents()
    if not agents or len(agents) <= 1:
        return ""

    own_name = orch._cli_service._config.agent_name
    peers = [a for a in agents if a != own_name]

    lines = [
        "## Active Agent Roster",
        f"Your name: `{own_name}`",
        f"Other agents online: {', '.join(f'`{a}`' for a in peers)}",
        "",
        "Use `ask_agent.py` (sync) or `ask_agent_async.py` (async) to communicate.",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Heartbeat flow
# ---------------------------------------------------------------------------


def _strip_ack_token(text: str, token: str) -> str:
    """Remove leading/trailing ack token from response text."""
    stripped = text.strip()
    if stripped == token:
        return ""
    if stripped.startswith(token):
        stripped = stripped[len(token) :].strip()
    if stripped.endswith(token):
        stripped = stripped[: -len(token)].strip()
    return stripped


async def named_session_flow(  # noqa: PLR0911
    orch: Orchestrator,
    key: SessionKey,
    session_name: str,
    text: str,
) -> OrchestratorResult:
    """Handle a foreground follow-up to a named session (non-streaming)."""
    ns = orch._named_sessions.get(key.chat_id, session_name)
    if ns is None:
        return OrchestratorResult(text=t("session.not_found", name=session_name))
    if ns.status == "ended":
        return OrchestratorResult(text=t("session.ended", name=session_name))
    if ns.status == "running":
        return OrchestratorResult(text=t("session.still_running", name=session_name))

    old_model = ns.model
    try:
        ns = await orch.bind_named_followup(key, ns, text)
    except ValueError as exc:
        return OrchestratorResult(text=str(exc))
    tag = f"**[{session_name} | {ns.provider}]**\n"
    if ns.preferred_model and old_model != ns.model:
        tag += t("model.replaced", old=old_model, new=ns.model) + "\n"
    request = AgentRequest(
        prompt=text,
        model_override=ns.model,
        preferred_model=ns.preferred_model,
        automatic_model=ns.automatic_model,
        provider_override=ns.provider,
        reasoning_effort_override=ns.reasoning_effort or None,
        context_window_override=ns.context_window,
        context_signature=ns.context_signature,
        inherit_topic_context=key.transport == "tg",
        model_selection_origin="infrastructure",
        chat_id=key.chat_id,
        topic_id=key.topic_id,
        user_id=key.user_id,
        transport=key.transport,
        process_label=f"ns:{session_name}",
        resume_session=ns.session_id or None,
        timeout_seconds=resolve_timeout(orch._config, "normal"),
        timeout_controller=_make_timeout_controller(orch, "normal"),
    )
    if denial := _model_policy_denial(orch, request):
        orch._named_sessions.release(ns)
        return denial
    try:
        response = await orch._cli_service.execute(request)

    except BaseException:
        orch._named_sessions.release(ns)
        raise
    _reg = orch._process_registry
    if (
        _reg.was_aborted(key.chat_id)
        or _reg.was_aborted_topic(key.chat_id, key.topic_id)
        or _reg.was_interrupted(key.chat_id)
    ):
        _reg.clear_interrupt(key.chat_id)
        orch._named_sessions.release(ns)
        return OrchestratorResult(text="")
    if response.is_error:
        orch._named_sessions.release(ns)
        return OrchestratorResult(text=f"{tag}{t('error.generic', detail=response.result[:500])}")

    orch._named_sessions.update_after_response(key.chat_id, session_name, response.session_id or "")
    return OrchestratorResult(text=f"{tag}{response.result}")


async def named_session_streaming(  # noqa: C901, PLR0911
    orch: Orchestrator,
    key: SessionKey,
    session_name: str,
    text: str,
    *,
    cbs: StreamingCallbacks | None = None,
) -> OrchestratorResult:
    """Handle a foreground streaming follow-up to a named session."""
    ns = orch._named_sessions.get(key.chat_id, session_name)
    if ns is None:
        return OrchestratorResult(text=t("session.not_found", name=session_name))
    if ns.status == "ended":
        return OrchestratorResult(text=t("session.ended", name=session_name))
    if ns.status == "running":
        return OrchestratorResult(text=t("session.still_running", name=session_name))

    cb = cbs or StreamingCallbacks()
    old_model = ns.model
    try:
        ns = await orch.bind_named_followup(key, ns, text)
    except ValueError as exc:
        return OrchestratorResult(text=str(exc))
    tag = f"**[{session_name} | {ns.provider}]**\n"
    if ns.preferred_model and old_model != ns.model:
        tag += t("model.replaced", old=old_model, new=ns.model) + "\n"
    request = AgentRequest(
        prompt=text,
        model_override=ns.model,
        preferred_model=ns.preferred_model,
        automatic_model=ns.automatic_model,
        provider_override=ns.provider,
        reasoning_effort_override=ns.reasoning_effort or None,
        context_window_override=ns.context_window,
        context_signature=ns.context_signature,
        inherit_topic_context=key.transport == "tg",
        model_selection_origin="infrastructure",
        chat_id=key.chat_id,
        topic_id=key.topic_id,
        user_id=key.user_id,
        transport=key.transport,
        process_label=f"ns:{session_name}",
        resume_session=ns.session_id or None,
        timeout_seconds=resolve_timeout(orch._config, "normal"),
        timeout_controller=_make_timeout_controller(orch, "normal"),
    )
    if denial := _model_policy_denial(orch, request):
        orch._named_sessions.release(ns)
        return denial

    tag_sent = False

    async def _tagged_text_delta(chunk: str) -> None:
        nonlocal tag_sent
        if cb.on_text_delta is not None:
            if not tag_sent:
                await cb.on_text_delta(tag)
                tag_sent = True
            await cb.on_text_delta(chunk)

    try:
        response = await orch._cli_service.execute_streaming(
            request,
            on_text_delta=_tagged_text_delta,
            on_tool_activity=cb.on_tool_activity,
            on_system_status=cb.on_system_status,
            on_reasoning_delta=cb.on_reasoning_delta,
        )

    except BaseException:
        orch._named_sessions.release(ns)
        raise
    _reg2 = orch._process_registry
    if (
        _reg2.was_aborted(key.chat_id)
        or _reg2.was_aborted_topic(key.chat_id, key.topic_id)
        or _reg2.was_interrupted(key.chat_id)
    ):
        _reg2.clear_interrupt(key.chat_id)
        orch._named_sessions.release(ns)
        return OrchestratorResult(text="")
    if response.is_error:
        orch._named_sessions.release(ns)
        return OrchestratorResult(text=f"{tag}{t('error.generic', detail=response.result[:500])}")

    orch._named_sessions.update_after_response(key.chat_id, session_name, response.session_id or "")
    return OrchestratorResult(text=f"{tag}{response.result}")


# ---------------------------------------------------------------------------
# Heartbeat flow
# ---------------------------------------------------------------------------


async def heartbeat_flow(
    orch: Orchestrator,
    key: SessionKey,
    *,
    prompt: str | None = None,
    ack_token: str | None = None,
) -> str | None:
    """Run a heartbeat turn in the existing session.

    Returns the alert text if the model has something to say, or None if the
    response was a HEARTBEAT_OK acknowledgment. Does NOT update session state
    (last_active, message_count) for ack responses.

    *prompt* and *ack_token* override the global heartbeat config when set
    (used by per-target overrides in HeartbeatObserver).
    """
    hb_cfg = orch._config.heartbeat
    effective_prompt = prompt or hb_cfg.prompt
    effective_ack = ack_token or hb_cfg.ack_token
    memory_scope = memory_scope_for_key(orch.paths, orch._config, key)
    effective_prompt = apply_memory_scope_to_prompt(effective_prompt, memory_scope)

    # Read-only check: never create/overwrite a session from the heartbeat path.
    session = await orch._sessions.get_active(key)

    if not session or not session.session_id:
        logger.debug("Heartbeat skipped: no active session")
        return None

    set_log_context(session_id=session.session_id)

    idle_seconds = (datetime.now(UTC) - datetime.fromisoformat(session.last_active)).total_seconds()
    cooldown_seconds = hb_cfg.cooldown_minutes * 60
    if idle_seconds < cooldown_seconds:
        logger.debug(
            "Heartbeat skipped: idle=%ds cooldown=%ds",
            int(idle_seconds),
            cooldown_seconds,
        )
        return None

    current = await orch.resolve_silent_session(key, session)
    if current is None:
        return None

    request = AgentRequest(
        prompt=effective_prompt,
        model_override=current.target.model,
        preferred_model=current.target.preferred_model,
        automatic_model=current.target.automatic_model,
        provider_override=current.target.provider,
        reasoning_effort_override=current.target.reasoning_effort,
        context_window_override=current.window,
        context_signature=current.signature,
        model_selection_origin="infrastructure",
        chat_id=key.chat_id,
        topic_id=key.topic_id,
        user_id=key.user_id,
        transport=key.transport,
        resume_session=current.session_id,
        timeout_seconds=resolve_timeout(orch._config, "normal"),
        timeout_controller=_make_timeout_controller(orch, "normal"),
    )

    response = await orch._cli_service.execute(request)
    if response.is_error:
        logger.warning("Heartbeat CLI error")
        return None

    alert_text = _strip_ack_token(response.result, effective_ack)
    if not alert_text:
        logger.info("Heartbeat OK (suppressed)")
        return None

    if current.session_id:
        await _update_session(orch, session, response)
    logger.info("Heartbeat alert chars=%d", len(alert_text))
    return alert_text
