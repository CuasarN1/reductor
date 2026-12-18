"""Session injection: routes inter-agent messages and task questions through CLIService.

Extracts the common "build prompt → get active session → execute → update"
pattern from the Orchestrator into reusable helpers.

Note: task *results* are injected via the MessageBus (see ``bus.adapters``).
"""

from __future__ import annotations

import logging
import time
from dataclasses import replace
from typing import TYPE_CHECKING

from ductor_bot.cli.types import AgentRequest
from ductor_bot.config import AUTO_MODEL_SELECTOR
from ductor_bot.model_policy import no_models_available_text
from ductor_bot.orchestrator.flows import _is_invalid_session, _update_session
from ductor_bot.session.key import SessionKey
from ductor_bot.session.named import NamedSession

if TYPE_CHECKING:
    from ductor_bot.multiagent.bus import AsyncInterAgentResult
    from ductor_bot.orchestrator.core import Orchestrator

logger = logging.getLogger(__name__)

_TRANSPORT_ALIASES = {"telegram": "tg", "matrix": "mx"}


def _transport_id(value: str) -> str:
    """Return the short transport id used by SessionKey and Envelope."""
    stripped = value.strip().lower()
    return _TRANSPORT_ALIASES.get(stripped, stripped or "tg")


# ---------------------------------------------------------------------------
# Shared injection helper
# ---------------------------------------------------------------------------


async def _inject_prompt(  # noqa: PLR0913
    orch: Orchestrator,
    prompt: str,
    chat_id: int,
    process_label: str,
    *,
    topic_id: int | None = None,
    transport: str = "tg",
) -> str:
    """Execute *prompt* in the current active session and update session state.

    Shared by ``handle_async_interagent_result`` and ``inject_prompt``.
    """
    key = SessionKey(transport=transport, chat_id=chat_id, topic_id=topic_id)
    active = await orch._sessions.get_active(key)
    resume_id = active.session_id if active else None
    if active is not None:
        provider, model = active.provider, active.model
    elif orch._config.model == AUTO_MODEL_SELECTOR:
        selected = orch.automatic_default_target(key)
        if selected is None:
            return no_models_available_text()
        provider, model = selected.provider, selected.model
    else:
        model, provider = orch.resolve_runtime_target(orch._config.model)
    if denial := orch.concrete_target_denial(key, provider, model):
        logger.warning(
            "Inter-agent injection skipped provider=%s model=%s reason=%s", provider, model, denial
        )
        return denial

    request = AgentRequest(
        prompt=prompt,
        chat_id=chat_id,
        topic_id=topic_id,
        transport=transport,
        process_label=process_label,
        provider_override=provider,
        model_override=model,
        model_selection_origin="infrastructure",
        resume_session=resume_id,
        timeout_seconds=orch._config.cli_timeout,
    )

    response = await orch._cli_service.execute(request)

    if active and response and not response.is_error:
        await _update_session(orch, active, response)

    return response.result if response else ""


# ---------------------------------------------------------------------------
# Inter-agent session helpers
# ---------------------------------------------------------------------------


def _interagent_chat_id(orch: Orchestrator) -> int:
    """Return the real Telegram chat_id for inter-agent sessions."""
    if not orch._config.allowed_user_ids:
        logger.warning("No allowed_user_ids configured — inter-agent sessions use chat_id=0")
        return 0
    return orch._config.allowed_user_ids[0]


def _get_or_create_interagent_session(
    orch: Orchestrator,
    sender: str,
    *,
    new_session: bool = False,
) -> tuple[NamedSession, bool, str]:
    """Get or create a Named Session for an inter-agent conversation.

    Uses a deterministic name ``ia-{sender}`` so follow-up messages from
    the same sender automatically resume the same session.

    If *new_session* is True, any existing session for this sender is
    ended first so a fresh one is created.

    If the active provider/model has changed since the session was created,
    the old session is ended automatically (the CLI session ID is not
    portable across providers) and a provider-switch notice is returned.

    Returns ``(session, is_new, provider_switch_notice)``.
    """
    chat_id = _interagent_chat_id(orch)
    session_name = f"ia-{sender}"
    provider_switch_notice = ""

    ns = orch._named_sessions.get(chat_id, session_name)
    configured_provider = (
        orch._config.provider
        if orch._config.model == AUTO_MODEL_SELECTOR
        else orch.models.provider_for(orch._config.model)
    )
    key = SessionKey(transport=_transport_id(orch._config.transport), chat_id=chat_id)
    # A same-provider session keeps its saved model across default changes.
    if (
        ns is not None
        and ns.status != "ended"
        and not new_session
        and ns.provider == configured_provider
    ):
        if denial := orch.concrete_target_denial(key, ns.provider, ns.model):
            raise ValueError(denial)
        return ns, False, ""

    if orch._config.model == AUTO_MODEL_SELECTOR:
        selected = orch.automatic_default_target(key)
        if selected is None:
            raise ValueError(no_models_available_text())
        model_name, provider_name = selected.model, selected.provider
    else:
        model_name, provider_name = orch.resolve_runtime_target(orch._config.model)
    if denial := orch.concrete_target_denial(key, provider_name, model_name):
        raise ValueError(denial)

    if ns is not None and ns.status != "ended":
        if new_session:
            orch._named_sessions.end_session(chat_id, session_name)
            logger.info("Inter-agent session reset: %s (sender=%s)", session_name, sender)
        elif ns.provider != provider_name:
            old_provider = ns.provider
            orch._named_sessions.end_session(chat_id, session_name)
            logger.info(
                "Inter-agent session %s reset: provider changed %s -> %s",
                session_name,
                old_provider,
                provider_name,
            )
            provider_switch_notice = (
                f"Agent `{orch._cli_service._config.agent_name}` switched "
                f"provider from `{old_provider}` to `{provider_name}`.\n"
                f"The previous inter-agent session `{session_name}` is no longer "
                f"resumable and has been ended.\n"
                f"A new session `{session_name}` was started with `{provider_name}`."
            )

    ns = NamedSession(
        name=session_name,
        chat_id=chat_id,
        provider=provider_name,
        model=model_name,
        session_id="",
        prompt_preview=f"Inter-agent session with {sender}",
        status="running",
        created_at=time.time(),
    )
    orch._named_sessions.add(ns)
    logger.info("Inter-agent named session created: %s (sender=%s)", session_name, sender)
    return ns, True, provider_switch_notice


def _interagent_request(
    ns: NamedSession, prompt: str, sender: str, transport: str, timeout: float
) -> AgentRequest:
    """Bind every inter-agent CLI call to its persisted named-session target."""
    return AgentRequest(
        prompt=prompt,
        provider_override=ns.provider,
        model_override=ns.model,
        model_selection_origin="infrastructure",
        inherit_topic_context=False,
        chat_id=ns.chat_id,
        transport=transport,
        process_label=f"interagent:{sender}",
        resume_session=ns.session_id or None,
        timeout_seconds=timeout,
    )


# ---------------------------------------------------------------------------
# Public handlers (called by Orchestrator as thin delegations)
# ---------------------------------------------------------------------------


async def handle_interagent_message(
    orch: Orchestrator,
    sender: str,
    message: str,
    *,
    new_session: bool = False,
) -> tuple[str, str, str]:
    """Process a message from another agent via the InterAgentBus.

    Uses a Named Session per sender so that context is preserved across
    multiple inter-agent interactions.  The session can also be resumed
    manually from Telegram via ``@ia-{sender} <message>``.

    Returns ``(result_text, session_name, provider_switch_notice)``.
    The *provider_switch_notice* is non-empty when a provider change
    caused an automatic session reset — callers should notify the user.
    """
    own_name = orch._cli_service._config.agent_name
    chat_id = _interagent_chat_id(orch)
    transport = _transport_id(orch._config.transport)
    try:
        ns, _is_new, provider_switch_notice = _get_or_create_interagent_session(
            orch, sender, new_session=new_session
        )
    except ValueError as exc:
        logger.warning("Inter-agent target unavailable sender=%s reason=%s", sender, exc)
        return str(exc), f"ia-{sender}", ""

    prompt = (
        f"[INTER-AGENT MESSAGE from '{sender}' to '{own_name}']\n"
        f"{message}\n"
        f"[END INTER-AGENT MESSAGE]\n\n"
        f"You are agent '{own_name}'. Respond to this inter-agent request "
        f"from '{sender}'. Be direct and concise."
    )

    ns.status = "running"
    request = _interagent_request(ns, prompt, sender, transport, orch._config.cli_timeout)

    try:
        response = await orch._cli_service.execute(request)
    except Exception:
        ns.status = "idle"
        logger.exception("Inter-agent message handling failed (from=%s)", sender)
        return (
            f"Error processing inter-agent message from '{sender}'",
            ns.name,
            provider_switch_notice,
        )

    # #81: Claude / Codex CLI can invalidate cached session IDs after a
    # version bump or cache clear. Detect the stale-session error and retry
    # ONCE with a fresh session so async inter-agent sends don't silently
    # fail. The recovery is visible: it emits a WARNING log AND prepends a
    # notice to provider_switch_notice so the caller sees what happened.
    if _is_invalid_session(response):
        stale_id = ns.session_id
        logger.warning(
            "Inter-agent session stale (from=%s session=%s stale_id=%s) -- "
            "retrying with fresh session",
            sender,
            ns.name,
            stale_id,
        )
        key = SessionKey(transport=transport, chat_id=chat_id)
        if denial := orch.concrete_target_denial(key, ns.provider, ns.model):
            ns.status = "idle"
            logger.warning(
                "Inter-agent retry skipped target=%s/%s reason=%s", ns.provider, ns.model, denial
            )
            return denial, ns.name, provider_switch_notice
        orch._named_sessions.end_session(chat_id, ns.name)
        ns = replace(ns, session_id="", message_count=0, status="running", created_at=time.time())
        orch._named_sessions.add(ns)
        ns.status = "running"
        retry_request = _interagent_request(ns, prompt, sender, transport, orch._config.cli_timeout)
        try:
            response = await orch._cli_service.execute(retry_request)
        except Exception:
            ns.status = "idle"
            logger.exception("Inter-agent retry failed (from=%s)", sender)
            return (
                f"Error processing inter-agent message from '{sender}' (after stale-session retry)",
                ns.name,
                provider_switch_notice,
            )
        recovery_notice = (
            f"Inter-agent session `{ns.name}` was stale "
            f"(CLI rejected session `{stale_id}`); started a fresh session "
            f"and retried. This is normal after a CLI update."
        )
        provider_switch_notice = (
            f"{provider_switch_notice}\n{recovery_notice}".strip()
            if provider_switch_notice
            else recovery_notice
        )

    if response and not response.is_error and response.session_id:
        orch._named_sessions.update_after_response(
            chat_id, ns.name, response.session_id, status="idle"
        )
    else:
        ns.status = "idle"
    return (response.result if response else ""), ns.name, provider_switch_notice


async def handle_async_interagent_result(
    orch: Orchestrator,
    result: AsyncInterAgentResult,
    *,
    chat_id: int = 0,
) -> str:
    """Inject an async inter-agent result into the current active session.

    Called when another agent completes an async request we sent.
    Resumes the *current* active session (not the one that was active when
    the task was dispatched) so the agent has full conversation context.

    The prompt is self-contained: it includes both the original task
    description and the sub-agent's response, so the agent can process
    the result even if the session changed (``/new``, provider switch).

    Caller must hold the per-chat lock to prevent concurrent session access.
    """
    own_name = orch._cli_service._config.agent_name
    recipient = result.recipient
    task_id = result.task_id

    session_hint = (
        f"\nThe recipient processed this in session `{result.session_name}`. "
        f"The user can continue this session in the recipient's Telegram chat "
        f"via `@{result.session_name} <message>`."
        if result.session_name
        else ""
    )

    task_context = (
        f"\n\nOriginal task you sent to '{recipient}':\n{result.original_message}"
        if result.original_message
        else ""
    )

    prompt = (
        f"[ASYNC INTER-AGENT RESPONSE from '{recipient}' (task {task_id})]\n"
        f"{result.result_text}\n"
        f"[END ASYNC INTER-AGENT RESPONSE]{session_hint}{task_context}\n\n"
        f"You are agent '{own_name}'. Process this response from agent "
        f"'{recipient}' and communicate the relevant results to the user "
        f"in your Telegram chat."
    )

    logger.debug(
        "Injecting async result into main session: task=%s from=%s "
        "resume_session=%s original_msg_len=%d",
        task_id,
        recipient,
        "<pending>",
        len(result.original_message),
    )

    try:
        return await _inject_prompt(orch, prompt, chat_id, f"interagent-async:{recipient}")
    except Exception:
        logger.exception(
            "Async inter-agent result handling failed (from=%s)",
            recipient,
        )
        return f"Error processing async result from '{recipient}'"
