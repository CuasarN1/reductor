"""Interactive model selector wizard for Telegram inline keyboards."""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ductor_bot.cli.auth import AuthStatus, check_all_auth
from ductor_bot.config import (
    ANTIGRAVITY_MODELS_ORDERED,
    AUTO_MODEL_SELECTOR,
    CLAUDE_MODELS_ORDERED,
    get_antigravity_models,
    get_gemini_models,
    update_config_file_async,
)
from ductor_bot.i18n import t
from ductor_bot.model_policy import (
    SelectedModelTarget,
    can_switch_models,
    filter_allowed_models,
    filter_allowed_reasoning_efforts,
    is_model_allowed,
    is_reasoning_effort_allowed,
    model_denied_text,
    model_switch_denied_text,
    no_models_available_text,
    no_reasoning_efforts_available_text,
    reasoning_denied_text,
    subject_id_for_key,
)
from ductor_bot.multiagent.registry import update_agent_fields
from ductor_bot.orchestrator.selectors.models import Button, ButtonGrid, SelectorResponse

if TYPE_CHECKING:
    from ductor_bot.cli.codex_cache import CodexModelCache
    from ductor_bot.orchestrator.core import Orchestrator
    from ductor_bot.session import SessionData
    from ductor_bot.session.key import SessionKey

logger = logging.getLogger(__name__)

MS_PREFIX = "ms:"

_EFFORT_LABELS: dict[str, str] = {
    "low": "Low",
    "medium": "Medium",
    "high": "High",
    "xhigh": "XHigh",
}


@dataclass(frozen=True)
class _SwitchSummaryContext:
    old_model: str
    new_model: str
    old_provider: str
    new_provider: str
    provider_changed: bool
    reasoning_effort: str | None
    effort_only: bool
    resume_session_id: str
    resume_message_count: int


def _resume_state_for_provider(session: SessionData | None, provider: str) -> tuple[str, int]:
    """Return (session_id, message_count) for provider if resumable history exists."""
    if session is None:
        return "", 0
    provider_data = session.provider_sessions.get(provider)
    if provider_data is None or provider_data.message_count <= 0:
        return "", 0
    return provider_data.session_id, provider_data.message_count


def _format_resume_hint(session_id: str, message_count: int, model_id: str) -> str:
    """Build post-switch resume hint text."""
    message_label = t("model.resume_msg_one") if message_count == 1 else t("model.resume_msg_other")
    sid_display = session_id or "pending"
    return "\n" + t(
        "model.resume_hint",
        sid=sid_display,
        count=message_count,
        label=message_label,
        model=model_id,
    )


def _build_switch_summary(ctx: _SwitchSummaryContext) -> str:
    """Build user-facing model switch summary text."""
    parts: list[str] = [t("model.switched")]
    if ctx.old_model == ctx.new_model:
        parts.append(t("model.model_line", model=ctx.new_model))
    else:
        parts.append(t("model.model_change", old=ctx.old_model, new=ctx.new_model))
    if ctx.provider_changed:
        parts.append(t("model.provider_change", old=ctx.old_provider, new=ctx.new_provider))
    if ctx.reasoning_effort:
        parts.append(t("model.reasoning_line", effort=ctx.reasoning_effort))
    if ctx.old_model != ctx.new_model and ctx.resume_message_count > 0:
        parts.append(
            _format_resume_hint(
                ctx.resume_session_id,
                ctx.resume_message_count,
                ctx.new_model,
            )
        )
    if ctx.effort_only:
        parts.append("\n" + t("model.effort_updated"))
    return "\n".join(parts)


def _validate_codex_reasoning_effort(
    orch: Orchestrator,
    model_id: str,
    reasoning_effort: str | None,
) -> str | None:
    """Return a user-facing error when Codex effort is unsupported."""
    if not reasoning_effort or orch.models.provider_for(model_id) != "codex":
        return None

    codex_cache = (
        orch._observers.codex_cache_obs.get_cache() if orch._observers.codex_cache_obs else None
    )
    if codex_cache is None:
        return None

    model_info = codex_cache.get_model(model_id)
    if model_info is None:
        return None

    supported = tuple(model_info.supported_efforts)
    if reasoning_effort in supported:
        return None

    supported_display = ", ".join(supported) if supported else "none"
    return (
        f"Invalid reasoning effort `{reasoning_effort}` for `{model_id}`. "
        f"Supported: {supported_display}."
    )


def _validate_codex_model_available(orch: Orchestrator, model_id: str) -> str | None:
    """Return a user-facing error when a Codex model is not locally discovered."""
    if orch.models.provider_for(model_id) != "codex":
        return None

    codex_cache = (
        orch._observers.codex_cache_obs.get_cache() if orch._observers.codex_cache_obs else None
    )
    if codex_cache is None or not codex_cache.models:
        return None

    if codex_cache.validate_model(model_id):
        return None

    available = ", ".join(m.id for m in codex_cache.models)
    return t("model.codex_model_not_available", model=model_id, available=available)


# Built-in Gemini aliases accepted by the Gemini CLI as `--model` values.
# `auto` lets the CLI pick the best model per request; `pro`/`flash`/`flash-lite`
# select the latest model of that tier without pinning a specific version.
_GEMINI_ALIAS_ORDER: tuple[str, ...] = ("auto", "pro", "flash", "flash-lite")


def _gemini_models_for_selector() -> list[str]:
    """Return Gemini built-in aliases, then models discovered from the CLI files."""
    models = sorted(get_gemini_models())
    # Prefer stable models before previews in the selector.
    stable = [model for model in models if "preview" not in model]
    preview = [model for model in models if "preview" in model]
    return [*_GEMINI_ALIAS_ORDER, *stable, *preview]


def _antigravity_models_for_selector() -> list[str]:
    """Return the agy default, then models discovered from ``agy models``."""
    discovered = sorted(get_antigravity_models())
    return [*ANTIGRAVITY_MODELS_ORDERED, *discovered]


def _button_label(model_id: str) -> str:
    """Compact button label while preserving identity in callback data."""
    return model_id.removeprefix("gemini-").removeprefix("auto-")


def _chunk_buttons(
    model_ids: list[str],
    *,
    columns: int = 3,
) -> list[list[Button]]:
    rows: list[list[Button]] = []
    for index in range(0, len(model_ids), columns):
        chunk = model_ids[index : index + columns]
        rows.append(
            [
                Button(
                    text=_button_label(model_id),
                    callback_data=f"ms:m:{model_id}",
                )
                for model_id in chunk
            ]
        )
    return rows


def _provider_has_allowed_models(
    orch: Orchestrator,
    user_id: int | None,
    provider: str,
    codex_cache: CodexModelCache | None = None,
) -> bool:
    """Return whether a provider has at least one model visible to this user."""
    if provider == "claude":
        return bool(
            filter_allowed_models(
                orch._config,
                user_id,
                list(CLAUDE_MODELS_ORDERED),
                provider="claude",
            )
        )
    if provider == "gemini":
        return bool(
            filter_allowed_models(
                orch._config,
                user_id,
                _gemini_models_for_selector(),
                provider="gemini",
            )
        )
    if provider == "antigravity":
        return bool(
            filter_allowed_models(
                orch._config,
                user_id,
                _antigravity_models_for_selector(),
                provider="antigravity",
            )
        )
    if provider == "codex" and codex_cache is not None:
        return any(
            is_model_allowed(orch._config, user_id, model.id, provider="codex")
            for model in codex_cache.models
        )
    return True


def _no_allowed_models_response(header: str) -> SelectorResponse:
    keyboard = ButtonGrid(
        rows=[
            [Button(text=t("model.btn_back"), callback_data="ms:b:root")],
        ]
    )
    return SelectorResponse(text=f"{header}\n\n{no_models_available_text()}", buttons=keyboard)


def is_model_selector_callback(data: str) -> bool:
    """Return True if *data* belongs to the model selector wizard."""
    return data.startswith(MS_PREFIX)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


async def model_selector_start(
    orch: Orchestrator,
    key: SessionKey,
) -> SelectorResponse:
    """Build the initial ``/model`` response with provider buttons.

    Returns a ``SelectorResponse``. Buttons are ``None`` when no providers
    are authenticated.
    """
    user_id = subject_id_for_key(key)
    if not can_switch_models(orch._config, user_id):
        return SelectorResponse(text=f"{t('model.header')}\n\n{model_switch_denied_text()}")

    auth = await asyncio.to_thread(check_all_auth)
    codex_cache = (
        orch._observers.codex_cache_obs.get_cache() if orch._observers.codex_cache_obs else None
    )
    authenticated = [name for name, res in auth.items() if res.status == AuthStatus.AUTHENTICATED]
    authed = [
        name
        for name in authenticated
        if _provider_has_allowed_models(orch, user_id, name, codex_cache)
    ]

    header = await _status_line(orch, key)
    if not authed:
        if authenticated:
            return SelectorResponse(text=f"{header}\n\n{no_models_available_text()}")
        return SelectorResponse(
            text=f"{header}\n\n{t('model.no_auth')}",
        )

    if len(authed) == 1:
        provider = authed[0]
        return await _build_model_step(orch, key, provider, header, codex_cache)

    buttons: list[Button] = []
    if "claude" in authed:
        buttons.append(Button(text="CLAUDE", callback_data="ms:p:claude"))
    if "codex" in authed:
        buttons.append(Button(text="CODEX", callback_data="ms:p:codex"))
    if "gemini" in authed:
        buttons.append(Button(text="GEMINI", callback_data="ms:p:gemini"))
    if "antigravity" in authed:
        buttons.append(Button(text="ANTIGRAVITY", callback_data="ms:p:antigravity"))

    provider_rows = [buttons[i : i + 2] for i in range(0, len(buttons), 2)]
    keyboard = ButtonGrid(rows=provider_rows)
    return SelectorResponse(text=f"{header}\n\n{t('model.pick_provider')}", buttons=keyboard)


async def handle_model_callback(  # noqa: PLR0911
    orch: Orchestrator,
    key: SessionKey,
    data: str,
) -> SelectorResponse:
    """Route an ``ms:*`` callback to the correct wizard step.

    Returns a ``SelectorResponse`` for editing the message in-place.
    """
    logger.debug("Model selector step=%s", data[:40])
    parts = data[len(MS_PREFIX) :].split(":", 2)
    action = parts[0] if parts else ""
    payload = parts[1] if len(parts) > 1 else ""
    extra = parts[2] if len(parts) > 2 else ""

    codex_cache = (
        orch._observers.codex_cache_obs.get_cache() if orch._observers.codex_cache_obs else None
    )
    if not can_switch_models(orch._config, subject_id_for_key(key)):
        return SelectorResponse(text=model_switch_denied_text())

    if action == "p":
        return await _build_model_step(
            orch, key, payload, await _status_line(orch, key), codex_cache
        )

    if action == "m":
        return await _handle_model_selected(orch, key, payload, codex_cache)

    if action == "r":
        return await _handle_reasoning_selected(orch, key, effort=payload, model_id=extra)

    if action == "b":
        if payload == "root":
            return await model_selector_start(orch, key)
        return await _build_model_step(
            orch, key, payload, await _status_line(orch, key), codex_cache
        )

    logger.warning("Unknown model selector callback: %s", data)
    return SelectorResponse(text=t("model.unknown_action"))


async def switch_model(  # noqa: C901, PLR0911, PLR0912, PLR0915
    orch: Orchestrator,
    key: SessionKey,
    model_id: str,
    *,
    reasoning_effort: str | None = None,
) -> str:
    """Execute model switch: kill topic processes, preserve sessions, persist config.

    Shared by ``/model <name>`` text command and the wizard callbacks.
    """
    user_id = subject_id_for_key(key)
    if not can_switch_models(orch._config, user_id):
        return model_switch_denied_text()

    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_./:+-]*(?:\[1m\])?", model_id):
        return t("model.unknown_action")
    automatic = model_id == AUTO_MODEL_SELECTOR
    new_provider = orch._config.provider if automatic else orch.models.provider_for(model_id)
    effective_model = model_id
    if automatic:
        effective_model = orch.default_model_for_provider(new_provider)
        if not effective_model:
            available = sorted(
                item.model
                for item in orch._providers.available_models()
                if item.provider == new_provider
            )
            effective_model = available[0] if available else ""
        if not effective_model:
            return no_models_available_text()
    if not automatic and orch._providers.has_verified_inventory(new_provider):
        if reasoning_effort and not is_reasoning_effort_allowed(
            orch._config, user_id, reasoning_effort
        ):
            return reasoning_denied_text(reasoning_effort)
        try:
            target = orch._providers.resolve_preference(
                SelectedModelTarget(effective_model, new_provider, reasoning_effort),
                user_id,
                context_choice=await orch.context_choice(key),
            )
        except ValueError as exc:
            return str(exc)
        if target.preferred_model:
            try:
                window = await orch.topic_context_window(key, target.provider, target.model)
            except ValueError as exc:
                return str(exc)
            signature = orch.context_signature(target.provider, target.model, window)
            # This is a local recovery binding, never a global config change.
            await orch._sessions.resolve_session(
                key,
                provider=target.provider,
                model=target.model,
                preferred_model=target.preferred_model,
                context_signature=signature,
                model_origin="manual",
            )
            return t("model.replaced", old=model_id, new=target.model)
    if validation_error := _validate_codex_model_available(orch, effective_model):
        return validation_error
    if not is_model_allowed(orch._config, user_id, effective_model, provider=new_provider):
        return model_denied_text(effective_model)
    if (
        reasoning_effort
        and new_provider == "codex"
        and not is_reasoning_effort_allowed(orch._config, user_id, reasoning_effort)
    ):
        return reasoning_denied_text(reasoning_effort)

    is_topic = key.topic_id is not None
    active_session = await orch._sessions.get_active(key)

    old = active_session.model if active_session else orch._config.model
    same_model = old == effective_model
    effort_only = same_model and reasoning_effort is not None

    if (
        same_model
        and reasoning_effort is None
        and not (automatic and not active_session and orch._config.model != AUTO_MODEL_SELECTOR)
        and not (
            active_session
            and (
                active_session.model_origin != ("automatic" if automatic else "manual")
                or active_session.preferred_model
            )
        )
    ):
        return t("model.already_running", model=model_id)

    old_provider = orch.resolve_runtime_target(old)[1]
    provider_changed = old_provider != new_provider

    validation_error = _validate_codex_reasoning_effort(orch, effective_model, reasoning_effort)
    if validation_error is not None:
        return validation_error

    resume_session_id, resume_message_count = _resume_state_for_provider(
        active_session,
        new_provider,
    )

    if active_session and active_session.provider_models.get(new_provider) != effective_model:
        resume_session_id, resume_message_count = "", 0
    try:
        window = await orch.topic_context_window(key, new_provider, effective_model)
    except ValueError as exc:
        return str(exc)
    signature = orch.context_signature(new_provider, effective_model, window)
    if not same_model:
        await orch._process_registry.kill_by_chat_topic(key.chat_id, key.topic_id)
    await orch._sessions.resolve_session(
        key,
        provider=new_provider,
        model=effective_model,
        context_signature=signature,
        model_origin="automatic" if automatic else "manual",
    )

    if not is_topic:
        # Global config: update only from main chat / DM (not from topics).
        orch._config.model = model_id
        orch._cli_service.update_default_model(model_id)
        if provider_changed:
            orch._config.provider = new_provider

        updates: dict[str, object] = {"model": model_id, "provider": orch._config.provider}

        if reasoning_effort is not None:
            orch._config.reasoning_effort = reasoning_effort
            orch._cli_service.update_reasoning_effort(reasoning_effort)
            updates["reasoning_effort"] = reasoning_effort

        await update_config_file_async(orch.paths.config_path, **updates)

        # Sub-agent: also sync model/provider/effort to agents.json so the
        # registry stays current and survives restarts without merge hacks.
        if orch.paths.ductor_home.parent.name == "agents":
            agents_path = orch.paths.ductor_home.parent.parent / "agents.json"
            agent_name = orch._cli_service._config.agent_name
            registry_updates = dict(updates)
            # Only Codex uses reasoning_effort — remove it when switching away
            if new_provider != "codex" and "reasoning_effort" not in registry_updates:
                registry_updates["reasoning_effort"] = None
            await asyncio.to_thread(
                update_agent_fields, agents_path, agent_name, **registry_updates
            )

    is_busy = orch.is_chat_busy(key.chat_id, key.topic_id)
    logger.info("Model switch model=%s provider=%s", model_id, orch._config.provider)

    summary = _build_switch_summary(
        _SwitchSummaryContext(
            old_model=old,
            new_model=effective_model,
            old_provider=old_provider,
            new_provider=new_provider,
            provider_changed=provider_changed,
            reasoning_effort=reasoning_effort,
            effort_only=effort_only,
            resume_session_id=resume_session_id,
            resume_message_count=resume_message_count,
        )
    )
    if is_busy:
        summary += f"\n\n_{t('model.switched_while_busy')}_"
    return summary


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


async def _status_line(orch: Orchestrator, key: SessionKey) -> str:
    """Current model + reasoning effort as a short header."""
    session = await orch._sessions.get_active(key)
    if session:
        model = session.model
        provider = session.provider
    else:
        model, provider = orch.resolve_runtime_target(orch._config.model)

    effort = orch._config.reasoning_effort

    if provider == "codex":
        current = (
            f"{t('model.header')}\n{t('model.current_with_effort', model=model, effort=effort)}"
        )
    else:
        current = f"{t('model.header')}\n{t('model.current', model=model)}"

    if key.topic_id is None:
        configured = orch._config.model
        if model != configured:
            current += f"\n{t('model.configured_default', configured=configured)}"

    return current


async def _build_model_step(  # noqa: PLR0911
    orch: Orchestrator,
    key: SessionKey,
    provider: str,
    header: str,
    codex_cache: CodexModelCache | None = None,
) -> SelectorResponse:
    """Build the model selection keyboard for a provider."""
    user_id = subject_id_for_key(key)
    if provider == "claude":
        model_ids = filter_allowed_models(
            orch._config,
            user_id,
            list(CLAUDE_MODELS_ORDERED),
            provider="claude",
        )
        if not model_ids:
            return _no_allowed_models_response(header)
        buttons = [Button(text=m.upper(), callback_data=f"ms:m:{m}") for m in model_ids]
        keyboard = ButtonGrid(
            rows=[
                buttons,
                [Button(text=t("model.btn_back"), callback_data="ms:b:root")],
            ]
        )
        return SelectorResponse(text=f"{header}\n\n{t('model.select_claude')}", buttons=keyboard)

    if provider == "gemini":
        gemini_models = filter_allowed_models(
            orch._config,
            user_id,
            _gemini_models_for_selector(),
            provider="gemini",
        )
        if not gemini_models:
            keyboard = ButtonGrid(
                rows=[
                    [Button(text=t("model.btn_back"), callback_data="ms:b:root")],
                ]
            )
            return SelectorResponse(
                text=f"{header}\n\n{t('model.no_gemini')}",
                buttons=keyboard,
            )

        gemini_rows = _chunk_buttons(gemini_models)
        gemini_rows.append([Button(text=t("model.btn_back"), callback_data="ms:b:root")])
        keyboard = ButtonGrid(rows=gemini_rows)
        return SelectorResponse(text=f"{header}\n\n{t('model.select_gemini')}", buttons=keyboard)

    if provider == "antigravity":
        antigravity_models = filter_allowed_models(
            orch._config,
            user_id,
            _antigravity_models_for_selector(),
            provider="antigravity",
        )
        if not antigravity_models:
            return _no_allowed_models_response(header)
        antigravity_rows = _chunk_buttons(antigravity_models, columns=1)
        antigravity_rows.append([Button(text=t("model.btn_back"), callback_data="ms:b:root")])
        keyboard = ButtonGrid(rows=antigravity_rows)
        return SelectorResponse(
            text=f"{header}\n\n{t('model.select_antigravity')}", buttons=keyboard
        )

    # Use cache instead of live discovery
    codex_models = [
        m
        for m in (codex_cache.models if codex_cache else [])
        if is_model_allowed(orch._config, user_id, m.id, provider="codex")
    ]
    if not codex_models:
        keyboard = ButtonGrid(
            rows=[
                [Button(text=t("model.btn_back"), callback_data="ms:b:root")],
            ]
        )
        return SelectorResponse(text=f"{header}\n\n{t('model.no_codex')}", buttons=keyboard)

    rows: list[list[Button]] = [
        [Button(text=m.display_name, callback_data=f"ms:m:{m.id}")] for m in codex_models
    ]
    rows.append([Button(text=t("model.btn_back"), callback_data="ms:b:root")])

    keyboard = ButtonGrid(rows=rows)
    return SelectorResponse(text=f"{header}\n\n{t('model.select_codex')}", buttons=keyboard)


async def _handle_model_selected(
    orch: Orchestrator,
    key: SessionKey,
    model_id: str,
    codex_cache: CodexModelCache | None = None,
) -> SelectorResponse:
    """Handle a model button press. Codex shows reasoning; other providers switch directly."""
    user_id = subject_id_for_key(key)
    provider = orch.models.provider_for(model_id)
    if not is_model_allowed(orch._config, user_id, model_id, provider=provider):
        return SelectorResponse(text=model_denied_text(model_id))

    if provider in ("claude", "gemini", "antigravity"):
        result = await switch_model(orch, key, model_id)
        return SelectorResponse(text=result)

    # Use cache instead of live discovery
    codex_info = codex_cache.get_model(model_id) if codex_cache else None
    efforts = codex_info.supported_efforts if codex_info else ("low", "medium", "high", "xhigh")
    efforts = filter_allowed_reasoning_efforts(orch._config, user_id, efforts)
    if not efforts:
        return SelectorResponse(text=no_reasoning_efforts_available_text())

    buttons = [
        Button(
            text=_EFFORT_LABELS.get(e, e),
            callback_data=f"ms:r:{e}:{model_id}",
        )
        for e in efforts
    ]
    keyboard = ButtonGrid(
        rows=[
            buttons,
            [Button(text=t("model.btn_back"), callback_data="ms:b:codex")],
        ]
    )

    header = await _status_line(orch, key)
    return SelectorResponse(
        text=f"{header}\n\n{t('model.thinking_level', model=model_id)}", buttons=keyboard
    )


async def _handle_reasoning_selected(
    orch: Orchestrator,
    key: SessionKey,
    *,
    effort: str,
    model_id: str,
) -> SelectorResponse:
    """Handle a reasoning effort button press. Final step: switch model + effort."""
    result = await switch_model(orch, key, model_id, reasoning_effort=effort)
    return SelectorResponse(text=result)
