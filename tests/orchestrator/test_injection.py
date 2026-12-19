"""Tests for _inject_prompt provider/model resolution from the active session."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

from ductor_bot.cli.types import AgentRequest, AgentResponse
from ductor_bot.orchestrator.injection import _inject_prompt


def _make_orch(active: Any) -> MagicMock:
    orch = MagicMock()
    orch._sessions.get_active = AsyncMock(return_value=active)
    orch._cli_service.execute = AsyncMock(
        return_value=AgentResponse(result="ok", session_id="any", is_error=False)
    )
    orch._config.cli_timeout = 60
    orch._config.model = "opus"
    orch.resolve_runtime_target.return_value = ("opus", "claude")
    from ductor_bot.model_policy import SelectedModelTarget

    orch.resolve_policy_execution_target = AsyncMock(
        return_value=SelectedModelTarget(active.model, active.provider)
        if active
        else SelectedModelTarget("opus", "claude")
    )
    orch.topic_context_window = AsyncMock(return_value=None)
    orch.context_signature.return_value = ""
    orch._sessions.resolve_session = AsyncMock(return_value=(active, False))
    return orch


def _captured_request(orch: MagicMock) -> AgentRequest:
    return cast("AgentRequest", orch._cli_service.execute.await_args.args[0])


class TestInjectPromptProviderOverride:
    """`_inject_prompt` passes the active session's provider/model into AgentRequest."""

    async def test_uses_active_session_provider_model(self) -> None:
        active = MagicMock(session_id="sid", provider="codex", model="gpt-5.5")
        orch = _make_orch(active)

        with patch("ductor_bot.orchestrator.injection._update_session", new=AsyncMock()):
            await _inject_prompt(orch, "hi", chat_id=1, process_label="task_result:x")

        req = _captured_request(orch)
        assert req.provider_override == "codex"
        assert req.model_override == "gpt-5.5"
        assert req.resume_session == "sid"

    async def test_resolves_concrete_target_when_no_active_session(self) -> None:
        orch = _make_orch(None)

        with patch("ductor_bot.orchestrator.injection._update_session", new=AsyncMock()):
            await _inject_prompt(orch, "hi", chat_id=1, process_label="task_result:x")

        req = _captured_request(orch)
        assert req.provider_override == "claude"
        assert req.model_override == "opus"
        assert req.resume_session is None

    async def test_claude_active_session(self) -> None:
        active = MagicMock(session_id="sid", provider="claude", model="opus")
        orch = _make_orch(active)

        with patch("ductor_bot.orchestrator.injection._update_session", new=AsyncMock()):
            await _inject_prompt(orch, "hi", chat_id=1, process_label="task_result:x")

        req = _captured_request(orch)
        assert req.provider_override == "claude"
        assert req.model_override == "opus"


async def test_injection_resolves_auto_to_concrete_model(orch: object) -> None:
    from ductor_bot.cli.codex_cache import CodexModelCache
    from ductor_bot.cli.codex_discovery import CodexModelInfo
    from ductor_bot.orchestrator.core import Orchestrator

    assert isinstance(orch, Orchestrator)
    orch._config.provider = "codex"
    orch._config.model = "provider-default"
    orch._providers._available_providers = frozenset({"codex"})
    orch._providers._codex_cache_fn = lambda: CodexModelCache(
        datetime.now(UTC).isoformat(), [CodexModelInfo("gpt-new", "new", "", ("low",), "low", True)]
    )
    execute = AsyncMock(return_value=AgentResponse(result="ok"))
    object.__setattr__(orch._cli_service, "execute", execute)
    await _inject_prompt(orch, "hi", chat_id=999, process_label="task_result:x")
    request = execute.call_args[0][0]
    assert (request.provider_override, request.model_override) == ("codex", "gpt-new")
    assert request.model_selection_origin == "infrastructure"
    assert not request.inherit_topic_context


async def test_injection_saved_pin_missing_then_unverified_preserves_history(orch: object) -> None:
    from ductor_bot.cli.codex_cache import CodexModelCache
    from ductor_bot.cli.codex_discovery import CodexModelInfo
    from ductor_bot.orchestrator.core import Orchestrator
    from ductor_bot.session import SessionKey

    assert isinstance(orch, Orchestrator)
    orch._config.provider = "codex"
    orch._config.model = "provider-default"
    orch._providers._available_providers = frozenset({"codex"})
    new = CodexModelInfo("gpt-new", "new", "", ("low",), "low", True)
    orch._providers._codex_cache_fn = lambda: CodexModelCache(datetime.now(UTC).isoformat(), [new])
    key = SessionKey.telegram(999, None, None)
    session, _ = await orch._sessions.resolve_session(
        key, provider="codex", model="gpt-manual", model_origin="manual"
    )
    session.session_id = "manual-history"
    await orch._sessions._save({key.storage_key: session})
    execute = AsyncMock(return_value=AgentResponse(result="ok", session_id="replacement-history"))
    object.__setattr__(orch._cli_service, "execute", execute)
    assert await _inject_prompt(orch, "hi", chat_id=999, process_label="task_result:x") == "ok"
    assert execute.call_args.args[0].resume_session is None
    assert (await orch._sessions.get_active(key)).previous_binding["session_id"] == "manual-history"
    orch._providers._codex_cache_fn = lambda: None
    await _inject_prompt(orch, "hi", chat_id=999, process_label="task_result:x")
    request = execute.call_args[0][0]
    assert (request.provider_override, request.model_override, request.resume_session) == (
        "codex",
        "gpt-new",
        "replacement-history",
    )
