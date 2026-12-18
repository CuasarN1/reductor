"""Tests for the heartbeat flow (orchestrator integration)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock

import pytest
import time_machine

from ductor_bot.cli.types import AgentResponse
from ductor_bot.orchestrator.core import Orchestrator
from ductor_bot.orchestrator.flows import heartbeat_flow
from ductor_bot.session.key import SessionKey


def _mock_response(**kwargs: Any) -> AgentResponse:
    defaults: dict[str, Any] = {
        "result": "HEARTBEAT_OK",
        "session_id": "sess-123",
        "is_error": False,
        "cost_usd": 0.01,
        "total_tokens": 100,
    }
    defaults.update(kwargs)
    return AgentResponse(**defaults)


def _past_cooldown() -> time_machine.travel:
    """Return a time_machine context that jumps 10 minutes into the future."""
    return time_machine.travel(datetime.now(UTC) + timedelta(minutes=10))


@pytest.fixture
def orch(orch: Orchestrator) -> Orchestrator:
    orch._config.allowed_user_ids = [1]
    return orch


async def test_heartbeat_ok_returns_none(
    orch: Orchestrator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HEARTBEAT_OK response is suppressed."""
    from ductor_bot.orchestrator.flows import normal

    monkeypatch.setattr(
        orch._cli_service, "execute", AsyncMock(return_value=_mock_response(result="Hello"))
    )
    await normal(orch, SessionKey(chat_id=1), "init")

    with _past_cooldown():
        monkeypatch.setattr(
            orch._cli_service,
            "execute",
            AsyncMock(return_value=_mock_response(result="HEARTBEAT_OK")),
        )
        result = await heartbeat_flow(orch, SessionKey(chat_id=1))
        assert result is None


@pytest.mark.parametrize("eligible", [False, True])
@pytest.mark.parametrize("new_id", [None, "heartbeat-id"])
async def test_manual_pin_heartbeat_never_retargets_or_mutates_on_skip(
    orch: Orchestrator, eligible: bool, new_id: str | None
) -> None:
    from dataclasses import asdict

    from ductor_bot.cli.codex_cache import CodexModelCache
    from ductor_bot.cli.codex_discovery import CodexModelInfo

    def item(name: str, default: bool = False) -> CodexModelInfo:
        return CodexModelInfo(name, name, "", ("low",), "low", default)

    orch._config.provider = "codex"
    orch._config.model = "provider-default"
    orch._providers._available_providers = frozenset({"codex"})
    cache = CodexModelCache(
        datetime.now(UTC).isoformat(), [item("gpt-manual"), item("gpt-new", True)]
    )
    orch._providers._codex_cache_fn = lambda: cache
    key = SessionKey.telegram(1, 7, 1)
    session, _ = await orch._sessions.resolve_session(
        key, provider="codex", model="gpt-manual", model_origin="manual"
    )
    session.session_id = "manual-history"
    session.last_active = (
        datetime.now(UTC) - timedelta(minutes=10) if eligible else datetime.now(UTC)
    ).isoformat()
    await orch._sessions._save({key.storage_key: session})
    from ductor_bot.session.manager import SessionManager

    orch._sessions = SessionManager(orch._sessions._path, orch._config)
    orch._config.provider = "claude"  # Config reload cannot retarget an active manual session.
    before = asdict(await orch._sessions.get_active(key))
    execute = AsyncMock(return_value=_mock_response(result="HEARTBEAT_OK", session_id=new_id))
    object.__setattr__(orch._cli_service, "execute", execute)
    assert await heartbeat_flow(orch, key) is None
    after = await orch._sessions.get_active(key)
    assert after is not None
    assert asdict(after) == before
    if eligible:
        request = execute.call_args[0][0]
        assert (request.provider_override, request.model_override) == ("codex", "gpt-manual")
        assert request.resume_session == "manual-history"
    else:
        execute.assert_not_called()


async def test_heartbeat_fails_over_statelessly_without_erasing_history(orch: Orchestrator) -> None:
    from ductor_bot.cli.codex_cache import CodexModelCache
    from ductor_bot.cli.codex_discovery import CodexModelInfo

    orch._config.provider = "codex"
    orch._config.model = "provider-default"
    orch._providers._available_providers = frozenset({"codex"})
    new = CodexModelInfo("gpt-new", "new", "", ("low",), "low", True)
    orch._providers._codex_cache_fn = lambda: CodexModelCache(datetime.now(UTC).isoformat(), [new])
    key = SessionKey.telegram(1, 7, 1)
    session, _ = await orch._sessions.resolve_session(
        key, provider="codex", model="gpt-manual", model_origin="manual"
    )
    session.session_id = "manual-history"
    session.last_active = (datetime.now(UTC) - timedelta(minutes=10)).isoformat()
    await orch._sessions._save({key.storage_key: session})
    execute = AsyncMock(return_value=_mock_response(result="HEARTBEAT_OK"))
    object.__setattr__(orch._cli_service, "execute", execute)
    assert await heartbeat_flow(orch, key) is None
    assert execute.call_args.args[0].model_override == "gpt-new"
    assert execute.call_args.args[0].resume_session is None
    saved = await orch._sessions.get_active(key)
    assert saved is not None
    assert (saved.provider, saved.model, saved.model_origin, saved.session_id) == (
        "codex",
        "gpt-manual",
        "manual",
        "manual-history",
    )
    orch._providers._codex_cache_fn = lambda: None
    assert await heartbeat_flow(orch, key) is None
    assert execute.call_count == 2
    orch._providers._codex_cache_fn = lambda: CodexModelCache(
        datetime.now(UTC).isoformat(),
        [CodexModelInfo("gpt-manual", "manual", "", ("low",), "low", False), new],
    )
    assert await heartbeat_flow(orch, key) is None
    assert execute.call_count == 3
    assert execute.call_args[0][0].model_override == "gpt-manual"
    from ductor_bot.config import ModelPolicyConfig, ModelPolicyRule

    orch._config.model_policy = ModelPolicyConfig(
        enabled=True, default=ModelPolicyRule(allowed_models=["gpt-new"])
    )
    orch._config.allowed_user_ids = [999]
    assert await heartbeat_flow(orch, key) is None
    assert execute.call_count == 3


@pytest.mark.parametrize("new_id", [None, "heartbeat-new-id"])
async def test_manual_pin_heartbeat_alert_updates_only_its_history(
    orch: Orchestrator, new_id: str | None
) -> None:
    from ductor_bot.cli.codex_cache import CodexModelCache
    from ductor_bot.cli.codex_discovery import CodexModelInfo

    orch._config.provider = "codex"
    orch._config.model = "provider-default"
    orch._providers._available_providers = frozenset({"codex"})
    manual = CodexModelInfo("gpt-manual", "manual", "", ("low",), "low", False)
    new = CodexModelInfo("gpt-new", "new", "", ("low",), "low", True)
    orch._providers._codex_cache_fn = lambda: CodexModelCache(
        datetime.now(UTC).isoformat(), [manual, new]
    )
    key = SessionKey.telegram(1, 7, 1)
    session, _ = await orch._sessions.resolve_session(
        key, provider="codex", model="gpt-manual", model_origin="manual"
    )
    session.session_id = "manual-history"
    session.last_active = (datetime.now(UTC) - timedelta(minutes=10)).isoformat()
    await orch._sessions._save({key.storage_key: session})
    execute = AsyncMock(return_value=_mock_response(result="Alert", session_id=new_id))
    object.__setattr__(orch._cli_service, "execute", execute)
    assert await heartbeat_flow(orch, key) == "Alert"
    saved = await orch._sessions.get_active(key)
    assert saved is not None
    assert (saved.provider, saved.model, saved.model_origin) == ("codex", "gpt-manual", "manual")
    assert saved.session_id == (new_id or "manual-history")


async def test_heartbeat_alert_returns_text(
    orch: Orchestrator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non-OK response returns the alert text."""
    from ductor_bot.orchestrator.flows import normal

    monkeypatch.setattr(
        orch._cli_service, "execute", AsyncMock(return_value=_mock_response(result="Hello"))
    )
    await normal(orch, SessionKey(chat_id=1), "init")

    alert = "Hey! I found something interesting about Python 3.14!"
    with _past_cooldown():
        monkeypatch.setattr(
            orch._cli_service, "execute", AsyncMock(return_value=_mock_response(result=alert))
        )
        result = await heartbeat_flow(orch, SessionKey(chat_id=1))
        assert result == alert


async def test_heartbeat_skips_new_session(orch: Orchestrator) -> None:
    """Heartbeat does nothing if there is no established session."""
    result = await heartbeat_flow(orch, SessionKey(chat_id=999))
    assert result is None


async def test_heartbeat_uses_scoped_memory_for_non_admin(
    orch: Orchestrator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Heartbeat default prompt is rewritten to the non-admin scoped memory path."""
    from ductor_bot.orchestrator.flows import normal

    orch._config.allowed_user_ids = [1, 2]
    key = SessionKey(chat_id=2, user_id=2)
    monkeypatch.setattr(
        orch._cli_service, "execute", AsyncMock(return_value=_mock_response(result="Hello"))
    )
    await normal(orch, key, "init")

    hb_mock = AsyncMock(return_value=_mock_response(result="HEARTBEAT_OK"))
    with _past_cooldown():
        monkeypatch.setattr(orch._cli_service, "execute", hb_mock)
        result = await heartbeat_flow(orch, key)

    assert result is None
    hb_mock.assert_awaited_once()
    request = hb_mock.call_args[0][0]
    assert "memory_system/users/2/MAINMEMORY.md" in request.prompt


async def test_heartbeat_ok_does_not_increment_message_count(
    orch: Orchestrator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HEARTBEAT_OK should not change message_count."""
    from ductor_bot.orchestrator.flows import normal

    monkeypatch.setattr(
        orch._cli_service, "execute", AsyncMock(return_value=_mock_response(result="Hello"))
    )
    await normal(orch, SessionKey(chat_id=1), "init")

    session_before = await orch._sessions.get_active(SessionKey(chat_id=1))
    assert session_before is not None
    count_before = session_before.message_count

    with _past_cooldown():
        monkeypatch.setattr(
            orch._cli_service,
            "execute",
            AsyncMock(return_value=_mock_response(result="HEARTBEAT_OK")),
        )
        await heartbeat_flow(orch, SessionKey(chat_id=1))

    session_after = await orch._sessions.get_active(SessionKey(chat_id=1))
    assert session_after is not None
    assert session_after.message_count == count_before


async def test_heartbeat_alert_increments_message_count(
    orch: Orchestrator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Alert responses should update session state normally."""
    from ductor_bot.orchestrator.flows import normal

    monkeypatch.setattr(
        orch._cli_service, "execute", AsyncMock(return_value=_mock_response(result="Hello"))
    )
    await normal(orch, SessionKey(chat_id=1), "init")

    session_before = await orch._sessions.get_active(SessionKey(chat_id=1))
    assert session_before is not None
    count_before = session_before.message_count

    alert = "Check out this cool fact!"
    with _past_cooldown():
        monkeypatch.setattr(
            orch._cli_service, "execute", AsyncMock(return_value=_mock_response(result=alert))
        )
        await heartbeat_flow(orch, SessionKey(chat_id=1))

    session_after = await orch._sessions.get_active(SessionKey(chat_id=1))
    assert session_after is not None
    assert session_after.message_count == count_before + 1


async def test_heartbeat_cli_error_returns_none(
    orch: Orchestrator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLI errors during heartbeat are silently logged, not propagated."""
    from ductor_bot.orchestrator.flows import normal

    monkeypatch.setattr(
        orch._cli_service, "execute", AsyncMock(return_value=_mock_response(result="Hello"))
    )
    await normal(orch, SessionKey(chat_id=1), "init")

    with _past_cooldown():
        monkeypatch.setattr(
            orch._cli_service,
            "execute",
            AsyncMock(return_value=_mock_response(is_error=True, result="Rate limited")),
        )
        result = await heartbeat_flow(orch, SessionKey(chat_id=1))
        assert result is None


async def test_heartbeat_does_not_apply_hooks(
    orch: Orchestrator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Heartbeat prompt should not have message hooks injected."""
    from ductor_bot.orchestrator.flows import normal

    monkeypatch.setattr(
        orch._cli_service, "execute", AsyncMock(return_value=_mock_response(result="Hello"))
    )

    # Send 5 messages to reach hook threshold
    for _ in range(5):
        await normal(orch, SessionKey(chat_id=1), "msg")

    # Now heartbeat -- the prompt should be the raw heartbeat prompt, no REMINDER
    with _past_cooldown():
        hb_mock = AsyncMock(return_value=_mock_response(result="HEARTBEAT_OK"))
        monkeypatch.setattr(orch._cli_service, "execute", hb_mock)
        await heartbeat_flow(orch, SessionKey(chat_id=1))

        hb_request = hb_mock.call_args[0][0]
        assert "REMINDER" not in hb_request.prompt
        assert "heartbeat" in hb_request.prompt.lower()


async def test_heartbeat_skips_during_cooldown(
    orch: Orchestrator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Heartbeat is skipped if user was active within cooldown_minutes."""
    from ductor_bot.orchestrator.flows import normal

    monkeypatch.setattr(
        orch._cli_service, "execute", AsyncMock(return_value=_mock_response(result="Hello"))
    )
    await normal(orch, SessionKey(chat_id=1), "just chatting")

    # Immediately after user message -> within cooldown -> skip
    cooldown_mock = AsyncMock(return_value=_mock_response(result="HEARTBEAT_OK"))
    monkeypatch.setattr(orch._cli_service, "execute", cooldown_mock)
    result = await heartbeat_flow(orch, SessionKey(chat_id=1))
    assert result is None
    # CLI should NOT have been called since cooldown skipped early
    cooldown_mock.assert_not_awaited()


async def test_heartbeat_runs_after_cooldown(
    orch: Orchestrator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Heartbeat fires when last_active is older than cooldown_minutes."""
    from ductor_bot.orchestrator.flows import normal

    monkeypatch.setattr(
        orch._cli_service, "execute", AsyncMock(return_value=_mock_response(result="Hello"))
    )
    await normal(orch, SessionKey(chat_id=1), "init")

    # Travel 10 minutes into the future -> past default 5 min cooldown
    future = datetime.now(UTC) + timedelta(minutes=10)
    with time_machine.travel(future):
        after_cooldown_mock = AsyncMock(return_value=_mock_response(result="HEARTBEAT_OK"))
        monkeypatch.setattr(orch._cli_service, "execute", after_cooldown_mock)
        result = await heartbeat_flow(orch, SessionKey(chat_id=1))
        assert result is None
        # CLI WAS called (cooldown passed, returned OK)
        after_cooldown_mock.assert_awaited_once()


async def test_heartbeat_skips_when_session_provider_differs_from_configured_provider(
    orch: Orchestrator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Heartbeat should skip when active session provider does not match current provider target."""
    orch._providers._available_providers = frozenset({"codex"})

    key = SessionKey(chat_id=1)
    session, _ = await orch._sessions.resolve_session(key, provider="codex", model="opus")
    session.session_id = "legacy-heartbeat-sid"
    await orch._sessions.update_session(session)
    count_before = session.message_count

    with _past_cooldown():
        monkeypatch.setattr(
            orch._cli_service,
            "execute",
            AsyncMock(return_value=_mock_response(result="HEARTBEAT_OK")),
        )
        result = await heartbeat_flow(orch, SessionKey(chat_id=1))
        assert result is None

    session_after = await orch._sessions.get_active(SessionKey(chat_id=1))
    assert session_after is not None
    assert session_after.provider == "codex"
    assert session_after.model == "opus"
    assert session_after.message_count == count_before
