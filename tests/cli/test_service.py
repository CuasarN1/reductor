"""Tests for CLIService gateway."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ductor_bot.cli.process_registry import ProcessRegistry
from ductor_bot.cli.service import CLIService, CLIServiceConfig
from ductor_bot.cli.stream_events import AssistantTextDelta, ResultEvent, StreamEvent, ToolUseEvent
from ductor_bot.cli.types import AgentRequest, CLIResponse
from ductor_bot.config import ModelPolicyConfig, ModelPolicyRule, ModelRegistry
from ductor_bot.errors import CLIError


def _make_service(**overrides: Any) -> CLIService:
    config = CLIServiceConfig(
        working_dir=overrides.pop("working_dir", "/tmp"),
        default_model=overrides.pop("default_model", "opus"),
        provider=overrides.pop("provider", "claude"),
        max_turns=overrides.pop("max_turns", None),
        max_budget_usd=overrides.pop("max_budget_usd", None),
        permission_mode=overrides.pop("permission_mode", "bypassPermissions"),
        model_policy=overrides.pop("model_policy", ModelPolicyConfig()),
        model_policy_admin_user_ids=overrides.pop("model_policy_admin_user_ids", ()),
    )
    models = ModelRegistry()

    return CLIService(
        config=config,
        models=models,
        available_providers=frozenset({"claude"}),
        process_registry=ProcessRegistry(),
    )


@pytest.mark.parametrize("provider_override", [None, "codex"])
async def test_unresolved_auto_selector_never_reaches_cli(provider_override: str | None) -> None:
    svc = _make_service(default_model="provider-default")
    with (
        patch("ductor_bot.cli.service.create_cli") as create,
        pytest.raises(CLIError, match="not resolved"),
    ):
        await svc.execute(
            AgentRequest(
                prompt="hello",
                provider_override=provider_override,
                model_override="provider-default" if provider_override else None,
            )
        )
    create.assert_not_called()


async def test_gemini_auto_alias_remains_a_concrete_model() -> None:
    svc = _make_service(default_model="provider-default")
    with patch("ductor_bot.cli.service.create_cli") as create:
        cli = AsyncMock()
        cli.send.return_value = CLIResponse(result="ok")
        create.return_value = cli
        response = await svc.execute(
            AgentRequest(prompt="hello", provider_override="gemini", model_override="auto")
        )
    assert response.result == "ok"
    assert create.call_args.args[0].model == "auto"


async def test_execute_returns_agent_response() -> None:
    svc = _make_service()
    mock_response = CLIResponse(
        result="Hello!",
        session_id="sess-1",
        total_cost_usd=0.05,
        usage={"input_tokens": 500, "output_tokens": 200},
    )
    with patch("ductor_bot.cli.service.create_cli") as mock_create:
        mock_cli = AsyncMock()
        mock_cli.send.return_value = mock_response
        mock_create.return_value = mock_cli

        resp = await svc.execute(AgentRequest(prompt="hello", chat_id=1))

    assert resp.result == "Hello!"
    assert resp.session_id == "sess-1"
    assert resp.cost_usd == 0.05
    assert resp.is_error is False


async def test_execute_error_response() -> None:
    svc = _make_service()
    mock_response = CLIResponse(result="Error occurred", is_error=True)
    with patch("ductor_bot.cli.service.create_cli") as mock_create:
        mock_cli = AsyncMock()
        mock_cli.send.return_value = mock_response
        mock_create.return_value = mock_cli

        resp = await svc.execute(AgentRequest(prompt="fail", chat_id=1))

    assert resp.is_error is True
    assert resp.result == "Error occurred"


async def test_execute_rejects_model_policy_violation() -> None:
    svc = _make_service(
        model_policy=ModelPolicyConfig(
            enabled=True,
            default=ModelPolicyRule(allowed_models=["sonnet"]),
        )
    )

    with patch("ductor_bot.cli.service.create_cli") as mock_create:
        resp = await svc.execute(AgentRequest(prompt="hello", chat_id=1, user_id=99))

    assert resp.is_error is True
    assert "not allowed" in resp.result
    mock_create.assert_not_called()


async def test_execute_rejects_manual_override_when_switching_is_disabled() -> None:
    svc = _make_service(
        model_policy=ModelPolicyConfig(
            enabled=True,
            default=ModelPolicyRule(allowed_models=["sonnet"], allow_model_switch=False),
        )
    )

    with patch("ductor_bot.cli.service.create_cli") as mock_create:
        resp = await svc.execute(
            AgentRequest(
                prompt="hello",
                chat_id=1,
                user_id=99,
                model_override="sonnet",
                provider_override="claude",
            )
        )

    assert resp.is_error is True
    assert resp.result == "Manual model selection is disabled for this user."
    mock_create.assert_not_called()


async def test_execute_allows_allowed_infrastructure_override() -> None:
    svc = _make_service(
        model_policy=ModelPolicyConfig(
            enabled=True,
            default=ModelPolicyRule(allowed_models=["sonnet"], allow_model_switch=False),
        )
    )
    with patch("ductor_bot.cli.service.create_cli") as mock_create:
        mock_cli = AsyncMock()
        mock_cli.send.return_value = CLIResponse(result="ok")
        mock_create.return_value = mock_cli

        resp = await svc.execute(
            AgentRequest(
                prompt="resume",
                chat_id=1,
                user_id=99,
                model_override="sonnet",
                provider_override="claude",
                model_selection_origin="infrastructure",
                resume_session="sess-1",
            )
        )

    assert resp.is_error is False
    assert resp.result == "ok"
    mock_create.assert_called_once()


async def test_execute_rejects_disallowed_infrastructure_model() -> None:
    svc = _make_service(
        model_policy=ModelPolicyConfig(
            enabled=True,
            default=ModelPolicyRule(allowed_models=["sonnet"], allow_model_switch=False),
        )
    )

    with patch("ductor_bot.cli.service.create_cli") as mock_create:
        resp = await svc.execute(
            AgentRequest(
                prompt="resume",
                chat_id=1,
                user_id=99,
                model_override="opus",
                provider_override="claude",
                model_selection_origin="infrastructure",
                resume_session="sess-1",
            )
        )

    assert resp.is_error is True
    assert "Model `opus` is not allowed" in resp.result
    mock_create.assert_not_called()


async def test_execute_rejects_disallowed_infrastructure_reasoning_effort() -> None:
    svc = _make_service(
        default_model="gpt-6-sol",
        provider="codex",
        model_policy=ModelPolicyConfig(
            enabled=True,
            default=ModelPolicyRule(
                allowed_models=["gpt-6-sol"],
                allowed_reasoning_efforts=["low"],
                allow_model_switch=False,
            ),
        ),
    )

    with patch("ductor_bot.cli.service.create_cli") as mock_create:
        resp = await svc.execute(
            AgentRequest(
                prompt="resume",
                chat_id=1,
                user_id=99,
                model_override="gpt-6-sol",
                provider_override="codex",
                reasoning_effort_override="high",
                model_selection_origin="infrastructure",
                resume_session="sess-1",
            )
        )

    assert resp.is_error is True
    assert "Reasoning effort `high` is not allowed" in resp.result
    mock_create.assert_not_called()


async def test_execute_allows_policy_admin_without_explicit_wildcard_rule() -> None:
    svc = _make_service(
        model_policy=ModelPolicyConfig(
            enabled=True,
            default=ModelPolicyRule(allowed_models=["sonnet"], allow_model_switch=False),
        ),
        model_policy_admin_user_ids=(99,),
    )
    with patch("ductor_bot.cli.service.create_cli") as mock_create:
        mock_cli = AsyncMock()
        mock_cli.send.return_value = CLIResponse(result="ok")
        mock_create.return_value = mock_cli
        resp = await svc.execute(
            AgentRequest(
                prompt="hello",
                chat_id=1,
                user_id=99,
                model_override="opus",
                provider_override="claude",
            )
        )

    assert resp.result == "ok"
    assert resp.is_error is False


async def test_execute_router_is_stateless_and_policy_exempt() -> None:
    svc = _make_service(
        model_policy=ModelPolicyConfig(
            enabled=True,
            default=ModelPolicyRule(allowed_models=["sonnet"]),
        )
    )
    request = AgentRequest(
        prompt='{"candidates":[]}',
        system_prompt="classify",
        chat_id=1,
        user_id=99,
        model_override="haiku",
        provider_override="claude",
        process_label="model-router",
    )
    with patch("ductor_bot.cli.service.create_cli") as mock_create:
        mock_cli = AsyncMock()
        mock_cli.send.return_value = CLIResponse(result='{"candidate_id":"c0"}')
        mock_create.return_value = mock_cli
        resp = await svc.execute_router(request)

    assert resp.is_error is False
    send_kwargs = mock_cli.send.call_args.kwargs
    assert send_kwargs["resume_session"] is None
    assert send_kwargs["continue_session"] is False
    cli_config = mock_create.call_args.args[0]
    assert cli_config.max_turns == 1
    assert cli_config.max_budget_usd is None
    assert cli_config.disallowed_tools == ["*"]
    assert cli_config.permission_mode == "default"
    assert cli_config.cli_parameters == []


async def test_execute_streaming_success() -> None:
    svc = _make_service()

    from ductor_bot.cli.stream_events import AssistantTextDelta, ResultEvent

    async def fake_stream(*_args: Any, **_kwargs: Any) -> AsyncGenerator[StreamEvent, None]:
        yield AssistantTextDelta(type="assistant", text="Hello ")
        yield AssistantTextDelta(type="assistant", text="world!")
        yield ResultEvent(
            type="result",
            session_id="sess-1",
            result="Hello world!",
            total_cost_usd=0.03,
            usage={"input_tokens": 100, "output_tokens": 50},
        )

    deltas: list[str] = []

    async def on_delta(text: str) -> None:
        deltas.append(text)

    with patch("ductor_bot.cli.service.create_cli") as mock_create:
        mock_cli = MagicMock()
        mock_cli.send_streaming = fake_stream
        mock_create.return_value = mock_cli

        resp = await svc.execute_streaming(
            AgentRequest(prompt="hello", chat_id=1),
            on_text_delta=on_delta,
        )

    assert resp.result == "Hello world!"
    assert resp.session_id == "sess-1"
    assert deltas == ["Hello ", "world!"]


async def test_execute_streaming_fallback_on_error() -> None:
    svc = _make_service()

    mock_response = CLIResponse(result="Fallback result", session_id="sess-2")
    with patch("ductor_bot.cli.service.create_cli") as mock_create:
        mock_cli = MagicMock()
        mock_cli.send_streaming = MagicMock(side_effect=RuntimeError("Stream broken"))
        mock_cli.send = AsyncMock(return_value=mock_response)
        mock_create.return_value = mock_cli

        resp = await svc.execute_streaming(AgentRequest(prompt="hello", chat_id=1))

    assert resp.stream_fallback is True
    assert resp.result == "Fallback result"


async def test_execute_streaming_retries_transient_codex_error_before_text() -> None:
    svc = _make_service()
    attempts = 0

    async def fake_stream(*_args: Any, **_kwargs: Any) -> AsyncGenerator[StreamEvent, None]:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            yield ResultEvent(
                type="result",
                result=(
                    "stream disconnected before completion: Transport error: "
                    "network error: error decoding response body"
                ),
                is_error=True,
                returncode=1,
            )
            return
        yield AssistantTextDelta(type="assistant", text="Recovered")
        yield ResultEvent(
            type="result",
            session_id="sess-ok",
            result="Recovered",
            is_error=False,
        )

    deltas: list[str] = []

    async def on_delta(text: str) -> None:
        deltas.append(text)

    with (
        patch("ductor_bot.cli.service.create_cli") as mock_create,
        patch("ductor_bot.cli.service.asyncio.sleep", AsyncMock()) as mock_sleep,
    ):
        mock_cli = MagicMock()
        mock_cli.send_streaming = fake_stream
        mock_create.return_value = mock_cli

        resp = await svc.execute_streaming(
            AgentRequest(prompt="hello", chat_id=1, provider_override="codex"),
            on_text_delta=on_delta,
        )

    assert attempts == 2
    mock_sleep.assert_awaited_once()
    assert resp.is_error is False
    assert resp.stream_fallback is False
    assert resp.result == "Recovered"
    assert resp.session_id == "sess-ok"
    assert deltas == ["Recovered"]


async def test_execute_streaming_does_not_retry_transient_codex_error_after_text() -> None:
    svc = _make_service()
    attempts = 0

    async def fake_stream(*_args: Any, **_kwargs: Any) -> AsyncGenerator[StreamEvent, None]:
        nonlocal attempts
        attempts += 1
        yield AssistantTextDelta(type="assistant", text="Partial")
        yield ResultEvent(
            type="result",
            result="stream disconnected before completion: network error",
            is_error=True,
            returncode=1,
        )

    deltas: list[str] = []

    async def on_delta(text: str) -> None:
        deltas.append(text)

    with (
        patch("ductor_bot.cli.service.create_cli") as mock_create,
        patch("ductor_bot.cli.service.asyncio.sleep", AsyncMock()) as mock_sleep,
    ):
        mock_cli = MagicMock()
        mock_cli.send_streaming = fake_stream
        mock_create.return_value = mock_cli

        resp = await svc.execute_streaming(
            AgentRequest(prompt="hello", chat_id=1, provider_override="codex"),
            on_text_delta=on_delta,
        )

    assert attempts == 1
    mock_sleep.assert_not_awaited()
    assert resp.is_error is True
    assert resp.result == "stream disconnected before completion: network error"
    assert deltas == ["Partial"]


async def test_execute_streaming_does_not_retry_transient_codex_error_after_tool() -> None:
    svc = _make_service()
    attempts = 0

    async def fake_stream(*_args: Any, **_kwargs: Any) -> AsyncGenerator[StreamEvent, None]:
        nonlocal attempts
        attempts += 1
        yield ToolUseEvent(type="tool_use", tool_name="shell")
        yield ResultEvent(
            type="result",
            result="failed to connect to websocket: IO error: tls handshake eof",
            is_error=True,
            returncode=1,
        )

    with (
        patch("ductor_bot.cli.service.create_cli") as mock_create,
        patch("ductor_bot.cli.service.asyncio.sleep", AsyncMock()) as mock_sleep,
    ):
        mock_cli = MagicMock()
        mock_cli.send_streaming = fake_stream
        mock_create.return_value = mock_cli

        resp = await svc.execute_streaming(
            AgentRequest(prompt="hello", chat_id=1, provider_override="codex"),
        )

    assert attempts == 1
    mock_sleep.assert_not_awaited()
    assert resp.is_error is True


def test_update_default_model() -> None:
    svc = _make_service()
    svc.update_default_model("sonnet")
    assert svc._config.default_model == "sonnet"


def test_update_available_providers() -> None:
    svc = _make_service()
    svc.update_available_providers(frozenset({"claude", "codex"}))
    assert svc._available_providers == frozenset({"claude", "codex"})


def test_cli_parameters_for_antigravity() -> None:
    cfg = CLIServiceConfig(
        working_dir="/tmp",
        default_model="antigravity-default",
        provider="antigravity",
        max_turns=None,
        max_budget_usd=None,
        permission_mode="bypassPermissions",
        antigravity_cli_parameters=("--log-file", "agy.log"),
    )

    assert cfg.cli_parameters_for_provider("antigravity") == ["--log-file", "agy.log"]


async def test_stream_callbacks_dispatches_compact_boundary() -> None:
    """CompactBoundaryEvent fires on_compact_boundary and on_status(None), in order."""
    from ductor_bot.cli.service import _StreamCallbacks
    from ductor_bot.cli.stream_events import CompactBoundaryEvent

    order: list[str] = []

    async def on_boundary() -> None:
        order.append("boundary")

    async def on_status(status: str | None) -> None:
        order.append(f"status:{status}")

    cbs = _StreamCallbacks(
        on_text=None,
        on_tool=None,
        on_status=on_status,
        on_compact_boundary=on_boundary,
    )
    event = CompactBoundaryEvent(
        type="system", subtype="compact_boundary", trigger="auto", pre_tokens=12345
    )
    text, result = await cbs.dispatch(event)

    assert text == ""
    assert result is None
    assert order == ["boundary", "status:None"]


async def test_replacement_does_not_bypass_revoked_preference_at_dispatch() -> None:
    service = _make_service(
        model_policy=ModelPolicyConfig(
            enabled=True, default=ModelPolicyRule(allowed_models=["gpt-new"])
        )
    )
    with patch("ductor_bot.cli.service.create_cli") as factory:
        response = await service.execute(
            AgentRequest(
                prompt="work",
                provider_override="codex",
                model_override="gpt-new",
                preferred_model="gpt-retired",
                model_selection_origin="infrastructure",
            )
        )
    factory.assert_not_called()
    assert response.is_error
    assert "gpt-retired" in response.result


@pytest.mark.parametrize("event", [True, False])
async def test_streaming_replacement_does_not_replay_on_disconnect(event: bool) -> None:
    service = _make_service()
    attempts = 0

    async def stream(*_args: Any, **_kwargs: Any) -> AsyncGenerator[StreamEvent, None]:
        nonlocal attempts
        attempts += 1
        if event:
            yield ResultEvent(type="result", is_error=True, result="network error")
        else:
            raise OSError("disconnected")

    with patch("ductor_bot.cli.service.create_cli") as factory:
        factory.return_value.send_streaming = stream
        response = await service.execute_streaming(
            AgentRequest(
                prompt="work",
                provider_override="codex",
                model_override="gpt-new",
                preferred_model="gpt-retired",
                model_selection_origin="infrastructure",
            )
        )
    factory.return_value.send.assert_not_called()
    assert attempts == 1
    assert response.is_error
