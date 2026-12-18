"""Model retirement through real execution paths, with no external CLI calls."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ductor_bot.cli.codex_cache import CodexModelCache
from ductor_bot.cli.codex_discovery import CodexModelInfo, _parse_response
from ductor_bot.cli.gemini_cache import GeminiModelCache
from ductor_bot.cli.param_resolver import TaskOverrides
from ductor_bot.cli.types import AgentResponse
from ductor_bot.config import ModelPolicyConfig, ModelPolicyRule
from ductor_bot.cron.execution import OneShotExecutionResult
from ductor_bot.cron.manager import CronJob
from ductor_bot.cron.observer import CronObserver
from ductor_bot.model_policy import SelectedModelTarget
from ductor_bot.orchestrator.core import NamedSessionRequest, Orchestrator
from ductor_bot.orchestrator.flows import named_session_flow, named_session_streaming, normal
from ductor_bot.session import SessionKey
from ductor_bot.session.named import NamedSessionRegistry
from ductor_bot.webhook.models import WebhookEntry
from ductor_bot.webhook.observer import WebhookObserver

OLD = "gpt-5.6-sol"
NEW = "gpt-6-luna"
KEY = SessionKey.telegram(-400, 22, 43)


def _model(
    name: str,
    *,
    default: bool = False,
    recommended: bool = False,
    efforts: tuple[str, ...] = ("low", "high"),
) -> CodexModelInfo:
    return CodexModelInfo(name, name, "", efforts, "low", default, recommended, 100000)


def _inventory(*models: CodexModelInfo) -> CodexModelCache:
    return CodexModelCache(datetime.now(UTC).isoformat(), list(models))


@pytest.fixture
def retired(orch: Orchestrator) -> Orchestrator:
    orch._config.provider = "codex"
    orch._config.model = OLD
    orch._config.reasoning_effort = "xhigh"
    orch._providers._available_providers = frozenset({"codex", "claude"})
    orch._observers.codex_cache = _inventory(_model(OLD, default=True))
    observer = MagicMock()
    observer.get_cache.return_value = _inventory(_model("gpt-a"), _model(NEW, default=True))
    orch._observers.codex_cache_obs = observer
    return orch


@pytest.mark.parametrize("hook", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
async def test_monitor_uses_live_target_without_rewriting_config(
    retired: Orchestrator, hook: bool, explicit: bool, caplog: pytest.LogCaptureFixture
) -> None:
    orch = retired
    name = "codex-usage-limit-monitor"
    (orch.paths.cron_tasks_dir / name).mkdir(parents=True, exist_ok=True)
    pin = OLD if explicit else None
    cache = orch._observers.codex_cache
    assert cache is not None
    cron = CronObserver(orch.paths, orch._cron_manager, config=orch.config, codex_cache=cache)
    web = WebhookObserver(orch.paths, orch._webhook_manager, config=orch.config, codex_cache=cache)
    cron.set_execution_router(orch.route_task_overrides)
    web.set_execution_router(orch.route_task_overrides)
    orch._cron_manager.add_job(
        CronJob(
            id=name,
            title=name,
            description="",
            schedule="0 * * * *",
            task_folder=name,
            agent_instruction="private-input",
            model=pin,
            cli_parameters=["--json-test"],
        )
    )
    orch._webhook_manager.add_hook(
        WebhookEntry(
            id=name,
            title=name,
            description="",
            mode="cron_task",
            prompt_template="{{value}}",
            task_folder=name,
            model=pin,
            cli_parameters=["--json-test"],
        )
    )
    result = OneShotExecutionResult("success", "ok", b"", b"", 0, False)
    with (
        patch("ductor_bot.cron.execution.which", return_value="/test/codex"),
        patch("ductor_bot.cron.execution.execute_one_shot", return_value=result) as run,
    ):
        for _ in range(2):
            if hook:
                response = await web._dispatch(name, {"value": "private-input"})
                assert response.status == "success"
            else:
                await cron._execute_job(name, "private-input", name)
                assert orch._cron_manager.get_job(name).last_run_status == "success"
    assert run.await_count == 2
    for call in run.await_args_list:
        cmd = call.args[0].cmd
        assert cmd[cmd.index("--model") + 1] == NEW
        assert "model_reasoning_effort=low" in cmd
        assert "--json-test" in cmd
    assert orch._cron_manager.get_job(name).model == pin
    assert orch._webhook_manager.get_hook(name).model == pin
    assert orch.config.model == OLD
    assert caplog.text.count("Model replacement") == 1
    assert "private-input" not in caplog.text


async def test_dependency_wait_rechecks_inventory_and_policy(retired: Orchestrator) -> None:
    routed = await retired.route_task_overrides(KEY, "work", TaskOverrides(model=OLD))
    assert routed.model == NEW
    assert routed.bind is not None
    retired._observers.codex_cache_obs.get_cache.return_value = _inventory(_model("gpt-next"))
    assert routed.bind().model == "gpt-next"
    retired.config.model_policy = ModelPolicyConfig(
        enabled=True, default=ModelPolicyRule(allowed_models=[OLD])
    )
    with pytest.raises(ValueError, match="/model"):
        routed.bind()


async def test_policy_limits_apply_to_requested_and_replacement_targets(
    retired: Orchestrator,
) -> None:
    config = retired.config
    config.model_policy = ModelPolicyConfig(
        enabled=True,
        default=ModelPolicyRule(
            allowed_models=[OLD, "gpt-a"],
            allowed_reasoning_efforts=["high"],
        ),
    )
    selected = await retired.resolve_policy_execution_target(KEY, "work")
    assert selected == SelectedModelTarget("gpt-a", "codex", "high", OLD)
    with pytest.raises(ValueError, match="Manual"):
        await retired.resolve_policy_execution_target(
            KEY, "work", model_override=OLD, selection_origin="user"
        )
    with pytest.raises(ValueError, match="not allowed"):
        await retired.resolve_policy_execution_target(
            KEY, "work", model_override=OLD, reasoning_effort_override="xhigh"
        )
    config.model_policy.default.allowed_models = [NEW]
    with pytest.raises(ValueError, match="not allowed"):
        await retired.resolve_policy_execution_target(KEY, "work")
    config.model_policy.default.allowed_models = [OLD, "sonnet"]
    session, _ = await retired._sessions.resolve_session(KEY, provider="codex", model=OLD)
    session.session_id = "history"
    await retired._sessions.update_session(session)
    retired._cli_service.execute = AsyncMock()
    result = await normal(retired, KEY, "continue")
    assert "/model" in result.text
    retired._cli_service.execute.assert_not_called()
    assert (await retired._sessions.get_active(KEY)).session_id == "history"


async def test_recommendation_and_stable_order_with_incompatible_default(
    retired: Orchestrator,
) -> None:
    retired._observers.codex_cache_obs.get_cache.return_value = _inventory(
        _model("gpt-z", recommended=True),
        _model("gpt-a"),
        _model(NEW, default=True, efforts=()),
    )
    selected = await retired.resolve_policy_execution_target(KEY, "work")
    assert selected.model == "gpt-z"
    retired._observers.codex_cache_obs.get_cache.return_value = _inventory(
        _model("gpt-z"), _model("gpt-a")
    )
    assert (await retired.resolve_policy_execution_target(KEY, "work")).model == "gpt-a"


async def test_failed_rediscovery_and_stale_or_partial_lists_cannot_retire(
    retired: Orchestrator, tmp_path: Path
) -> None:
    path = tmp_path / "models.json"
    good = _inventory(_model(NEW))
    path.write_text(json.dumps(good.to_json()))
    with patch.object(CodexModelCache, "_discover", return_value=[]):
        fallback = await CodexModelCache.load_or_refresh(path, force_refresh=True)
    assert fallback.models == good.models
    for cache in [
        fallback,
        None,
        CodexModelCache((datetime.now(UTC) - timedelta(days=2)).isoformat(), good.models),
    ]:
        retired._observers.codex_cache_obs.get_cache.return_value = cache
        assert (await retired.resolve_policy_execution_target(KEY, "work")).model == OLD
        assert retired._providers.resolve_router_target("codex", [], OLD, "low") is None
    retired._observers.codex_cache_obs.get_cache.return_value = good
    retired._providers._available_providers = frozenset({"claude"})
    assert (await retired.resolve_policy_execution_target(KEY, "work")).model == OLD
    assert (
        _parse_response(
            json.dumps({"id": 2, "result": {"data": [{"id": NEW}], "nextCursor": "more"}})
        )
        == []
    )


@pytest.mark.parametrize("origin", ["legacy", "configured", "manual", "automatic"])
async def test_history_split_is_durable_and_scoped(retired: Orchestrator, origin: str) -> None:
    sessions = retired._sessions
    other = SessionKey.telegram(-400, 23, 43)
    for key in (KEY, other):
        session, _ = await sessions.resolve_session(
            key, provider="codex", model=OLD, model_origin=origin
        )
        session.session_id = "prior"
        await sessions.update_session(session)

    async def execute(request):
        saved = await sessions.get_active(KEY)
        assert saved.model == NEW
        assert saved.preferred_model == OLD
        assert saved.session_id == ""
        assert saved.previous_binding["session_id"] == "prior"
        assert request.resume_session is None
        return AgentResponse("ok", session_id="replacement")

    retired._cli_service.execute = AsyncMock(side_effect=execute)
    result = await normal(retired, KEY, "continue")
    assert NEW in result.text
    assert (await sessions.get_active(other)).session_id == "prior"
    assert (await sessions.get_active(KEY)).session_id == "replacement"


@pytest.mark.parametrize("mode", ["foreground", "stream", "background"])
async def test_named_session_binding_after_restart(retired: Orchestrator, mode: str) -> None:
    bg = MagicMock()
    bg.submit.return_value = "task"
    retired._observers.background = bg
    retired._observers.codex_cache_obs.get_cache.return_value = _inventory(_model(OLD))
    _, name = await retired.submit_named_session(
        KEY.chat_id,
        "init",
        NamedSessionRequest(
            message_id=1,
            thread_id=KEY.topic_id,
            user_id=KEY.user_id,
            model_override=OLD,
        ),
    )
    retired.named_sessions.update_after_response(KEY.chat_id, name, "prior")
    retired._observers.codex_cache_obs.get_cache.return_value = _inventory(_model(NEW))
    retired._named_sessions = NamedSessionRegistry(retired.paths.named_sessions_path)
    if mode == "background":
        await retired.submit_named_followup_bg(
            KEY.chat_id, name, "follow", 2, KEY.topic_id, KEY.user_id
        )
        sub = bg.submit.call_args.args[0]
        assert sub.model_override == NEW
        assert not sub.resume_session_id
    else:
        call = AsyncMock(return_value=AgentResponse("ok"))
        retired._cli_service.execute = call
        retired._cli_service.execute_streaming = call
        func = named_session_flow if mode == "foreground" else named_session_streaming
        await func(retired, KEY, name, "follow")
        assert call.call_args.args[0].model_override == NEW
        assert not call.call_args.args[0].resume_session
    saved = NamedSessionRegistry(retired.paths.named_sessions_path).get(KEY.chat_id, name)
    assert (saved.provider, saved.model, saved.session_id) == ("codex", NEW, "")
    assert saved.previous_session_id == "prior"
    assert saved.preferred_model == OLD


async def test_gemini_live_list_retirement_preserves_auto_alias(retired: Orchestrator) -> None:
    retired._providers._available_providers = frozenset({"gemini"})
    retired._providers.gemini_cache_fn = lambda: GeminiModelCache(
        datetime.now(UTC).isoformat(), ("gemini-next",)
    )
    selected = await retired.resolve_policy_execution_target(
        KEY, "work", model_override="gemini-old"
    )
    assert selected == SelectedModelTarget("auto", "gemini", None, "gemini-old")
    alias = await retired.resolve_policy_execution_target(KEY, "work", model_override="auto")
    assert alias == SelectedModelTarget("auto", "gemini")


async def test_inline_and_ambiguous_cli_failure_never_replay(retired: Orchestrator) -> None:
    retired._cli_service.execute = AsyncMock(
        return_value=AgentResponse("model not found, 429 network error", is_error=True)
    )
    await retired.handle_message(KEY, f"@{OLD} private-input")
    retired._cli_service.execute.assert_awaited_once()
    request = retired._cli_service.execute.call_args.args[0]
    assert request.model_override == NEW
    assert f"@{OLD}" not in request.prompt
    assert (await retired._sessions.get_active(KEY)).preferred_model == OLD


async def test_unverified_oneshot_keeps_pin_without_retiring_it(retired: Orchestrator) -> None:
    retired._observers.codex_cache_obs.get_cache.return_value = None
    target = await retired.route_task_overrides(KEY, "check", TaskOverrides())
    assert target.bind is not None
    assert target.bind().model == OLD
    retired.config.model = "provider-default"
    with pytest.raises(ValueError, match="/model"):
        await retired.route_task_overrides(KEY, "check", TaskOverrides())


async def test_manual_pin_recovers_and_returns_without_global_edits(retired: Orchestrator) -> None:
    retired.config.model = "provider-default"
    result = await retired.handle_message(KEY, f"/model {OLD}")
    assert NEW in result.text
    retired._cli_service.execute = AsyncMock(return_value=AgentResponse("ok", session_id="new-sid"))
    assert (await normal(retired, KEY, "work")).text == "ok"
    saved = await retired._sessions.get_active(KEY)
    assert (saved.model, saved.preferred_model, saved.model_origin) == (NEW, OLD, "manual")
    retired._observers.codex_cache_obs.get_cache.return_value = _inventory(
        _model(OLD), _model(NEW, default=True)
    )
    await normal(retired, KEY, "continue")
    request = retired._cli_service.execute.call_args.args[0]
    assert request.model_override == OLD
    assert request.resume_session is None
    assert retired.config.model == "provider-default"
    assert (await retired._sessions.get_active(KEY)).previous_binding["session_id"] == "new-sid"


@pytest.mark.parametrize("code", [-9, 1, 429])
async def test_webhook_wake_does_not_replay_ambiguous_failures(
    retired: Orchestrator, code: int
) -> None:
    retired._observers.codex_cache_obs.get_cache.return_value = _inventory(
        _model(OLD), _model(NEW, default=True)
    )
    retired._cli_service.execute = AsyncMock(
        return_value=AgentResponse(
            "Invalid session, model unavailable, auth failure or rate limit",
            is_error=True,
            returncode=code,
        )
    )
    await retired.handle_message(KEY, "wake", allow_recovery=False)
    retired._cli_service.execute.assert_awaited_once()
    assert retired._cli_service.execute.call_args.args[0].model_override == OLD
    assert (await retired._sessions.get_active(KEY)).model == OLD


async def test_retirement_during_classification_rechecks_inventory(retired: Orchestrator) -> None:
    retired.config.model_policy.router.enabled = True
    retired.config.model_policy.router.model = "gpt-gone"
    retired._observers.codex_cache_obs.get_cache.return_value = _inventory(
        _model(OLD), _model(NEW, default=True)
    )

    async def classify(*_args, **kwargs):
        assert kwargs["router_target"].model == NEW
        retired._observers.codex_cache_obs.get_cache.return_value = _inventory(_model(NEW))
        return SelectedModelTarget(OLD, "codex", "high")

    with patch("ductor_bot.orchestrator.core.classify_model_target", side_effect=classify) as run:
        selected = await retired.resolve_policy_execution_target(
            KEY, "classify", model_override=OLD
        )
    run.assert_awaited_once()
    assert selected == SelectedModelTarget(NEW, "codex", "high", OLD)


@pytest.mark.parametrize("transport", ["tg", "matrix"])
async def test_restart_notifies_once_without_resubmitting_prompt(
    retired: Orchestrator, transport: str
) -> None:
    from ductor_bot.messenger.matrix.startup import _handle_recovery as matrix_recovery
    from ductor_bot.messenger.telegram.startup import _handle_recovery as telegram_recovery

    path = retired.paths.named_sessions_path
    ns = retired.named_sessions.create(
        KEY.chat_id, "codex", OLD, "private-input", transport=transport
    )
    retired.named_sessions.update_after_response(KEY.chat_id, ns.name, "sid", status="running")
    retired._named_sessions = NamedSessionRegistry(path)
    retired.submit_named_followup_bg = AsyncMock()
    bot = MagicMock(
        _orch=retired, _orchestrator=retired, config=retired.config, _config=retired.config
    )
    bot.notification_service.notify = AsyncMock()
    if transport == "tg":
        await telegram_recovery(bot, {})
    else:
        await matrix_recovery(bot)
    retired.submit_named_followup_bg.assert_not_awaited()
    bot.notification_service.notify.assert_awaited_once()
    note = bot.notification_service.notify.call_args.args[1]
    assert ns.name in note
    assert "private-input" not in note
    registry = NamedSessionRegistry(path)
    assert not registry.pop_recovered_running()
    assert registry.get(KEY.chat_id, ns.name).session_id == "sid"


async def test_failed_named_binding_does_not_launch_or_forget_identity(
    retired: Orchestrator,
) -> None:
    ns = retired.named_sessions.create(KEY.chat_id, "codex", OLD, "input", user_id=KEY.user_id)
    retired.named_sessions.update_after_response(KEY.chat_id, ns.name, "prior")
    retired._cli_service.execute = AsyncMock()
    with (
        patch("ductor_bot.session.named.atomic_json_save", side_effect=OSError("write failed")),
        pytest.raises(OSError, match="write failed"),
    ):
        await retired.bind_named_followup(KEY, ns, "continue")
    retired._cli_service.execute.assert_not_awaited()
    for registry in [
        retired.named_sessions,
        NamedSessionRegistry(retired.paths.named_sessions_path),
    ]:
        stored = registry.get(KEY.chat_id, ns.name)
        assert (stored.model, stored.session_id) == (OLD, "prior")


async def test_deferred_replacement_requires_live_inventory_at_launch(
    retired: Orchestrator,
) -> None:
    routed = await retired.route_task_overrides(KEY, "check", TaskOverrides(model=OLD))
    assert routed.bind is not None
    retired._observers.codex_cache_obs.get_cache.return_value = None
    with pytest.raises(ValueError, match="/model"):
        routed.bind()
