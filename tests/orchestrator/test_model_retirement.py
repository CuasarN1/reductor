"""Model retirement through real execution paths, with no external CLI calls."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ductor_bot.cli.codex_cache import CodexModelCache
from ductor_bot.cli.codex_discovery import CodexModelInfo, _parse_response
from ductor_bot.cli.gemini_cache import GeminiModelCache
from ductor_bot.cli.param_resolver import TaskOverrides
from ductor_bot.cli.stream_events import ResultEvent, ToolUseEvent
from ductor_bot.cli.types import AgentResponse, CLIResponse
from ductor_bot.config import ModelPolicyConfig, ModelPolicyRule
from ductor_bot.cron.execution import OneShotExecutionResult
from ductor_bot.cron.manager import CronJob
from ductor_bot.cron.observer import CronObserver
from ductor_bot.messenger.telegram.app import TelegramBot
from ductor_bot.model_policy import SelectedModelTarget
from ductor_bot.orchestrator.core import NamedSessionRequest, Orchestrator
from ductor_bot.orchestrator.flows import named_session_flow, named_session_streaming, normal
from ductor_bot.orchestrator.injection import _inject_prompt
from ductor_bot.session import SessionKey
from ductor_bot.session.named import NamedSessionRegistry
from ductor_bot.tasks.registry import TaskRegistry
from ductor_bot.webhook.models import WebhookEntry
from ductor_bot.webhook.observer import WebhookObserver
from tests.orchestrator.test_legacy_task_binding import _cache, _setup, _submit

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
    orch.config.model_policy = ModelPolicyConfig(
        enabled=True,
        default=ModelPolicyRule(allowed_models=[OLD, NEW], allowed_reasoning_efforts=["medium"]),
    )
    orch._observers.codex_cache_obs.get_cache.return_value = _inventory(
        replace(_model(NEW, default=True, efforts=("high", "medium")), default_effort="high")
    )
    orch.config.cli_parameters.codex = [
        "--model=bad",
        "--config",
        "model_reasoning_effort=bad",
        "--preserve",
    ]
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
            cli_parameters=[
                "--json-test",
                "-m",
                "bad",
                "-cmodel=bad",
                "--config=model_reasoning_effort=bad",
            ],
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
            cli_parameters=[
                "--json-test",
                "-m",
                "bad",
                "-cmodel=bad",
                "--config=model_reasoning_effort=bad",
            ],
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
        assert "bad" not in " ".join(cmd)
        assert "model_reasoning_effort=medium" in cmd
        assert "--preserve" in cmd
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


async def test_gemini_hints_preserve_pins_and_auto_alias(retired: Orchestrator) -> None:
    retired._providers._available_providers = frozenset({"gemini"})
    retired._providers.gemini_cache_fn = lambda: GeminiModelCache(
        datetime.now(UTC).isoformat(), ("gemini-next",)
    )
    selected = await retired.resolve_policy_execution_target(
        KEY, "work", model_override="gemini-old"
    )
    assert selected == SelectedModelTarget("gemini-old", "gemini")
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


async def _seed_history(o, key=KEY, model=OLD):
    s, _ = await o._sessions.resolve_session(
        key,
        provider="codex",
        model=model,
        model_origin="legacy",
        context_signature=f"{model}:100000",
    )
    s.session_id = "original"
    await o._sessions.update_session(s)
    return s


async def test_injection_retains_context_for_next_turn(retired):
    o = retired
    k = SessionKey.telegram(42)
    await _seed_history(o, k)
    o._cli_service.execute.side_effect = [
        AgentResponse("done", session_id="injected"),
        AgentResponse("ok", session_id="next"),
    ]
    await _inject_prompt(o, "task result", 42, "task_result:x")
    s = await o._sessions.get_active(k)
    assert (s.model, s.session_id, s.preferred_model) == (NEW, "injected", OLD)
    await o.handle_message(k, "continue")
    assert o._cli_service.execute.await_args.args[0].resume_session == "injected"


@pytest.mark.parametrize("streaming", [True, False])
async def test_named_spawn_error(retired, streaming):
    o = retired
    ns = o.named_sessions.create(KEY.chat_id, "codex", OLD, "init", user_id=KEY.user_id)
    o.named_sessions.update_after_response(KEY.chat_id, ns.name, "original")
    execute = o._cli_service.execute_streaming if streaming else o._cli_service.execute
    handle = o.handle_message_streaming if streaming else o.handle_message
    execute.side_effect = FileNotFoundError("missing binary")
    await handle(KEY, "@" + ns.name + " next")
    saved = NamedSessionRegistry(o.paths.named_sessions_path).get(KEY.chat_id, ns.name)
    assert saved.status == "idle"
    execute.side_effect = None
    execute.return_value = AgentResponse("ok")
    await handle(KEY, "@" + ns.name + " next")
    assert execute.await_count == 2


async def test_no_context_compatible_model_keeps_original_binding(retired: Orchestrator) -> None:
    await _seed_history(retired)
    await retired._sessions.set_context_choice(KEY, "max")
    retired._providers._codex_cache_fn = lambda: _inventory(
        replace(_model(NEW, default=True), context_window=None)
    )
    await retired.handle_message(KEY, "next")
    retired._cli_service.execute.assert_not_awaited()
    after = await retired._sessions.get_active(KEY)
    assert (after.model, after.session_id) == (OLD, "original")
    assert await retired.context_choice(KEY) == "max"


async def test_restoration_replay(workspace):
    paths, cfg = workspace
    cfg.model = OLD
    cfg.provider = "codex"
    o = Orchestrator(cfg, paths)
    o._providers._available_providers = frozenset({"codex"})
    o._cli_service.update_available_providers(frozenset({"codex"}))
    o._providers._codex_cache_fn = lambda: _inventory(_model(NEW), _model(OLD))
    s, _ = await o._sessions.resolve_session(KEY, provider="codex", model=NEW, preferred_model=OLD)
    s.session_id = "fallback"
    await o._sessions.update_session(s)

    async def stream(**_kw):
        yield ToolUseEvent(type="tool_use", tool_name="mock-action")
        raise OSError("disconnect")

    with patch("ductor_bot.cli.service.create_cli") as factory:
        factory.return_value.send_streaming = stream
        factory.return_value.send = AsyncMock(return_value=CLIResponse(result="duplicate"))
        await o.handle_message_streaming(KEY, "action")
        assert factory.call_args.args[0].model == OLD
        factory.return_value.send.assert_not_awaited()


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize(
    "suffix",
    [
        "",
        "\n## Original request\nDo work",
        "\n  ## Other\nNext item",
        "\n## Progress\nAmbiguous",
        "\nwork",
        "\nOriginal request: work",
        "\n<!-- Completed invoice review\nNext check the ledger -->",
        "\n_No progress yet._",
        "\n[ ] TODO",
        "\nCompleted nothing yet\nNext verify the ledger",
        "\nCompleted invoice review",
        "\nReady for review",
    ],
)
async def test_no_checkpoint(workspace, tmp_path, direct, suffix):
    _o, h, r, cli = _setup(workspace, tmp_path, _cache(NEW))
    e = r.create(_submit(), "codex", OLD)
    r.update_status(
        e.task_id,
        "running",
        session_id="prior",
        result_preview="partial",
        last_question="pending",
        num_turns=3,
    )
    with r.taskmemory_path(e.task_id).open("a") as out:
        out.write(suffix)
    r.release_owner()
    replacement = type(h)(
        TaskRegistry(tmp_path / "tasks.json", tmp_path / "tasks"),
        h._paths, cli_service=cli, config=h._config,
    )
    replacement.set_result_handler("main", h._result_handlers["main"])
    replacement.set_route_handler("main", h._route_handlers["main"])
    h = replacement
    r = h.registry
    before = r.get(e.task_id).to_dict()
    assert before["status"] == "failed"
    cli.execute.assert_not_awaited()
    if direct:
        h.resume(e.task_id, "continue")
        await h._in_flight[e.task_id].asyncio_task
        assert "TASKMEMORY" in h._result_handlers["main"].await_args.args[0].error
    else:
        with pytest.raises(ValueError, match="TASKMEMORY"):
            await h.resume_routed(e.task_id, "continue")
    cli.execute.assert_not_awaited()
    assert r.get(e.task_id).to_dict() == before


@pytest.mark.parametrize("change", ["effort", "context", "unverified", "returned"])
async def test_stale_generation(workspace, tmp_path, change):
    o, h, r, _cli = _setup(workspace, tmp_path, _cache(NEW))
    o.config.model = OLD
    h._cli_service = o._cli_service
    o._cli_service.update_available_providers(frozenset({"codex"}))
    with patch("ductor_bot.cli.service.create_cli") as factory:
        factory.return_value.send = AsyncMock(return_value=CLIResponse(result="ok"))
        tid = await h.submit_routed(_submit())
        changed = {
            "effort": _inventory(_model(NEW, efforts=("high",))),
            "context": _inventory(_model(NEW)),
            "unverified": None,
            "returned": _inventory(_model(OLD), _model(NEW)),
        }[change]
        o._providers._codex_cache_fn = lambda: changed
        await h._in_flight[tid].asyncio_task
        factory.assert_not_called()
        assert r.get(tid).status == "failed"


@pytest.mark.parametrize("transport", ["tg", "mx"])
async def test_task_delivery_identity(workspace, tmp_path, transport):
    from ductor_bot.bus.bus import MessageBus
    from ductor_bot.messenger.matrix.bot import MatrixBot

    o, h, _r, cli = _setup(workspace, tmp_path, _cache(NEW))
    o.config.model = OLD
    o._providers._codex_cache_fn = lambda: _inventory(
        _model(NEW, default=True), _model("gpt-approved")
    )
    policy = ModelPolicyConfig(
        enabled=True, users={"43": ModelPolicyRule(allowed_models=[OLD, "gpt-approved"])}
    )
    o.config.model_policy = policy
    o._cli_service.update_model_policy(policy)
    o._cli_service.update_available_providers(frozenset({"codex"}))
    b = MessageBus()
    b.set_injector(o)
    bot = MagicMock(_bus=b)
    handler = TelegramBot.on_task_result if transport == "tg" else MatrixBot.on_task_result
    h.set_result_handler("main", lambda result: handler(bot, result))
    k = SessionKey(transport=transport, chat_id=-400, user_id=43, topic_id=22)
    await _seed_history(o, k)
    sub = replace(_submit(), chat_id=-400, thread_id=22, user_id=43, transport=transport)
    with patch("ductor_bot.cli.service.create_cli") as factory:
        factory.return_value.send = AsyncMock(
            return_value=CLIResponse(result="ok", session_id="injected")
        )
        task = await h.submit_routed(sub)
        await h._in_flight[task].asyncio_task
        assert cli.execute.await_args.args[0].model_override == "gpt-approved"
        factory.return_value.send.assert_awaited_once()
        actual = factory.call_args.args[0]
        assert (actual.model, actual.user_id, actual.transport) == ("gpt-approved", 43, transport)


async def test_heartbeat_flush(retired):
    from ductor_bot.config import MemoryCompactionConfig, MemoryFlushConfig
    from ductor_bot.orchestrator.flows import heartbeat_flow
    from ductor_bot.orchestrator.memory_flush import MemoryFlusher

    o = retired
    await _seed_history(o)
    s = await o._sessions.get_active(KEY)
    o.config.heartbeat.cooldown_minutes = 0
    o._cli_service.execute.return_value = AgentResponse("alert", session_id="aux")
    assert await heartbeat_flow(o, KEY) == "alert"
    mf = MemoryFlusher(
        MemoryFlushConfig(),
        o._cli_service,
        MemoryCompactionConfig(),
        o.paths,
        session_resolver=o.resolve_silent_session,
    )
    mf.mark_boundary(KEY)
    await mf.flush(KEY, s)
    await mf.compact(KEY, s)
    assert o._cli_service.execute.await_count == 2
    for call in o._cli_service.execute.await_args_list:
        req = call.args[0]
        assert (req.model_override, req.preferred_model, req.resume_session, req.user_id) == (
            NEW,
            OLD,
            None,
            43,
        )
    assert (await o._sessions.get_active(KEY)).session_id == "original"
    assert mf.should_flush(KEY), "deferred flush request discarded"


async def test_manual_auto_topic(retired):
    o = retired
    o.config.model = "gpt-a"
    await _seed_history(o)
    await o.handle_message(KEY, "/model " + OLD)
    result = await o.handle_message(KEY, "/model provider-default")
    assert NEW in result.text
    o._cli_service.execute.return_value = AgentResponse("ok")
    await o.handle_message(KEY, "next")
    assert o._cli_service.execute.await_args.args[0].model_override == NEW


async def test_context_preflight(retired):
    o = retired
    await _seed_history(o)
    await o._sessions.set_context_choice(KEY, "max")
    o._providers._codex_cache_fn = lambda: _inventory(
        replace(_model(NEW, default=True), context_window=None), _model("gpt-compatible")
    )
    result = await o.handle_message(KEY, "next")
    after = await o._sessions.get_active(KEY)
    if not o._cli_service.execute.called:
        pytest.fail(result.text)
    else:
        assert after.model == "gpt-compatible"


async def test_second_disappearance(retired):
    o = retired
    await _seed_history(o)
    o._cli_service.execute.side_effect = [
        AgentResponse("ok", session_id="second"),
        AgentResponse("ok", session_id="third"),
    ]
    await o.handle_message(KEY, "first transition")
    o._providers._codex_cache_fn = lambda: _inventory(_model("gpt-third"))
    r = await o.handle_message(KEY, "second transition")
    s = await o._sessions.get_active(KEY)
    assert (s.preferred_model, s.previous_binding["session_id"], s.session_id) == (
        OLD,
        "second",
        "third",
    )
    assert NEW in r.text
    assert "gpt-third" in r.text
    assert s.binding_history[-1]["session_id"] == "original"


async def test_matrix_primary_wake_is_room_scoped(retired: Orchestrator) -> None:
    from ductor_bot.messenger.matrix.bot import MatrixBot

    retired.config.allowed_user_ids = [42]
    await _seed_history(retired, SessionKey.matrix(140))
    retired._cli_service.execute.return_value = AgentResponse("done", session_id="new")
    observer = WebhookObserver(
        retired.paths, retired._webhook_manager, config=retired.config, codex_cache=None
    )
    bot = MagicMock(_orchestrator=retired)
    bot._lock_pool.get.return_value = asyncio.Lock()
    bot._bus.submit = AsyncMock()
    observer.set_wake_handler(
        lambda chat, prompt: MatrixBot._handle_webhook_wake(bot, chat, prompt),
        targets=lambda: [140, 140],
    )
    result = await observer._dispatch_wake("id", "title", "wake")
    assert result.status == "success"
    retired._cli_service.execute.assert_awaited_once()
    request = retired._cli_service.execute.await_args.args[0]
    assert (request.model_override, request.transport, request.chat_id, request.resume_session) == (
        NEW,
        "mx",
        140,
        None,
    )
    assert bot._bus.submit.await_args.args[0].transport == "mx"


async def test_hidden_model_can_keep_pin_but_never_replace_one(retired: Orchestrator) -> None:
    retired._providers._codex_cache_fn = lambda: _inventory(
        replace(_model(NEW, default=True), hidden=True), _model("gpt-visible")
    )
    assert (await retired.resolve_policy_execution_target(KEY, "run")).model == "gpt-visible"
    assert (
        await retired.resolve_policy_execution_target(KEY, "run", model_override=NEW)
    ).model == NEW


@pytest.mark.parametrize(
    ("transport", "user_id"), [("", 43), ("mx", None), ("tg", None), ("tg", "43")]
)
async def test_uncertain_group_actor_cannot_resume(workspace, tmp_path, transport, user_id):
    _, hub, registry, cli = _setup(workspace, tmp_path, _cache(NEW))
    if user_id is not None and type(user_id) is not int:
        with pytest.raises(ValueError, match="user_id"):
            registry.create(
                replace(_submit(), chat_id=-400, transport=transport, user_id=user_id),
                "codex", OLD,
            )
        cli.execute.assert_not_awaited()
        return
    entry = registry.create(
        replace(_submit(), chat_id=-400, transport=transport, user_id=user_id), "codex", OLD
    )
    registry.update_status(entry.task_id, "failed", session_id="prior", result_preview="partial")
    registry.taskmemory_path(entry.task_id).write_text("## Progress\nChecked the first file")
    before = entry.to_dict()
    with pytest.raises(ValueError, match="owner"):
        await hub.resume_routed(entry.task_id, "review")
    with pytest.raises(ValueError, match="owner"):
        hub.resume(entry.task_id, "review")
    cli.execute.assert_not_awaited()
    assert registry.get(entry.task_id).to_dict() == before


@pytest.mark.parametrize("transport", ["tg", "mx"])
@pytest.mark.parametrize("permitted", [False, True])
async def test_notification_address_never_authorizes_child_or_parent(
    workspace, tmp_path, transport, permitted
):
    from ductor_bot.bus.bus import MessageBus

    orch, hub, registry, _ = _setup(workspace, tmp_path, _cache(NEW))
    hub._cli_service = orch._cli_service
    orch.config.model = OLD
    orch.config.allowed_user_ids = [77]
    hub.set_agent_chat_id("main", 77)
    policy = ModelPolicyConfig(
        enabled=True,
        default=ModelPolicyRule(allowed_models=[OLD, NEW] if permitted else ["gpt-restricted"]),
    )
    orch.config.model_policy = policy
    orch._cli_service.update_model_policy(policy, admin_user_ids=(77,))
    orch._cli_service.update_available_providers(frozenset({"codex"}))
    bus = MessageBus()
    bus.set_injector(orch)
    delivery = MagicMock(transport_name="tg", deliver=AsyncMock())
    bus.register_transport(delivery)
    bot = MagicMock(_bus=bus)
    hub.set_result_handler("main", lambda result: TelegramBot.on_task_result(bot, result))
    submit = replace(_submit(), chat_id=0, user_id=None, transport=transport, thread_id=None)
    with patch("ductor_bot.cli.service.create_cli") as factory:
        factory.return_value.send = AsyncMock(
            return_value=CLIResponse(result="done", session_id="child")
        )
        if not permitted:
            with pytest.raises(ValueError, match="not allowed"):
                await hub.submit_routed(submit)
            factory.assert_not_called()
            assert not registry.list_all()
            return
        tid = await hub.submit_routed(submit)
        await hub._in_flight[tid].asyncio_task
        saved = TaskRegistry(tmp_path / "tasks.json", tmp_path / "tasks").get(tid)
        assert (saved.chat_id, saved.user_id, saved.transport) == (0, None, transport)
        factory.assert_called_once()
        cfg = factory.call_args.args[0]
        assert (cfg.chat_id, cfg.user_id, cfg.transport) == (0, None, transport)
        if transport == "tg":
            delivery.deliver.assert_awaited_once()
            envelope = delivery.deliver.await_args.args[0]
            assert (envelope.chat_id, envelope.user_id, envelope.needs_injection) == (
                77,
                None,
                False,
            )
        else:
            delivery.deliver.assert_not_awaited()
        with pytest.raises(ValueError, match="owner"):
            await hub.resume_routed(tid, "continue")


async def test_legacy_owner_dm_without_actor_is_not_a_private_input(workspace, tmp_path):
    _, hub, registry, cli = _setup(workspace, tmp_path, _cache(NEW))
    entry = registry.create(replace(_submit(), chat_id=77, user_id=None), "codex", NEW)
    assert entry.user_id == 77
    registry.update_status(entry.task_id, "done", user_id=None, session_id="prior")
    hub._registry = TaskRegistry(tmp_path / "tasks.json", tmp_path / "tasks")
    with pytest.raises(ValueError, match="owner"):
        await hub.resume_routed(entry.task_id, "continue")
    cli.execute.assert_not_awaited()


@pytest.mark.parametrize("visibility", ["hidden", "offline"])
@pytest.mark.parametrize("pin", [None, OLD, NEW])
async def test_queue_rechecks_automatic_and_explicit_targets(workspace, tmp_path, visibility, pin):
    orch, hub, _registry, _ = _setup(workspace, tmp_path, _cache(NEW))
    hub._cli_service = orch._cli_service
    orch._cli_service.update_available_providers(frozenset({"codex"}))
    job = await orch.route_task_overrides(KEY, "run", TaskOverrides(model=pin))
    async def stream(**_kwargs):
        yield ResultEvent(type="result", result="done")

    with patch("ductor_bot.cli.service.create_cli") as factory:
        factory.return_value.send_streaming = stream
        factory.return_value.send = AsyncMock(return_value=CLIResponse(result="done"))
        tid = await hub.submit_routed(replace(_submit(), model_override=pin or ""))
        orch._providers._codex_cache_fn = lambda: (
            None
            if visibility == "offline"
            else _inventory(replace(_cache(NEW).models[0], hidden=True))
        )
        await hub._in_flight[tid].asyncio_task
        saved = TaskRegistry(tmp_path / "tasks.json", tmp_path / "tasks").get(tid)
        assert saved.automatic_model == (pin is None)
        assert saved.status == ("done" if pin == NEW else "failed")
        if pin == NEW:
            factory.assert_called_once()
            assert job.bind().model == NEW
        else:
            factory.assert_not_called()
            with pytest.raises(ValueError, match="/model"):
                job.bind()


async def test_hidden_model_is_not_a_heuristic_candidate(retired):
    retired.config.model = "provider-default"
    retired.config.model_policy = ModelPolicyConfig(
        enabled=True,
        users={
            "43": ModelPolicyRule(allowed_models=[NEW, "gpt-visible"], allow_model_switch=False)
        },
    )
    retired._providers._codex_cache_fn = lambda: _inventory(
        replace(_model(NEW), hidden=True), _model("gpt-visible", default=True)
    )
    target = await retired.resolve_policy_execution_target(KEY, "hello")
    assert target.model == "gpt-visible"
    assert target.automatic_model


async def test_late_direct_refusal_preserves_status_and_identity(workspace, tmp_path):
    orch, hub, registry, _ = _setup(workspace, tmp_path, _cache(NEW))
    hub._cli_service = orch._cli_service
    orch._cli_service.update_available_providers(frozenset({"codex"}))
    entry = registry.create(_submit(), "codex", OLD)
    registry.update_status(
        entry.task_id,
        "failed",
        session_id="before",
        result_preview="partial",
        last_question="pending",
    )
    registry.taskmemory_path(entry.task_id).write_text(
        "## Progress\nCompleted first file review\nNext verify remaining files"
    )
    before = entry.to_dict()

    async def route(submit, target):
        selected = await orch.route_task_submit(submit, target)
        orch._providers._codex_cache_fn = lambda: _cache(OLD)
        return selected

    hub.set_route_handler("main", route)
    with patch("ductor_bot.cli.service.create_cli") as factory:
        hub.resume(entry.task_id, "continue")
        await hub._in_flight[entry.task_id].asyncio_task
        factory.assert_not_called()
    assert not hub._in_flight
    assert registry.get(entry.task_id).to_dict() == before


async def test_capacity_denial_releases_named_followup(retired):
    from ductor_bot.background.observer import BackgroundObserver

    retired._observers.background = BackgroundObserver(
        retired.paths, timeout_seconds=30, cli_service=retired._cli_service
    )
    ns = retired.named_sessions.create(KEY.chat_id, "codex", OLD, "first", user_id=KEY.user_id)
    retired.named_sessions.update_after_response(KEY.chat_id, ns.name, "original")
    with (
        patch("ductor_bot.background.observer.MAX_TASKS_PER_CHAT", 0),
        pytest.raises(ValueError, match="Too many"),
    ):
        await retired.submit_named_followup_bg(
            KEY.chat_id, ns.name, "next", 1, KEY.topic_id, KEY.user_id
        )
    saved = NamedSessionRegistry(retired.paths.named_sessions_path).get(KEY.chat_id, ns.name)
    assert saved.status == "idle"
    assert "original" in (saved.session_id, saved.previous_session_id)


async def test_timeout_preserves_authoritative_id(retired):
    await _seed_history(retired, KEY, NEW)
    retired._cli_service.execute.return_value = AgentResponse(
        "", timed_out=True, is_error=True, session_id="different"
    )
    with patch.object(retired._process_registry, "kill_by_chat_topic", new=AsyncMock()):
        await retired.handle_message(KEY, "continue")
    retired._cli_service.execute.assert_awaited_once()
    assert retired._cli_service.execute.await_args.args[0].resume_session == "original"
    assert (await retired._sessions.get_active(KEY)).session_id == "original"


async def test_successful_cli_id_rotation_archives_prior_identity(retired):
    await _seed_history(retired, KEY, NEW)
    retired._cli_service.execute.return_value = AgentResponse("done", session_id="rotated")
    await retired.handle_message(KEY, "continue")
    current = await retired._sessions.get_active(KEY)
    assert (current.session_id, current.previous_binding["session_id"]) == ("rotated", "original")


async def test_automatic_task_cannot_resume_from_stale_inventory(workspace, tmp_path):
    orch, hub, registry, _ = _setup(workspace, tmp_path, _cache(NEW))
    hub._cli_service = orch._cli_service
    orch._cli_service.update_available_providers(frozenset({"codex"}))
    async def stream(**_kwargs):
        yield ResultEvent(type="result", result="done", session_id="saved")

    with patch("ductor_bot.cli.service.create_cli") as factory:
        factory.return_value.send_streaming = stream
        factory.return_value.send = AsyncMock(
            return_value=CLIResponse(result="done", session_id="saved")
        )
        tid = await hub.submit_routed(_submit())
        await hub._in_flight[tid].asyncio_task
        registry.release_owner()
        hub._registry = TaskRegistry(tmp_path / "tasks.json", tmp_path / "tasks")
        hub._registry.acquire_owner()
        assert hub._registry.get(tid).automatic_model
        orch._providers._codex_cache_fn = lambda: None
        await hub.resume_routed(tid, "verify")
        await hub._in_flight[tid].asyncio_task
        factory.assert_called_once()
        saved = hub._registry.get(tid)
        assert saved.session_id == "saved"
        assert saved.result_preview == registry.get(tid).result_preview
        assert saved.status != "running"


@pytest.mark.parametrize("direct", [True, False])
@pytest.mark.parametrize("failure", ["timeout", "cancel", "exception"])
async def test_interruption_requires_progress_even_with_compatible_id(
    workspace, tmp_path, direct, failure
):
    _, hub, registry, cli = _setup(workspace, tmp_path, _cache(NEW))
    tid = await hub.submit_routed(_submit())
    await hub._in_flight[tid].asyncio_task
    assert registry.get(tid).session_id == "saved"
    cli.execute.side_effect = [
        RuntimeError()
        if failure == "exception"
        else AgentResponse(
            result="",
            timed_out=failure == "timeout",
            is_error=True,
            returncode=143 if failure == "cancel" else 1,
            session_id="unconfirmed",
        )
    ]
    await hub.resume_routed(tid, "inspect receipt")
    await hub._in_flight[tid].asyncio_task
    assert cli.execute.await_count == 2
    registry.release_owner()
    hub._registry = registry = TaskRegistry(tmp_path / "tasks.json", tmp_path / "tasks")
    registry.acquire_owner()
    entry = registry.get(tid)
    assert entry.interrupted
    assert entry.session_id == "saved"
    assert entry.status == ("cancelled" if failure == "cancel" else "failed")
    before = entry.to_dict()
    if direct:
        hub.resume(tid, "continue")
        await hub._in_flight[tid].asyncio_task
    else:
        with pytest.raises(ValueError, match="TASKMEMORY"):
            await hub.resume_routed(tid, "continue")
    assert cli.execute.await_count == 2
    assert registry.get(tid).to_dict() == before
    await hub.shutdown()


@pytest.mark.parametrize("direct", [True, False])
@pytest.mark.parametrize("history", ["failed", "cancelled", "done", "waiting", "predispatch"])
async def test_upgrade_with_compatible_session(workspace, tmp_path, direct, history):
    # v0.20.0 stored failures (including restart recovery) without provenance.
    record = {
        "task_id": "previous",
        "chat_id": -400,
        "user_id": 43,
        "thread_id": 22,
        "transport": "tg",
        "provider": "codex",
        "model": NEW,
        "context_signature": f"{NEW}:100000",
        "session_id": "saved",
        "status": history,
        "last_question": "waiting for input",
        "result_preview": "partial",
        "original_prompt": "Do not repeat this request",
    }
    if history == "predispatch":
        record.update(status="failed", interrupted=False)
    path = tmp_path / "tasks.json"
    path.write_text(json.dumps({"tasks": [record]}))
    memory = tmp_path / "tasks" / "previous" / "TASKMEMORY.md"
    memory.parent.mkdir(parents=True)
    memory.write_text("## Progress\n<!-- Add progress here -->\n")
    _, hub, registry, cli = _setup(workspace, tmp_path, _inventory(_model(NEW, default=True)))
    before = path.read_bytes()
    entry = registry.get("previous")
    interrupted = history in {"failed", "cancelled"}
    assert entry.interrupted is interrupted

    async def resume():
        if direct:
            hub.resume("previous", "verify only")
        else:
            await hub.resume_routed("previous", "verify only")
        await hub._in_flight["previous"].asyncio_task

    if interrupted:
        snapshot = entry.to_dict()
        route = AsyncMock(wraps=hub._route_handlers["main"])
        hub.set_route_handler("main", route)
        if direct:
            await resume()
            refusal = hub._result_handlers["main"].await_args.args[0]
            assert not refusal.allow_injection
            assert "TASKMEMORY" in refusal.error
        else:
            with pytest.raises(ValueError, match="TASKMEMORY"):
                await resume()
        route.assert_not_awaited()
        cli.execute.assert_not_awaited()
        assert not hub._in_flight
        assert registry.get("previous").to_dict() == snapshot
        assert path.read_bytes() == before
        memory.write_text(
            "## Description\nExcluded detail\n## Progress\nCompleted receipt reconciliation\n"
            "Next verify ledger entries\n## Notes\nUnrelated note"
        )
    await resume()
    cli.execute.assert_awaited_once()
    request = cli.execute.await_args.args[0]
    assert request.resume_session == "saved"
    assert request.prompt.count("<progress>") == int(interrupted)
    if interrupted:
        assert "Completed receipt reconciliation\nNext verify ledger entries" in request.prompt
    assert "verify only" in request.prompt
    assert all(
        text not in request.prompt
        for text in ("Excluded detail", "Unrelated note", record["original_prompt"])
    )
    loaded = TaskRegistry(path, tmp_path / "tasks").get("previous")
    assert loaded.status == "done"
    assert not loaded.interrupted
    await hub.shutdown()


async def test_chat_moves_disallowed_saved_pin_but_never_dispatches_it(retired):
    config = retired.config
    config.model = "provider-default"
    config.model_policy = ModelPolicyConfig(
        enabled=True, default=ModelPolicyRule(allowed_models=[NEW], allow_model_switch=True)
    )
    retired._observers.codex_cache_obs.get_cache.return_value = _inventory(
        _model("gpt-6.2-sol", default=True), _model(NEW)
    )
    await _seed_history(retired, KEY, "gpt-6.2-sol")
    retired._cli_service.execute = AsyncMock(return_value=AgentResponse("done", session_id="new"))

    with pytest.raises(ValueError, match="not allowed"):
        await retired.resolve_policy_execution_target(
            KEY,
            "manual selection",
            model_override="gpt-6.2-sol",
            selection_origin="user",
            replace_disallowed_chat_pin=True,
        )
    retired._cli_service.execute.assert_not_awaited()

    result = await normal(retired, KEY, "new request")
    retired._cli_service.execute.assert_awaited_once()
    request = retired._cli_service.execute.await_args.args[0]
    assert request.model_override == NEW
    assert request.provider_override == "codex"
    assert request.resume_session is None
    assert request.preferred_model == ""
    assert "gpt-6.2-sol" in result.text
    saved = await retired._sessions.get_active(KEY)
    assert saved.model == NEW
    assert saved.model_origin == "automatic"
    assert saved.previous_binding["session_id"] == "original"
    assert config.model_policy.default.allowed_models == [NEW]


async def test_disallowed_chat_pin_requires_verified_inventory(retired):
    retired.config.model_policy = ModelPolicyConfig(
        enabled=True, default=ModelPolicyRule(allowed_models=[NEW])
    )
    await _seed_history(retired, KEY, "gpt-6.2-sol")
    retired._providers._codex_cache_fn = lambda: None
    retired._cli_service.execute = AsyncMock()
    result = await normal(retired, KEY, "continue")
    assert "not allowed" in result.text
    retired._cli_service.execute.assert_not_awaited()
    saved = await retired._sessions.get_active(KEY)
    assert saved.model == "gpt-6.2-sol"
    assert saved.session_id == "original"


async def test_scoped_chat_injection_moves_denied_pin_without_reusing_history(retired):
    from ductor_bot.orchestrator.injection import _inject_prompt

    retired.config.model = "provider-default"
    retired.config.model_policy = ModelPolicyConfig(
        enabled=True, default=ModelPolicyRule(allowed_models=[NEW])
    )
    retired._observers.codex_cache_obs.get_cache.return_value = _inventory(
        _model("gpt-6.2-sol", default=True), _model(NEW)
    )
    await _seed_history(retired, KEY, "gpt-6.2-sol")
    retired._cli_service.execute = AsyncMock(return_value=AgentResponse("done", session_id="new"))

    assert (
        await _inject_prompt(
            retired,
            "task result",
            KEY.chat_id,
            "task:fixture",
            topic_id=KEY.topic_id,
            transport=KEY.transport,
            user_id=KEY.user_id,
        )
        == "done"
    )
    retired._cli_service.execute.assert_awaited_once()
    request = retired._cli_service.execute.await_args.args[0]
    assert request.model_override == NEW
    assert request.resume_session is None
    assert request.user_id == KEY.user_id
    saved = await retired._sessions.get_active(KEY)
    assert saved.previous_binding["session_id"] == "original"


def _enable_reserve(o):
    o.config.allowed_user_ids = [42, 43]
    o.config.model_policy.enabled = True
    o.config.model_policy.users["43"] = ModelPolicyRule(
        allowed_models=[OLD],
        allowed_reasoning_efforts=["medium", "high"],
        allow_model_switch=False,
        auto_economy_fallback=True,
    )


def _budget(name="future-model"):
    return replace(
        _model(name, efforts=("medium", "high")), description="Fast and affordable model."
    )


async def test_reserve_tracks_live_catalog_and_returns_to_primary(retired):
    from ductor_bot.model_policy import request_policy_denial

    _enable_reserve(retired)
    await _seed_history(retired)
    config_before = retired.config.model_dump()
    retired._cli_service.execute = AsyncMock(return_value=AgentResponse("done", session_id="new"))
    for name in ("future-model", "another-new-name", OLD):
        selected = _budget(name) if name != OLD else _model(OLD, efforts=("medium",))
        retired._observers.codex_cache_obs.get_cache.return_value = _inventory(
            _model("expensive", default=True), selected
        )
        result = await normal(retired, KEY, "continue")
        assert "done" in result.text
        request = retired._cli_service.execute.await_args.args[0]
        assert request.model_override == name
        assert request.reasoning_effort_override == "medium"
        assert request.resume_session is None
        if name != OLD:
            assert request_policy_denial(
                retired.config, 43, name, provider="codex", reasoning_effort="high"
            )
    assert retired.config.model_dump() == config_before
    assert retired._cli_service.execute.await_count == 3


@pytest.mark.parametrize(
    "candidate",
    [
        replace(_budget(), hidden=True),
        replace(_budget(), supported_efforts=("high",)),
        replace(_budget(), description="Most capable flagship. Affordable."),
        replace(_budget(), description="Fast general model."),
        replace(_budget(), description="Not affordable."),
        replace(_budget(), id="new-premium"),
    ],
)
async def test_reserve_exhausted_preserves_history(retired, candidate):
    _enable_reserve(retired)
    await _seed_history(retired)
    retired._observers.codex_cache_obs.get_cache.return_value = _inventory(candidate)
    result = await normal(retired, KEY, "continue")
    assert "administrator" in result.text
    retired._cli_service.execute.assert_not_called()
    assert (await retired._sessions.get_active(KEY)).session_id == "original"


async def test_reserve_enforces_opt_in_effort_and_inventory(retired):
    from ductor_bot.model_policy import resolve_model_policy

    _enable_reserve(retired)
    policy = retired.config.model_policy
    obs = retired._observers.codex_cache_obs
    obs.get_cache.return_value = _inventory(_budget())
    assert resolve_model_policy(policy, 43).reserve_model == "future-model"
    assert not resolve_model_policy(policy, 44).reserve_model
    with pytest.raises(ValueError, match="Manual"):
        await retired.resolve_policy_execution_target(
            KEY, "test", model_override="future-model", selection_origin="user"
        )
    policy.users["43"].allowed_reasoning_efforts = ["high"]
    assert resolve_model_policy(policy, 43).reserve_status == "empty"
    policy.users["43"].allowed_reasoning_efforts = ["medium"]
    obs.get_cache.return_value = replace(_inventory(_budget()), discovered=False)
    assert resolve_model_policy(policy, 43).reserve_status == "unverified"
    obs.get_cache.return_value = _inventory(_budget(), _model(OLD, efforts=("medium",)))
    assert resolve_model_policy(policy, 43).reserve_status == "ready"
    policy.users["43"].allowed_models = []
    assert resolve_model_policy(policy, 43).reserve_status == "off"


async def test_reserve_alerts_admin_only_retries_and_deduplicates(retired):
    from ductor_bot.messenger.telegram.model_alerts import ModelAlerts

    _enable_reserve(retired)
    retired.config.model_policy.admin_user_ids = [42]
    bot = AsyncMock()
    alerts = ModelAlerts(bot, retired.config)
    obs = retired._observers.codex_cache_obs
    obs.get_cache.return_value = _inventory(_model(OLD))
    await alerts.check()
    bot.send_message.assert_not_called()
    bot.send_message.side_effect = [OSError(), None, None, None, None, None]
    for inventory in (
        _inventory(_budget()),
        _inventory(_budget("new-id")),
        _inventory(_model("pricey")),
        None,
        _inventory(_model(OLD)),
    ):
        obs.get_cache.return_value = inventory
        for _ in range(3):
            await alerts.check()
    calls = bot.send_message.await_args_list
    assert len(calls) == 6
    assert all(c.kwargs["chat_id"] == 42 and "43" in c.kwargs["text"] for c in calls)
    assert "future-model" in calls[1].kwargs["text"]
    assert "new-id" in calls[2].kwargs["text"]
    assert "No eligible" in calls[3].kwargs["text"]
    assert "Cannot verify" in calls[4].kwargs["text"]
    assert "available again" in calls[5].kwargs["text"]


async def test_reserve_new_chat_revalidates_at_dispatch_and_hot_reload(workspace):
    from ductor_bot.cli.types import AgentRequest

    paths, config = workspace
    config.provider = "codex"
    config.model = OLD
    orch = Orchestrator(config, paths)
    orch._providers._available_providers = frozenset({"codex"})
    obs = MagicMock()
    obs.get_cache.return_value = _inventory(_budget("new-id"))
    orch._observers.codex_cache_obs = obs
    config.model_policy = ModelPolicyConfig()
    _enable_reserve(orch)
    orch._on_config_hot_reload(
        config, {"model_policy": config.model_policy, "allowed_user_ids": config.allowed_user_ids}
    )
    target = await orch.resolve_policy_execution_target(
        KEY, "test", replace_disallowed_chat_pin=True
    )
    assert target.model == "new-id"
    request = AgentRequest(
        prompt="test",
        chat_id=KEY.chat_id,
        user_id=KEY.user_id,
        model_override=target.model,
        provider_override=target.provider,
        automatic_model=True,
        reasoning_effort_override=target.reasoning_effort,
        model_selection_origin="policy",
    )
    assert orch._cli_service.dispatch_denial(request) is None
    assert orch._cli_service.dispatch_denial(replace(request, reasoning_effort_override="high"))
    obs.get_cache.return_value = _inventory(_budget("new-id"), _model(OLD))
    assert orch._cli_service.dispatch_denial(request)
    obs.get_cache.return_value = _inventory(_budget("new-id"), _budget("brand-new"))
    assert orch._cli_service.dispatch_denial(request)
    obs.get_cache.return_value = None
    assert orch._cli_service.dispatch_denial(request)
