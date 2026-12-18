"""Legacy TaskHub entries bind a verified policy target before CLI execution."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from ductor_bot.cli.codex_cache import CodexModelCache
from ductor_bot.cli.codex_discovery import CodexModelInfo
from ductor_bot.cli.types import AgentRequest, AgentResponse
from ductor_bot.config import AgentConfig, ModelPolicyConfig, ModelPolicyRule
from ductor_bot.model_policy import SelectedModelTarget
from ductor_bot.orchestrator.core import Orchestrator
from ductor_bot.tasks.hub import TaskHub
from ductor_bot.tasks.models import TaskSubmit
from ductor_bot.tasks.registry import TaskRegistry
from ductor_bot.workspace.paths import DuctorPaths


def _cache(name: str) -> CodexModelCache:
    return CodexModelCache("live", [CodexModelInfo(name, name, "", ("low",), "low", True)])


def _setup(
    workspace: tuple[DuctorPaths, AgentConfig], tmp_path: Path, cache: CodexModelCache | None
) -> tuple[Orchestrator, TaskHub, TaskRegistry, MagicMock]:
    paths, config = workspace
    config.provider = "codex"
    config.model = "provider-default"
    config.reasoning_effort = "low"
    orch = Orchestrator(config, paths)
    orch._providers._available_providers = frozenset({"codex"})
    orch._providers._codex_cache_fn = lambda: cache
    registry = TaskRegistry(tmp_path / "tasks.json", tmp_path / "tasks")
    cli = MagicMock()
    cli.execute = AsyncMock(return_value=AgentResponse(result="ok", session_id="saved"))
    hub = TaskHub(
        registry,
        paths,
        cli_service=cli,
        config=MagicMock(enabled=True, max_parallel=5, timeout_seconds=30),
    )
    hub.set_route_handler("main", orch.route_task_submit)
    hub.set_result_handler("main", AsyncMock())
    return orch, hub, registry, cli


def _submit() -> TaskSubmit:
    return TaskSubmit(
        chat_id=42,
        user_id=42,
        prompt="work",
        message_id=1,
        thread_id=99,
        parent_agent="main",
    )


@pytest.mark.parametrize("router_enabled", [False, True])
async def test_blank_direct_task_binds_verified_target_before_cli(
    workspace: tuple[DuctorPaths, AgentConfig], tmp_path: Path, router_enabled: bool
) -> None:
    orch, hub, registry, cli = _setup(workspace, tmp_path, _cache("gpt-new"))
    orch._config.model_policy.router.enabled = router_enabled

    async def execute(request: object) -> AgentResponse:
        saved = registry.list_all()[0]
        assert (saved.provider, saved.model, saved.thinking) == ("codex", "gpt-new", "low")
        assert (request.provider_override, request.model_override) == ("codex", "gpt-new")
        assert request.model_selection_origin == "policy"
        assert not request.inherit_topic_context
        return AgentResponse(result="ok", session_id="saved")

    cli.execute = AsyncMock(side_effect=execute)
    hub.submit(_submit())
    await asyncio.sleep(0.1)
    cli.execute.assert_awaited_once()
    await hub.shutdown()


@pytest.mark.parametrize("cache", [None, CodexModelCache("fallback", [])])
async def test_blank_direct_task_fails_without_verified_inventory(
    workspace: tuple[DuctorPaths, AgentConfig], tmp_path: Path, cache: CodexModelCache | None
) -> None:
    _orch, hub, registry, cli = _setup(workspace, tmp_path, cache)
    task_id = hub.submit(_submit())
    await asyncio.sleep(0.1)
    cli.execute.assert_not_awaited()
    saved = registry.get(task_id)
    assert saved is not None
    assert saved.status == "failed"
    assert not saved.provider
    assert not saved.model
    await hub.shutdown()


async def test_blank_direct_task_policy_denial_never_invokes_cli(
    workspace: tuple[DuctorPaths, AgentConfig], tmp_path: Path
) -> None:
    orch, hub, registry, cli = _setup(workspace, tmp_path, _cache("gpt-new"))
    orch._config.model_policy = ModelPolicyConfig(
        enabled=True, default=ModelPolicyRule(allowed_models=["gpt-other"])
    )
    task_id = hub.submit(_submit())
    await asyncio.sleep(0.1)
    cli.execute.assert_not_awaited()
    saved = registry.get(task_id)
    assert saved is not None
    assert saved.status == "failed"
    assert not saved.provider
    assert not saved.model
    await hub.shutdown()


async def test_default_change_and_saved_task_precedence_after_restart(
    workspace: tuple[DuctorPaths, AgentConfig], tmp_path: Path
) -> None:
    orch, hub, registry, cli = _setup(workspace, tmp_path, _cache("gpt-old"))
    first_id = hub.submit(_submit())
    await asyncio.sleep(0.1)
    orch._providers._codex_cache_fn = lambda: CodexModelCache(
        "changed",
        [
            CodexModelInfo("gpt-old", "old", "", ("low",), "low", False),
            CodexModelInfo("gpt-new", "new", "", ("low",), "low", True),
        ],
    )
    second_id = hub.submit(_submit())
    await asyncio.sleep(0.1)
    assert registry.get(first_id).model == "gpt-old"
    assert registry.get(second_id).model == "gpt-new"
    reloaded = TaskRegistry(tmp_path / "tasks.json", tmp_path / "tasks")
    assert reloaded.get(first_id).model == "gpt-old"
    assert reloaded.get(second_id).model == "gpt-new"
    hub.resume(first_id, "continue")
    await asyncio.sleep(0.1)
    request = cli.execute.call_args.args[0]
    assert (request.provider_override, request.model_override) == ("codex", "gpt-old")
    assert request.resume_session == "saved"
    await hub.shutdown()


async def test_concurrent_blank_binding_persists_once_before_requests(
    workspace: tuple[DuctorPaths, AgentConfig], tmp_path: Path
) -> None:
    _orch, hub, registry, _cli = _setup(workspace, tmp_path, _cache("gpt-new"))
    entry = registry.create(_submit(), "", "")
    route = AsyncMock(return_value=await hub._route_handlers["main"](_submit(), None))
    hub.set_route_handler("main", route)
    requests = await asyncio.gather(
        hub._bind_task_target(entry, AgentRequest(prompt="one")),
        hub._bind_task_target(entry, AgentRequest(prompt="two")),
    )
    route.assert_awaited_once()
    assert all((r.provider_override, r.model_override) == ("codex", "gpt-new") for r in requests)
    reloaded = TaskRegistry(tmp_path / "tasks.json", tmp_path / "tasks")
    assert (reloaded.get(entry.task_id).provider, reloaded.get(entry.task_id).model) == (
        "codex",
        "gpt-new",
    )
    await hub.shutdown()


async def test_legacy_recovery_without_id_resolves_fresh_target(
    workspace: tuple[DuctorPaths, AgentConfig], tmp_path: Path
) -> None:
    _orch, hub, registry, cli = _setup(workspace, tmp_path, _cache("gpt-new"))
    entry = registry.create(_submit(), "", "")
    registry.update_status(entry.task_id, "failed")
    hub.resume(entry.task_id, "retry")
    await asyncio.sleep(0.1)
    request = cli.execute.call_args.args[0]
    assert (request.provider_override, request.model_override) == ("codex", "gpt-new")
    assert request.resume_session is None
    await hub.shutdown()


async def test_bound_target_survives_cli_crash_and_restart(
    workspace: tuple[DuctorPaths, AgentConfig], tmp_path: Path
) -> None:
    _orch, hub, registry, cli = _setup(workspace, tmp_path, _cache("gpt-new"))
    cli.execute = AsyncMock(side_effect=RuntimeError("crash after binding"))
    task_id = hub.submit(_submit())
    await asyncio.sleep(0.1)
    saved = registry.get(task_id)
    assert saved is not None
    assert saved.status == "failed"
    assert (saved.provider, saved.model) == ("codex", "gpt-new")
    reloaded = TaskRegistry(tmp_path / "tasks.json", tmp_path / "tasks")
    assert (reloaded.get(task_id).provider, reloaded.get(task_id).model) == ("codex", "gpt-new")
    await hub.shutdown()


async def test_gemini_auto_alias_is_concrete_for_blank_task(
    workspace: tuple[DuctorPaths, AgentConfig], tmp_path: Path
) -> None:
    orch, hub, registry, cli = _setup(workspace, tmp_path, None)
    orch._config.provider = "gemini"
    orch._config.model = "auto"
    orch._providers._available_providers = frozenset({"gemini"})
    task_id = hub.submit(_submit())
    await asyncio.sleep(0.1)
    saved = registry.get(task_id)
    assert saved is not None
    assert (saved.provider, saved.model) == ("gemini", "auto")
    request = cli.execute.call_args.args[0]
    assert (request.provider_override, request.model_override) == ("gemini", "auto")
    await hub.shutdown()


async def test_manual_switch_restriction_does_not_block_infrastructure_auto(
    workspace: tuple[DuctorPaths, AgentConfig], tmp_path: Path
) -> None:
    orch, hub, registry, cli = _setup(workspace, tmp_path, _cache("gpt-new"))
    orch._config.model_policy = ModelPolicyConfig(
        enabled=True,
        default=ModelPolicyRule(allowed_models=["gpt-new"], allow_model_switch=False),
    )
    task_id = hub.submit(_submit())
    await asyncio.sleep(0.1)
    saved = registry.get(task_id)
    assert saved is not None
    assert (saved.provider, saved.model) == ("codex", "gpt-new")
    cli.execute.assert_awaited_once()
    await hub.shutdown()


async def test_explicit_interactive_topic_inheritance_survives_blank_binding(
    workspace: tuple[DuctorPaths, AgentConfig], tmp_path: Path
) -> None:
    _orch, hub, registry, cli = _setup(workspace, tmp_path, _cache("gpt-new"))

    async def route(submit: TaskSubmit, _saved: SelectedModelTarget | None) -> SelectedModelTarget:
        assert submit.inherit_context
        submit.context_window = 300_000
        submit.context_signature = "gpt-new:300000"
        return SelectedModelTarget(provider="codex", model="gpt-new", reasoning_effort="low")

    hub.set_route_handler("main", route)
    submit = _submit()
    submit.inherit_context = True
    task_id = hub.submit(submit)
    await asyncio.sleep(0.1)
    saved = registry.get(task_id)
    assert saved is not None
    assert (saved.context_window, saved.context_signature) == (300_000, "gpt-new:300000")
    request = cli.execute.call_args.args[0]
    assert request.context_window_override == 300_000
    assert request.inherit_topic_context
    await hub.shutdown()


async def test_routed_resume_of_legacy_blank_entry_starts_fresh(
    workspace: tuple[DuctorPaths, AgentConfig], tmp_path: Path
) -> None:
    _orch, hub, registry, cli = _setup(workspace, tmp_path, _cache("gpt-new"))
    entry = registry.create(_submit(), "", "")
    registry.update_status(entry.task_id, "failed")
    await hub.resume_routed(entry.task_id, "continue")
    await asyncio.sleep(0.1)
    saved = registry.get(entry.task_id)
    assert saved is not None
    assert (saved.provider, saved.model) == ("codex", "gpt-new")
    request = cli.execute.call_args.args[0]
    assert (request.provider_override, request.model_override) == ("codex", "gpt-new")
    assert request.resume_session is None
    await hub.shutdown()


async def test_old_blank_json_user_origin_migrates_to_policy_origin(
    workspace: tuple[DuctorPaths, AgentConfig], tmp_path: Path
) -> None:
    orch, hub, registry, cli = _setup(workspace, tmp_path, _cache("gpt-new"))
    orch._config.model_policy = ModelPolicyConfig(
        enabled=True,
        default=ModelPolicyRule(allowed_models=["gpt-new"], allow_model_switch=False),
    )
    entry = registry.create(_submit(), "", "")
    registry.update_status(entry.task_id, "failed", model_selection_origin="user")
    hub.resume(entry.task_id, "retry")
    await asyncio.sleep(0.1)
    saved = registry.get(entry.task_id)
    assert saved is not None
    assert saved.model_selection_origin == "policy"
    request = cli.execute.call_args.args[0]
    assert request.model_selection_origin == "policy"
    assert (request.provider_override, request.model_override) == ("codex", "gpt-new")
    await hub.shutdown()
