"""Legacy TaskHub entries bind a verified policy target before CLI execution."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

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
    return CodexModelCache(
        datetime.now(UTC).isoformat(), [CodexModelInfo(name, name, "", ("low",), "low", True)]
    )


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
        assert hub._in_flight[saved.task_id].entry.model == "gpt-new"
        assert (request.provider_override, request.model_override) == ("codex", "gpt-new")
        assert request.model_selection_origin == "policy"
        assert not request.inherit_topic_context
        return AgentResponse(result="ok", session_id="saved")

    cli.execute = AsyncMock(side_effect=execute)
    hub.submit(_submit())
    await asyncio.sleep(0.1)
    cli.execute.assert_awaited_once()
    await hub.shutdown()


@pytest.mark.parametrize("cache", [None, CodexModelCache(datetime.now(UTC).isoformat(), [])])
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
        datetime.now(UTC).isoformat(),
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
    registry.taskmemory_path(entry.task_id).write_text(
        "# Task\n## Progress\nCompleted initial file review\nNext verify the results"
    )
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
    registry.taskmemory_path(entry.task_id).write_text(
        "# Task\n## Progress\nCompleted initial file review\nNext verify the results"
    )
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
    registry.taskmemory_path(entry.task_id).write_text(
        "# Task\n## Progress\nCompleted initial file review\nNext verify the results"
    )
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
    registry.taskmemory_path(entry.task_id).write_text(
        "# Task\n## Progress\nCompleted initial file review\nNext verify the results"
    )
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


async def test_routed_resume_binds_identity_and_clears_unknown_id_in_one_durable_write(
    workspace: tuple[DuctorPaths, AgentConfig], tmp_path: Path
) -> None:
    from ductor_bot.tasks.ownership import durable_save

    _orch, hub, registry, cli = _setup(workspace, tmp_path, _cache("gpt-new"))
    entry = registry.create(_submit(), "", "")
    registry.taskmemory_path(entry.task_id).write_text(
        "# Task\n## Progress\nCompleted initial file review\nNext verify the results"
    )
    registry.update_status(entry.task_id, "failed", session_id="unknown-legacy-id")
    snapshots: list[tuple[str, str, str, str]] = []

    def observe(path: Path, data: dict, *, fence: Callable[[], None]) -> None:
        durable_save(path, data, fence=fence)
        loaded = TaskRegistry(tmp_path / "tasks.json", tmp_path / "tasks").get(entry.task_id)
        assert loaded is not None
        snapshots.append(
            (loaded.provider, loaded.model, loaded.session_id, loaded.model_selection_origin)
        )

    with patch("ductor_bot.tasks.registry.durable_save", side_effect=observe):
        await hub.resume_routed(entry.task_id, "continue")
        await asyncio.sleep(0.1)
    assert snapshots
    assert snapshots[0] == ("codex", "gpt-new", "", "policy")
    assert all(
        not (model == "gpt-new" and session == "unknown-legacy-id")
        for _, model, session, _ in snapshots
    )
    request = cli.execute.call_args.args[0]
    assert request.resume_session is None
    await hub.shutdown()


async def test_registry_write_failure_keeps_old_targetless_state_and_skips_cli(
    workspace: tuple[DuctorPaths, AgentConfig], tmp_path: Path
) -> None:
    _orch, hub, registry, cli = _setup(workspace, tmp_path, _cache("gpt-new"))
    entry = registry.create(_submit(), "", "")
    registry.taskmemory_path(entry.task_id).write_text(
        "# Task\n## Progress\nCompleted initial file review\nNext verify the results"
    )
    registry.update_status(entry.task_id, "failed", session_id="unknown-legacy-id")
    with (
        patch("ductor_bot.tasks.registry.durable_save", side_effect=OSError("write failed")),
        pytest.raises(OSError, match="write failed"),
    ):
        await hub.resume_routed(entry.task_id, "continue")
    cli.execute.assert_not_awaited()
    loaded = TaskRegistry(tmp_path / "tasks.json", tmp_path / "tasks").get(entry.task_id)
    assert loaded is not None
    assert (loaded.provider, loaded.model, loaded.session_id) == ("", "", "unknown-legacy-id")
    assert (registry.get(entry.task_id).provider, registry.get(entry.task_id).model) == ("", "")
    await hub.shutdown()


async def test_directory_fsync_failure_leaves_only_complete_bound_disk_state(
    workspace: tuple[DuctorPaths, AgentConfig], tmp_path: Path
) -> None:
    import os

    _orch, hub, registry, cli = _setup(workspace, tmp_path, _cache("gpt-new"))
    entry = registry.create(_submit(), "", "")
    registry.taskmemory_path(entry.task_id).write_text(
        "# Task\n## Progress\nCompleted initial file review\nNext verify the results"
    )
    registry.update_status(entry.task_id, "failed", session_id="unknown-legacy-id")
    original_fsync = os.fsync
    calls = 0

    def fail_directory(fd: int) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("directory fsync failed")
        original_fsync(fd)

    with (
        patch("ductor_bot.infra.atomic_io.os.fsync", side_effect=fail_directory),
        pytest.raises(OSError, match="directory fsync failed"),
    ):
        await hub.resume_routed(entry.task_id, "continue")
    cli.execute.assert_not_awaited()
    loaded = TaskRegistry(tmp_path / "tasks.json", tmp_path / "tasks").get(entry.task_id)
    assert loaded is not None
    assert (loaded.provider, loaded.model, loaded.session_id) == ("codex", "gpt-new", "")
    current = registry.get(entry.task_id)
    assert current is not None
    assert (current.provider, current.model, current.session_id) == ("codex", "gpt-new", "")
    await hub.shutdown()


@pytest.mark.parametrize(("provider", "model"), [("codex", ""), ("", "gpt-new")])
async def test_partial_legacy_pin_clears_unattributed_session_atomically(
    workspace: tuple[DuctorPaths, AgentConfig],
    tmp_path: Path,
    provider: str,
    model: str,
) -> None:
    _orch, hub, registry, cli = _setup(workspace, tmp_path, _cache("gpt-new"))
    entry = registry.create(_submit(), provider, model)
    registry.taskmemory_path(entry.task_id).write_text(
        "# Task\n## Progress\nCompleted initial file review\nNext verify the results"
    )
    registry.update_status(entry.task_id, "failed", session_id="unknown-legacy-id")
    await hub.resume_routed(entry.task_id, "continue")
    await asyncio.sleep(0.1)
    loaded = TaskRegistry(tmp_path / "tasks.json", tmp_path / "tasks").get(entry.task_id)
    assert loaded is not None
    assert (loaded.provider, loaded.model) == ("codex", "gpt-new")
    request = cli.execute.call_args.args[0]
    assert request.resume_session is None
    await hub.shutdown()


async def test_saved_target_retains_attributed_session_on_routed_resume(
    workspace: tuple[DuctorPaths, AgentConfig], tmp_path: Path
) -> None:
    _orch, hub, registry, cli = _setup(workspace, tmp_path, _cache("gpt-new"))
    entry = registry.create(_submit(), "codex", "gpt-new")
    registry.taskmemory_path(entry.task_id).write_text(
        "# Task\n## Progress\nCompleted initial file review\nNext verify the results"
    )
    registry.update_status(entry.task_id, "done", session_id="attributed-id")
    await hub.resume_routed(entry.task_id, "continue")
    await asyncio.sleep(0.1)
    request = cli.execute.call_args.args[0]
    assert request.resume_session == "attributed-id"
    assert (request.provider_override, request.model_override) == ("codex", "gpt-new")
    await hub.shutdown()


async def test_context_change_clears_session_in_same_identity_write(
    workspace: tuple[DuctorPaths, AgentConfig], tmp_path: Path
) -> None:
    from ductor_bot.tasks.ownership import durable_save

    _orch, hub, registry, cli = _setup(workspace, tmp_path, _cache("gpt-new"))
    entry = registry.create(_submit(), "codex", "gpt-new")
    registry.taskmemory_path(entry.task_id).write_text(
        "# Task\n## Progress\nCompleted initial file review\nNext verify the results"
    )
    registry.update_status(
        entry.task_id,
        "done",
        session_id="old-context-id",
        context_window=800_000,
        context_signature="gpt-new:800000",
    )

    async def route(submit: TaskSubmit, saved: SelectedModelTarget | None) -> SelectedModelTarget:
        assert saved is not None
        submit.context_window = 300_000
        submit.context_signature = "gpt-new:300000"
        return saved

    hub.set_route_handler("main", route)
    snapshots: list[tuple[int | None, str]] = []

    def observe(path: Path, data: dict, *, fence: Callable[[], None]) -> None:
        durable_save(path, data, fence=fence)
        loaded = TaskRegistry(tmp_path / "tasks.json", tmp_path / "tasks").get(entry.task_id)
        assert loaded is not None
        snapshots.append((loaded.context_window, loaded.session_id))

    with patch("ductor_bot.tasks.registry.durable_save", side_effect=observe):
        await hub.resume_routed(entry.task_id, "continue")
        await asyncio.sleep(0.1)
    assert snapshots[0] == (300_000, "")
    request = cli.execute.call_args.args[0]
    assert request.context_window_override == 300_000
    assert request.resume_session is None
    await hub.shutdown()


async def test_crash_after_bound_write_reloads_safe_and_retries_fresh(
    workspace: tuple[DuctorPaths, AgentConfig], tmp_path: Path
) -> None:
    _orch, hub, registry, cli = _setup(workspace, tmp_path, _cache("gpt-new"))
    entry = registry.create(_submit(), "", "")
    registry.taskmemory_path(entry.task_id).write_text(
        "# Task\n## Progress\nCompleted initial file review\nNext verify the results"
    )
    registry.update_status(entry.task_id, "failed", session_id="unknown-legacy-id")
    with (
        patch.object(hub, "resume", side_effect=RuntimeError("crash before spawn")),
        pytest.raises(RuntimeError, match="crash before spawn"),
    ):
        await hub.resume_routed(entry.task_id, "continue")
    cli.execute.assert_not_awaited()
    reloaded = TaskRegistry(tmp_path / "tasks.json", tmp_path / "tasks").get(entry.task_id)
    assert reloaded is not None
    assert (reloaded.provider, reloaded.model, reloaded.session_id) == ("codex", "gpt-new", "")
    assert reloaded.status == "failed"
    await hub.resume_routed(entry.task_id, "retry")
    await asyncio.sleep(0.1)
    request = cli.execute.call_args.args[0]
    assert request.resume_session is None
    await hub.shutdown()


async def test_cancel_during_routing_leaves_targetless_identity_unchanged(
    workspace: tuple[DuctorPaths, AgentConfig], tmp_path: Path
) -> None:
    _orch, hub, registry, cli = _setup(workspace, tmp_path, _cache("gpt-new"))
    entry = registry.create(_submit(), "", "")
    registry.taskmemory_path(entry.task_id).write_text(
        "# Task\n## Progress\nCompleted initial file review\nNext verify the results"
    )
    registry.update_status(entry.task_id, "failed", session_id="unknown-legacy-id")
    entered = asyncio.Event()
    release = asyncio.Event()

    async def blocked(
        _submit: TaskSubmit, _saved: SelectedModelTarget | None
    ) -> SelectedModelTarget:
        entered.set()
        await release.wait()
        return SelectedModelTarget(provider="codex", model="gpt-new")

    hub.set_route_handler("main", blocked)
    running = asyncio.create_task(hub.resume_routed(entry.task_id, "continue"))
    await entered.wait()
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    cli.execute.assert_not_awaited()
    loaded = TaskRegistry(tmp_path / "tasks.json", tmp_path / "tasks").get(entry.task_id)
    assert loaded is not None
    assert (loaded.provider, loaded.model, loaded.session_id) == ("", "", "unknown-legacy-id")
    await hub.shutdown()


async def test_emulated_windows_routed_resume_commits_and_executes(
    workspace: tuple[DuctorPaths, AgentConfig], tmp_path: Path
) -> None:
    import os

    _orch, hub, registry, cli = _setup(workspace, tmp_path, _cache("gpt-new"))
    entry = registry.create(_submit(), "", "")
    registry.taskmemory_path(entry.task_id).write_text(
        "# Task\n## Progress\nCompleted initial file review\nNext verify the results"
    )
    registry.update_status(entry.task_id, "failed", session_id="unknown-legacy-id")
    with (
        patch("ductor_bot.infra.atomic_io._native_windows", return_value=True),
        patch("ductor_bot.tasks.ownership.os", wraps=os) as platform_os,
        patch("ductor_bot.infra.atomic_io.os.open", wraps=os.open) as opened,
    ):
        platform_os.name = "nt"
        platform_os.O_RDONLY = os.O_RDONLY
        platform_os.O_NOFOLLOW = os.O_NOFOLLOW
        await hub.resume_routed(entry.task_id, "continue")
        await asyncio.sleep(0.1)
    assert all(str(call.args[0]) != str(tmp_path) for call in opened.call_args_list)
    cli.execute.assert_awaited_once()
    request = cli.execute.call_args.args[0]
    assert request.resume_session is None
    assert (request.provider_override, request.model_override) == ("codex", "gpt-new")
    reloaded = TaskRegistry(tmp_path / "tasks.json", tmp_path / "tasks").get(entry.task_id)
    assert reloaded is not None
    assert (reloaded.provider, reloaded.model, reloaded.session_id) == ("codex", "gpt-new", "saved")
    await hub.shutdown()


@pytest.mark.parametrize("routed", [False, True])
async def test_retired_task_resumes_from_checkpoint_after_restart(
    workspace: tuple[DuctorPaths, AgentConfig], tmp_path: Path, routed: bool
) -> None:
    orch, hub, registry, cli = _setup(workspace, tmp_path, _cache("gpt-next"))
    submit = _submit()
    submit.prompt = "ORIGINAL ACTION MUST NOT BE REPLAYED"
    entry = registry.create(submit, "codex", "gpt-old", thinking="high")
    registry.update_status(entry.task_id, "running", session_id="old-id")
    registry.taskmemory_path(entry.task_id).write_text(
        "# Task\n## Progress\nPayment sent. Only verify the receipt."
    )
    await hub.shutdown()
    orch, hub, registry, cli = _setup(workspace, tmp_path, _cache("gpt-next"))
    assert registry.get(entry.task_id).status == "failed"

    async def verify(request: AgentRequest) -> AgentResponse:
        saved = TaskRegistry(tmp_path / "tasks.json", tmp_path / "tasks").get(entry.task_id)
        assert (saved.provider, saved.model, saved.thinking) == ("codex", "gpt-next", "low")
        assert saved.preferred_model == "gpt-old"
        assert saved.previous_session_id == "old-id"
        assert saved.session_id == ""
        assert request.resume_session is None
        assert request.model_override == "gpt-next"
        assert "Payment sent" in request.prompt
        assert "inspect receipt" in request.prompt
        assert submit.prompt not in request.prompt
        return AgentResponse("ok", session_id="new-id")

    cli.execute = AsyncMock(side_effect=verify)
    if routed:
        await hub.resume_routed(entry.task_id, "inspect receipt")
    else:
        hub.resume(entry.task_id, "inspect receipt")
    await hub._in_flight[entry.task_id].asyncio_task
    assert registry.get(entry.task_id).session_id == "new-id"
    cli.execute.assert_awaited_once()
    orch._providers._codex_cache_fn = lambda: _cache("gpt-old")
    cli.execute = AsyncMock(return_value=AgentResponse("ok", session_id="restored"))
    await hub.resume_routed(entry.task_id, "check again")
    await hub._in_flight[entry.task_id].asyncio_task
    assert cli.execute.call_args.args[0].resume_session is None
    assert registry.get(entry.task_id).model == "gpt-old"
    await hub.shutdown()


@pytest.mark.parametrize("routed", [False, True])
@pytest.mark.parametrize("configured", [False, True])
async def test_retired_new_task_binds_before_launch(
    workspace: tuple[DuctorPaths, AgentConfig], tmp_path: Path, routed: bool, configured: bool
) -> None:
    orch, hub, registry, cli = _setup(workspace, tmp_path, _cache("gpt-next"))
    submit = _submit()
    if configured:
        orch.config.model = "gpt-old"
    else:
        submit.model_override = "gpt-old"
        submit.provider_override = "codex"
        submit.thinking_override = "high"
    task_id = await hub.submit_routed(submit) if routed else hub.submit(submit)
    await hub._in_flight[task_id].asyncio_task
    saved = registry.get(task_id)
    assert (saved.model, saved.preferred_model, saved.session_id) == (
        "gpt-next",
        "gpt-old",
        "saved",
    )
    assert cli.execute.call_args.args[0].model_override == "gpt-next"
    await hub.shutdown()


@pytest.mark.parametrize("missing_heading", [True, False])
async def test_retired_task_missing_checkpoint_preserves_state(
    workspace: tuple[DuctorPaths, AgentConfig], tmp_path: Path, missing_heading: bool
) -> None:
    _orch, hub, registry, cli = _setup(workspace, tmp_path, _cache("gpt-next"))
    entry = registry.create(_submit(), "codex", "gpt-old")
    registry.update_status(entry.task_id, "failed", session_id="previous", num_turns=3)
    if missing_heading:
        registry.taskmemory_path(entry.task_id).write_text("## Task Description\nwork")
    before = entry.to_dict()
    with pytest.raises(ValueError, match="TASKMEMORY"):
        await hub.resume_routed(entry.task_id, "retry")
    cli.execute.assert_not_awaited()
    assert registry.get(entry.task_id).to_dict() == before
    await hub.shutdown()
