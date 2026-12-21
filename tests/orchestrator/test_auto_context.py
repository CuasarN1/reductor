"""Dynamic router/default and per-topic context regression tests."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from ductor_bot.cli.base import CLIConfig
from ductor_bot.cli.codex_cache import CodexModelCache
from ductor_bot.cli.codex_discovery import CodexModelInfo, _parse_model
from ductor_bot.cli.codex_provider import CodexCLI
from ductor_bot.cli.types import AgentResponse
from ductor_bot.config import AgentConfig
from ductor_bot.orchestrator.context_window import resolve_context_window
from ductor_bot.orchestrator.providers import ProviderManager
from ductor_bot.session import SessionKey
from ductor_bot.session.manager import SessionManager


def model(
    name: str, *, default: bool = False, efforts: tuple[str, ...] = ("low", "high")
) -> CodexModelInfo:
    return CodexModelInfo(
        name,
        name,
        "",
        efforts,
        efforts[0],
        default,
        context_window=200_000,
        max_context_window=800_000,
        effective_context_window_percent=95,
    )


def provider(cache: CodexModelCache) -> ProviderManager:
    mgr = ProviderManager(
        AgentConfig(provider="codex", model="provider-default"), codex_cache_fn=lambda: cache
    )
    mgr._available_providers = frozenset({"codex"})
    return mgr


def test_router_disappearing_pin_and_default_change() -> None:
    cache = CodexModelCache(
        datetime.now(UTC).isoformat(), [model("gpt-old", default=True), model("gpt-new")]
    )
    mgr = provider(cache)
    assert mgr.resolve_router_target("codex", ["gpt-gone"], "gpt-old", "low").model == "gpt-old"
    mgr._codex_cache_fn = lambda: CodexModelCache(
        datetime.now(UTC).isoformat(), [model("gpt-new", default=True)]
    )
    assert mgr.resolve_router_target("codex", ["gpt-gone"], "gpt-old", "low").model == "gpt-new"


def test_router_invalid_effort_and_one_candidate() -> None:
    mgr = provider(
        CodexModelCache(datetime.now(UTC).isoformat(), [model("gpt-one", efforts=("medium",))])
    )
    target = mgr.resolve_router_target("codex", [], "provider-default", "xhigh")
    assert target is not None
    assert (target.model, target.reasoning_effort) == ("gpt-one", "medium")
    mgr._codex_cache_fn = lambda: None
    assert mgr.resolve_router_target("codex", [], "provider-default", "low") is None


def test_discovery_context_metadata_and_old_cache() -> None:
    parsed = _parse_model(
        {
            "id": "gpt-test",
            "contextWindow": 200000,
            "maxContextWindow": 800000,
            "effectiveContextWindowPercent": 95,
        }
    )
    assert (
        parsed.context_window,
        parsed.max_context_window,
        parsed.effective_context_window_percent,
    ) == (200000, 800000, 95)
    old = CodexModelCache.from_json(
        {
            "last_updated": "old",
            "models": [
                {
                    "id": "gpt-old",
                    "display_name": "old",
                    "description": "",
                    "supported_efforts": ["low"],
                    "default_effort": "low",
                    "is_default": True,
                }
            ],
        }
    )
    assert old.models[0].context_window is None
    assert (
        CodexModelCache.from_json(
            CodexModelCache(datetime.now(UTC).isoformat(), [parsed]).to_json()
        ).models[0]
        == parsed
    )


def test_context_choices_and_cli_flags() -> None:
    m = model("gpt-test")
    assert resolve_context_window("auto", m) is None
    assert resolve_context_window("max", m) == 800_000
    assert resolve_context_window("300000", m) == 300_000
    with pytest.raises(ValueError, match="between"):
        resolve_context_window("900000", m)
    with pytest.raises(ValueError, match="metadata"):
        resolve_context_window("max", None)
    cli = CodexCLI(CLIConfig(provider="codex", model="gpt-test", context_window=800_000))
    command = cli._build_command("hello")
    assert "model_context_window=800000" in command
    assert "model_auto_compact_token_limit=720000" in command
    assert "model_context_window=800000" in cli._build_resume_command("session", json_output=True)


async def test_context_isolated_and_survives_restart(tmp_path: Path) -> None:
    path = tmp_path / "sessions.json"
    manager = SessionManager(path, AgentConfig(provider="codex", model="gpt-test"))
    a = SessionKey.telegram(-100, 1, 21)
    b = SessionKey.telegram(-100, 2, 21)
    c = SessionKey.telegram(-100, 1, 22)
    await manager.set_context_choice(a, "max")
    await manager.set_context_choice(b, "300000")
    await manager.set_context_choice(c, "auto")
    restarted = SessionManager(path, AgentConfig(provider="codex", model="gpt-test"))
    assert (await restarted.get_active(a)).context_choices == {"21": "max", "22": "auto"}
    assert (await restarted.get_active(b)).context_choices == {"21": "300000"}
    choice, changed = await restarted.prepare_context_choice(a, "codex")
    assert (choice, changed) == ("max", True)
    assert await restarted.prepare_context_choice(a, "codex") == ("max", False)
    assert await restarted.prepare_context_choice(c, "codex") == ("auto", True)


async def test_context_update_affects_next_turn_only(tmp_path: Path) -> None:
    manager = SessionManager(
        tmp_path / "sessions.json", AgentConfig(provider="codex", model="gpt-test")
    )
    key = SessionKey.telegram(111, 7, 111)
    session, _ = await manager.resolve_session(key, provider="codex", model="gpt-test")
    session.session_id = "original-codex-session"
    await manager.update_session(session)
    assert await manager.prepare_context_choice(key, "codex") == ("auto", False)
    await manager.set_context_choice(key, "max")
    assert session.session_id == "original-codex-session"  # prepared request snapshot
    assert await manager.prepare_context_choice(key, "codex") == ("max", True)
    assert (await manager.get_active(key)).session_id == ""
    assert await manager.prepare_context_choice(key, "codex") == ("max", False)


def test_task_context_survives_registry_roundtrip() -> None:
    from ductor_bot.tasks.models import TaskEntry

    entry = TaskEntry(
        task_id="task",
        chat_id=1,
        parent_agent="main",
        name="task",
        prompt_preview="prompt",
        provider="codex",
        model="gpt-test",
        status="done",
        context_window=800_000,
        context_signature="gpt-test:800000",
        inherit_context=True,
    )
    restored = TaskEntry.from_dict(entry.to_dict())
    assert restored.context_window == 800_000
    assert restored.context_signature == "gpt-test:800000"
    assert restored.inherit_context
    legacy = entry.to_dict()
    del legacy["context_window"]
    assert TaskEntry.from_dict(legacy).context_window is None
    del legacy["context_signature"]
    assert TaskEntry.from_dict(legacy).context_signature == ""


def test_recommended_model_used_when_default_missing() -> None:
    recommended = CodexModelInfo(
        "gpt-recommended",
        "recommended",
        "",
        ("low",),
        "low",
        False,
        is_recommended=True,
    )
    mgr = provider(
        CodexModelCache(datetime.now(UTC).isoformat(), [model("gpt-other"), recommended])
    )
    assert mgr.default_model_for_provider("codex") == "gpt-recommended"
    target = mgr.resolve_router_target("codex", [], "provider-default", "low")
    assert target is not None
    assert target.model == "gpt-recommended"


def test_automatic_execution_default_tracks_discovery() -> None:
    from ductor_bot.cli.param_resolver import resolve_cli_config

    config = AgentConfig(provider="codex", model="provider-default")
    first = CodexModelCache(
        datetime.now(UTC).isoformat(), [model("gpt-first", default=True), model("gpt-second")]
    )
    second = CodexModelCache(datetime.now(UTC).isoformat(), [model("gpt-second", default=True)])
    assert resolve_cli_config(config, first).model == "gpt-first"
    assert resolve_cli_config(config, second).model == "gpt-second"
    mgr = provider(second)
    assert mgr.resolve_runtime_target("provider-default") == ("gpt-second", "codex")
    assert mgr.resolve_runtime_target("auto") == ("auto", "gemini")


def test_router_does_not_call_hardcoded_fallback_inventory() -> None:
    from ductor_bot.cli.codex_cache import _FALLBACK_CODEX_MODELS

    cache = CodexModelCache(datetime.now(UTC).isoformat(), list(_FALLBACK_CODEX_MODELS))
    assert cache.is_hardcoded_fallback
    assert provider(cache).resolve_router_target("codex", [], "provider-default", "low") is None


async def test_missing_pinned_resume_selects_verified_replacement(orch: object) -> None:
    from ductor_bot.model_policy import SelectedModelTarget
    from ductor_bot.orchestrator.core import Orchestrator

    assert isinstance(orch, Orchestrator)
    orch._providers._available_providers = frozenset({"codex"})
    orch._providers._codex_cache_fn = lambda: CodexModelCache(
        datetime.now(UTC).isoformat(), [model("gpt-new")]
    )
    selected = await orch.resolve_policy_execution_target(
        SessionKey.telegram(111, 1, 111),
        "continue",
        session_target=SelectedModelTarget("gpt-gone", "codex"),
    )
    assert (selected.model, selected.preferred_model) == ("gpt-new", "gpt-gone")


def test_unverified_fallback_excluded_from_all_automatic_inventory() -> None:
    from ductor_bot.cli.codex_cache import _FALLBACK_CODEX_MODELS

    mgr = provider(CodexModelCache(datetime.now(UTC).isoformat(), list(_FALLBACK_CODEX_MODELS)))
    assert mgr.available_models() == ()
    assert mgr.default_model_for_provider("codex") == ""
    assert not mgr.has_verified_inventory("codex")
    assert mgr.resolve_router_target("codex", [], "provider-default", "low") is None


def test_automatic_execution_never_uses_hardcoded_fallback(orch: object) -> None:
    from ductor_bot.cli.codex_cache import _FALLBACK_CODEX_MODELS
    from ductor_bot.orchestrator.core import Orchestrator

    assert isinstance(orch, Orchestrator)
    orch._config.provider = "codex"
    orch._config.model = "provider-default"
    orch._providers._available_providers = frozenset({"codex"})
    orch._providers._codex_cache_fn = lambda: CodexModelCache(
        datetime.now(UTC).isoformat(), list(_FALLBACK_CODEX_MODELS)
    )
    assert orch.automatic_default_target(SessionKey.telegram(111, 1, 111)) is None


async def test_context_menu_warns_and_auto_works_without_metadata(orch: object) -> None:
    from unittest.mock import MagicMock

    from ductor_bot.orchestrator.commands import cmd_context
    from ductor_bot.orchestrator.core import Orchestrator

    assert isinstance(orch, Orchestrator)
    key = SessionKey.telegram(111, 7, 111)
    await orch._sessions.resolve_session(key, provider="codex", model="gpt-test")
    observer = MagicMock()
    observer.get_cache.return_value = CodexModelCache(
        datetime.now(UTC).isoformat(), [model("gpt-test")]
    )
    orch._observers.codex_cache_obs = observer
    status = await cmd_context(orch, key, "/context")
    assert "new Codex conversation" in status.text
    assert status.buttons is not None
    assert [button.callback_data for button in status.buttons.rows[0]] == ["cx:auto", "cx:max"]
    updated = await cmd_context(orch, key, "/context max")
    assert "new Codex conversation" in updated.text
    observer.get_cache.return_value = None
    reset = await cmd_context(orch, key, "/context auto")
    assert "new Codex conversation" in reset.text
    assert (await orch._sessions.get_active(key)).context_choices["111"] == "auto"


async def test_stale_context_reconciles_for_task_routing(orch: object) -> None:
    from unittest.mock import MagicMock

    from ductor_bot.orchestrator.core import Orchestrator
    from ductor_bot.tasks.models import TaskSubmit

    assert isinstance(orch, Orchestrator)
    key = SessionKey.telegram(111, 7, 111)
    await orch._sessions.resolve_session(key, provider="codex", model="gpt-test")
    await orch._sessions.set_context_choice(key, "800000")
    observer = MagicMock()
    observer.get_cache.return_value = CodexModelCache(
        datetime.now(UTC).isoformat(),
        [
            CodexModelInfo(
                "gpt-test",
                "test",
                "",
                ("low",),
                "low",
                True,
                context_window=100_000,
                max_context_window=200_000,
            )
        ],
    )
    orch._observers.codex_cache_obs = observer
    orch._providers._available_providers = frozenset({"codex"})
    orch._providers._codex_cache_fn = observer.get_cache
    submit = TaskSubmit(
        111, "prompt", 0, 7, "main", user_id=111, model_override="gpt-test", inherit_context=True
    )
    await orch.route_task_submit(submit, None)
    assert submit.context_window is None
    assert (await orch._sessions.get_active(key)).context_choices["111"] == "auto"


async def test_stale_context_reconciles_on_named_followup(orch: object) -> None:
    from unittest.mock import MagicMock

    from ductor_bot.cli.types import AgentResponse
    from ductor_bot.orchestrator.core import Orchestrator
    from ductor_bot.orchestrator.flows import named_session_flow

    assert isinstance(orch, Orchestrator)
    key = SessionKey.telegram(111, 7, 111)
    await orch._sessions.resolve_session(key, provider="codex", model="gpt-test")
    await orch._sessions.set_context_choice(key, "800000")
    observer = MagicMock()
    observer.get_cache.return_value = CodexModelCache(
        datetime.now(UTC).isoformat(),
        [
            CodexModelInfo(
                "gpt-test",
                "test",
                "",
                ("low",),
                "low",
                True,
                context_window=100_000,
                max_context_window=200_000,
            )
        ],
    )
    orch._observers.codex_cache_obs = observer
    orch._providers._available_providers = frozenset({"codex"})
    orch._providers._codex_cache_fn = observer.get_cache
    named = orch._named_sessions.create(111, "codex", "gpt-test", "first", user_id=111)
    named.status = "idle"
    named.session_id = "old-session"
    named.context_window = 800_000
    orch._cli_service.execute.return_value = AgentResponse(result="ok", session_id="new-session")
    result = await named_session_flow(orch, key, named.name, "follow up")
    assert "ok" in result.text
    request = orch._cli_service.execute.call_args.args[0]
    assert request.context_window_override is None
    assert request.resume_session is None
    assert (await orch._sessions.get_active(key)).context_choices["111"] == "auto"


def test_oneshot_automatic_rejects_hardcoded_fallback() -> None:
    from ductor_bot.cli.codex_cache import _FALLBACK_CODEX_MODELS
    from ductor_bot.cli.param_resolver import resolve_cli_config
    from ductor_bot.errors import DuctorError

    config = AgentConfig(provider="codex", model="provider-default")
    with pytest.raises(DuctorError, match="verified Codex"):
        resolve_cli_config(
            config, CodexModelCache(datetime.now(UTC).isoformat(), list(_FALLBACK_CODEX_MODELS))
        )
    explicit = AgentConfig(provider="codex", model="gpt-5.5")
    assert (
        resolve_cli_config(
            explicit, CodexModelCache(datetime.now(UTC).isoformat(), list(_FALLBACK_CODEX_MODELS))
        ).model
        == "gpt-5.5"
    )


async def test_explicit_gemini_auto_survives_ordinary_flow_and_reload(orch: object) -> None:
    from ductor_bot.orchestrator.core import Orchestrator
    from ductor_bot.orchestrator.flows import _prepare_normal

    assert isinstance(orch, Orchestrator)
    orch._config.provider = "gemini"
    orch._config.model = "auto"
    orch._providers._available_providers = frozenset({"gemini"})
    orch._on_config_hot_reload(orch._config, {"provider": "gemini", "model": "auto"})
    assert orch.resolve_runtime_target("auto") == ("auto", "gemini")
    request, _session = await _prepare_normal(orch, SessionKey.telegram(111, 1, 111), "hello")
    assert (request.provider_override, request.model_override) == ("gemini", "auto")


async def test_model_command_explicit_gemini_auto_from_semantic_default(orch: object) -> None:
    from unittest.mock import AsyncMock

    from ductor_bot.orchestrator.core import Orchestrator
    from ductor_bot.orchestrator.selectors.model_selector import switch_model

    assert isinstance(orch, Orchestrator)
    orch._config.model = "provider-default"
    orch._process_registry.kill_by_chat_topic = AsyncMock(return_value=0)
    result = await switch_model(orch, SessionKey.telegram(111), "auto")
    assert "gemini" in result.lower()
    assert orch._config.model == "auto"
    assert orch._config.provider == "gemini"


async def test_stale_numeric_reconciles_on_ordinary_turn(orch: object) -> None:
    from unittest.mock import MagicMock

    from ductor_bot.orchestrator.core import Orchestrator
    from ductor_bot.orchestrator.flows import _prepare_normal

    assert isinstance(orch, Orchestrator)
    key = SessionKey.telegram(111, 1, 111)
    orch._config.provider = "codex"
    orch._config.model = "provider-default"
    session, _ = await orch._sessions.resolve_session(key, provider="codex", model="gpt-test")
    session.session_id = "old-session"
    await orch._sessions.update_session(session)
    await orch._sessions.set_context_choice(key, "800000")
    session = await orch._sessions.get_active(key)
    assert session is not None
    session.applied_context["codex"] = "800000"
    await orch._sessions._save({key.storage_key: session})
    observer = MagicMock()
    observer.get_cache.return_value = CodexModelCache(
        datetime.now(UTC).isoformat(),
        [
            CodexModelInfo(
                "gpt-test",
                "test",
                "",
                ("medium",),
                "medium",
                True,
                context_window=100_000,
                max_context_window=200_000,
            )
        ],
    )
    orch._observers.codex_cache_obs = observer
    orch._providers._available_providers = frozenset({"codex"})
    orch._providers._codex_cache_fn = observer.get_cache
    request, _session = await _prepare_normal(orch, key, "continue")
    assert request.context_window_override is None
    assert request.resume_session is None
    assert (await orch._sessions.get_active(key)).context_choices["111"] == "auto"


async def test_max_choice_tracks_shrinking_maximum(orch: object) -> None:
    from unittest.mock import MagicMock

    from ductor_bot.orchestrator.core import Orchestrator

    assert isinstance(orch, Orchestrator)
    key = SessionKey.telegram(111, 1, 111)
    await orch._sessions.set_context_choice(key, "max")
    observer = MagicMock()
    observer.get_cache.return_value = CodexModelCache(
        datetime.now(UTC).isoformat(),
        [
            CodexModelInfo(
                "gpt-test",
                "test",
                "",
                ("low",),
                "low",
                True,
                context_window=100_000,
                max_context_window=200_000,
            )
        ],
    )
    orch._observers.codex_cache_obs = observer
    assert await orch.topic_context_window(key, "codex", "gpt-test") == 200_000


async def test_pinned_codex_history_survives_unverified_refresh(orch: object) -> None:
    from ductor_bot.cli.codex_cache import _FALLBACK_CODEX_MODELS
    from ductor_bot.orchestrator.core import Orchestrator
    from ductor_bot.orchestrator.flows import _prepare_normal

    assert isinstance(orch, Orchestrator)
    key = SessionKey.telegram(111, 1, 111)
    orch._config.provider = "codex"
    orch._config.model = "provider-default"
    session, _ = await orch._sessions.resolve_session(key, provider="codex", model="gpt-previous")
    session.session_id = "resume-me"
    await orch._sessions.update_session(session)
    orch._providers._available_providers = frozenset({"codex", "claude"})
    orch._providers._codex_cache_fn = lambda: CodexModelCache(
        datetime.now(UTC).isoformat(), list(_FALLBACK_CODEX_MODELS)
    )
    request, _session = await _prepare_normal(orch, key, "continue")
    assert (request.provider_override, request.model_override) == ("codex", "gpt-previous")
    assert request.resume_session == "resume-me"


async def test_context_warning_localized_in_every_locale(orch: object) -> None:
    from unittest.mock import MagicMock

    from ductor_bot.i18n import LANGUAGES, init, t
    from ductor_bot.orchestrator.commands import cmd_context
    from ductor_bot.orchestrator.core import Orchestrator

    assert isinstance(orch, Orchestrator)
    key = SessionKey.telegram(111, 1, 111)
    await orch._sessions.resolve_session(key, provider="codex", model="gpt-test")
    observer = MagicMock()
    observer.get_cache.return_value = CodexModelCache(
        datetime.now(UTC).isoformat(), [model("gpt-test")]
    )
    orch._observers.codex_cache_obs = observer
    try:
        for lang in LANGUAGES:
            init(lang)
            warning = t("context.continuity_warning")
            assert warning
            assert warning in (await cmd_context(orch, key, "/context")).text
            assert warning in (await cmd_context(orch, key, "/context max")).text
    finally:
        init("en")


async def test_stale_context_reconciles_on_task_resume_route(orch: object) -> None:
    from unittest.mock import MagicMock

    from ductor_bot.model_policy import SelectedModelTarget
    from ductor_bot.orchestrator.core import Orchestrator
    from ductor_bot.tasks.models import TaskSubmit

    assert isinstance(orch, Orchestrator)
    key = SessionKey.telegram(111, 7, 111)
    await orch._sessions.set_context_choice(key, "800000")
    observer = MagicMock()
    observer.get_cache.return_value = CodexModelCache(
        datetime.now(UTC).isoformat(),
        [
            CodexModelInfo(
                "gpt-test",
                "test",
                "",
                ("medium",),
                "medium",
                True,
                context_window=100_000,
                max_context_window=200_000,
            )
        ],
    )
    orch._observers.codex_cache_obs = observer
    orch._providers._available_providers = frozenset({"codex"})
    orch._providers._codex_cache_fn = observer.get_cache
    submit = TaskSubmit(111, "continue", 0, 7, "main", user_id=111, inherit_context=True)
    target = await orch.route_task_submit(submit, SelectedModelTarget("gpt-test", "codex"))
    assert target.model == "gpt-test"
    assert submit.context_window is None
    assert (await orch._sessions.get_active(key)).context_choices["111"] == "auto"


def test_explicit_config_pin_uses_verified_replacement(orch: object) -> None:
    from ductor_bot.orchestrator.core import Orchestrator

    assert isinstance(orch, Orchestrator)
    orch._config.provider = "codex"
    orch._config.model = "gpt-pinned"
    orch._providers._available_providers = frozenset({"codex", "claude"})
    orch._providers._codex_cache_fn = lambda: CodexModelCache(
        datetime.now(UTC).isoformat(), [model("gpt-new")]
    )
    selected = orch.automatic_default_target(SessionKey.telegram(111, 1, 111))
    assert selected is not None
    assert (selected.model, selected.preferred_model) == ("gpt-new", "gpt-pinned")


async def test_infrastructure_task_does_not_inherit_topic_context(orch: object) -> None:
    from unittest.mock import MagicMock

    from ductor_bot.orchestrator.core import Orchestrator
    from ductor_bot.tasks.models import TaskSubmit

    assert isinstance(orch, Orchestrator)
    key = SessionKey.telegram(111, 7, 111)
    await orch._sessions.set_context_choice(key, "max")
    observer = MagicMock()
    observer.get_cache.return_value = CodexModelCache(
        datetime.now(UTC).isoformat(), [model("gpt-test")]
    )
    orch._observers.codex_cache_obs = observer
    orch._providers._available_providers = frozenset({"codex"})
    orch._providers._codex_cache_fn = observer.get_cache
    submit = TaskSubmit(
        111,
        "cron prompt",
        0,
        7,
        "main",
        user_id=111,
        model_override="gpt-test",
        inherit_context=False,
    )
    await orch.route_task_submit(submit, None)
    assert submit.context_window is None
    assert (await orch._sessions.get_active(key)).context_choices["111"] == "max"


@pytest.mark.parametrize("router_enabled", [False, True])
async def test_explicit_pin_only_replaced_on_verified_absence(
    orch: object, router_enabled: bool
) -> None:
    from ductor_bot.config import ModelRouterConfig
    from ductor_bot.orchestrator.core import Orchestrator

    assert isinstance(orch, Orchestrator)
    orch._config.provider = "codex"
    orch._config.model = "gpt-pinned"
    orch._config.model_policy.router = ModelRouterConfig(enabled=router_enabled)
    orch._providers._available_providers = frozenset({"codex"})
    orch._providers._codex_cache_fn = lambda: CodexModelCache(
        datetime.now(UTC).isoformat(), [model("gpt-new", efforts=("low",))]
    )
    key = SessionKey.telegram(111, 1, 111)
    selected = await orch.select_execution_target(key, "continue")
    assert selected is not None
    assert selected.model == "gpt-new"
    orch._providers._codex_cache_fn = lambda: None
    selected = await orch.select_execution_target(key, "continue")
    assert selected is not None
    assert selected.model == "gpt-pinned"


async def test_effective_max_refresh_splits_and_persists(orch: object) -> None:
    from unittest.mock import MagicMock

    from ductor_bot.orchestrator.core import Orchestrator
    from ductor_bot.orchestrator.flows import _prepare_normal

    assert isinstance(orch, Orchestrator)
    key = SessionKey.telegram(111, 1, 111)
    orch._config.provider = "codex"
    orch._config.model = "provider-default"
    observer = MagicMock()
    observer.get_cache.return_value = CodexModelCache(
        datetime.now(UTC).isoformat(), [model("gpt-test", default=True)]
    )
    orch._observers.codex_cache_obs = observer
    orch._providers._available_providers = frozenset({"codex"})
    orch._providers._codex_cache_fn = observer.get_cache
    await orch._sessions.set_context_choice(key, "max")
    first, _ = await _prepare_normal(orch, key, "first")
    assert first.context_window_override == 800_000
    session = await orch._sessions.get_active(key)
    assert session is not None
    session.session_id = "old-codex-id"
    await orch._sessions.update_session(session)
    observer.get_cache.return_value = CodexModelCache(
        datetime.now(UTC).isoformat(),
        [
            CodexModelInfo(
                "gpt-test",
                "test",
                "",
                ("low",),
                "low",
                True,
                context_window=200_000,
                max_context_window=300_000,
            )
        ],
    )
    second, _ = await _prepare_normal(orch, key, "second")
    assert second.context_window_override == 300_000
    assert second.resume_session is None
    saved = await orch._sessions.get_active(key)
    assert saved is not None
    assert saved.applied_context_effective["codex"] == "gpt-test:300000"
    saved.session_id = "new-codex-id"
    await orch._sessions.update_session(saved)
    third, _ = await _prepare_normal(orch, key, "third")
    assert third.resume_session == "new-codex-id"


async def test_legacy_applied_max_without_effective_size_splits(tmp_path: Path) -> None:
    manager = SessionManager(tmp_path / "sessions.json", AgentConfig(provider="codex"))
    key = SessionKey.telegram(111, 1, 111)
    await manager.set_context_choice(key, "max")
    session = await manager.get_active(key)
    assert session is not None
    session.applied_context["codex"] = "max"
    session.session_id = "old"
    await manager.update_session(session)
    restarted = SessionManager(tmp_path / "sessions.json", AgentConfig(provider="codex"))
    _choice, changed = await restarted.prepare_context_choice(key, "codex", "gpt-test:300000")
    assert changed
    assert (await restarted.get_active(key)).session_id == ""


def test_named_effective_context_refresh_and_restart(tmp_path: Path) -> None:
    from ductor_bot.session.named import NamedSessionRegistry

    path = tmp_path / "named.json"
    registry = NamedSessionRegistry(path)
    named = registry.create(111, "codex", "gpt-test", "prompt")
    assert registry.set_context_window(111, named.name, 800_000, "gpt-test:800000")
    named.session_id = "old"
    registry._persist()
    restarted = NamedSessionRegistry(path)
    recovered = restarted.get(111, named.name)
    assert recovered is not None
    assert recovered.context_signature == "gpt-test:800000"
    assert restarted.set_context_window(111, named.name, 300_000, "gpt-test:300000")
    assert recovered.session_id == ""


async def test_auto_default_change_splits_after_restart(tmp_path: Path) -> None:
    path = tmp_path / "sessions.json"
    key = SessionKey.telegram(111, 1, 111)
    manager = SessionManager(path, AgentConfig(provider="codex"))
    await manager.set_context_choice(key, "auto")
    await manager.prepare_context_choice(key, "codex", "gpt-test:200000")
    current = await manager.get_active(key)
    assert current is not None
    current.session_id = "old"
    await manager.update_session(current)
    restarted = SessionManager(path, AgentConfig(provider="codex"))
    _choice, changed = await restarted.prepare_context_choice(key, "codex", "gpt-test:150000")
    assert changed
    assert (await restarted.get_active(key)).session_id == ""


async def test_manual_topic_pin_before_first_turn_survives_disappearance(orch: object) -> None:
    from unittest.mock import AsyncMock, MagicMock

    from ductor_bot.orchestrator.core import Orchestrator
    from ductor_bot.orchestrator.flows import _prepare_normal, normal
    from ductor_bot.orchestrator.selectors.model_selector import switch_model

    assert isinstance(orch, Orchestrator)
    orch._config.provider = "codex"
    orch._config.model = "provider-default"
    key = SessionKey.telegram(111, 7, 111)
    observer = MagicMock()
    observer.get_cache.return_value = CodexModelCache(
        datetime.now(UTC).isoformat(), [model("gpt-manual"), model("gpt-new", default=True)]
    )
    orch._observers.codex_cache_obs = observer
    orch._providers._available_providers = frozenset({"codex"})
    orch._providers._codex_cache_fn = observer.get_cache
    assert "gpt-manual" in await switch_model(orch, key, "gpt-manual")
    saved = await orch._sessions.get_active(key)
    assert saved is not None
    assert saved.model_origin == "manual"
    first, _ = await _prepare_normal(orch, key, "first")
    assert first.model_override == "gpt-manual"
    saved = await orch._sessions.get_active(key)
    assert saved is not None
    saved.session_id = "manual-history"
    await orch._sessions.update_session(saved)
    observer.get_cache.return_value = CodexModelCache(
        datetime.now(UTC).isoformat(), [model("gpt-new", default=True)]
    )
    execute = AsyncMock(return_value=AgentResponse(result="ok", session_id="new-history"))
    object.__setattr__(orch._cli_service, "execute", execute)
    response = await normal(orch, key, "continue")
    assert "gpt-manual" in response.text
    assert "gpt-new" in response.text
    assert execute.call_args.args[0].resume_session is None
    saved = await orch._sessions.get_active(key)
    assert saved is not None
    assert saved.model == "gpt-new"
    assert saved.previous_binding["session_id"] == "manual-history"
    assert saved.session_id == "new-history"
    observer.get_cache.return_value = None
    retry, _ = await _prepare_normal(orch, key, "retry")
    assert retry.model_override == "gpt-new"
    assert retry.resume_session == "new-history"
    assert not retry.model_notice
    observer.get_cache.return_value = CodexModelCache(
        datetime.now(UTC).isoformat(), [model("gpt-manual"), model("gpt-new", default=True)]
    )
    resumed, _ = await _prepare_normal(orch, key, "resumed")
    assert resumed.model_override == "gpt-manual"
    assert resumed.resume_session is None
    assert "gpt-new" in await switch_model(orch, key, "provider-default")
    automatic = await orch._sessions.get_active(key)
    assert automatic is not None
    assert automatic.model_origin == "automatic"
    next_request, _ = await _prepare_normal(orch, key, "automatic")
    assert next_request.model_override == "gpt-new"


async def test_legacy_concrete_session_is_conservative_pin(tmp_path: Path) -> None:
    path = tmp_path / "sessions.json"
    manager = SessionManager(path, AgentConfig(provider="codex", model="provider-default"))
    key = SessionKey.telegram(111, 7, 111)
    await manager.resolve_session(key, provider="codex", model="gpt-old")
    session = await manager.get_active(key)
    assert session is not None
    raw = session.__dict__.copy()
    raw.pop("model_origin", None)
    from ductor_bot.session.manager import SessionData

    migrated = SessionData(**raw)
    assert migrated.model_origin == "legacy"


async def test_manual_origin_survives_restart_and_config_reload(orch: object) -> None:
    from unittest.mock import MagicMock

    from ductor_bot.orchestrator.core import Orchestrator
    from ductor_bot.orchestrator.flows import _prepare_normal
    from ductor_bot.orchestrator.selectors.model_selector import switch_model

    assert isinstance(orch, Orchestrator)
    orch._config.provider = "codex"
    orch._config.model = "provider-default"
    key = SessionKey.telegram(111, 7, 111)
    observer = MagicMock()
    observer.get_cache.return_value = CodexModelCache(
        datetime.now(UTC).isoformat(), [model("gpt-manual"), model("gpt-new", default=True)]
    )
    orch._observers.codex_cache_obs = observer
    orch._providers._available_providers = frozenset({"codex"})
    orch._providers._codex_cache_fn = observer.get_cache
    await switch_model(orch, key, "gpt-manual")
    orch._sessions = SessionManager(orch._sessions._path, orch._config)
    orch._config.model = "gpt-new"
    request, _ = await _prepare_normal(orch, key, "continue")
    assert request.model_override == "gpt-manual"
    assert (await orch._sessions.get_active(key)).model_origin == "manual"


async def test_config_reload_explicit_missing_pin_is_localized(orch: object) -> None:
    from unittest.mock import MagicMock

    from ductor_bot.orchestrator.core import Orchestrator
    from ductor_bot.orchestrator.flows import normal

    assert isinstance(orch, Orchestrator)
    orch._config.provider = "codex"
    orch._config.model = "provider-default"
    key = SessionKey.telegram(111, 7, 111)
    observer = MagicMock()
    observer.get_cache.return_value = CodexModelCache(
        datetime.now(UTC).isoformat(), [model("gpt-new", default=True)]
    )
    orch._observers.codex_cache_obs = observer
    orch._providers._available_providers = frozenset({"codex"})
    orch._providers._codex_cache_fn = observer.get_cache
    orch._config.model = "gpt-missing"
    orch._cli_service.execute = AsyncMock(return_value=AgentResponse(result="ok"))
    response = await normal(orch, key, "first")
    assert "gpt-missing" in response.text
    assert "gpt-new" in response.text
    assert (await orch._sessions.get_active(key)).preferred_model == "gpt-missing"


async def test_saved_pin_policy_denial_uses_permitted_target_without_classification(
    orch: object,
) -> None:
    from unittest.mock import MagicMock

    from ductor_bot.config import ModelPolicyConfig, ModelPolicyRule, ModelRouterConfig
    from ductor_bot.orchestrator.core import Orchestrator
    from ductor_bot.orchestrator.flows import normal
    from ductor_bot.orchestrator.selectors.model_selector import switch_model

    assert isinstance(orch, Orchestrator)
    orch._config.provider = "codex"
    orch._config.model = "provider-default"
    key = SessionKey.telegram(111, 7, 111)
    observer = MagicMock()
    observer.get_cache.return_value = CodexModelCache(
        datetime.now(UTC).isoformat(), [model("gpt-manual"), model("gpt-new", default=True)]
    )
    orch._observers.codex_cache_obs = observer
    orch._providers._available_providers = frozenset({"codex"})
    orch._providers._codex_cache_fn = observer.get_cache
    await switch_model(orch, key, "gpt-manual")
    orch._config.model_policy = ModelPolicyConfig(
        enabled=True,
        router=ModelRouterConfig(enabled=True),
        default=ModelPolicyRule(allowed_models=["gpt-new"], allow_model_switch=False),
    )
    orch._cli_service.execute = AsyncMock(return_value=AgentResponse(result="ok"))
    orch._cli_service.execute_router = AsyncMock()
    response = await normal(orch, key, "continue")
    orch._cli_service.execute_router.assert_not_awaited()
    orch._cli_service.execute.assert_awaited_once()
    request = orch._cli_service.execute.await_args.args[0]
    assert request.model_override == "gpt-new"
    assert request.resume_session is None
    assert "gpt-manual" in response.text
    saved = await orch._sessions.get_active(key)
    assert saved is not None
    assert saved.model == "gpt-new"
    assert saved.model_origin == "automatic"


async def test_router_target_records_policy_origin_and_stays_pinned(orch: object) -> None:
    from unittest.mock import MagicMock

    from ductor_bot.config import ModelRouterConfig
    from ductor_bot.orchestrator.core import Orchestrator
    from ductor_bot.orchestrator.flows import _prepare_normal, normal

    assert isinstance(orch, Orchestrator)
    orch._config.provider = "codex"
    orch._config.model = "provider-default"
    orch._config.model_policy.router = ModelRouterConfig(enabled=True)
    key = SessionKey.telegram(111, 7, 111)
    observer = MagicMock()
    observer.get_cache.return_value = CodexModelCache(
        datetime.now(UTC).isoformat(), [model("gpt-policy", default=True, efforts=("low",))]
    )
    orch._observers.codex_cache_obs = observer
    orch._providers._available_providers = frozenset({"codex"})
    orch._providers._codex_cache_fn = observer.get_cache
    first, _ = await _prepare_normal(orch, key, "first")
    assert first.model_override == "gpt-policy"
    saved = await orch._sessions.get_active(key)
    assert saved is not None
    assert saved.model_origin == "policy"
    observer.get_cache.return_value = CodexModelCache(
        datetime.now(UTC).isoformat(), [model("gpt-new", default=True)]
    )
    orch._cli_service.execute = AsyncMock(return_value=AgentResponse(result="ok"))
    unavailable = await normal(orch, key, "next")
    assert "gpt-policy" in unavailable.text
    assert (await orch._sessions.get_active(key)).preferred_model == "gpt-policy"


def test_legacy_semantic_selector_migrates_to_automatic() -> None:
    from ductor_bot.session.manager import SessionData

    session = SessionData(chat_id=1, provider="codex", model="provider-default")
    assert session.model_origin == "automatic"


@pytest.mark.parametrize("expiry", ["idle", "messages", "daily"])
@pytest.mark.parametrize("new_id", [None, "fresh-cli-id"])
async def test_manual_origin_survives_lifecycle_expiry_and_next_turn(
    orch: object, expiry: str, new_id: str | None
) -> None:
    from datetime import UTC, datetime, timedelta
    from unittest.mock import AsyncMock, MagicMock

    from ductor_bot.cli.types import AgentResponse
    from ductor_bot.orchestrator.core import Orchestrator
    from ductor_bot.orchestrator.flows import normal

    assert isinstance(orch, Orchestrator)
    orch._config.provider = "codex"
    orch._config.model = "provider-default"
    orch._config.idle_timeout_minutes = 0
    key = SessionKey.telegram(111, 7, 111)
    observer = MagicMock()
    observer.get_cache.return_value = CodexModelCache(
        datetime.now(UTC).isoformat(), [model("gpt-manual"), model("gpt-new", default=True)]
    )
    orch._observers.codex_cache_obs = observer
    orch._providers._available_providers = frozenset({"codex"})
    orch._providers._codex_cache_fn = observer.get_cache
    session, _ = await orch._sessions.resolve_session(
        key, provider="codex", model="gpt-manual", model_origin="manual"
    )
    session.session_id = "stale-cli-id"
    if expiry == "idle":
        orch._config.idle_timeout_minutes = 1
        session.last_active = (datetime.now(UTC) - timedelta(minutes=3)).isoformat()
    elif expiry == "messages":
        orch._config.max_session_messages = 1
        session.message_count = 1
    else:
        orch._config.daily_reset_enabled = True
        orch._config.daily_reset_hour = 0
        orch._config.user_timezone = "UTC"
        session.last_active = (datetime.now(UTC) - timedelta(days=2)).isoformat()
    await orch._sessions._save({key.storage_key: session})
    execute = AsyncMock(
        side_effect=[
            AgentResponse(result="ok", session_id=new_id),
            AgentResponse(result="ok again", session_id=new_id),
            AgentResponse(result="replacement", session_id="new-history"),
        ]
    )
    object.__setattr__(orch._cli_service, "execute", execute)
    await normal(orch, key, "first")
    after_first = await orch._sessions.get_active(key)
    assert after_first is not None
    assert after_first.model_origin == "manual"
    assert after_first.model == "gpt-manual"
    assert execute.call_args_list[0][0][0].resume_session is None
    await normal(orch, key, "second")
    assert execute.call_args_list[1][0][0].model_override == "gpt-manual"
    assert (await orch._sessions.get_active(key)).model_origin == "manual"
    observer.get_cache.return_value = CodexModelCache(
        datetime.now(UTC).isoformat(), [model("gpt-new", default=True)]
    )
    unavailable = await normal(orch, key, "third")
    assert "gpt-manual" in unavailable.text
    assert execute.call_count == 3
    assert execute.call_args.args[0].resume_session is None
    observer.get_cache.return_value = CodexModelCache(
        datetime.now(UTC).isoformat(), [model("gpt-manual"), model("gpt-new", default=True)]
    )
    from ductor_bot.orchestrator.flows import _prepare_normal

    retry, _ = await _prepare_normal(orch, key, "fourth")
    assert retry.model_override == "gpt-manual"


@pytest.mark.parametrize(
    "origin", ["manual", "configured", "policy", "infrastructure", "legacy", "automatic"]
)
async def test_same_target_recreation_preserves_every_origin(tmp_path: Path, origin: str) -> None:
    from datetime import UTC, datetime, timedelta

    config = AgentConfig(provider="codex", model="provider-default", idle_timeout_minutes=1)
    manager = SessionManager(tmp_path / "sessions.json", config)
    key = SessionKey.telegram(111, 7, 111)
    session, _ = await manager.resolve_session(
        key, provider="codex", model="gpt-manual", model_origin=origin
    )
    session.session_id = "old"
    session.last_active = (datetime.now(UTC) - timedelta(minutes=3)).isoformat()
    await manager._save({key.storage_key: session})
    restarted = SessionManager(tmp_path / "sessions.json", config)
    fresh, created = await restarted.resolve_session(key, provider="codex", model="gpt-manual")
    assert created
    assert fresh.model_origin == origin
    assert fresh.session_id == ""
    fresh.session_id = "new-id"
    await restarted._save({key.storage_key: fresh})
    forced = await restarted.reset_session(key, provider="codex", model="gpt-manual")
    assert forced.model_origin == origin
    assert forced.session_id == ""
    forced.session_id = "other-id"
    await restarted._save({key.storage_key: forced})
    provider_reset = await restarted.reset_provider_session(key, "codex", "gpt-manual")
    assert provider_reset.model_origin == origin
    assert provider_reset.session_id == ""


@pytest.mark.parametrize("recover", [False, True])
async def test_manual_origin_survives_error_and_recovery(orch: object, recover: bool) -> None:
    from unittest.mock import AsyncMock, MagicMock

    from ductor_bot.cli.types import AgentResponse
    from ductor_bot.orchestrator.core import Orchestrator
    from ductor_bot.orchestrator.flows import normal

    assert isinstance(orch, Orchestrator)
    orch._config.provider = "codex"
    orch._config.model = "provider-default"
    key = SessionKey.telegram(111, 7, 111)
    observer = MagicMock()
    observer.get_cache.return_value = CodexModelCache(
        datetime.now(UTC).isoformat(), [model("gpt-manual"), model("gpt-new", default=True)]
    )
    orch._observers.codex_cache_obs = observer
    orch._providers._available_providers = frozenset({"codex"})
    orch._providers._codex_cache_fn = observer.get_cache
    session, _ = await orch._sessions.resolve_session(
        key, provider="codex", model="gpt-manual", model_origin="manual"
    )
    session.session_id = "old-cli-id"
    await orch._sessions.update_session(session)
    first_error = AgentResponse(
        result="killed" if recover else "ordinary error",
        is_error=True,
        returncode=-9 if recover else 1,
    )
    execute = AsyncMock(side_effect=[first_error, AgentResponse(result="retry success")])
    object.__setattr__(orch._cli_service, "execute", execute)
    await normal(orch, key, "first")
    saved = await orch._sessions.get_active(key)
    assert saved is not None
    assert saved.model_origin == "manual"
    assert saved.model == "gpt-manual"
    assert execute.call_count == 1
    await normal(orch, key, "second")
    assert execute.call_args_list[1][0][0].model_override == "gpt-manual"


async def test_manual_pin_disappearing_during_recovery_preserves_history(orch: object) -> None:
    from unittest.mock import AsyncMock, MagicMock

    from ductor_bot.cli.types import AgentResponse
    from ductor_bot.orchestrator.core import Orchestrator
    from ductor_bot.orchestrator.flows import normal

    assert isinstance(orch, Orchestrator)
    orch._config.provider = "codex"
    orch._config.model = "provider-default"
    key = SessionKey.telegram(111, 7, 111)
    observer = MagicMock()
    observer.get_cache.return_value = CodexModelCache(
        datetime.now(UTC).isoformat(), [model("gpt-manual"), model("gpt-new", default=True)]
    )
    orch._observers.codex_cache_obs = observer
    orch._providers._available_providers = frozenset({"codex"})
    orch._providers._codex_cache_fn = observer.get_cache
    session, _ = await orch._sessions.resolve_session(
        key, provider="codex", model="gpt-manual", model_origin="manual"
    )
    session.session_id = "keep-this-id"
    session.message_count = 1
    session.applied_context["codex"] = "auto"
    session.applied_context_effective["codex"] = "gpt-manual:200000"
    await orch._sessions._save({key.storage_key: session})

    async def disappear(_request: object) -> AgentResponse:
        observer.get_cache.return_value = CodexModelCache(
            datetime.now(UTC).isoformat(), [model("gpt-new", default=True)]
        )
        return AgentResponse(result="killed", is_error=True, returncode=-9)

    execute = AsyncMock(side_effect=disappear)
    object.__setattr__(orch._cli_service, "execute", execute)
    result = await normal(orch, key, "continue")
    assert "Verify" in result.text
    assert execute.call_count == 1
    saved = await orch._sessions.get_active(key)
    assert saved is not None
    assert saved.session_id == "keep-this-id"
    assert saved.model_origin == "manual"
