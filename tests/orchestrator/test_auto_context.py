"""Dynamic router/default and per-topic context regression tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from ductor_bot.cli.base import CLIConfig
from ductor_bot.cli.codex_cache import CodexModelCache
from ductor_bot.cli.codex_discovery import CodexModelInfo, _parse_model
from ductor_bot.cli.codex_provider import CodexCLI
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
    mgr = ProviderManager(AgentConfig(provider="codex", model="auto"), codex_cache_fn=lambda: cache)
    mgr._available_providers = frozenset({"codex"})
    return mgr


def test_router_disappearing_pin_and_default_change() -> None:
    cache = CodexModelCache("now", [model("gpt-old", default=True), model("gpt-new")])
    mgr = provider(cache)
    assert mgr.resolve_router_target("codex", ["gpt-gone"], "gpt-old", "low").model == "gpt-old"
    mgr._codex_cache_fn = lambda: CodexModelCache("later", [model("gpt-new", default=True)])
    assert mgr.resolve_router_target("codex", ["gpt-gone"], "gpt-old", "low").model == "gpt-new"


def test_router_invalid_effort_and_one_candidate() -> None:
    mgr = provider(CodexModelCache("now", [model("gpt-one", efforts=("medium",))]))
    target = mgr.resolve_router_target("codex", [], "auto", "xhigh")
    assert target is not None
    assert (target.model, target.reasoning_effort) == ("gpt-one", "medium")
    mgr._codex_cache_fn = lambda: None
    assert mgr.resolve_router_target("codex", [], "auto", "low") is None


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
    assert CodexModelCache.from_json(CodexModelCache("new", [parsed]).to_json()).models[0] == parsed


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
    )
    restored = TaskEntry.from_dict(entry.to_dict())
    assert restored.context_window == 800_000
    legacy = entry.to_dict()
    del legacy["context_window"]
    assert TaskEntry.from_dict(legacy).context_window is None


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
    mgr = provider(CodexModelCache("now", [model("gpt-other"), recommended]))
    assert mgr.default_model_for_provider("codex") == "gpt-recommended"
    target = mgr.resolve_router_target("codex", [], "auto", "low")
    assert target is not None
    assert target.model == "gpt-recommended"


def test_automatic_execution_default_tracks_discovery() -> None:
    from ductor_bot.cli.param_resolver import resolve_cli_config

    config = AgentConfig(provider="codex", model="auto")
    first = CodexModelCache("now", [model("gpt-first", default=True), model("gpt-second")])
    second = CodexModelCache("later", [model("gpt-second", default=True)])
    assert resolve_cli_config(config, first).model == "gpt-first"
    assert resolve_cli_config(config, second).model == "gpt-second"
    mgr = provider(second)
    assert mgr.resolve_runtime_target("auto") == ("gpt-second", "codex")


def test_router_does_not_call_hardcoded_fallback_inventory() -> None:
    from ductor_bot.cli.codex_cache import _FALLBACK_CODEX_MODELS

    cache = CodexModelCache("now", list(_FALLBACK_CODEX_MODELS))
    assert cache.is_hardcoded_fallback
    assert provider(cache).resolve_router_target("codex", [], "auto", "low") is None


async def test_missing_pinned_resume_is_rejected(orch: object) -> None:
    from ductor_bot.model_policy import SelectedModelTarget
    from ductor_bot.orchestrator.core import Orchestrator

    assert isinstance(orch, Orchestrator)
    orch._providers._available_providers = frozenset({"codex"})
    orch._providers._codex_cache_fn = lambda: CodexModelCache("now", [model("gpt-new")])
    with pytest.raises(ValueError, match="no longer available"):
        await orch.resolve_policy_execution_target(
            SessionKey.telegram(111, 1, 111),
            "continue",
            session_target=SelectedModelTarget("gpt-gone", "codex"),
        )
