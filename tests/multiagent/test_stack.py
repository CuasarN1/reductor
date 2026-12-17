"""Tests for AgentStack workspace ownership."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from ductor_bot.config import AgentConfig
from ductor_bot.multiagent.stack import AgentStack
from ductor_bot.workspace.paths import DuctorPaths


async def test_main_stack_initializes_workspace_once(tmp_path: Path) -> None:
    """The standard main stack owns exactly one workspace initialization."""
    paths = DuctorPaths(ductor_home=tmp_path / "main")
    config = AgentConfig(ductor_home=str(paths.ductor_home))
    bot = MagicMock()

    with (
        patch("ductor_bot.multiagent.stack.resolve_paths", return_value=paths),
        patch("ductor_bot.multiagent.stack.init_workspace") as init_workspace,
        patch("ductor_bot.messenger.registry.create_bot", return_value=bot),
    ):
        stack = await AgentStack.create("main", config, is_main=True)

    init_workspace.assert_called_once_with(paths)
    assert stack.paths == paths
    assert stack.is_main is True


async def test_sub_agent_stack_initializes_own_workspace(tmp_path: Path) -> None:
    """Removing config-loader init must not skip sub-agent initialization."""
    paths = DuctorPaths(ductor_home=tmp_path / "agents" / "reviewer")
    config = AgentConfig(ductor_home=str(paths.ductor_home))
    bot = MagicMock()

    with (
        patch("ductor_bot.multiagent.stack.resolve_paths", return_value=paths),
        patch("ductor_bot.multiagent.stack.init_workspace") as init_workspace,
        patch("ductor_bot.messenger.registry.create_bot", return_value=bot),
    ):
        stack = await AgentStack.create("reviewer", config)

    init_workspace.assert_called_once_with(paths)
    assert stack.paths == paths
    assert stack.is_main is False
