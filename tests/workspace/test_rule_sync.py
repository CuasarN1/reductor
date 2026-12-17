"""Tests for CLAUDE.md / AGENTS.md recursive synchronization."""

from __future__ import annotations

import asyncio
import contextlib
import os
import time
from pathlib import Path
from unittest.mock import patch

from ductor_bot.workspace.init import sync_rule_files, watch_rule_files


def _write_rule_pair(directory: Path, *, current: str = "current", stale: str = "stale") -> None:
    directory.mkdir(parents=True, exist_ok=True)
    claude = directory / "CLAUDE.md"
    agents = directory / "AGENTS.md"
    claude.write_text(current)
    agents.write_text(stale)
    os.utime(agents, (0, 0))


def _guard_scandir(forbidden: set[Path]):
    real_scandir = os.scandir

    def guarded(path: os.PathLike[str] | str):
        candidate = Path(path)
        if candidate in forbidden:
            msg = f"pruned directory was scanned: {candidate}"
            raise AssertionError(msg)
        return real_scandir(path)

    return guarded


def test_sync_does_not_create_missing_files(tmp_path: Path) -> None:
    """_sync_group only syncs existing files, does not create missing ones."""
    (tmp_path / "CLAUDE.md").write_text("# Rules")
    sync_rule_files(tmp_path)
    assert not (tmp_path / "AGENTS.md").exists()
    assert not (tmp_path / "GEMINI.md").exists()


def test_sync_does_not_create_claude_from_agents(tmp_path: Path) -> None:
    """AGENTS.md exists alone -> CLAUDE.md is NOT created."""
    (tmp_path / "AGENTS.md").write_text("# Codex Rules")
    sync_rule_files(tmp_path)
    assert not (tmp_path / "CLAUDE.md").exists()


def test_sync_newer_claude_overwrites_agents(tmp_path: Path) -> None:
    """CLAUDE.md is newer -> overwrites AGENTS.md."""
    agents = tmp_path / "AGENTS.md"
    agents.write_text("old content")

    # Ensure mtime difference
    time.sleep(0.05)

    claude = tmp_path / "CLAUDE.md"
    claude.write_text("new content")

    sync_rule_files(tmp_path)
    assert agents.read_text() == "new content"


def test_sync_newer_agents_overwrites_claude(tmp_path: Path) -> None:
    """AGENTS.md is newer -> overwrites CLAUDE.md."""
    claude = tmp_path / "CLAUDE.md"
    claude.write_text("old content")

    time.sleep(0.05)

    agents = tmp_path / "AGENTS.md"
    agents.write_text("new content")

    sync_rule_files(tmp_path)
    assert claude.read_text() == "new content"


def test_sync_identical_no_write(tmp_path: Path) -> None:
    """Both exist with same mtime -> no writes happen."""
    claude = tmp_path / "CLAUDE.md"
    agents = tmp_path / "AGENTS.md"
    claude.write_text("same content")
    agents.write_text("same content")

    # Set same mtime
    mtime = claude.stat().st_mtime
    os.utime(agents, (mtime, mtime))

    stat_before = agents.stat().st_mtime
    sync_rule_files(tmp_path)
    stat_after = agents.stat().st_mtime
    assert stat_before == stat_after


def test_sync_recursive_subdirs(tmp_path: Path) -> None:
    """Sync works across nested subdirectories when both files exist."""
    sub1 = tmp_path / "sub1"
    sub2 = tmp_path / "sub1" / "sub2"
    sub2.mkdir(parents=True)

    # Create both files in each subdir, CLAUDE.md newer
    (sub1 / "AGENTS.md").write_text("old")
    (sub2 / "AGENTS.md").write_text("old")
    time.sleep(0.05)
    (sub1 / "CLAUDE.md").write_text("# Sub1 Rules")
    (sub2 / "CLAUDE.md").write_text("# Sub2 Rules")

    sync_rule_files(tmp_path)

    assert (sub1 / "AGENTS.md").read_text() == "# Sub1 Rules"
    assert (sub2 / "AGENTS.md").read_text() == "# Sub2 Rules"


def test_sync_recursive_does_not_create_missing(tmp_path: Path) -> None:
    """Sync in subdirectories does not create missing files."""
    sub = tmp_path / "sub1"
    sub.mkdir()
    (sub / "CLAUDE.md").write_text("# Rules")

    sync_rule_files(tmp_path)

    assert not (sub / "AGENTS.md").exists()
    assert not (sub / "GEMINI.md").exists()


def test_sync_skips_venv_and_dotdirs(tmp_path: Path) -> None:
    """Directories like .venv, .git, __pycache__ are skipped."""
    venv_dir = tmp_path / ".venv"
    venv_dir.mkdir()
    (venv_dir / "CLAUDE.md").write_text("should not sync")

    pycache = tmp_path / "__pycache__"
    pycache.mkdir()
    (pycache / "CLAUDE.md").write_text("should not sync")

    sync_rule_files(tmp_path)

    assert not (venv_dir / "AGENTS.md").exists()
    assert not (pycache / "AGENTS.md").exists()


def test_sync_prunes_ignored_directories_before_descent(tmp_path: Path) -> None:
    """Ignored trees must never be opened by the filesystem walker."""
    ignored = {tmp_path / name for name in (".git", ".venv", "node_modules", "__pycache__")}
    for directory in ignored:
        _write_rule_pair(directory)

    with patch("ductor_bot.workspace.init.os.scandir", side_effect=_guard_scandir(ignored)):
        sync_rule_files(tmp_path)

    for directory in ignored:
        assert (directory / "AGENTS.md").read_text() == "stale"


def test_sync_runtime_roots_without_descending(tmp_path: Path) -> None:
    """Managed root rules sync, while task/output/download contents stay untouched."""
    runtime_roots = {tmp_path / name for name in ("tasks", "output_to_user", "telegram_files")}
    nested_dirs: list[Path] = []
    for directory in runtime_roots:
        _write_rule_pair(directory, current="managed root")
        nested = directory / "large-repository"
        _write_rule_pair(nested, current="must not propagate")
        nested_dirs.append(nested)

    with patch(
        "ductor_bot.workspace.init.os.scandir",
        side_effect=_guard_scandir(runtime_roots),
    ):
        sync_rule_files(tmp_path)

    for directory in runtime_roots:
        assert (directory / "AGENTS.md").read_text() == "managed root"
    for nested in nested_dirs:
        assert (nested / "AGENTS.md").read_text() == "stale"


def test_sync_cron_task_roots_without_descending(tmp_path: Path) -> None:
    """Cron task rules remain managed without scanning task-owned artifacts."""
    task_root = tmp_path / "cron_tasks" / "daily-report"
    _write_rule_pair(task_root, current="task rules")
    nested = task_root / "repository"
    _write_rule_pair(nested, current="must not propagate")

    with patch(
        "ductor_bot.workspace.init.os.scandir",
        side_effect=_guard_scandir({task_root}),
    ):
        sync_rule_files(tmp_path)

    assert (task_root / "AGENTS.md").read_text() == "task rules"
    assert (nested / "AGENTS.md").read_text() == "stale"


# -- watch_rule_files (async watcher) --


async def test_watch_rule_files_syncs_after_change(tmp_path: Path) -> None:
    """Watcher syncs existing AGENTS.md when CLAUDE.md is updated."""
    # Both files must exist; watcher only syncs existing files
    claude = tmp_path / "CLAUDE.md"
    agents = tmp_path / "AGENTS.md"
    agents.write_text("old content")
    # Make CLAUDE.md newer via explicit mtime
    claude.write_text("# Synced")
    os.utime(agents, (0, 0))

    task = asyncio.create_task(watch_rule_files(tmp_path, interval=0.1))
    try:
        await asyncio.sleep(0.3)
        assert agents.read_text() == "# Synced"
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


async def test_watch_rule_files_syncs_subdirs(tmp_path: Path) -> None:
    """Watcher syncs AGENTS.md -> CLAUDE.md in subdirectories when both exist."""
    sub = tmp_path / "cron_tasks" / "daily"
    sub.mkdir(parents=True)

    # Both files must exist; AGENTS.md newer
    (sub / "CLAUDE.md").write_text("old content")
    (sub / "AGENTS.md").write_text("# Updated by Codex")
    os.utime(sub / "CLAUDE.md", (0, 0))

    task = asyncio.create_task(watch_rule_files(tmp_path, interval=0.1))
    try:
        await asyncio.sleep(0.3)
        assert (sub / "CLAUDE.md").read_text() == "# Updated by Codex"
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


async def test_watch_does_not_create_missing_files(tmp_path: Path) -> None:
    """Watcher does not create missing files from a single existing one."""
    (tmp_path / "CLAUDE.md").write_text("# Rules")

    task = asyncio.create_task(watch_rule_files(tmp_path, interval=0.1))
    try:
        await asyncio.sleep(0.3)
        assert not (tmp_path / "AGENTS.md").exists()
        assert not (tmp_path / "GEMINI.md").exists()
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
