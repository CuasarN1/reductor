"""Self-update observer: periodic version check + upgrade execution."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING

from ductor_bot.infra.platform import CREATION_FLAGS as _CREATION_FLAGS
from ductor_bot.infra.strict_proxy import enabled
from ductor_bot.infra.version import VersionInfo, _parse_version, check_github_release, check_pypi

if TYPE_CHECKING:
    from ductor_bot.config import AgentConfig

logger = logging.getLogger(__name__)

_CHECK_INTERVAL_S = 3600  # 60 minutes
_INITIAL_DELAY_S = 60  # 1 minute after startup
_VERIFY_DELAYS_S: tuple[float, ...] = (0.15, 0.35, 0.75, 1.5)

VersionCallback = Callable[[VersionInfo], Awaitable[None]]
VersionChecker = Callable[[], Awaitable[VersionInfo | None]]

_UPGRADE_SENTINEL_NAME = "upgrade-sentinel.json"


def make_update_checker(config: AgentConfig, *, fresh: bool = False) -> VersionChecker:
    """Build the configured version checker for background update notifications."""
    notifications = config.notifications
    source = notifications.update_source.strip().lower()
    if source in {"github", "github_release", "github_releases", "release", "releases", "tags"}:

        async def _check_github() -> VersionInfo | None:
            return await check_github_release(
                repo=notifications.update_github_repo,
                releases_url=notifications.update_github_releases_url,
                include_prereleases=notifications.update_include_prereleases,
                fresh=fresh,
            )

        return _check_github

    if source in {"pypi", "package"}:

        async def _check_pypi() -> VersionInfo | None:
            return await check_pypi(fresh=fresh)

        return _check_pypi

    async def _disabled() -> VersionInfo | None:
        logger.info("Update checks disabled by notifications.update_source=%r", source)
        return None

    return _disabled


class UpdateObserver:
    """Background task that checks the configured release source periodically."""

    def __init__(self, *, notify: VersionCallback, check: VersionChecker | None = None) -> None:
        self._notify = notify
        self._check = check or _default_pypi_checker
        self._task: asyncio.Task[None] | None = None
        self._last_notified: str = ""

    def start(self) -> None:
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task

    async def _loop(self) -> None:
        await asyncio.sleep(_INITIAL_DELAY_S)
        while True:
            try:
                info = await self._check()
                if info and info.update_available and info.latest != self._last_notified:
                    self._last_notified = info.latest
                    await self._notify(info)
            except Exception:
                logger.debug("Update check failed", exc_info=True)
            await asyncio.sleep(_CHECK_INTERVAL_S)


async def _default_pypi_checker() -> VersionInfo | None:
    return await check_pypi()


# ---------------------------------------------------------------------------
# Upgrade execution
# ---------------------------------------------------------------------------


def _normalize_target_version(target_version: str | None) -> str | None:
    """Normalize optional target version value for upgrade commands."""
    if target_version is None:
        return None
    normalized = target_version.strip()
    if not normalized or normalized.lower() == "latest":
        return None
    return normalized


def _is_newer_version(candidate: str, current: str) -> bool:
    """Return True when *candidate* is strictly newer than *current*."""
    return _parse_version(candidate) > _parse_version(current)


def _build_upgrade_command(
    *,
    mode: str,
    target_version: str | None,
    force_reinstall: bool,
) -> list[str]:
    """Build provider-specific upgrade command."""
    if mode == "pipx":
        # On non-Windows, prefer `pipx upgrade` for plain upgrades (no pin).
        if target_version is None and not force_reinstall and sys.platform != "win32":
            return ["pipx", "upgrade", "--force", "ductor"]
        # `pipx runpip` upgrades inside the venv.  On Windows this is
        # required because `pipx upgrade` tries to overwrite the global
        # ductor.exe which the running process holds locked.
        spec = f"ductor=={target_version}" if target_version else "ductor"
        cmd = ["pipx", "runpip", "ductor", "install", "--upgrade", "--no-cache-dir"]
        if force_reinstall:
            cmd.append("--force-reinstall")
        cmd.append(spec)
        return cmd

    if mode == "uv":
        spec = f"ductor=={target_version}" if target_version else "ductor"
        cmd = ["uv", "tool", "upgrade"]
        if force_reinstall:
            cmd.append("--reinstall")
        cmd.append(spec)
        return cmd

    spec = f"ductor=={target_version}" if target_version else "ductor"
    cmd = [sys.executable, "-m", "pip", "install", "--upgrade", "--no-cache-dir"]
    if force_reinstall:
        cmd.append("--force-reinstall")
    cmd.append(spec)
    return cmd


async def _run_upgrade_command(
    cmd: list[str],
    *,
    env: dict[str, str],
) -> tuple[bool, str]:
    """Execute one upgrade command and return ``(success, output)``."""
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        env=env,
        creationflags=_CREATION_FLAGS,
    )
    stdout, _ = await proc.communicate()
    output = stdout.decode(errors="replace") if stdout else ""
    return (proc.returncode or 0) == 0, output


async def _perform_upgrade_impl(
    *,
    target_version: str | None,
    force_reinstall: bool,
) -> tuple[bool, str]:
    """Run upgrade command with optional target pin and reinstall mode.

    Refuses to upgrade dev/editable installs -- those should use ``git pull``.
    Sets ``PIP_NO_CACHE_DIR=1`` to avoid stale local wheel cache.
    """
    from ductor_bot.infra.strict_proxy import reject_unsupported

    reject_unsupported("package upgrade")
    from ductor_bot.infra.install import detect_install_mode

    mode = detect_install_mode()
    if mode == "dev":
        return False, "Running from source (editable install). Use `git pull` to update."

    normalized_target = _normalize_target_version(target_version)
    env = {**os.environ, "PIP_NO_CACHE_DIR": "1"}
    cmd = _build_upgrade_command(
        mode=mode,
        target_version=normalized_target,
        force_reinstall=force_reinstall,
    )
    ok, output = await _run_upgrade_command(cmd, env=env)
    if ok:
        return True, output

    # Older pipx setups may not support/handle runpip as expected.
    # Fall back to plain pipx upgrade so we keep behavior resilient.
    # On Windows the fallback would hit the same PermissionError on the
    # locked exe, so skip it there.
    if mode == "pipx" and normalized_target is not None and sys.platform != "win32":
        fallback_cmd = ["pipx", "upgrade", "--force", "ductor"]
        fb_ok, fb_output = await _run_upgrade_command(fallback_cmd, env=env)
        combined = "\n\n".join(part for part in (output.strip(), fb_output.strip()) if part)
        return fb_ok, combined

    return False, output


async def get_installed_version() -> str:
    """Read the installed package version in a fresh subprocess.

    The running process caches module metadata, so we spawn a child to
    reliably read the version that is actually on disk after an upgrade.
    """
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        "from importlib.metadata import version; print(version('ductor'))",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        creationflags=_CREATION_FLAGS,
    )
    stdout, _ = await proc.communicate()
    return stdout.decode().strip() if stdout else "0.0.0"


async def _wait_for_version_change(previous_version: str) -> str:
    """Wait briefly for package metadata to settle, then return installed version."""
    installed = await get_installed_version()
    if installed != previous_version:
        return installed
    for delay in _VERIFY_DELAYS_S:
        await asyncio.sleep(delay)
        installed = await get_installed_version()
        if installed != previous_version:
            return installed
    return previous_version


def _combine_outputs(outputs: list[str]) -> str:
    """Combine command outputs into one readable block."""
    parts = [part.strip() for part in outputs if part and part.strip()]
    return "\n\n".join(parts)


async def _resolve_retry_target(current_version: str, target_version: str | None) -> str | None:
    """Resolve retry target version for forced second attempt."""
    normalized_target = _normalize_target_version(target_version)
    if normalized_target and _is_newer_version(normalized_target, current_version):
        return normalized_target

    info = await check_pypi(fresh=True)
    if info and _is_newer_version(info.latest, current_version):
        return info.latest
    return None


async def perform_upgrade_pipeline(
    *,
    current_version: str,
    target_version: str | None = None,
) -> tuple[bool, str, str]:
    """Upgrade and verify with one deterministic retry path.

    Strategy:
    1. Run normal upgrade command.
    2. Verify installed version with short settle polling.
    3. If unchanged (or initial attempt fails), resolve a retry target and
       perform one forced reinstall attempt pinned to that version.

    Returns:
        ``(changed, installed_version, output)``
    """
    if enabled():
        return False, current_version, "Package upgrade is disabled in AWG strict mode."

    outputs: list[str] = []

    _ok, output = await _perform_upgrade_impl(target_version=None, force_reinstall=False)
    outputs.append(output)

    # Always verify version regardless of the command exit code.  On
    # Windows, pipx may report failure (exe file lock) even though the
    # package was upgraded successfully inside the venv.
    installed = await _wait_for_version_change(current_version)
    if installed != current_version:
        return True, installed, _combine_outputs(outputs)

    retry_target = await _resolve_retry_target(current_version, target_version)
    if retry_target is None:
        return False, current_version, _combine_outputs(outputs)

    _retry_ok, retry_output = await _perform_upgrade_impl(
        target_version=retry_target,
        force_reinstall=True,
    )
    outputs.append(retry_output)

    installed = await _wait_for_version_change(current_version)
    if installed != current_version:
        return True, installed, _combine_outputs(outputs)

    # Detect PyPI CDN propagation delay — the JSON API may announce a
    # version before the package index used by pip has it available.
    combined = _combine_outputs(outputs)
    if "No matching distribution found" in combined:
        outputs.append(
            "The new version may not have propagated to all PyPI mirrors yet. "
            "Please try again in a few minutes."
        )

    return False, current_version, _combine_outputs(outputs)


# ---------------------------------------------------------------------------
# Upgrade sentinel (post-restart notification)
# ---------------------------------------------------------------------------


def write_upgrade_sentinel(
    sentinel_dir: Path,
    *,
    chat_id: int,
    old_version: str,
    new_version: str,
) -> None:
    """Write sentinel so the bot can notify the user after upgrade restart."""
    from ductor_bot.infra.atomic_io import atomic_bytes_save

    path = sentinel_dir / _UPGRADE_SENTINEL_NAME
    content = json.dumps(
        {"chat_id": chat_id, "old_version": old_version, "new_version": new_version}
    )
    atomic_bytes_save(path, content.encode())


def consume_upgrade_sentinel(sentinel_dir: Path) -> dict[str, str | int] | None:
    """Read and delete the upgrade sentinel. Returns None if absent."""
    path = sentinel_dir / _UPGRADE_SENTINEL_NAME
    if not path.exists():
        return None
    try:
        data: dict[str, str | int] = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        logger.exception("Failed to read upgrade sentinel")
        path.unlink(missing_ok=True)
        return None
    else:
        path.unlink(missing_ok=True)
        logger.info(
            "Upgrade sentinel consumed: %s -> %s", data.get("old_version"), data.get("new_version")
        )
        return data
