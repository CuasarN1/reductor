"""Strict proxy policy and the POSIX startup handshake."""

from __future__ import annotations

import io
import json
import os
import stat
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ductor_bot.cli.antigravity_runtime import antigravity_process_env
from ductor_bot.cli.base import CLIConfig, docker_wrap
from ductor_bot.cli.executor import build_subprocess_env
from ductor_bot.config import AgentConfig
from ductor_bot.cron.execution import OneShotCommand, execute_one_shot
from ductor_bot.infra import strict_proxy, version
from ductor_bot.infra.updater import perform_upgrade_pipeline
from ductor_bot.messenger.matrix.bot import MatrixBot
from ductor_bot.messenger.telegram.app import TelegramBot

_PROXY = "http://127.0.0.1:10809"
_LOCAL = "localhost,127.0.0.1,::1"
_CHALLENGE = {"run_id": "a" * 32, "generation": "b" * 32}


@pytest.fixture
def _strict(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DUCTOR_HOME", str(tmp_path))
    monkeypatch.setenv("DUCTOR_AWG_STRICT", "1")
    monkeypatch.setenv("DUCTOR_TELEGRAM_PROXY_URL", _PROXY)
    monkeypatch.delenv("DUCTOR_TELEGRAM_PROXY_SSL_VERIFY", raising=False)
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"):
        for key in (name, name.lower()):
            monkeypatch.setenv(key, _LOCAL if name == "NO_PROXY" else _PROXY)


def test_normal_mode_preserves_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DUCTOR_AWG_STRICT", raising=False)
    assert strict_proxy.child_environment({"NO_PROXY": "*"}) == {"NO_PROXY": "*"}
    assert strict_proxy.request_proxy() is None
    strict_proxy.publish_app_ready()
    strict_proxy.reject_unsupported("Docker")


@pytest.mark.usefixtures("_strict")
@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("HTTP_PROXY", ""),
        ("https_proxy", "http://localhost:80"),
        ("ALL_PROXY", ""),
        ("no_proxy", "*"),
        ("DUCTOR_TELEGRAM_PROXY_URL", ""),
        ("DUCTOR_TELEGRAM_PROXY_SSL_VERIFY", " False "),
    ],
)
def test_unsafe_parent_rejected(monkeypatch: pytest.MonkeyPatch, key: str, value: str) -> None:
    monkeypatch.setenv(key, value)
    with pytest.raises(RuntimeError, match="unsafe"):
        TelegramBot(AgentConfig())
    with pytest.raises(RuntimeError, match="unsafe"):
        strict_proxy.request_proxy()
    with pytest.raises(RuntimeError, match="unsafe"):
        strict_proxy.child_environment({})


@pytest.mark.usefixtures("_strict")
def test_provider_environments(tmp_path: Path) -> None:
    env = build_subprocess_env(CLIConfig(working_dir=tmp_path))
    assert env is not None
    assert env["DUCTOR_HOME"] == str(tmp_path)
    assert env["https_proxy"] == _PROXY
    child = antigravity_process_env({"no_proxy": "*", "DUCTOR_TELEGRAM_PROXY_SSL_VERIFY": "0"})
    assert child["no_proxy"] == _LOCAL
    assert child["HTTPS_PROXY"] == _PROXY
    assert "DUCTOR_TELEGRAM_PROXY_SSL_VERIFY" not in child


@pytest.mark.usefixtures("_strict")
async def test_cron_cannot_override_proxy(tmp_path: Path) -> None:
    command = OneShotCommand(["example"], env_overrides={"ALL_PROXY": "", "NO_PROXY": "*"})
    with patch("ductor_bot.cron.execution.asyncio.create_subprocess_exec") as spawn:
        spawn.return_value.communicate = AsyncMock(return_value=(b"", b""))
        spawn.return_value.returncode = 0
        await execute_one_shot(
            command, cwd=tmp_path, provider="codex", timeout_seconds=1, timeout_label="test"
        )
    env = spawn.call_args.kwargs["env"]
    assert env["ALL_PROXY"] == _PROXY
    assert env["NO_PROXY"] == _LOCAL


@pytest.mark.usefixtures("_strict")
async def test_version_requests_pin_proxy() -> None:
    with patch("ductor_bot.infra.version.aiohttp.ClientSession") as session:
        get = MagicMock()
        session.return_value.__aenter__.return_value.get = get
        get.return_value.__aenter__.return_value.status = 404
        await version.check_pypi()
        await version.check_github_release()
        await version.fetch_changelog("1.0")
        assert get.call_count == 5
        assert all(call.kwargs["proxy"] == _PROXY for call in get.call_args_list)


@pytest.mark.usefixtures("_strict")
async def test_unsupported_features_blocked() -> None:
    with pytest.raises(RuntimeError, match="Docker"):
        docker_wrap(["codex"], CLIConfig(docker_container="sandbox"))
    with pytest.raises(RuntimeError, match="Matrix"):
        MatrixBot(AgentConfig())
    with patch("ductor_bot.infra.updater._run_upgrade_command") as upgrade:
        changed, _, output = await perform_upgrade_pipeline(current_version="1.0")
        assert not changed
        assert "disabled" in output
        upgrade.assert_not_called()


@pytest.fixture
def challenge(_strict: None, tmp_path: Path) -> Path:
    if os.name != "posix":
        pytest.skip("POSIX coordinator")
    base = tmp_path / "awg-current-user"
    base.mkdir(mode=0o700)
    path = base / "challenge.json"
    path.write_text(json.dumps(_CHALLENGE))
    path.chmod(0o600)
    return path


@pytest.mark.parametrize("use_default", [True, False])
def test_ready_uses_ductor_home(
    challenge: Path, monkeypatch: pytest.MonkeyPatch, use_default: bool
) -> None:
    if use_default:
        home = challenge.parent.parent
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.delenv("DUCTOR_HOME")
        (home / ".ductor").mkdir()
        challenge = (
            challenge.parent.rename(home / ".ductor" / challenge.parent.name) / challenge.name
        )
    with patch("ductor_bot.infra.strict_proxy.socket.create_connection") as connect:
        sock = connect.return_value.__enter__.return_value
        sock.makefile.return_value = io.BytesIO(b"HTTP/1.1 200 OK\r\n")
        strict_proxy.publish_app_ready()
        connect.assert_called_once_with(("127.0.0.1", 10809), timeout=2)
    marker = challenge.with_name("app-ready.json")
    assert stat.S_IMODE(marker.stat().st_mode) == 0o600
    assert json.loads(marker.read_text()) == {**_CHALLENGE, "ready": True, "pid": os.getpid()}


@pytest.mark.parametrize("problem", ["directory", "permissions", "symlink", "format", "generation"])
def test_bad_challenges_never_connect(challenge: Path, problem: str) -> None:
    if problem == "directory":
        challenge.parent.chmod(0o750)
    elif problem == "permissions":
        challenge.chmod(0o640)
    elif problem == "symlink":
        target = challenge.rename(challenge.with_name("target"))
        challenge.symlink_to(target)
    elif problem == "format":
        challenge.write_text("[]")
    else:
        challenge.write_text(json.dumps({**_CHALLENGE, "generation": "x" * 32}))
    with (
        patch("ductor_bot.infra.strict_proxy.socket.create_connection") as connect,
        pytest.raises((RuntimeError, OSError)),
    ):
        strict_proxy.publish_app_ready()
    connect.assert_not_called()
    assert not challenge.with_name("app-ready.json").exists()


def test_connect_failure_prevents_readiness(challenge: Path) -> None:
    with patch("ductor_bot.infra.strict_proxy.socket.create_connection") as connect:
        sock = connect.return_value.__enter__.return_value
        sock.makefile.return_value = io.BytesIO(b"HTTP/1.1 403 Forbidden\r\n")
        with pytest.raises(RuntimeError, match="CONNECT"):
            strict_proxy.publish_app_ready()
    assert not challenge.with_name("app-ready.json").exists()


def test_rotated_challenge_prevents_readiness(challenge: Path) -> None:
    def rotate() -> None:
        challenge.write_text(json.dumps({**_CHALLENGE, "generation": "c" * 32}))

    with (
        patch("ductor_bot.infra.strict_proxy._check_proxy", side_effect=rotate),
        pytest.raises(RuntimeError, match="changed"),
    ):
        strict_proxy.publish_app_ready()
    assert not challenge.with_name("app-ready.json").exists()
