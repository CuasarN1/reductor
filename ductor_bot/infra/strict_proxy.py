"""Opt-in AWG policy for Ductor-managed clients and provider environments.

Native programs can ignore proxy variables. System-wide egress enforcement
requires separate OS controls.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import socket
import stat
import uuid
from collections.abc import Mapping

_PROXY_ADDRESS = ("127.0.0.1", 10809)
PROXY = f"http://{_PROXY_ADDRESS[0]}:{_PROXY_ADDRESS[1]}"
LOCAL = "localhost,127.0.0.1,::1"
_PROXY_KEYS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")
_REQUIRED = {
    **dict.fromkeys(_PROXY_KEYS, PROXY),
    "NO_PROXY": LOCAL,
    "no_proxy": LOCAL,
    "DUCTOR_TELEGRAM_PROXY_URL": PROXY,
    "DUCTOR_AWG_STRICT": "1",
}


def enabled() -> bool:
    return os.environ.get("DUCTOR_AWG_STRICT") == "1"


def require_environment(env: Mapping[str, str] | None = None) -> None:
    if not enabled():
        return
    values = os.environ if env is None else env
    verify = values.get("DUCTOR_TELEGRAM_PROXY_SSL_VERIFY", "true").strip().lower()
    if any(values.get(k) != v for k, v in _REQUIRED.items()) or verify in {
        "0",
        "false",
        "no",
        "off",
    }:
        raise RuntimeError("AWG strict proxy environment is incomplete or unsafe")


def child_environment(env: dict[str, str]) -> dict[str, str]:
    if enabled():
        require_environment()
        env.update(_REQUIRED)
        env.pop("DUCTOR_TELEGRAM_PROXY_SSL_VERIFY", None)
    return env


def request_proxy() -> str | None:
    require_environment()
    return PROXY if enabled() else None


def reject_unsupported(feature: str) -> None:
    if enabled():
        raise RuntimeError(f"{feature} is disabled in AWG strict mode")


def _read_challenge(directory: int) -> dict[str, str]:
    # Validate the open descriptors so a link swap cannot redirect the read.
    base = os.fstat(directory)
    if base.st_uid != os.geteuid() or stat.S_IMODE(base.st_mode) != 0o700:
        raise RuntimeError("unsafe AWG readiness directory")
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open("challenge.json", flags, dir_fd=directory), encoding="utf-8") as stream:
        info = os.fstat(stream.fileno())
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.geteuid()
            or stat.S_IMODE(info.st_mode) != 0o600
        ):
            raise RuntimeError("unsafe AWG readiness challenge")
        value = json.load(stream)
    if (
        not isinstance(value, dict)
        or set(value) != {"run_id", "generation"}
        or any(
            not isinstance(v, str) or not re.fullmatch("[0-9a-f]{32}", v) for v in value.values()
        )
    ):
        raise RuntimeError("invalid AWG readiness challenge")
    return value


def _check_proxy() -> None:
    with socket.create_connection(_PROXY_ADDRESS, timeout=2) as sock:
        sock.settimeout(4)
        sock.sendall(
            b"CONNECT controlplane.tailscale.com:443 HTTP/1.1\r\n"
            b"Host: controlplane.tailscale.com:443\r\n\r\n"
        )
        with sock.makefile("rb") as response:
            line = response.readline(256)
    if not line.startswith((b"HTTP/1.1 200 ", b"HTTP/1.0 200 ")):
        raise RuntimeError("AWG proxy CONNECT failed at application startup")


def _write_marker(directory: int, challenge: dict[str, str]) -> None:
    tmp = "app-ready.json.tmp." + uuid.uuid4().hex
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    fd = os.open(tmp, flags, 0o600, dir_fd=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump({"ready": True, **challenge, "pid": os.getpid()}, stream, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, "app-ready.json", src_dir_fd=directory, dst_dir_fd=directory)
        os.fsync(directory)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp, dir_fd=directory)
        raise


def publish_app_ready() -> None:
    """Bind completed Telegram startup to the coordinator's challenge and PID."""
    if not enabled():
        return
    require_environment()
    if os.name != "posix":
        raise RuntimeError("AWG strict readiness requires POSIX file permissions")

    from ductor_bot.workspace.paths import resolve_paths

    base = resolve_paths().ductor_home / "awg-current-user"
    directory = os.open(base, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        challenge = _read_challenge(directory)
        _check_proxy()
        if challenge != _read_challenge(directory):
            raise RuntimeError("AWG readiness challenge changed during startup")
        _write_marker(directory, challenge)
    finally:
        os.close(directory)
