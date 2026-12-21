"""Dynamic Codex model discovery via ``codex app-server`` JSON-RPC."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
from dataclasses import dataclass
from shutil import which

from ductor_bot.infra.platform import CREATION_FLAGS as _CREATION_FLAGS
from ductor_bot.infra.strict_proxy import child_environment

logger = logging.getLogger(__name__)

_INIT_MSG = json.dumps(
    {
        "jsonrpc": "2.0",
        "method": "initialize",
        "id": 1,
        "params": {"clientInfo": {"name": "ductor", "version": "1.0"}},
    }
)
_LIST_MSG = json.dumps(
    {
        "jsonrpc": "2.0",
        "method": "model/list",
        "id": 2,
        "params": {"includeHidden": True},
    }
)
_INITIALIZED = json.dumps({"method": "initialized"})
_ACCOUNT = json.dumps({"method": "account/read", "id": 3, "params": {"refreshToken": False}})


@dataclass(frozen=True, slots=True)
class CodexModelInfo:
    """A model discovered from the Codex app-server."""

    id: str
    display_name: str
    description: str
    supported_efforts: tuple[str, ...]
    default_effort: str
    is_default: bool
    is_recommended: bool = False
    context_window: int | None = None
    max_context_window: int | None = None
    effective_context_window_percent: int | None = None
    hidden: bool = False


DISCOVERY_TIMEOUT = 30.0
_SUPPORTED_EFFORTS = frozenset({"none", "minimal", "low", "medium", "high", "xhigh"})
_EFFORT_ID = re.compile(r"[a-z][a-z0-9_-]{0,31}")


async def discover_codex_models(*, deadline: float = DISCOVERY_TIMEOUT) -> list[CodexModelInfo]:
    """Query ``codex app-server`` for available models.

    Returns an empty list on timeout, missing CLI, or parse error.
    Never raises -- all errors are logged and swallowed.
    """
    codex_path = which("codex")
    if not codex_path:
        logger.debug("codex CLI not found, skipping model discovery")
        return []

    process: asyncio.subprocess.Process | None = None
    models: list[CodexModelInfo] = []

    try:
        process = await asyncio.create_subprocess_exec(
            codex_path,
            "app-server",
            limit=4 * 1024 * 1024,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            creationflags=_CREATION_FLAGS,
            env=child_environment(dict(os.environ)),
        )
        if process.stdin is None or process.stdout is None:
            logger.warning("Codex app-server spawned without pipes")
            return []

        async with asyncio.timeout(deadline):
            models = await _conversation(process.stdout, process.stdin)
    except ValueError:
        return []
    except TimeoutError:
        logger.warning("Codex discovery timeout after %.0fs", deadline)
        return []
    except OSError:
        logger.warning("Failed to spawn codex app-server", exc_info=True)
        return []
    finally:
        if process is not None:
            if process.stdin is not None and not process.stdin.is_closing():
                with contextlib.suppress(Exception):
                    process.stdin.close()
            await _kill_process(process)

    logger.info("Codex discovery found %d models", len(models))
    return models


async def _conversation(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter
) -> list[CodexModelInfo]:
    models: list[CodexModelInfo] = []
    # One subprocess and one ordered conversation. Do not retain account data.
    for request, expected in (
        (_INIT_MSG, 1),
        (f"{_INITIALIZED}\n{_ACCOUNT}", 3),
        (_LIST_MSG, 2),
    ):
        writer.write((request + "\n").encode())
        await writer.drain()
        while True:
            line = await reader.readline()
            if not line:
                return []
            msg = json.loads(line)
            if isinstance(msg, dict) and "method" in msg and "id" not in msg:
                continue
            if not _success(msg, expected):
                return []
            if expected == 2:
                models = _inventory(msg["result"])
            break
    return models


async def _kill_process(process: asyncio.subprocess.Process) -> None:
    """Best-effort kill of a hung process."""
    with contextlib.suppress(OSError):
        process.kill()
    with contextlib.suppress(asyncio.TimeoutError, ProcessLookupError):
        await asyncio.wait_for(process.wait(), timeout=0.2)


def _success(msg: object, expected: int) -> bool:
    if (
        not isinstance(msg, dict)
        or type(msg.get("id")) is not int
        or msg["id"] != expected
        or "error" in msg
        or not isinstance(msg.get("result"), dict)
    ):
        return False
    result = msg["result"]
    if expected == 1:
        agent = result.get("userAgent")
        return isinstance(agent, str) and bool(agent.strip())
    if expected == 3:
        account = result.get("account")
        return isinstance(account, dict) and account.get("type") in (
            "chatgpt",
            "apiKey",
            "chatgptAuthTokens",
        )
    return expected == 2


def _parse_response(raw: str) -> list[CodexModelInfo]:
    """Validate a captured conversation with the same checks as streaming discovery."""
    try:
        replies = [json.loads(line) for line in raw.splitlines() if line.strip()]
    except ValueError:
        return []
    replies = [m for m in replies if not (isinstance(m, dict) and "method" in m and "id" not in m)]
    if len(replies) != 3 or not all(
        _success(m, i) for m, i in zip(replies, (1, 3, 2), strict=True)
    ):
        return []
    return _inventory(replies[-1]["result"])


def _inventory(result: dict[str, object]) -> list[CodexModelInfo]:
    data = result.get("data")
    if result.get("nextCursor", False) is not None or not isinstance(data, list):
        return []
    models = []
    seen: set[str] = set()
    for entry in data:
        if not isinstance(entry, dict):
            return []
        name = entry.get("id")
        efforts = entry.get("supportedReasoningEfforts")
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._/-]*", name)
            or name in seen
            or entry.get("model", name) != name
            or not all(
                isinstance(entry.get(k, False), bool)
                for k in ("isDefault", "isRecommended", "recommended", "hidden")
            )
            or not isinstance(efforts, list)
            or any(
                not isinstance(item, dict)
                or not isinstance(item.get("reasoningEffort"), str)
                or not _EFFORT_ID.fullmatch(item["reasoningEffort"])
                for item in efforts
            )
        ):
            return []
        seen.add(name)
        models.append(_parse_model(entry))
    return models


def _parse_model(entry: dict[str, object]) -> CodexModelInfo:
    """Parse a single model entry from the JSON-RPC response."""
    efforts_raw = entry.get("supportedReasoningEfforts", [])
    efforts = tuple(
        e["reasoningEffort"]
        for e in (efforts_raw if isinstance(efforts_raw, list) else [])
        if isinstance(e, dict)
        and isinstance(e.get("reasoningEffort"), str)
        and e["reasoningEffort"] in _SUPPORTED_EFFORTS
    )
    return CodexModelInfo(
        hidden=entry.get("hidden") is True,
        id=str(entry.get("id", "")),
        display_name=str(entry.get("displayName", "")),
        description=str(entry.get("description", "")),
        supported_efforts=efforts,
        default_effort=str(entry.get("defaultReasoningEffort", "medium")),
        is_default=bool(entry.get("isDefault", False)),
        is_recommended=bool(entry.get("isRecommended", entry.get("recommended", False))),
        context_window=_positive_int(entry.get("contextWindow", entry.get("context_window"))),
        max_context_window=_positive_int(
            entry.get("maxContextWindow", entry.get("max_context_window"))
        ),
        effective_context_window_percent=_percent(
            entry.get(
                "effectiveContextWindowPercent", entry.get("effective_context_window_percent")
            )
        ),
    )


def _positive_int(value: object) -> int | None:
    return value if type(value) is int and value > 0 else None


def _percent(value: object) -> int | None:
    return value if type(value) is int and 0 < value <= 100 else None
