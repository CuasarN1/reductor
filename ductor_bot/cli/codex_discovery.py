"""Dynamic Codex model discovery via ``codex app-server`` JSON-RPC."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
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
        "params": {},
    }
)
_INPUT = f"{_INIT_MSG}\n{_LIST_MSG}\n"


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


DISCOVERY_TIMEOUT = 30.0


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
    lines: list[str] = []

    try:
        process = await asyncio.create_subprocess_exec(
            codex_path,
            "app-server",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            creationflags=_CREATION_FLAGS,
            env=child_environment(dict(os.environ)),
        )
        if process.stdin is None or process.stdout is None:
            logger.warning("Codex app-server spawned without pipes")
            return []

        process.stdin.write(_INPUT.encode())
        await process.stdin.drain()
        # Keep stdin open while reading; closing early can terminate app-server
        # before it sends the model/list response.

        async with asyncio.timeout(deadline):
            while True:
                line_bytes = await process.stdout.readline()
                if not line_bytes:
                    break
                line = line_bytes.decode(errors="replace")
                lines.append(line)
                with contextlib.suppress(json.JSONDecodeError):
                    msg = json.loads(line)
                    if isinstance(msg, dict) and msg.get("id") == 2:
                        break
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

    models = _parse_response("".join(lines))
    logger.info("Codex discovery found %d models", len(models))
    return models


async def _kill_process(process: asyncio.subprocess.Process) -> None:
    """Best-effort kill of a hung process."""
    with contextlib.suppress(OSError):
        process.kill()
    with contextlib.suppress(asyncio.TimeoutError, ProcessLookupError):
        await asyncio.wait_for(process.wait(), timeout=0.2)


def _parse_response(raw: str) -> list[CodexModelInfo]:
    """Parse JSON-RPC stdout lines for the model/list response."""
    for line in raw.strip().splitlines():
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(msg, dict) or msg.get("id") != 2:
            continue
        result = msg.get("result")
        if msg.get("error") or not isinstance(result, dict) or result.get("nextCursor"):
            # Never infer retirement from a failed or partial inventory.
            return []
        data = result.get("data")
        if not isinstance(data, list) or not all(
            isinstance(m, dict)
            and isinstance(m.get("id"), str)
            and m["id"]
            and not any(c.isspace() for c in m["id"])
            for m in data
        ):
            return []
        return [_parse_model(m) for m in data]

    logger.warning("No model/list response found in codex app-server output")
    return []


def _parse_model(entry: dict[str, object]) -> CodexModelInfo:
    """Parse a single model entry from the JSON-RPC response."""
    efforts_raw = entry.get("supportedReasoningEfforts", [])
    efforts = tuple(
        e["reasoningEffort"]
        for e in (efforts_raw if isinstance(efforts_raw, list) else [])
        if isinstance(e, dict)
        and isinstance(e.get("reasoningEffort"), str)
        and e["reasoningEffort"]
    )
    return CodexModelInfo(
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
