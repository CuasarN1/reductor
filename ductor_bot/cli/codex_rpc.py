"""One private Codex App Server over stdio. No listening socket or shared client."""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from ductor_bot.cli.executor import build_subprocess_env
from ductor_bot.infra.platform import CREATION_FLAGS
from ductor_bot.infra.process_tree import force_kill_process_tree, interrupt_process

if TYPE_CHECKING:
    from ductor_bot.cli.base import CLIConfig

Object = dict[str, Any]


class RpcRejectedError(RuntimeError):
    """The server returned a JSON-RPC error for this specific request."""


def obj(value: object) -> Object:
    if not isinstance(value, dict):
        raise RuntimeError("Invalid App Server response")  # noqa: TRY004 -- remote protocol failure
    return value


def identifier(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Missing App Server identifier")
    return value


class Rpc:
    """A single reader routes responses by request ID even during streaming."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._reader = reader
        self._writer = writer
        self._next_id = 0
        self._pending: dict[int, asyncio.Future[Object]] = {}
        self._events: asyncio.Queue[Object | None] = asyncio.Queue(maxsize=2048)
        self.closed = False
        self.active: tuple[str, str] | None = None
        self._interrupt: asyncio.Task[None] | None = None
        self.finished: set[tuple[str, str]] = set()

    def _send(self, payload: Object) -> None:
        if self.closed or self._writer.is_closing():
            raise ConnectionError("App Server disconnected")
        # No await between encoding and writing the complete JSON line.
        self._writer.write(json.dumps(payload, ensure_ascii=False).encode() + b"\n")

    async def request(self, method: str, params: Object) -> Object:
        self._next_id += 1
        key = self._next_id
        response = asyncio.get_running_loop().create_future()
        self._pending[key] = response
        try:
            self._send({"id": key, "method": method, "params": params})
            await self._writer.drain()
            reply = await response
            if reply.get("error") is not None:
                raise RpcRejectedError(f"Codex rejected {method}")
            return obj(reply.get("result"))
        finally:
            self._pending.pop(key, None)

    def interrupt(self, child: asyncio.subprocess.Process) -> bool:
        if self.active is None or self.closed or self.active in self.finished:
            return False
        if self._interrupt is None or self._interrupt.done():
            self._interrupt = asyncio.create_task(self._soft_interrupt(child, *self.active))
        return True

    async def _soft_interrupt(
        self, child: asyncio.subprocess.Process, thread: str, turn: str
    ) -> None:
        try:
            async with asyncio.timeout(3):
                await self.request("turn/interrupt", {"threadId": thread, "turnId": turn})
        except (OSError, RuntimeError, ValueError):
            if child.returncode is None and (thread, turn) not in self.finished:
                interrupt_process(child.pid)

    async def initialize(self) -> None:
        await self.request("initialize", {"clientInfo": {"name": "reductor", "version": "1.0"}})
        self._send({"method": "initialized"})
        await self._writer.drain()

    async def next_event(self) -> Object:
        if self.closed and self._events.empty():
            raise ConnectionError("App Server stopped")
        event = await self._events.get()
        if event is None:
            raise ConnectionError("App Server stopped")
        return event

    def _route(self, msg: Object) -> None:
        if "id" in msg:
            key = msg["id"]
            if "method" in msg:
                # A server request must never be treated as an approval or a client reply.
                self._send({"id": key, "error": {"code": -32601, "message": "Unsupported request"}})
            elif type(key) is int:
                future = self._pending.get(key)
                if future is not None and not future.done():
                    future.set_result(msg)
            return
        if msg.get("method") == "turn/completed":
            params = obj(msg.get("params"))
            self.finished.add(
                (identifier(params.get("threadId")), identifier(obj(params.get("turn")).get("id")))
            )
        self._events.put_nowait(msg)

    async def read_loop(self) -> None:
        try:
            while line := await self._reader.readline():
                self._route(obj(json.loads(line)))
        except (OSError, RuntimeError, ValueError, RecursionError, asyncio.QueueFull):
            # Neither raw RPC traffic nor server error bodies belong in logs.
            pass
        finally:
            self.closed = True
            for future in self._pending.values():
                if not future.done():
                    future.set_result({})
            with contextlib.suppress(asyncio.QueueFull):
                self._events.put_nowait(None)


async def _close(child: asyncio.subprocess.Process, reader: asyncio.Task[None]) -> None:
    if child.stdin:
        child.stdin.close()
    try:
        # Keep draining stdout during the normal EOF shutdown.
        async with asyncio.timeout(1.5):
            await child.wait()
    except (TimeoutError, asyncio.CancelledError) as exc:
        if child.returncode is None:
            force_kill_process_tree(child.pid)
        if isinstance(exc, asyncio.CancelledError):
            raise
    finally:
        reader.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await reader
        if child.stdout:
            while await child.stdout.read(65536):
                pass
        await child.wait()


@asynccontextmanager
async def connect(executable: str, cfg: CLIConfig, *, startup: float = 15) -> AsyncIterator[Rpc]:
    """Apply the same environment, process tracking, and PID checkpoints as exec."""
    if cfg.docker_container:
        raise ValueError("Local App Server cannot run inside a Docker request")
    child = await asyncio.create_subprocess_exec(
        executable,
        "app-server",
        "--listen",
        "stdio://",
        cwd=cfg.working_dir,
        env=build_subprocess_env(cfg),
        creationflags=CREATION_FLAGS,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        limit=16 * 1024 * 1024,
    )
    assert child.stdout is not None
    assert child.stdin is not None
    rpc = Rpc(child.stdout, child.stdin)
    reader = asyncio.create_task(rpc.read_loop())
    registry = cfg.process_registry
    tracked = None
    try:
        if registry is not None:
            tracked = registry.register(
                cfg.chat_id, child, cfg.process_label, topic_id=cfg.topic_id
            )
            tracked.request_interrupt = lambda: rpc.interrupt(child)
        if cfg.on_process_start is not None:
            cfg.on_process_start(child.pid)
        async with asyncio.timeout(min(startup, 15)):
            await rpc.initialize()
        yield rpc
    finally:
        try:
            await _close(child, reader)
            if rpc._interrupt is not None:
                await rpc._interrupt
        finally:
            if registry is not None and tracked is not None:
                registry.unregister(tracked)
