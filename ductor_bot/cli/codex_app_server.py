"""Experimental, opt-in Codex execution for interactive Telegram turns."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING

from ductor_bot.cli.codex_rpc import Object, Rpc, connect, identifier, obj
from ductor_bot.cli.codex_steering import ActiveTurn, CodexTurns
from ductor_bot.cli.stream_events import (
    AssistantTextDelta,
    CompactBoundaryEvent,
    ResultEvent,
    StreamEvent,
    SystemInitEvent,
    ThinkingEvent,
    ToolUseEvent,
)
from ductor_bot.cli.timeout_controller import TimeoutConfig, TimeoutController

if TYPE_CHECKING:
    from ductor_bot.cli.base import CLIConfig
    from ductor_bot.cli.types import AgentRequest

_TOOL_ITEMS = {
    "commandExecution",
    "fileChange",
    "mcpToolCall",
    "webSearch",
    "imageGeneration",
    "dynamicToolCall",
    "collabAgentToolCall",
}


async def _open_thread(rpc: Rpc, cfg: CLIConfig, resume: str | None) -> str:
    sandbox = (
        "danger-full-access" if cfg.permission_mode == "bypassPermissions" else cfg.sandbox_mode
    )
    params: Object = {
        "cwd": str(cfg.working_dir),
        "model": cfg.model,
        "sandbox": "danger-full-access" if sandbox == "full-access" else sandbox,
        "approvalPolicy": "never" if cfg.permission_mode == "bypassPermissions" else "on-request",
    }
    if cfg.context_window is not None:
        if cfg.context_window <= 0:
            raise ValueError("Invalid context window")
        params["config"] = {
            "model_context_window": cfg.context_window,
            "model_auto_compact_token_limit": cfg.context_window * 9 // 10,
        }
    if resume:
        params.update(threadId=resume, excludeTurns=True)
    response = await rpc.request("thread/resume" if resume else "thread/start", params)
    thread = identifier(obj(response.get("thread")).get("id"))
    if resume and resume != thread:
        raise RuntimeError("Codex resumed a different thread")
    if cfg.model and cfg.model != response.get("model"):
        raise RuntimeError("Codex selected an unexpected model")
    return thread


async def _start_turn(rpc: Rpc, cfg: CLIConfig, thread: str, prompt: str) -> str:
    params: Object = {
        "threadId": thread,
        "model": cfg.model,
        "input": [{"type": "text", "text": prompt}],
    }
    if cfg.reasoning_effort and cfg.reasoning_effort != "default":
        params["effort"] = cfg.reasoning_effort
    result = await rpc.request("turn/start", params)
    return identifier(obj(result.get("turn")).get("id"))


class _Output:
    """Collect only this turn's events. Prefer completed messages over partial deltas."""

    def __init__(self, thread: str, turn: str) -> None:
        self.thread = thread
        self.turn = turn
        self.usage: dict[str, int] = {}
        self.parts: dict[str, str] = {}
        self.final: dict[str, str] = {}

    def _message(self, item: Object) -> None:
        if item.get("type") == "agentMessage" and isinstance(item.get("text"), str):
            key = identifier(item.get("id"))
            self.parts[key] = item["text"]
            if item.get("phase") == "final_answer":
                self.final[key] = item["text"]

    def _complete(self, turn: Object) -> ResultEvent:
        for item in turn.get("items") or []:
            self._message(obj(item))
        ok = turn.get("status") == "completed"
        text = "\n\n".join((self.final or self.parts).values())
        if not ok:
            text = "Codex turn interrupted or failed. Check progress before retrying."
        return ResultEvent(
            type="result",
            session_id=self.thread,
            result=text,
            usage=self.usage,
            is_error=not ok,
            returncode=0 if ok else 1,
            num_turns=1,
        )

    def consume(self, event: Object) -> StreamEvent | None:
        params = event.get("params")
        if not isinstance(params, dict) or params.get("threadId") != self.thread:
            return None
        method = event.get("method")
        if method == "turn/completed":
            turn = obj(params.get("turn"))
            return self._complete(turn) if turn.get("id") == self.turn else None
        if params.get("turnId") != self.turn:
            return None
        return self._update(method, params)

    def _update(self, method: object, params: Object) -> StreamEvent | None:
        delta = params.get("delta")
        if method == "item/agentMessage/delta" and isinstance(delta, str):
            key = identifier(params.get("itemId"))
            self.parts[key] = self.parts.get(key, "") + delta
            return AssistantTextDelta(type="assistant", text=delta)
        if method == "item/reasoning/summaryTextDelta" and isinstance(delta, str):
            return ThinkingEvent(type="thinking", text=delta)
        if method == "item/completed":
            self._message(obj(params.get("item")))
        elif method == "item/started":
            item = obj(params.get("item"))
            kind = item.get("type")
            if kind in _TOOL_ITEMS:
                return ToolUseEvent(type="tool_use", tool_name=str(kind))
        elif method == "thread/compacted":
            return CompactBoundaryEvent(type="system", trigger="auto")
        elif method == "thread/tokenUsage/updated":
            usage = obj(obj(params.get("tokenUsage")).get("last"))
            for key, name in (("inputTokens", "input_tokens"), ("outputTokens", "output_tokens")):
                if type(usage.get(key)) is int:
                    self.usage[name] = usage[key]
        return None


async def _next(rpc: Rpc, timer: TimeoutController) -> Object:
    while True:
        try:
            async with asyncio.timeout(timer.remaining):
                return await rpc.next_event()
        except TimeoutError:
            if not timer.try_extend():
                raise


async def stream_turn(
    executable: str,
    cfg: CLIConfig,
    request: AgentRequest,
    prompt: str,
    turns: CodexTurns,
) -> AsyncGenerator[StreamEvent, None]:
    """Start exactly once. Never submit the prompt again after an ambiguous failure."""
    timeout = request.timeout_seconds if request.timeout_seconds is not None else 1800
    timer = request.timeout_controller or TimeoutController(
        TimeoutConfig(timeout_seconds=timeout, extend_on_activity=False)
    )
    timer.begin()
    warning = timer.start_warning_loop()
    started = time.monotonic()
    thread = None
    try:
        async with connect(executable, cfg, startup=timer.remaining) as rpc:
            async with asyncio.timeout(min(timer.remaining, 30)):
                thread = await _open_thread(rpc, cfg, request.resume_session)
            # Let TaskHub persist the session before Codex can start any work.
            yield SystemInitEvent(type="system", subtype="init", session_id=thread)
            async with asyncio.timeout(min(timer.remaining, 30)):
                turn = await _start_turn(rpc, cfg, thread, prompt)
            rpc.active = (thread, turn)
            output = _Output(thread, turn)
            with turns.register(ActiveTurn(request, rpc, thread, turn)):
                while True:
                    event = output.consume(await _next(rpc, timer))
                    if event is not None:
                        timer.record_activity()
                        if isinstance(event, ResultEvent):
                            result = event
                            break
                        yield event
    except TimeoutError:
        result = ResultEvent(type="result", session_id=thread, result="__TIMEOUT__", is_error=True)
    finally:
        if warning:
            warning.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await warning
    result.duration_ms = (time.monotonic() - started) * 1000
    yield result


async def read_limits(cfg: CLIConfig) -> list[tuple[int, int]]:
    """Read only window duration and remaining percentage, never account identifiers."""
    from shutil import which

    executable = which("codex")
    if not executable:
        return []
    async with asyncio.timeout(12), connect(executable, cfg) as rpc:
        response = await rpc.request("account/rateLimits/read", {})
    snapshot = obj(response.get("rateLimits"))
    windows = []
    for name in ("primary", "secondary"):
        window = snapshot.get(name)
        if isinstance(window, dict):
            minutes = window.get("windowDurationMins")
            used = window.get("usedPercent")
            if type(minutes) is int and minutes > 0 and type(used) is int and used >= 0:
                windows.append((minutes, max(0, 100 - used)))
    return windows
