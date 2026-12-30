"""Per-agent routing of follow-ups to an exact, currently active Codex turn."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

from ductor_bot.cli.codex_rpc import RpcRejectedError

if TYPE_CHECKING:
    from ductor_bot.cli.codex_rpc import Rpc
    from ductor_bot.cli.types import AgentRequest


class Outcome(Enum):
    INACTIVE = "inactive"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    UNCERTAIN = "uncertain"


@dataclass(frozen=True, slots=True)
class Target:
    # SessionKey equality deliberately ignores user_id, so never use it here.
    chat_id: int
    topic_id: int | None
    user_id: int
    label: str = "main"


@dataclass(slots=True)
class ActiveTurn:
    request: AgentRequest
    rpc: Rpc
    thread_id: str
    turn_id: str
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class CodexTurns:
    def __init__(self, denial: Callable[[AgentRequest], str | None]) -> None:
        self._turns: dict[Target, ActiveTurn] = {}
        self._denial = denial

    @contextmanager
    def register(self, turn: ActiveTurn) -> Iterator[None]:
        req = turn.request
        if req.transport != "tg" or not req.user_id:
            raise ValueError("Missing authenticated Telegram actor")
        key = Target(req.chat_id, req.topic_id, req.user_id, req.process_label)
        if key in self._turns:
            raise RuntimeError("Ambiguous active Codex turn")
        self._turns[key] = turn
        try:
            yield
        finally:
            self._turns.pop(key, None)

    async def steer(self, key: Target, text: str) -> Outcome:
        turn = self._turns.get(key)
        if turn is None:
            return Outcome.INACTIVE
        async with turn.lock:
            if (
                self._turns.get(key) is not turn
                or turn.rpc.closed
                or (turn.thread_id, turn.turn_id) in turn.rpc.finished
            ):
                return Outcome.REJECTED
            if not text.strip() or self._denial(turn.request):
                return Outcome.REJECTED
            try:
                async with asyncio.timeout(8):
                    result = await turn.rpc.request(
                        "turn/steer",
                        {
                            "threadId": turn.thread_id,
                            "expectedTurnId": turn.turn_id,
                            "input": [{"type": "text", "text": text}],
                        },
                    )
            except RpcRejectedError:
                return Outcome.REJECTED
            except (OSError, RuntimeError, ValueError):
                return Outcome.UNCERTAIN
            return Outcome.ACCEPTED if result.get("turnId") == turn.turn_id else Outcome.UNCERTAIN
