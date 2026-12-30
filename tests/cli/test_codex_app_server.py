"""Codex App Server protocol, process lifecycle and isolation tests. No network."""

from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ductor_bot.cli.base import CLIConfig
from ductor_bot.cli.codex_app_server import read_limits
from ductor_bot.cli.codex_rpc import Rpc, RpcRejectedError
from ductor_bot.cli.codex_steering import ActiveTurn, CodexTurns, Outcome, Target
from ductor_bot.cli.process_registry import ProcessRegistry
from ductor_bot.cli.service import CLIService, CLIServiceConfig
from ductor_bot.cli.types import AgentRequest
from ductor_bot.config import ModelRegistry

# Run a scripted peer through real subprocess pipes. It waits for a steer/interrupt
# before finishing, so a client that closes stdin or waits for EOF cannot pass.
_PEER = """
import json, sys
from pathlib import Path
def send(**msg):
    print(json.dumps(msg), flush=True)
def notice(method, **params):
    send(method=method, params={"threadId":"th", "turnId":"tr", **params})
for raw in sys.stdin:
    msg=json.loads(raw)
    with Path("requests").open("a") as out:
        print(raw.strip(),file=out)
    m=msg.get("method")
    key=msg.get("id")
    if m=="initialize":
        send(id=key,result={})
    elif m=="account/rateLimits/read":
        send(id=key,result={"accountId":"ignored","rateLimits":{
            "primary":{"usedPercent":35,"windowDurationMins":10080},"secondary":None}})
    elif m in ("thread/start","thread/resume"):
        send(id=key,result={"thread":{"id":"th"},"model":"codex-test"})
    elif m=="turn/start":
        send(id=key,result={"turn":{"id":"tr","status":"inProgress"}})
        if msg["params"]["input"][0]["text"]=="disconnect":
            break
        send(id=91,method="item/commandExecution/requestApproval",params={})
        notice("item/agentMessage/delta",threadId="other",itemId="alien",delta="wrong")
        notice("item/agentMessage/delta",turnId="old",itemId="old",delta="wrong")
        notice("item/agentMessage/delta",itemId="a",delta="initial")
    elif m in ("turn/steer","turn/interrupt"):
        send(id=key,result={"turnId":"tr"} if m=="turn/steer" else {})
        notice("thread/tokenUsage/updated",tokenUsage={"last":{"inputTokens":5,"outputTokens":2}})
        notice("item/started",item={"type":"commandExecution"})
        notice("item/completed",item={"type":"agentMessage","id":"a","text":"final","phase":"final_answer"})
        notice("turn/completed",turn={"id":"tr","status":"completed" if m=="turn/steer" else "interrupted"})
"""


@pytest.fixture
def service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> CLIService:
    spawn = asyncio.create_subprocess_exec

    async def peer(*args: str, **kwargs: object) -> asyncio.subprocess.Process:
        assert args == ("codex", "app-server", "--listen", "stdio://")
        return await spawn(sys.executable, "-I", "-S", "-u", "-c", _PEER, **kwargs)

    monkeypatch.setattr("shutil.which", lambda _name: "codex")
    monkeypatch.setattr("ductor_bot.cli.codex_provider.which", lambda _name: "codex")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", peer)
    return CLIService(
        config=CLIServiceConfig(
            working_dir=str(tmp_path),
            default_model="codex-test",
            provider="codex",
            max_turns=None,
            max_budget_usd=None,
            permission_mode="default",
            codex_app_server="auto",
        ),
        models=ModelRegistry(),
        available_providers=frozenset({"codex"}),
        process_registry=ProcessRegistry(),
    )


_REQUEST = AgentRequest(
    prompt="initial request",
    chat_id=10,
    topic_id=11,
    user_id=12,
    model_override="codex-test",
    provider_override="codex",
    context_window_override=300_000,
    interactive=True,
    timeout_seconds=5,
)
_KEY = Target(10, 11, 12)


def _requests(tmp_path: Path) -> list[dict]:
    return [json.loads(s) for s in (tmp_path / "requests").read_text().splitlines()]


@pytest.mark.parametrize("resume", [None, "th"])
async def test_live_request_steers_without_replaying(
    service: CLIService,
    tmp_path: Path,
    resume: str | None,
) -> None:
    seen: list[str] = []
    pids: list[int] = []
    checkpoints: list[str] = []
    tools = AsyncMock()

    def checkpoint(sid: str) -> None:
        assert sid == "th"
        if not checkpoints:
            assert not any(m.get("method") == "turn/start" for m in _requests(tmp_path))
        checkpoints.append(sid)

    async def on_text(text: str) -> None:
        seen.append(text)
        assert service._process_registry.has_active(10, 11)
        # RPC responses must still arrive while the stream consumer is busy.
        assert await service.codex_turns.steer(_KEY, "extra") is Outcome.ACCEPTED

    response = await asyncio.wait_for(
        service.execute_streaming(
            replace(
                _REQUEST,
                resume_session=resume,
                on_session_id=checkpoint,
                on_process_start=pids.append,
            ),
            on_text_delta=on_text,
            on_tool_activity=tools,
        ),
        timeout=6,
    )
    assert response.result == "final"
    assert response.session_id == "th"
    assert response.total_tokens == 7
    assert not response.is_error
    assert seen == ["initial"]
    assert len(pids) == 1
    assert checkpoints
    assert not service._process_registry.has_active(10, 11)
    assert await service.codex_turns.steer(_KEY, "later") is Outcome.INACTIVE
    tools.assert_awaited_once_with("commandExecution")
    messages = _requests(tmp_path)
    assert [m["method"] for m in messages if "method" in m] == [
        "initialize",
        "initialized",
        "thread/resume" if resume else "thread/start",
        "turn/start",
        "turn/steer",
    ]
    assert next(m for m in messages if m.get("id") == 91)["error"]["code"] == -32601
    thread = messages[2]["params"]
    assert thread["sandbox"] == "read-only"
    assert thread.get("threadId") == resume
    assert thread["config"] == {
        "model_context_window": 300_000,
        "model_auto_compact_token_limit": 270_000,
    }
    assert messages[-1]["params"] == {
        "threadId": "th",
        "expectedTurnId": "tr",
        "input": [{"type": "text", "text": "extra"}],
    }


async def test_mid_turn_disconnect_no_fallback(service: CLIService, tmp_path: Path) -> None:
    with patch("ductor_bot.cli.codex_provider.CodexCLI.send") as execute:
        response = await service.execute(replace(_REQUEST, prompt="disconnect"))
    assert response.is_error
    execute.assert_not_called()
    assert [m.get("method") for m in _requests(tmp_path)].count("turn/start") == 1
    assert not service._process_registry.has_active(10, 11)


async def test_wrong_resume_stops_before_turn(service: CLIService, tmp_path: Path) -> None:
    response = await service.execute(replace(_REQUEST, resume_session="other"))
    assert response.is_error
    assert "turn/start" not in [m.get("method") for m in _requests(tmp_path)]


async def test_timeout_removes_turn_and_process(service: CLIService) -> None:
    response = await service.execute(replace(_REQUEST, timeout_seconds=0.4))
    assert response.timed_out
    assert not service._process_registry.has_active(10, 11)
    assert await service.codex_turns.steer(_KEY, "late") is Outcome.INACTIVE


async def test_interrupt_uses_matching_turn(service: CLIService, tmp_path: Path) -> None:
    async def stop(_text: str) -> None:
        assert service._process_registry.interrupt_all(10) == 1

    response = await service.execute_streaming(_REQUEST, on_text_delta=stop)
    assert response.is_error
    assert _requests(tmp_path)[-1]["params"] == {"threadId": "th", "turnId": "tr"}
    assert _requests(tmp_path)[-1]["method"] == "turn/interrupt"


async def test_cancel_during_stream_cleans_up(service: CLIService) -> None:
    ready = asyncio.Event()

    async def hold(_text: str) -> None:
        ready.set()
        await asyncio.Event().wait()

    task = asyncio.create_task(service.execute_streaming(_REQUEST, on_text_delta=hold))
    await asyncio.wait_for(ready.wait(), 3)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not service._process_registry.has_active(10, 11)
    assert await service.codex_turns.steer(_KEY, "late") is Outcome.INACTIVE


def test_local_telegram_only_and_off_by_default(service: CLIService) -> None:
    assert service._interactive_codex(_REQUEST)
    for change in (
        {"interactive": False},
        {"user_id": None},
        {"transport": "mx"},
        {"provider_override": "claude"},
    ):
        assert not service._interactive_codex(replace(_REQUEST, **change))
    original = service._config
    for extra in (
        {"docker_container": "box"},
        {"codex_cli_parameters": ("--foo",)},
        {"codex_app_server": "off"},
    ):
        service.update_config(replace(original, **extra))
        assert not service._interactive_codex(_REQUEST)


def _fake_rpc() -> MagicMock:
    rpc = MagicMock(spec=Rpc)
    rpc.closed = False
    rpc.finished = set()
    rpc.request = AsyncMock(return_value={"turnId": "tr"})
    return rpc


async def test_target_isolated_and_policy_rechecked() -> None:
    denial = MagicMock(return_value=None)
    turns = CodexTurns(denial)
    rpc = _fake_rpc()
    with turns.register(ActiveTurn(_REQUEST, rpc, "th", "tr")):
        for delta in [{"chat_id": 2}, {"topic_id": None}, {"user_id": 7}, {"label": "task:other"}]:
            assert await turns.steer(replace(_KEY, **delta), "text") is Outcome.INACTIVE
        assert await CodexTurns(denial).steer(_KEY, "message") is Outcome.INACTIVE
        denial.return_value = "model no longer permitted"
        assert await turns.steer(_KEY, "text") is Outcome.REJECTED
        rpc.request.assert_not_awaited()


async def test_parallel_tasks_are_addressed_explicitly() -> None:
    turns = CodexTurns(lambda _r: None)
    a, b = _fake_rpc(), _fake_rpc()
    with (
        turns.register(ActiveTurn(replace(_REQUEST, process_label="task:a"), a, "th1", "tr")),
        turns.register(ActiveTurn(replace(_REQUEST, process_label="task:b"), b, "th2", "tr")),
    ):
        assert await turns.steer(_KEY, "message") is Outcome.INACTIVE
        assert await turns.steer(replace(_KEY, label="task:b"), "message") is Outcome.ACCEPTED
        b.request.assert_awaited_once()
        a.request.assert_not_awaited()


@pytest.mark.parametrize(
    ("reply", "outcome"),
    [
        ({"turnId": "stale"}, Outcome.UNCERTAIN),
        (TimeoutError(), Outcome.UNCERTAIN),
        (RpcRejectedError(), Outcome.REJECTED),
    ],
)
async def test_rejection_and_uncertain_ack_never_retry(reply: object, outcome: Outcome) -> None:
    turns = CodexTurns(lambda _r: None)
    rpc = _fake_rpc()
    if isinstance(reply, Exception):
        rpc.request.side_effect = reply
    else:
        rpc.request.return_value = reply
    with turns.register(ActiveTurn(_REQUEST, rpc, "th", "tr")):
        assert await turns.steer(_KEY, "test") is outcome
        rpc.finished.add(("th", "tr"))
        assert await turns.steer(_KEY, "late") is Outcome.REJECTED
    rpc.request.assert_awaited_once()


async def test_usage_read_returns_percentages_only(service: CLIService, tmp_path: Path) -> None:
    config = CLIConfig(
        provider="codex", working_dir=tmp_path, process_registry=service._process_registry
    )
    assert await read_limits(config) == [(10080, 65)]
    assert [m.get("method") for m in _requests(tmp_path)] == [
        "initialize",
        "initialized",
        "account/rateLimits/read",
    ]


async def test_waiting_update_cannot_cross_turn_boundary() -> None:
    turns = CodexTurns(lambda _r: None)
    old = ActiveTurn(_REQUEST, _fake_rpc(), "thread", "old")
    new = ActiveTurn(_REQUEST, _fake_rpc(), "thread", "new")
    async with old.lock:
        with turns.register(old):
            pending = asyncio.create_task(turns.steer(_KEY, "original"))
            await asyncio.sleep(0)
    with turns.register(new):
        assert await pending is Outcome.REJECTED
    new.rpc.request.assert_not_awaited()
    old.rpc.request.assert_not_awaited()
