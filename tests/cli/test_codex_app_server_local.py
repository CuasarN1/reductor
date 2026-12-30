"""Optional integration check with Codex itself and a loopback Responses fixture."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from ductor_bot.cli.codex_steering import ActiveTurn, Outcome, Target
from ductor_bot.cli.process_registry import ProcessRegistry
from ductor_bot.cli.service import CLIService, CLIServiceConfig
from ductor_bot.cli.types import AgentRequest
from ductor_bot.config import ModelRegistry

_CODEX = os.getenv("REDUCTOR_TEST_CODEX")
_MODEL = "gpt-6.3-astra"


def _response(index: int) -> web.Response:
    text = f"answer-{index}"
    item = {
        "type": "message",
        "id": f"msg_{index}",
        "role": "assistant",
        "phase": "final_answer",
        "content": [{"type": "output_text", "text": text}],
    }
    events = [
        {"type": "response.created", "response": {"id": f"response_{index}"}},
        {"type": "response.output_item.added", "item": {**item, "content": []}},
        {"type": "response.output_text.delta", "delta": text},
        {"type": "response.output_item.done", "item": item},
        {
            "type": "response.completed",
            "response": {
                "id": f"response_{index}",
                "status": "completed",
                "usage": {"input_tokens": 20, "output_tokens": 2, "total_tokens": 22},
            },
        },
    ]
    return web.Response(
        text="".join(f"data: {json.dumps(event)}\n\n" for event in events),
        content_type="text/event-stream",
    )


@pytest.mark.skipif(not _CODEX, reason="Set REDUCTOR_TEST_CODEX to a local Codex executable")
async def test_stdio_steer_and_resume_with_local_model(tmp_path: Path) -> None:
    assert _CODEX
    binary = Path(_CODEX)
    assert binary.is_absolute()
    root = tmp_path
    received: list[bool] = []
    first = asyncio.Event()
    release = asyncio.Event()

    async def respond(request: web.Request) -> web.Response:
        body = await request.read()
        if request.headers.get("Content-Encoding") == "zstd":
            from compression import zstd

            body = zstd.decompress(body)
        index = len(received)
        received.append(b"extra-detail" in body)
        if index == 0:
            first.set()
            await asyncio.wait_for(release.wait(), 10)
        return _response(index)

    app = web.Application()
    app.router.add_post("/v1/responses", respond)
    registry = ProcessRegistry()
    service = CLIService(
        config=CLIServiceConfig(
            working_dir=str(root),
            default_model=_MODEL,
            provider="codex",
            max_turns=None,
            max_budget_usd=None,
            permission_mode="default",
            codex_app_server="auto",
        ),
        models=ModelRegistry(),
        available_providers=frozenset({"codex"}),
        process_registry=registry,
    )
    request = AgentRequest(
        prompt="test only",
        model_override=_MODEL,
        provider_override="codex",
        chat_id=10,
        user_id=12,
        interactive=True,
        timeout_seconds=18,
    )
    registered = asyncio.Event()
    register = service.codex_turns.register

    @contextmanager
    def track(turn: ActiveTurn) -> Iterator[None]:
        with register(turn):
            registered.set()
            yield

    env = {"HOME": str(root), "CODEX_HOME": str(root), "PATH": os.defpath}
    async with TestServer(app) as server:
        config = f"""model = "{_MODEL}"
model_provider = "localcheck"
check_for_update_on_startup = false
[model_providers.localcheck]
name = "localcheck"
base_url = "{server.make_url("/v1")}"
wire_api = "responses"
request_max_retries = 0
stream_max_retries = 0
[projects.{json.dumps(str(root))}]
trust_level = "trusted"
"""
        await asyncio.to_thread((root / "config.toml").write_text, config, encoding="utf-8")
        with (
            patch.object(service.codex_turns, "register", track),
            patch("ductor_bot.cli.codex_provider.which", return_value=str(binary)),
            patch("ductor_bot.cli.codex_rpc.build_subprocess_env", return_value=env),
        ):
            task = asyncio.create_task(service.execute(request))
            try:
                async with asyncio.timeout(12):
                    await first.wait()
                    await registered.wait()
                    outcome = await service.codex_turns.steer(Target(10, None, 12), "extra-detail")
            finally:
                release.set()
                response = await task
            assert outcome is Outcome.ACCEPTED
            assert not response.is_error
            assert response.session_id
            assert received[0] is False
            assert any(received[1:])
            resumed = await service.execute(
                replace(request, resume_session=response.session_id, prompt="continue")
            )
            assert not resumed.is_error
            assert resumed.session_id == response.session_id
    assert not registry.has_active(10)
