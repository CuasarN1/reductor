"""Tests for dynamic Codex model discovery."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ductor_bot.cli.codex_discovery import CodexModelInfo, discover_codex_models

_INIT_RESPONSE = json.dumps(
    {
        "id": 1,
        "result": {"userAgent": "ductor/0.98.0"},
    }
)

_MODEL_LIST_RESPONSE = json.dumps(
    {
        "id": 2,
        "result": {
            "data": [
                {
                    "id": "gpt-5.2-codex",
                    "displayName": "gpt-5.2-codex",
                    "description": "Frontier agentic coding model.",
                    "supportedReasoningEfforts": [
                        {"reasoningEffort": "low", "description": "Fast"},
                        {"reasoningEffort": "medium", "description": "Balanced"},
                        {"reasoningEffort": "high", "description": "Deep"},
                        {"reasoningEffort": "xhigh", "description": "Extra deep"},
                    ],
                    "defaultReasoningEffort": "medium",
                    "isDefault": True,
                },
                {
                    "id": "gpt-5.1-codex-mini",
                    "displayName": "gpt-5.1-codex-mini",
                    "description": "Cheaper, faster.",
                    "supportedReasoningEfforts": [
                        {"reasoningEffort": "medium", "description": "Default"},
                        {"reasoningEffort": "high", "description": "Deep"},
                    ],
                    "defaultReasoningEffort": "medium",
                    "isDefault": False,
                },
            ],
            "nextCursor": None,
        },
    }
)

_ACCOUNT_RESPONSE = json.dumps({"id": 3, "result": {"account": {"type": "chatgpt"}}})
_STDOUT = f"{_INIT_RESPONSE}\n{_ACCOUNT_RESPONSE}\n{_MODEL_LIST_RESPONSE}\n"


def _mock_process(stdout: str = _STDOUT, returncode: int = 0) -> AsyncMock:
    proc = MagicMock()
    proc.stdin = MagicMock()
    proc.stdin.write = MagicMock()
    proc.stdin.drain = AsyncMock()
    proc.stdin.close = MagicMock()
    proc.stdout = MagicMock()
    lines = [f"{line}\n".encode() for line in stdout.splitlines()] + [b""]
    proc.stdout.readline = AsyncMock(side_effect=lines)
    proc.returncode = returncode
    proc.kill = MagicMock()
    proc.wait = AsyncMock(return_value=returncode)
    return proc


async def test_discover_models_parses_response() -> None:
    proc = _mock_process()
    with (
        patch("ductor_bot.cli.codex_discovery.which", return_value="/usr/bin/codex"),
        patch("asyncio.create_subprocess_exec", return_value=proc),
    ):
        models = await discover_codex_models()

    requests = [
        json.loads(line)
        for call in proc.stdin.write.call_args_list
        for line in call.args[0].splitlines()
    ]
    assert [r["method"] for r in requests] == [
        "initialize",
        "initialized",
        "account/read",
        "model/list",
    ]
    assert requests[-1]["params"]["includeHidden"] is True
    assert len(models) == 2

    first = models[0]
    assert first.id == "gpt-5.2-codex"
    assert first.display_name == "gpt-5.2-codex"
    assert first.supported_efforts == ("low", "medium", "high", "xhigh")
    assert first.default_effort == "medium"
    assert first.is_default is True

    second = models[1]
    assert second.id == "gpt-5.1-codex-mini"
    assert second.supported_efforts == ("medium", "high")
    assert second.is_default is False
    proc.stdin.close.assert_not_called()


async def test_discover_models_codex_not_installed() -> None:
    with patch("ductor_bot.cli.codex_discovery.which", return_value=None):
        models = await discover_codex_models()
    assert models == []


async def test_discover_models_timeout() -> None:
    async def _hang() -> bytes:
        await asyncio.sleep(1)
        return b""

    proc = _mock_process(stdout="")
    proc.stdout.readline = AsyncMock(side_effect=_hang)
    proc.kill = MagicMock()

    with (
        patch("ductor_bot.cli.codex_discovery.which", return_value="/usr/bin/codex"),
        patch("asyncio.create_subprocess_exec", return_value=proc),
    ):
        models = await discover_codex_models(deadline=0.1)

    assert models == []
    proc.kill.assert_called()


async def test_discover_models_invalid_json() -> None:
    proc = _mock_process(stdout="not json at all\n")
    with (
        patch("ductor_bot.cli.codex_discovery.which", return_value="/usr/bin/codex"),
        patch("asyncio.create_subprocess_exec", return_value=proc),
    ):
        models = await discover_codex_models()
    assert models == []


async def test_discover_models_spawn_error() -> None:
    with (
        patch("ductor_bot.cli.codex_discovery.which", return_value="/usr/bin/codex"),
        patch("asyncio.create_subprocess_exec", side_effect=OSError("exec failed")),
    ):
        models = await discover_codex_models()
    assert models == []


async def test_codex_model_info_is_frozen() -> None:
    info = CodexModelInfo(
        id="test",
        display_name="Test",
        description="A test model",
        supported_efforts=("medium", "high"),
        default_effort="medium",
        is_default=False,
    )
    with pytest.raises(AttributeError):
        info.id = "changed"  # type: ignore[misc]


@pytest.mark.parametrize(
    "reply",
    [
        _MODEL_LIST_RESPONSE,
        _STDOUT.replace(_INIT_RESPONSE, json.dumps({"id": 1, "error": {}})),
        _STDOUT.replace(_ACCOUNT_RESPONSE, json.dumps({"id": 3, "result": {"account": None}})),
        _STDOUT.replace('"nextCursor": null', '"nextCursor": "partial"'),
        _STDOUT.replace('"nextCursor"', '"unknown"'),
        _STDOUT.replace("gpt-5.1-codex-mini", "gpt-5.2-codex"),
        _STDOUT.replace('"medium"', "null"),
    ],
)
async def test_discovery_rejects_untrusted_inventory(reply: str) -> None:
    with (
        patch("ductor_bot.cli.codex_discovery.which", return_value="/mock/codex"),
        patch("asyncio.create_subprocess_exec", return_value=_mock_process(reply)),
    ):
        assert await discover_codex_models() == []


async def test_unknown_valid_effort_names_do_not_hide_the_inventory():
    value = json.loads(_MODEL_LIST_RESPONSE)
    for model in value["result"]["data"]:
        model["supportedReasoningEfforts"].extend(
            {"reasoningEffort": effort} for effort in ("max", "ultra", "persistent")
        )
    reply = _STDOUT.replace(_MODEL_LIST_RESPONSE, json.dumps(value))
    with (
        patch("ductor_bot.cli.codex_discovery.which", return_value="/mock/codex"),
        patch("asyncio.create_subprocess_exec", return_value=_mock_process(reply)),
    ):
        models = await discover_codex_models()
    assert len(models) == len(value["result"]["data"])
    for model in models:
        assert not {"max", "ultra", "persistent"}.intersection(model.supported_efforts)
