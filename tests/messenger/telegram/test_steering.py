"""Authenticated follow-ups must not be replayed as new queued messages."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from aiogram.types import Chat, Message, User

from ductor_bot.cli.codex_steering import Outcome, Target
from ductor_bot.config import AgentConfig
from ductor_bot.i18n import t
from ductor_bot.messenger.telegram.app import TelegramBot
from ductor_bot.messenger.telegram.middleware import AuthMiddleware, SequentialMiddleware
from ductor_bot.messenger.telegram.steering import steer_message


def _message(text: str, *, group: bool = True, user: int = 12) -> Message:
    return Message(
        message_id=1,
        date=datetime.now(UTC),
        chat=Chat(id=-10 if group else user, type="supergroup" if group else "private"),
        from_user=User(id=user, is_bot=False, first_name="test"),
        is_topic_message=group,
        message_thread_id=11 if group else None,
        text=text,
    )


@pytest.fixture
def orch() -> MagicMock:
    obj = MagicMock()
    obj.config = AgentConfig(allowed_user_ids=[12, 13], codex_app_server="auto")
    obj.text_denial.return_value = None
    obj.cli_service.codex_turns.steer = AsyncMock(return_value=Outcome.ACCEPTED)
    return obj


def _bot(orch: MagicMock) -> MagicMock:
    app = MagicMock()
    app._orchestrator = orch
    app._bot_username = "test_bot"
    app._bot.send_message = AsyncMock()
    return app


@pytest.mark.parametrize("outcome", list(Outcome))
async def test_live_message_precedes_chat_lock_and_dedupes(
    orch: MagicMock,
    outcome: Outcome,
) -> None:
    app = _bot(orch)
    orch.cli_service.codex_turns.steer.return_value = outcome
    middleware = SequentialMiddleware()
    middleware.set_steer_handler(lambda msg: TelegramBot._on_steer(app, msg))
    message = _message("correction")
    handler = AsyncMock()
    if outcome is Outcome.INACTIVE:
        await middleware(handler, message, {})
        handler.assert_awaited_once()
        app._bot.send_message.assert_not_awaited()
        return
    async with middleware.get_lock((-10, 11)):
        await asyncio.wait_for(middleware(handler, message, {}), 1)
        await asyncio.wait_for(middleware(handler, message, {}), 1)
    handler.assert_not_awaited()
    orch.cli_service.codex_turns.steer.assert_awaited_once_with(Target(-10, 11, 12), "correction")
    app._bot.send_message.assert_awaited_once()
    assert app._bot.send_message.await_args.kwargs["text"] == t("steer." + outcome.value)


@pytest.mark.parametrize("text", ["/new", "@other request", "/status", "!other", "/context max"])
async def test_commands_and_named_sessions_do_not_steer(orch: MagicMock, text: str) -> None:
    assert await steer_message(orch, _message(text), None) is None
    orch.cli_service.codex_turns.steer.assert_not_awaited()


async def test_explicit_and_disabled(orch: MagicMock) -> None:
    orch.config.codex_app_server = "explicit"
    assert await steer_message(orch, _message("normal input"), None) is None
    assert await steer_message(orch, _message("/steer task:abc next step"), None) == t(
        "steer.accepted"
    )
    orch.cli_service.codex_turns.steer.assert_awaited_once_with(
        Target(-10, 11, 12, "task:abc"), "next step"
    )
    orch.cli_service.codex_turns.steer.return_value = Outcome.INACTIVE
    assert await steer_message(orch, _message("/steer update"), None) == t("steer.inactive")
    orch.config.codex_app_server = "off"
    assert await steer_message(orch, _message("/steer update"), None) is None
    assert orch.cli_service.codex_turns.steer.await_count == 2


async def test_auth_and_group_addressing_precede_steer() -> None:
    handler = AsyncMock()
    auth = AuthMiddleware({12}, allowed_group_ids={-10})
    mw = SequentialMiddleware(group_mention_only=True)
    steer = AsyncMock(return_value=True)
    mw.set_steer_handler(steer)

    async def dispatch(message: Message, data: dict) -> None:
        await mw(handler, message, data)

    await auth(dispatch, _message("/steer text", user=13), {})
    await auth(dispatch, _message("not addressed"), {})
    steer.assert_not_awaited()
    handler.assert_not_awaited()


async def test_steer_respects_text_policy(orch: MagicMock) -> None:
    orch.text_denial.return_value = MagicMock(text="denied")
    assert await steer_message(orch, _message("/steer request"), None) == "denied"
    orch.cli_service.codex_turns.steer.assert_not_awaited()


async def test_no_retry_after_failed_telegram_ack(orch: MagicMock) -> None:
    app = _bot(orch)
    app._bot.send_message.side_effect = OSError()
    assert await TelegramBot._on_steer(app, _message("update")) is True
    orch.cli_service.codex_turns.steer.assert_awaited_once()


async def test_limits_only_in_private_admin_chat(orch: MagicMock) -> None:
    with patch(
        "ductor_bot.messenger.telegram.steering.read_limits", new_callable=AsyncMock
    ) as read:
        read.return_value = [(10080, 84)]
        for msg in [_message("/codex_limits"), _message("/codex_limits", group=False, user=13)]:
            assert await steer_message(orch, msg, None) == t("steer.limits_unavailable")
        read.assert_not_awaited()
        result = await steer_message(orch, _message("/codex_limits", group=False), None)
        assert result == t("steer.remaining", minutes=10080, percent=84)
        read.assert_awaited_once()
