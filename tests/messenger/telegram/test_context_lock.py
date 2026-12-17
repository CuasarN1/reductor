"""Context callbacks share the ordinary per-topic serialization lock."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

from ductor_bot.orchestrator.registry import OrchestratorResult
from ductor_bot.session import SessionKey
from tests.messenger.telegram.test_app import _make_tg_bot


async def test_context_callback_waits_for_active_topic_turn() -> None:
    bot, _telegram = _make_tg_bot()
    bot._orchestrator = MagicMock()
    key = SessionKey.telegram(-100, 7, 21)
    lock = bot._sequential.get_lock(key.lock_key)
    await lock.acquire()
    try:
        with (
            patch(
                "ductor_bot.orchestrator.commands.cmd_context", new_callable=AsyncMock
            ) as command,
            patch(
                "ductor_bot.messenger.telegram.app.edit_selector_response", new_callable=AsyncMock
            ) as edit,
        ):
            command.return_value = OrchestratorResult(text="saved")
            task = asyncio.create_task(bot._route_special_callback(key, 1, "cx:max"))
            await asyncio.sleep(0)
            assert not command.called
            assert not edit.called
            lock.release()
            assert await task
            command.assert_awaited_once()
            edit.assert_awaited_once()
    finally:
        if lock.locked():
            lock.release()
