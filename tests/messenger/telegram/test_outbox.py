"""Tests for the durable Telegram outbox."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

from aiogram.exceptions import TelegramNetworkError


async def test_drain_once_sends_and_retains_receipt(tmp_path: Path) -> None:
    from ductor_bot.messenger.telegram.outbox import drain_once, enqueue_text

    bot = MagicMock()
    sent = MagicMock()
    sent.message_id = 42
    bot.send_message = AsyncMock(return_value=sent)

    delivery_id = enqueue_text(
        tmp_path, chat_id=-1, text="hello", user_id=43, task_id="link", thread_id=22
    )

    assert delivery_id is not None
    assert (tmp_path / f"{delivery_id}.json").exists()

    record = json.loads((tmp_path / f"{delivery_id}.json").read_text())
    assert (
        record["transport"],
        record["chat_id"],
        record["thread_id"],
        record["user_id"],
        record["task_id"],
    ) == ("tg", -1, 22, 43, "link")
    sent_count = await drain_once(bot, tmp_path)

    assert sent_count == 1
    assert (tmp_path / "sent" / f"{delivery_id}.json").is_file()
    assert await drain_once(bot, tmp_path) == 0
    bot.send_message.assert_awaited_once()


async def test_drain_once_keeps_item_after_network_error(tmp_path: Path) -> None:
    from ductor_bot.messenger.telegram.outbox import drain_once, enqueue_text

    bot = MagicMock()
    bot.send_message = AsyncMock(
        side_effect=TelegramNetworkError(MagicMock(), "proxy unavailable"),
    )

    delivery_id = enqueue_text(
        tmp_path, chat_id=-1, text="hello", user_id=43, task_id="link", thread_id=22
    )

    assert delivery_id is not None
    path = tmp_path / f"{delivery_id}.json"
    before = json.loads(path.read_text(encoding="utf-8"))
    sent_count = await drain_once(bot, tmp_path, now=before["next_retry_at"])

    assert sent_count == 0
    assert json.loads(path.read_text()) == before
    payload = json.loads((tmp_path / "retry" / f"{delivery_id}.json").read_text())
    assert payload["attempts"] == 1
    assert payload["next_retry_at"] == before["next_retry_at"] + 30.0


async def test_upgrade_v021_preserves_pending_delivery_and_retry_time(tmp_path: Path) -> None:
    import os

    from ductor_bot.messenger.telegram.outbox import assert_quiescent, drain_once

    root = tmp_path
    queue = root / "legacy-id.json"
    old = {
        "delivery_id": "legacy-id",
        "chat_id": 100,
        "task_id": "work",
        "user_id": 42,
        "transport": "tg",
        "reply_to_message_id": None,
        "thread_id": None,
        "allowed_roots": None,
        "text": "finished",
        "status": "pending",
        "attempts": 2,
        "created_at": 1.0,
        "updated_at": 2.0,
        "next_retry_at": 62.0,
    }
    raw = json.dumps(old).encode()
    queue.write_bytes(raw)
    queue.chmod(0o644)
    bot = MagicMock()
    bot.send_message = AsyncMock(return_value=MagicMock(message_id=7))
    assert await drain_once(bot, root, now=61) == 0
    assert await drain_once(bot, root, now=62) == 1
    assert await drain_once(bot, root, now=63) == 0
    bot.send_message.assert_awaited_once()
    assert queue.read_bytes() == raw
    if os.name != "nt":
        assert queue.stat().st_mode & 0o777 == 0o600
    assert_quiescent(root)
