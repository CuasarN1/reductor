"""Private, per-administrator notifications about Codex reserve transitions."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from ductor_bot.i18n import t
from ductor_bot.model_policy import (
    is_model_policy_admin,
    model_policy_admin_user_ids,
    resolve_model_policy,
)

if TYPE_CHECKING:
    from aiogram import Bot

    from ductor_bot.config import AgentConfig

logger = logging.getLogger(__name__)


class ModelAlerts:
    def __init__(self, bot: Bot, config: AgentConfig) -> None:
        self.bot = bot
        self.config = config
        self.sent: dict[tuple[int, int], tuple[str, str]] = {}

    async def run(self) -> None:
        while True:
            try:
                await self.check()
            except Exception:
                logger.exception("Codex reserve monitor failed")
            await asyncio.sleep(30)

    async def check(self) -> None:
        """Check the existing live inventory without starting another discovery."""
        config = self.config
        watched = set()
        for uid in config.allowed_user_ids:
            if is_model_policy_admin(config, uid):
                continue
            policy = resolve_model_policy(config.model_policy, uid)
            status = policy.reserve_status
            if status == "off":
                continue
            for admin in model_policy_admin_user_ids(config):
                if admin <= 0 or admin not in config.allowed_user_ids:
                    continue
                key = (admin, uid)
                watched.add(key)
                state = (status, policy.reserve_model)
                if self.sent.get(key, ("ready", "")) == state:
                    continue
                text = t(f"model.reserve_{status}", user=uid, model=policy.reserve_model)
                try:
                    await self.bot.send_message(chat_id=admin, text=text, parse_mode=None)
                except Exception as exc:
                    logger.warning("Codex reserve notification failed: %s", type(exc).__name__)
                    continue
                self.sent[key] = state
        self.sent = {key: value for key, value in self.sent.items() if key in watched}
