"""Handle steering only after Telegram authorization, addressing and deduplication."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from ductor_bot.cli.base import CLIConfig
from ductor_bot.cli.codex_app_server import read_limits
from ductor_bot.cli.codex_steering import Outcome, Target
from ductor_bot.i18n import t
from ductor_bot.messenger.telegram.handlers import build_reply_prompt, strip_mention
from ductor_bot.messenger.telegram.topic import get_session_key
from ductor_bot.model_policy import is_model_policy_admin

if TYPE_CHECKING:
    from aiogram.types import Message

    from ductor_bot.orchestrator.core import Orchestrator


async def _limits(orch: Orchestrator, message: Message) -> str:
    sender = message.from_user
    if (
        message.chat.type != "private"
        or not sender
        or not is_model_policy_admin(orch.config, sender.id)
        or orch.config.docker.enabled
        or orch.config.cli_parameters.codex
    ):
        return t("steer.limits_unavailable")
    try:
        windows = await read_limits(
            CLIConfig(
                provider="codex",
                working_dir=orch.paths.workspace,
                chat_id=message.chat.id,
                user_id=sender.id,
                process_label="codex_limits",
                process_registry=orch.process_registry,
            )
        )
    except (OSError, RuntimeError, ValueError):
        return t("steer.limits_unavailable")
    return "\n".join(
        t("steer.remaining", minutes=minutes, percent=percent) for minutes, percent in windows
    ) or t("steer.limits_unavailable")


async def steer_message(orch: Orchestrator, message: Message, username: str | None) -> str | None:
    """Return a receipt or None to enter ordinary sequential processing."""
    mode = orch.config.codex_app_server
    text = strip_mention(message.text or "", username).strip()
    if mode == "off" or not text:
        return None
    command, *args = text.split(maxsplit=1)
    if command.lower() == "/codex_limits":
        return await _limits(orch, message)
    explicit = command.lower() == "/steer"
    label = "main"
    if explicit:
        if not args:
            return t("steer.help")
        text = args[0]
        if text.startswith("task:"):
            match = re.fullmatch(r"(task:[A-Za-z0-9_-]+)\s+(.+)", text, re.DOTALL)
            if not match:
                return t("steer.help")
            label, text = match.groups()
    elif mode != "auto" or text.startswith(("/", "@", "!")):
        return None

    return await _apply(orch, message, text, label, explicit=explicit)


async def _apply(
    orch: Orchestrator, message: Message, text: str, label: str, *, explicit: bool
) -> str | None:
    key = get_session_key(message)
    if not key.user_id or message.sender_chat or (message.from_user and message.from_user.is_bot):
        return t("steer.inactive") if explicit else None
    prompt = build_reply_prompt(message, text)
    if denial := orch.text_denial(key, prompt):
        return denial.text if explicit else None
    outcome = await orch.cli_service.codex_turns.steer(
        Target(key.chat_id, key.topic_id, key.user_id, label), prompt
    )
    if outcome is Outcome.INACTIVE and not explicit:
        return None
    return t(f"steer.{outcome.value}")
