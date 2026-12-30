"""Central message bus: intake, lock, inject, deliver."""

from __future__ import annotations

import logging
import secrets
from collections.abc import Awaitable, Callable
from typing import Protocol, runtime_checkable

from ductor_bot.bus.envelope import DeliveryMode, Envelope, LockMode, Origin
from ductor_bot.bus.lock_pool import LockPool
from ductor_bot.tasks.delivery import DeliveryCheckpoint

logger = logging.getLogger(__name__)


@runtime_checkable
class TransportAdapter(Protocol):
    """Protocol for transport-specific delivery."""

    @property
    def transport_name(self) -> str:
        """Short identifier for this transport (e.g. ``"tg"``, ``"mx"``)."""
        ...

    async def deliver(self, envelope: Envelope) -> None:
        """Send the envelope's result to the targeted chat."""
        ...

    async def deliver_broadcast(self, envelope: Envelope) -> None:
        """Send the envelope's result to all allowed users."""
        ...


@runtime_checkable
class SessionInjector(Protocol):
    """Protocol for injecting a prompt into the active CLI session.

    Implemented by the Orchestrator.  The bus calls this when
    ``envelope.needs_injection`` is True.
    """

    async def inject_prompt(  # noqa: PLR0913
        self,
        prompt: str,
        chat_id: int,
        label: str,
        *,
        topic_id: int | None = None,
        transport: str = "tg",
        user_id: int | None = None,
    ) -> str:
        """Execute *prompt* in the active session. Returns response text."""
        ...


class MessageBus:
    """Central coordinator for all background message routing.

    Usage::

        bus = MessageBus()
        bus.register_transport(TelegramTransport(bot))
        bus.set_injector(orchestrator)

        # Any observer callback:
        await bus.submit(from_cron_result(title, text, status))
    """

    def __init__(self, lock_pool: LockPool | None = None) -> None:
        self._locks = lock_pool if lock_pool is not None else LockPool()
        self._transports: list[TransportAdapter] = []
        self._injector: SessionInjector | None = None
        self._pre_deliver: Callable[[Envelope], Awaitable[None]] | None = None
        self._audit: Callable[[Envelope], Awaitable[None]] | None = None

    @property
    def lock_pool(self) -> LockPool:
        """The shared lock pool."""
        return self._locks

    def register_transport(self, transport: TransportAdapter) -> None:
        """Add a transport adapter for delivery."""
        self._transports.append(transport)

    def set_injector(self, injector: SessionInjector) -> None:
        """Set the session injector (typically the Orchestrator)."""
        self._injector = injector

    def set_pre_deliver_hook(self, hook: Callable[[Envelope], Awaitable[None]]) -> None:
        """Optional hook called after injection but before delivery.

        Useful for transport-specific actions like typing indicators
        or pre-delivery notifications.
        """
        self._pre_deliver = hook

    def set_audit_hook(self, hook: Callable[[Envelope], Awaitable[None]]) -> None:
        """Optional audit hook called for every submitted envelope."""
        self._audit = hook

    async def submit(self, envelope: Envelope) -> None:
        """Route an envelope: assign ID, acquire lock, inject, deliver."""
        if envelope.origin in {Origin.TASK_RESULT, Origin.TASK_QUESTION}:
            if (
                envelope.transport not in ("tg", "mx")
                or type(envelope.chat_id) is not int
                or not envelope.chat_id
            ):
                logger.warning("Task delivery has no verified destination")
                return
            if type(envelope.user_id) is not int or envelope.user_id <= 0:
                # A legacy result may still be delivered to its recorded chat,
                # but it cannot authorize a new CLI turn.
                envelope.needs_injection = False
        if not envelope.envelope_id:
            envelope.envelope_id = secrets.token_hex(6)

        if self._audit:
            try:
                await self._audit(envelope)
            except Exception:
                logger.exception("Audit hook failed for envelope %s", envelope.envelope_id)

        logger.debug(
            "Bus submit: origin=%s chat=%d delivery=%s lock=%s inject=%s",
            envelope.origin.value,
            envelope.chat_id,
            envelope.delivery.value,
            envelope.lock_mode.value,
            envelope.needs_injection,
        )

        if envelope.lock_mode == LockMode.REQUIRED:
            lock = self._locks.get(envelope.lock_key)
            async with lock:
                await self._process(envelope)
        else:
            await self._process(envelope)

    async def _process(self, envelope: Envelope) -> None:
        """Inject if needed, then deliver."""
        claimed = envelope.metadata.get("delivery_checkpoint")
        checkpoint = (
            DeliveryCheckpoint(
                envelope.metadata.get("task_folder", ""),
                envelope.metadata.get("task_id", ""),
                envelope.envelope_id,
                claimed,
                envelope.metadata.get(
                    "delivery_payload",
                    {
                        "chat_id": envelope.chat_id,
                        "topic_id": envelope.topic_id,
                        "prompt": envelope.prompt,
                        "result_text": envelope.result_text,
                        "status": envelope.status,
                        "provider": envelope.provider,
                        "model": envelope.model,
                        "session_id": envelope.session_id,
                        "transport": envelope.transport,
                    },
                ),
            )
            if claimed
            else None
        )
        saved = checkpoint.read() if checkpoint else None
        if saved and saved.get("state") == "done":
            return
        if saved and saved.get("state") == "prepared":
            envelope.result_text = saved["result_text"]
        elif envelope.needs_injection and self._injector and envelope.prompt:
            label = f"{envelope.origin.value}:{envelope.envelope_id}"
            try:
                response = await self._injector.inject_prompt(
                    envelope.prompt,
                    envelope.chat_id,
                    label,
                    topic_id=envelope.topic_id,
                    transport=envelope.transport,
                    user_id=envelope.user_id,
                )
                envelope.result_text = response
            except Exception:
                logger.exception(
                    "Injection failed: origin=%s chat=%d",
                    envelope.origin.value,
                    envelope.chat_id,
                )
                envelope.is_error = True
                if not envelope.result_text:
                    envelope.result_text = f"Error processing {envelope.origin.value} result"

        if checkpoint:
            checkpoint.save({"state": "prepared", "result_text": envelope.result_text})
        if self._pre_deliver:
            await self._pre_deliver(envelope)

        await self._deliver(envelope)
        if checkpoint:
            checkpoint.save({"state": "done"})

    async def _deliver(self, envelope: Envelope) -> None:  # noqa: C901, PLR0912 -- transport failure policy
        """Route to the correct transport(s) with cascading fallback."""
        if not self._transports:
            if envelope.metadata.get("delivery_checkpoint"):
                raise RuntimeError("No transport for durable task result")
            logger.warning(
                "No transports registered — envelope lost: origin=%s chat=%d",
                envelope.origin.value,
                envelope.chat_id,
            )
            return

        # BROADCAST goes to all transports unconditionally.
        if envelope.delivery == DeliveryMode.BROADCAST:
            for transport in self._transports:
                try:
                    await transport.deliver_broadcast(envelope)
                except Exception:
                    logger.exception(
                        "Broadcast delivery failed: %s",
                        type(transport).__name__,
                    )
            return

        # UNICAST: filter by transport name.
        target_transport = envelope.transport
        if target_transport:
            matching = [t for t in self._transports if t.transport_name == target_transport]
            others = [t for t in self._transports if t.transport_name != target_transport]
        else:
            # No transport specified -> deliver to all (backward compat).
            matching = list(self._transports)
            others = []

        if not matching and envelope.metadata.get("delivery_checkpoint"):
            raise RuntimeError("Target transport unavailable for durable task result")
        for transport in matching:
            try:
                await transport.deliver(envelope)
            except Exception:
                if envelope.metadata.get("delivery_checkpoint"):
                    raise
                logger.exception(
                    "Transport delivery failed: origin=%s transport=%s",
                    envelope.origin.value,
                    type(transport).__name__,
                )

        # Cascading fallback: target transport not registered at all.
        if not matching and envelope.origin in {
            Origin.TASK_RESULT,
            Origin.TASK_QUESTION,
            Origin.WEBHOOK_WAKE,
        }:
            logger.warning("Scoped delivery transport unavailable")
            return
        if not matching and others:
            logger.warning(
                "Transport '%s' not available for envelope origin=%s, falling back to %s",
                target_transport,
                envelope.origin.value,
                others[0].transport_name,
            )
            fallback_env = Envelope(
                origin=envelope.origin,
                chat_id=0,
                result_text=(
                    f"**Delivery fallback**\n\n"
                    f"Target transport '{target_transport}' is not available.\n\n"
                    f"---\n{envelope.result_text or ''}"
                ),
                status=envelope.status,
                delivery=DeliveryMode.BROADCAST,
                lock_mode=envelope.lock_mode,
                metadata=envelope.metadata,
            )
            try:
                await others[0].deliver_broadcast(fallback_env)
            except Exception:
                logger.exception("Fallback delivery also failed")
