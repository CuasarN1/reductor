"""Durable Telegram outbox with payload-bound, fail-closed sent receipts."""

from __future__ import annotations

import asyncio
import logging
import math
import os
import re
import stat
import time
import uuid
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from ductor_bot.infra.receipt_store import ReceiptDirectory, decode, digest, encode
from ductor_bot.messenger.telegram.sender import SendRichOpts, send_rich
from ductor_bot.tasks.delivery import validate_component
from ductor_bot.tasks.ownership import RegistryOwner

if TYPE_CHECKING:
    from aiogram import Bot

logger = logging.getLogger(__name__)
DEFAULT_RETRY_SECONDS = 30.0
_MAX_TIMESTAMP = 253402300799  # Last second of year 9999; no float coercion of huge ints.
_MAX_ATTEMPTS = 2**31 - 1
_PAYLOAD = {"delivery_id", "chat_id", "reply_to_message_id", "thread_id", "allowed_roots", "text"}
_FIELDS = _PAYLOAD | {
    "schema_version",
    "deduplicate",
    "status",
    "attempts",
    "created_at",
    "updated_at",
    "next_retry_at",
}


_ROUTING_FIELDS = {"task_id", "user_id", "transport"}
_V021_FIELDS = (_FIELDS | _ROUTING_FIELDS) - {"schema_version", "deduplicate"}


def outbox_dir(ductor_home: Path) -> Path:
    return ductor_home / "state" / "telegram_outbox"


def _now() -> float:
    return time.time()


def _number(value: object) -> bool:
    if type(value) not in (int, float):
        return False
    number = cast("int | float", value)
    return 0 <= number <= _MAX_TIMESTAMP and math.isfinite(number)


def _routing_integer(value: object) -> bool:
    return type(value) is int and -(2**63) <= value < 2**63


def _validate_item(raw: bytes, delivery_id: str) -> dict[str, Any]:
    item = decode(raw)
    if set(item) == _V021_FIELDS:
        # Keep the original queued bytes, retry count, and delivery identity.
        item.update(schema_version=1, deduplicate=False)
    if (
        set(item) not in (_FIELDS, _FIELDS | _ROUTING_FIELDS)
        or type(item["schema_version"]) is not int
        or item["schema_version"] != 1
    ):
        raise ValueError("Invalid outbox schema")
    if "transport" in item and (
        item["transport"] != "tg"
        or type(item["task_id"]) is not str
        or (item["user_id"] is not None and not _routing_integer(item["user_id"]))
    ):
        raise ValueError("Invalid outbox actor scope")
    if item["delivery_id"] != delivery_id or item["status"] != "pending":
        raise ValueError("Outbox identity/state mismatch")
    validate_component(delivery_id)
    if type(item["deduplicate"]) is not bool or not _routing_integer(item["chat_id"]):
        raise ValueError("Invalid outbox identity types")
    if any(
        item[k] is not None and not _routing_integer(item[k])
        for k in ("reply_to_message_id", "thread_id")
    ):
        raise ValueError("Invalid outbox routing")
    if type(item["text"]) is not str or not item["text"].strip():
        raise ValueError("Invalid outbox text")
    roots = item["allowed_roots"]
    if roots is not None and (type(roots) is not list or any(type(v) is not str for v in roots)):
        raise ValueError("Invalid outbox roots")
    if (
        type(item["attempts"]) is not int
        or not 0 <= item["attempts"] <= _MAX_ATTEMPTS
        or not all(_number(item[k]) for k in ("created_at", "updated_at", "next_retry_at"))
    ):
        raise ValueError("Invalid outbox retry state")
    return item


def _payload_hash(item: dict[str, Any]) -> str:
    return digest({k: item[k] for k in sorted(_PAYLOAD)})


def _sent(directory: ReceiptDirectory, item: dict[str, Any]) -> bool:
    raw = directory.read(item["delivery_id"] + ".json")
    if raw is None:
        return False
    value = decode(raw)
    if set(value) != {"schema_version", "state", "delivery_id", "payload_sha256", "sent_at"}:
        raise ValueError("Invalid sent receipt schema; queued result retained")
    if (
        type(value["schema_version"]) is not int
        or value["schema_version"] != 1
        or value["state"] != "sent"
        or value["delivery_id"] != item["delivery_id"]
        or value["payload_sha256"] != _payload_hash(item)
        or not _number(value["sent_at"])
    ):
        raise ValueError("Sent receipt mismatch; queued result retained")
    return True


def _retry_state(raw: bytes | None, item: dict[str, Any]) -> dict[str, Any]:
    if raw is None:
        return {"attempts": item["attempts"], "next_retry_at": item["next_retry_at"]}
    value = decode(raw)
    if (
        set(value) != {"schema_version", "payload_sha256", "attempts", "next_retry_at"}
        or type(value["schema_version"]) is not int
        or value["schema_version"] != 1
        or value["payload_sha256"] != _payload_hash(item)
        or type(value["attempts"]) is not int
        or not 0 <= value["attempts"] <= _MAX_ATTEMPTS
        or not _number(value["next_retry_at"])
    ):
        raise ValueError("Invalid retry receipt; queue retained")
    return value


def enqueue_text(  # noqa: PLR0913
    root: Path,
    *,
    chat_id: int,
    text: str,
    reply_to_message_id: int | None = None,
    thread_id: int | None = None,
    allowed_roots: Sequence[Path] | None = None,
    delivery_id: str | None = None,
    user_id: int | None = None,
    task_id: str = "",
) -> str | None:
    clean = text.strip()
    if not clean:
        return None
    now = _now()
    did = validate_component(delivery_id or f"{int(now)}-{uuid.uuid4().hex}")
    item = {
        "schema_version": 1,
        "delivery_id": did,
        "task_id": task_id,
        "user_id": user_id,
        "transport": "tg",
        "deduplicate": delivery_id is not None,
        "chat_id": chat_id,
        "reply_to_message_id": reply_to_message_id,
        "thread_id": thread_id,
        "allowed_roots": [str(p) for p in allowed_roots] if allowed_roots else None,
        "text": clean,
        "status": "pending",
        "attempts": 0,
        "created_at": now,
        "updated_at": now,
        "next_retry_at": now,
    }
    _validate_item(encode(item), did)
    with (
        ReceiptDirectory(root, create=True) as directory,
        ReceiptDirectory(root / "sent", create=True) as receipts,
    ):
        directory.recover_publications(_validate_item)
        previous = directory.read_publication(did + ".json", _validate_item)
        if previous is not None:
            queued = _validate_item(previous, did)
            if _payload_hash(queued) != _payload_hash(item) or (
                "transport" in queued and any(queued[k] != item[k] for k in _ROUTING_FIELDS)
            ):
                raise ValueError("Delivery id reused for different queued payload or actor scope")
        if _sent(receipts, item) or previous is not None:
            return did
        directory.write(did + ".json", encode(item), None, exclusive=True)
    return did


async def _drain_locked(  # noqa: C901 -- explicit receipt/send/retry transitions
    bot: Bot, root: Path, *, owner: RegistryOwner, limit: int = 20, now: float | None = None
) -> int:
    current = _now() if now is None else now
    if not _number(current):
        raise ValueError("Invalid drain timestamp")
    sent = 0
    with ReceiptDirectory(root, guard=owner.assert_owned) as directory:
        directory.recover_publications(_validate_item)
        paths = sorted(name for name in directory.names() if name.endswith(".json"))
    attempted = 0
    for name in paths:
        if attempted >= limit:
            break
        did = validate_component(name.removesuffix(".json"))
        with (
            ReceiptDirectory(root, guard=owner.assert_owned) as directory,
            ReceiptDirectory(root / "sent", create=True, guard=owner.assert_owned) as receipts,
        ):
            raw = directory.read_publication(name, _validate_item)
            if raw is None:
                continue
            item = _validate_item(raw, did)
            if _sent(receipts, item):
                if directory.read_publication(name, _validate_item) != raw:
                    raise ValueError("Queue changed while checking sent receipt")
                _require_receipt(receipts, item)
                continue
        with ReceiptDirectory(root / "retry", create=True, guard=owner.assert_owned) as retry:
            retry_raw = retry.read(name)
            retry_state = _retry_state(retry_raw, item)
        if max(item["next_retry_at"], retry_state["next_retry_at"]) > current:
            continue
        attempted += 1
        opts = SendRichOpts(
            reply_to_message_id=item["reply_to_message_id"],
            thread_id=item["thread_id"],
            allowed_roots=[Path(v) for v in item["allowed_roots"]]
            if item["allowed_roots"]
            else None,
            raise_network_errors=True,
            user_id=item.get("user_id"),
            task_id=item.get("task_id", ""),
        )
        try:
            await send_rich(bot, item["chat_id"], item["text"], opts)
        except Exception:
            attempts = min(retry_state["attempts"] + 1, _MAX_ATTEMPTS)
            retry_value = {
                "schema_version": 1,
                "payload_sha256": _payload_hash(item),
                "attempts": attempts,
                "next_retry_at": min(
                    current + min(DEFAULT_RETRY_SECONDS * attempts, 300.0), _MAX_TIMESTAMP
                ),
            }
            with ReceiptDirectory(root / "retry", guard=owner.assert_owned) as retry:
                retry.write(name, encode(retry_value), retry_raw)
            logger.exception("Telegram outbox send failed; retained delivery_id=%s", did)
            continue
        with (
            ReceiptDirectory(root, guard=owner.assert_owned) as directory,
            ReceiptDirectory(root / "sent", create=True, guard=owner.assert_owned) as receipts,
        ):
            if directory.read_publication(name, _validate_item) != raw:
                raise ValueError("Queue changed during external delivery; no acknowledgement")
            if not _sent(receipts, item):
                receipt = {
                    "schema_version": 1,
                    "state": "sent",
                    "delivery_id": did,
                    "payload_sha256": _payload_hash(item),
                    "sent_at": current,
                }
                receipts.write(name, encode(receipt), None)
            # Retain immutable queue bytes: pathname deletion/rollback could
            # destroy an uncooperative writer's replacement. No automatic GC.
            if directory.read_publication(name, _validate_item) != raw:
                raise ValueError("Queue changed during receipt commit")
            _require_receipt(receipts, item)
        sent += 1
    return sent


async def drain_once(bot: Bot, root: Path, *, limit: int = 20, now: float | None = None) -> int:
    with ReceiptDirectory(root, create=True):
        pass
    try:
        owner = RegistryOwner(root / ".drain.lock")
    except RuntimeError:
        return 0
    try:
        owner.assert_owned()
        return await _drain_locked(bot, root, limit=limit, now=now, owner=owner)
    finally:
        owner.close()


async def drain_loop(bot: Bot, root: Path, *, interval_seconds: float = 30.0) -> None:
    while True:
        try:
            await drain_once(bot, root)
        except Exception:
            logger.exception("Outbox drain failed closed; queued items retained")
        await asyncio.sleep(interval_seconds)


def require_sent(  # noqa: PLR0913 -- exact Telegram payload identity
    root: Path,
    delivery_id: str,
    *,
    chat_id: int,
    text: str,
    reply_to_message_id: int | None = None,
    thread_id: int | None = None,
    allowed_roots: Sequence[Path] | None = None,
) -> None:
    """A durable task callback may acknowledge only verified Telegram completion."""
    item = {
        "delivery_id": validate_component(delivery_id),
        "chat_id": chat_id,
        "text": text.strip(),
        "reply_to_message_id": reply_to_message_id,
        "thread_id": thread_id,
        "allowed_roots": [str(p) for p in allowed_roots] if allowed_roots else None,
    }
    with ReceiptDirectory(root / "sent") as receipts:
        if not _sent(receipts, item):
            raise RuntimeError("Task result queued but external delivery not acknowledged")


def _require_receipt(directory: ReceiptDirectory, item: dict[str, Any]) -> None:
    if not _sent(directory, item):
        raise ValueError("Matching sent receipt disappeared")


def _quiescent_queues(
    directory: ReceiptDirectory, inventory: dict[str, tuple[int, ...]]
) -> dict[str, tuple[bytes, dict[str, Any]]]:
    queues = {}
    for name, info in inventory.items():
        if name.endswith(".json"):
            raw = directory.read_publication(name, _validate_item)
            if raw is None:
                raise ValueError("Queue changed during quiescence check")
            queues[name] = (
                raw,
                _validate_item(raw, validate_component(name.removesuffix(".json"))),
            )
        elif name == ".drain.lock":
            if (
                not stat.S_ISREG(info[2])
                or (os.name != "nt" and info[3] != os.geteuid())
                or info[4] != 1
                or (os.name != "nt" and stat.S_IMODE(info[2]) != 0o600)
            ):
                raise ValueError("Unsafe outbox drain lock")
        elif name not in {"sent", "retry"} and not re.fullmatch(r"\.receipt-[0-9a-f]{32}", name):
            raise ValueError("Unknown outbox artifact; reconciliation required")
    for name, info in inventory.items():
        if not name.startswith(".receipt-"):
            continue
        # The sole allowed private residue is the bound historical nlink=2
        # alias of an already validated canonical queue. It still needs exact
        # sent proof below. Single-link payloads/partials/conflicts always block.
        aliases = [q for q in queues if inventory[q][:2] == info[:2]]
        if len(aliases) != 1 or info[4] != 2:
            raise ValueError("Private outbox publication requires reconciliation/drain")
        directory.read_publication(aliases[0], _validate_item)
    return queues


def assert_quiescent(root: Path) -> None:  # noqa: C901 -- explicit locked inventory validation
    """Read-only, conservative inventory gate; never recover or discard data.

    All canonical queues need exact sent proof. Private/unrecognized artifacts
    block export, except a strictly bound historical pending hardlink alias with
    that same proof. Hold all existing directory locks and compare inventories
    again. Operators must first stop producers/drainer and keep them stopped
    through export/cutover; no durable quiescence lease is granted by this call.
    """
    with ExitStack() as stack:
        directory = stack.enter_context(ReceiptDirectory(root))
        inventory = directory.inventory()
        queues = _quiescent_queues(directory, inventory)
        stores = {}
        snapshots = {}
        for kind in ("sent", "retry"):
            if kind not in inventory:
                continue
            store = stack.enter_context(ReceiptDirectory(root / kind))
            snapshot = store.inventory()
            # Includes private receipt writes, unknown journals, unsafe names,
            # and orphan receipts. No existence-only acknowledgement.
            if any(name not in queues for name in snapshot):
                raise ValueError("Unreconciled outbox receipt artifact")
            stores[kind], snapshots[kind] = store, snapshot
        for name, (raw, item) in queues.items():
            if "sent" not in stores:
                raise ValueError("Pending outbox queue; no sent receipt")
            _require_receipt(stores["sent"], item)
            if "retry" in stores:
                _retry_state(stores["retry"].read(name), item)
            if directory.read_publication(name, _validate_item) != raw:
                raise ValueError("Queue changed during quiescence check")
            _require_receipt(stores["sent"], item)
        for kind, store in stores.items():
            if store.inventory() != snapshots[kind]:
                raise ValueError("Receipt inventory changed during quiescence check")
        if directory.inventory() != inventory:
            raise ValueError("Queue inventory changed during quiescence check")
