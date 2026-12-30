"""Identity-bound prepared/done task delivery receipts; invalid receipts never ack."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ductor_bot.infra.receipt_store import ReceiptDirectory, decode, digest, encode

_COMPONENT = re.compile(r"[A-Za-z0-9_-]{1,128}\Z", re.ASCII)


def validate_component(value: object) -> str:
    if not isinstance(value, str) or not _COMPONENT.fullmatch(value):
        raise ValueError("Invalid task delivery component")
    return value


def checkpoint_path(folder: str, task_id: str, delivery_id: str) -> Path:
    validate_component(task_id)
    validate_component(delivery_id)
    path = Path(folder)
    if not path.is_absolute() or path.name != task_id or ".." in path.parts:
        raise ValueError("Invalid task delivery directory")
    for ancestor in (*reversed(path.parents), path):
        if ancestor.is_symlink():
            raise ValueError("Symlink in task delivery directory")
    return path / (delivery_id + ".delivery.json")


class DeliveryCheckpoint:
    """A done receipt is usable only with its matching durable prepared record."""

    def __init__(
        self, folder: str, task_id: str, delivery_id: str, claimed: str, payload: object = None
    ) -> None:
        self.path = checkpoint_path(folder, task_id, delivery_id)
        if str(self.path) != claimed:
            raise ValueError("Task delivery checkpoint mismatch")
        self.prepared_name = delivery_id + ".prepared.json"
        self.binding = {
            "schema_version": 1,
            "delivery_id": delivery_id,
            "task_id": task_id,
            "run_id": validate_component(delivery_id.removeprefix(f"task-{task_id}-")),
            "payload_sha256": digest(payload),
        }

    def _validate(self, raw: bytes, state: str) -> dict[str, Any]:
        value = decode(raw)
        if set(value) != set(self.binding) | {
            "state",
            "result_text",
            "result_sha256",
            "transition_sha256",
        }:
            raise ValueError("Invalid receipt schema")
        if type(value["schema_version"]) is not int or any(
            value[k] != v for k, v in self.binding.items()
        ):
            raise ValueError("Receipt identity/payload mismatch")
        if (
            value["state"] != state
            or type(value["result_text"]) is not str
            or value["result_sha256"] != digest(value["result_text"])
        ):
            raise ValueError("Receipt result/state mismatch")
        prepared = dict(value, state="prepared")
        transition = prepared.pop("transition_sha256")
        if transition != digest(prepared):
            raise ValueError("Receipt prepared transition mismatch")
        return value

    def _read(
        self, directory: ReceiptDirectory
    ) -> tuple[dict[str, Any] | None, bytes | None, bytes | None]:
        raw = directory.read(self.path.name)
        prepared_raw = directory.read(self.prepared_name)
        prepared = self._validate(prepared_raw, "prepared") if prepared_raw is not None else None
        if raw is None:
            return prepared, raw, prepared_raw
        done = self._validate(raw, "done")
        if prepared is None or dict(done, state="prepared") != prepared:
            raise ValueError("Done receipt has no matching prepared transition")
        return done, raw, prepared_raw

    def read(self) -> dict[str, Any] | None:
        with ReceiptDirectory(self.path.parent) as directory:
            return self._read(directory)[0]

    def save(self, data: dict[str, Any]) -> None:
        with ReceiptDirectory(self.path.parent) as directory:
            saved, raw, prepared_raw = self._read(directory)
            if (
                data.get("state") == "prepared"
                and set(data) == {"state", "result_text"}
                and type(data["result_text"]) is str
            ):
                value = dict(
                    self.binding,
                    state="prepared",
                    result_text=data["result_text"],
                    result_sha256=digest(data["result_text"]),
                )
                value["transition_sha256"] = digest(value)
                if saved is not None:
                    if dict(saved, state="prepared") != value:
                        raise ValueError("Prepared receipt cannot be rebound")
                    return
                directory.write(self.prepared_name, encode(value), prepared_raw)
            elif data == {"state": "done"}:
                if saved is None:
                    raise ValueError("Cannot acknowledge without prepared transition")
                if saved["state"] == "done":
                    return
                directory.write(self.path.name, encode(dict(saved, state="done")), raw)
            else:
                raise ValueError("Invalid receipt transition")
