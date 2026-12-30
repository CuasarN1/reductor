"""Cross-platform tests for the task result publication protocol."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from ductor_bot.infra.receipt_store import ReceiptDirectory, WindowsReceiptDirectory, encode
from ductor_bot.tasks.delivery import DeliveryCheckpoint, checkpoint_path
from ductor_bot.tasks.ownership import RegistryOwner


@pytest.mark.parametrize("backend", [ReceiptDirectory, WindowsReceiptDirectory])
def test_publication_conflicts_and_recovery(tmp_path: Path, backend: type) -> None:
    root = tmp_path.resolve() / "outbox"
    raw = encode({"delivery_id": "original"})
    with backend(root, create=True) as store:
        store.write("original.json", raw, None, exclusive=True)
        with pytest.raises(ValueError, match="concurrently changed"):
            store.write("original.json", b"different", None, exclusive=True)
        assert store.read("original.json") == raw
        store.write("retry.json", b"first", None)
        store.write("retry.json", b"second", b"first")
        assert store.read("retry.json") == b"second"
    private = root / (".receipt-" + "a" * 32)
    content = encode({"delivery_id": "recovered"})
    private.write_bytes(content)
    private.chmod(0o600)
    with backend(root) as store:
        store.recover_publications(lambda _data, _key: None)
        assert store.read("recovered.json") == content
        assert not private.exists()
        assert set(store.inventory()) == {"original.json", "retry.json", "recovered.json"}


def test_no_second_writer(tmp_path: Path) -> None:
    path = tmp_path / "lock"
    owner = RegistryOwner(path)
    try:
        with pytest.raises(RuntimeError, match="already owned"):
            RegistryOwner(path)
        owner.assert_owned()
    finally:
        owner.close()
    RegistryOwner(path).close()


def test_reject_linked_receipt(tmp_path: Path) -> None:
    source = tmp_path / "a.json"
    source.write_bytes(b"original")
    source.chmod(0o600)
    os.link(source, tmp_path / "b.json")
    with ReceiptDirectory(tmp_path.resolve()) as directory, pytest.raises(ValueError, match="link"):
        directory.read("a.json")


def test_task_receipt_survives_reopen(tmp_path: Path) -> None:
    folder = tmp_path.resolve() / "task42"
    folder.mkdir()
    delivery = "task-task42-turn1"
    path = checkpoint_path(str(folder), folder.name, delivery)
    args = (str(folder), folder.name, delivery, str(path))
    checkpoint = DeliveryCheckpoint(*args, payload="request")
    with pytest.raises(ValueError, match="without prepared"):
        checkpoint.save({"state": "done"})
    checkpoint.save({"state": "prepared", "result_text": "finished"})
    DeliveryCheckpoint(*args, payload="request").save({"state": "done"})
    saved = checkpoint.read()
    assert saved is not None
    assert saved["state"] == "done"
    with pytest.raises(ValueError, match="payload mismatch"):
        DeliveryCheckpoint(*args, payload="changed").read()
