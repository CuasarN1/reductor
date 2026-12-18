"""Tests for atomic file write primitives."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from ductor_bot.infra.atomic_io import atomic_bytes_save, atomic_text_save


class TestAtomicTextSave:
    def test_windows_durable_write_flushes_file_and_replaces_without_directory_open(
        self, tmp_path: Path
    ) -> None:
        import os

        target = tmp_path / "test.txt"
        target.write_text("old")
        with (
            patch("ductor_bot.infra.atomic_io._native_windows", return_value=True),
            patch("ductor_bot.infra.atomic_io.os.open", wraps=os.open) as opened,
            patch("ductor_bot.infra.atomic_io.os.fsync", wraps=os.fsync) as synced,
        ):
            atomic_text_save(target, "new", durable=True)
        assert target.read_text() == "new"
        synced.assert_called_once()
        assert all(str(call.args[0]) != str(tmp_path) for call in opened.call_args_list)

    def test_windows_file_fsync_failure_keeps_old_target(self, tmp_path: Path) -> None:
        target = tmp_path / "test.txt"
        target.write_text("old")
        with (
            patch("ductor_bot.infra.atomic_io._native_windows", return_value=True),
            patch("ductor_bot.infra.atomic_io.os.fsync", side_effect=OSError("file fsync")),
            pytest.raises(OSError, match="file fsync"),
        ):
            atomic_text_save(target, "new", durable=True)
        assert target.read_text() == "old"

    def test_windows_replace_failure_keeps_old_target(self, tmp_path: Path) -> None:
        target = tmp_path / "test.txt"
        target.write_text("old")
        with (
            patch("ductor_bot.infra.atomic_io._native_windows", return_value=True),
            patch("ductor_bot.infra.atomic_io.Path.replace", side_effect=OSError("replace")),
            pytest.raises(OSError, match="replace"),
        ):
            atomic_text_save(target, "new", durable=True)
        assert target.read_text() == "old"

    def test_windows_write_failure_keeps_old_target(self, tmp_path: Path) -> None:
        target = tmp_path / "test.txt"
        target.write_text("old")
        with (
            patch("ductor_bot.infra.atomic_io._native_windows", return_value=True),
            pytest.raises(TypeError),
        ):
            atomic_text_save(target, None, durable=True)  # type: ignore[arg-type]
        assert target.read_text() == "old"

    def test_posix_parent_open_error_propagates_after_replace(self, tmp_path: Path) -> None:
        import os

        target = tmp_path / "test.txt"
        real_open = os.open

        def fail_parent(path: object, flags: int, *args: object, **kwargs: object) -> int:
            if str(path) == str(tmp_path):
                raise PermissionError("parent open")
            return real_open(path, flags, *args, **kwargs)

        with (
            patch("ductor_bot.infra.atomic_io._native_windows", return_value=False),
            patch("ductor_bot.infra.atomic_io.os.open", side_effect=fail_parent),
            pytest.raises(PermissionError, match="parent open"),
        ):
            atomic_text_save(target, "new", durable=True)
        assert target.read_text() == "new"

    def test_writes_content(self, tmp_path: Path) -> None:
        target = tmp_path / "test.txt"
        atomic_text_save(target, "hello world")
        assert target.read_text(encoding="utf-8") == "hello world"

    def test_creates_parent_dirs(self, tmp_path: Path) -> None:
        target = tmp_path / "deep" / "nested" / "file.txt"
        atomic_text_save(target, "content")
        assert target.read_text(encoding="utf-8") == "content"

    def test_overwrites_existing(self, tmp_path: Path) -> None:
        target = tmp_path / "test.txt"
        target.write_text("old", encoding="utf-8")
        atomic_text_save(target, "new")
        assert target.read_text(encoding="utf-8") == "new"

    def test_no_leftover_temp_file(self, tmp_path: Path) -> None:
        target = tmp_path / "test.txt"
        atomic_text_save(target, "data")
        files = list(tmp_path.iterdir())
        assert len(files) == 1
        assert files[0].name == "test.txt"

    def test_empty_content(self, tmp_path: Path) -> None:
        target = tmp_path / "empty.txt"
        atomic_text_save(target, "")
        assert target.read_text(encoding="utf-8") == ""

    def test_unicode_content(self, tmp_path: Path) -> None:
        target = tmp_path / "unicode.txt"
        atomic_text_save(target, "Ähre wem Ähre gebührt — Ölgötze")
        assert target.read_text(encoding="utf-8") == "Ähre wem Ähre gebührt — Ölgötze"


class TestAtomicBytesSave:
    def test_writes_bytes(self, tmp_path: Path) -> None:
        target = tmp_path / "test.bin"
        atomic_bytes_save(target, b"hello")
        assert target.read_bytes() == b"hello"

    def test_creates_parent_dirs(self, tmp_path: Path) -> None:
        target = tmp_path / "deep" / "file.bin"
        atomic_bytes_save(target, b"data")
        assert target.read_bytes() == b"data"

    def test_overwrites_existing(self, tmp_path: Path) -> None:
        target = tmp_path / "test.bin"
        target.write_bytes(b"old")
        atomic_bytes_save(target, b"new")
        assert target.read_bytes() == b"new"

    def test_no_leftover_temp_file(self, tmp_path: Path) -> None:
        target = tmp_path / "test.bin"
        atomic_bytes_save(target, b"data")
        files = list(tmp_path.iterdir())
        assert len(files) == 1
        assert files[0].name == "test.bin"
