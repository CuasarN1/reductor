"""Process ownership and crash-durable checkpoints for task recovery."""

from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any


def _check_lock_file(info: os.stat_result) -> None:
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_nlink != 1
        or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise OSError("Unsafe lock file")


class RegistryOwner:
    """Nonblocking OS lock, released by the kernel on process death.

    The file is never removed: unlinking a lock allows two different inodes
    to be locked concurrently. No PID-based stealing or wall-clock leases.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._pid = os.getpid()
        self._valid = True
        path.parent.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            with suppress(FileNotFoundError):
                _check_lock_file(path.lstat())
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(path, flags, 0o600)
        self._file = os.fdopen(fd, "a+b", closefd=False)
        opened = os.fstat(fd)
        self._identity = (opened.st_dev, opened.st_ino)
        try:
            _check_lock_file(opened)
            if sys.platform == "win32":
                import msvcrt

                # A Windows byte-range lock may extend beyond EOF.
                self._file.seek(0)
                msvcrt.locking(self._file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assert_owned()
        except OSError as exc:
            self.close()
            raise RuntimeError("Task registry already owned by another process") from exc

    def assert_owned(self) -> None:
        """A detected loss permanently revokes this token, even if paths reappear."""
        if not self._valid:
            raise RuntimeError("Task registry owner lock lost")
        try:
            self._assert_owned()
        except (RuntimeError, OSError):
            self.close()
            raise

    def _assert_owned(self) -> None:
        """Never grant write authority to a closed, inherited or replaced lock."""
        if self._file.closed or self._pid != os.getpid():
            raise RuntimeError("Task registry owner lock lost")
        try:
            current = self._path.lstat()
            _check_lock_file(current)
            opened = os.fstat(self._file.fileno())
            if (current.st_dev, current.st_ino) != self._identity or (
                opened.st_dev,
                opened.st_ino,
            ) != self._identity:
                raise RuntimeError("Task registry owner lock replaced")
            if sys.platform != "win32":
                import fcntl

                # A separate open description must contend with our held flock.
                # Never silently reacquire a voluntarily unlocked fd with a stale cache.
                probe = os.open(self._path, os.O_RDONLY | os.O_NOFOLLOW)
                try:
                    self._check_probe(probe)
                    try:
                        fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        self._check_probe(probe)
                        fcntl.flock(self._file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        self._check_probe(probe)
                    else:
                        raise RuntimeError("Task registry owner lock lost")
                finally:
                    os.close(probe)
        except OSError as exc:
            raise RuntimeError("Task registry owner lock lost") from exc

    def _check_probe(self, probe: int) -> None:
        held, opened, current = os.fstat(self._file.fileno()), os.fstat(probe), self._path.lstat()
        if any((value.st_dev, value.st_ino) != self._identity for value in (held, opened, current)):
            raise RuntimeError("Task registry owner probe inode changed")

    def close(self) -> None:
        self._valid = False
        if self._file.closed:
            return
        fd = self._file.fileno()
        owns_fd = False
        try:
            info = os.fstat(fd)
            owns_fd = (info.st_dev, info.st_ino) == self._identity
        except OSError:
            pass
        with suppress(OSError):
            self._file.close()  # closefd=False: never closes a reused foreign descriptor.
        if owns_fd:
            os.close(fd)


def durable_save(
    path: Path, data: dict[str, Any], *, fence: Callable[[], None] | None = None
) -> None:
    """Publish once; never roll canonical state back after an uncertain commit.

    A post-rename error can mean a newer owner has already committed. The caller
    must revoke authority and reload for diagnostics, never restore old bytes.
    Crash recovery reads and validates whichever atomic generation survived.
    """
    if fence is not None:
        fence()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        if fence is not None:
            fence()
        Path(name).replace(path)
        if fence is not None:
            fence()
        if os.name != "nt":
            directory = os.open(path.parent, os.O_RDONLY | os.O_NOFOLLOW)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        if fence is not None:
            fence()
    finally:
        Path(name).unlink(missing_ok=True)
