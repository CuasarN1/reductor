"""Atomic file write primitives.

All persistent writes in the codebase should funnel through these helpers.
They use ``tempfile.mkstemp`` + ``os.replace`` so a partial write cannot
leave a corrupt target file. Durable text writes fsync the temporary file;
POSIX also fsyncs the parent directory after replacement. Native Windows
cannot open a directory through the Python CRT for fsync, so its durability
boundary is the flushed file followed by atomic replacement.
"""

from __future__ import annotations

import contextlib
import os
import tempfile
from pathlib import Path


def _native_windows() -> bool:
    """Use the platform capability, never an exception's error code, to branch."""
    return os.name == "nt"


def _fsync_parent_directory(path: Path) -> None:
    """Commit the replacement directory entry where Python supports it."""
    if _native_windows():
        return
    parent_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(parent_fd)
    finally:
        os.close(parent_fd)


def atomic_text_save(
    path: Path, content: str, *, encoding: str = "utf-8", durable: bool = False
) -> None:
    """Write *content* to *path* atomically via temp file + rename.

    Creates parent directories if they don't exist.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    tmp = Path(tmp_str)
    try:
        with os.fdopen(fd, "w", encoding=encoding) as f:
            f.write(content)
            if durable:
                f.flush()
                os.fsync(f.fileno())
        tmp.replace(path)
        if durable:
            _fsync_parent_directory(path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.close(fd)
        tmp.unlink(missing_ok=True)
        raise


def atomic_bytes_save(path: Path, data: bytes) -> None:
    """Write *data* to *path* atomically via temp file + rename.

    Creates parent directories if they don't exist.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    tmp = Path(tmp_str)
    try:
        os.write(fd, data)
        os.close(fd)
        tmp.replace(path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.close(fd)
        tmp.unlink(missing_ok=True)
        raise
