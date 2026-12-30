"""Darwin atomic same-directory, no-replace publication. No hardlink fallback."""

from __future__ import annotations

import ctypes
import errno
import os
import re
import sys
from collections.abc import Callable


def _native_rename() -> object:
    if sys.platform != "darwin":
        raise OSError(errno.ENOTSUP, "Atomic exclusive publication requires Darwin renameatx_np")
    library = ctypes.CDLL(None, use_errno=True)
    try:
        function = library.renameatx_np
    except AttributeError as exc:
        raise OSError(errno.ENOTSUP, "renameatx_np unavailable; publication refused") from exc
    function.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    function.restype = ctypes.c_int
    return function


def publish_exclusive(fd: int, source: str, target: str, fence: Callable[[], None]) -> None:
    """Move one safe component within a pinned directory, or preserve both names.

    RENAME_EXCL (0x4) refuses every existing destination, including links. Native
    errno propagates (EEXIST, EXDEV, ENOTSUP etc.); never emulate with link/unlink.
    Caller fsyncs source first, checks the resulting inode, then fsyncs directory.
    The fence executes after symbol lookup/audit and directly before the syscall.
    Same-uid uncooperative races after that observation remain outside flock's
    cooperative guarantee; the syscall itself never overwrites a destination.
    """
    for name in (source, target):
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,240}", name) or ".." in name or name == ".":
            raise ValueError("Unsafe atomic publication component")
    if type(fd) is not int or fd < 0 or source == target:
        raise ValueError("Invalid atomic publication arguments")
    function = _native_rename()
    sys.audit("os.rename", source, target, fd, fd)
    fence()
    # ctypes function signature is fixed above; no Python filesystem fallback.
    result = function(fd, os.fsencode(source), fd, os.fsencode(target), 0x4)  # type: ignore[operator]
    if result != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), target)
