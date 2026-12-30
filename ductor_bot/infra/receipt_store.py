"""Strict receipt IO with canonical inode checks and cooperative directory locking.

The lock serializes cooperating writers, not arbitrary same-uid rename syscalls.
Identity and exclusive flock ownership are checked at IO boundaries. A detected
rotation can remove a newly created receipt through the still locked directory;
existing content is never restored over a newer writer. Fsync uncertainty revokes
the context without rollback. No guarantee covers an uncooperative same-uid
rename after the final observation, or a race against best-effort confinement
cleanup. Queue payloads are retained and never enter that cleanup path.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import secrets
import stat
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any, Self

from ductor_bot.infra.atomic_publication import publish_exclusive


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate receipt field")
        result[key] = value
    return result


def _constant(value: str) -> None:
    raise ValueError(f"Nonfinite JSON constant: {value}")


def _float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Nonfinite JSON number")
    return result


def _integer(value: str) -> int:
    # Reject before conversion (also independent of Python's configurable digit limit).
    if len(value.lstrip("-")) > 20:
        raise ValueError("Receipt integer exceeds 64-bit identity range")
    number = int(value)
    if not -(2**63) <= number < 2**64:
        raise ValueError("Receipt integer exceeds 64-bit identity range")
    return number


def _structure(value: object) -> None:
    pending = [(value, 0)]
    while pending:
        item, depth = pending.pop()
        if depth > 64:
            raise ValueError("Receipt JSON exceeds nesting limit")
        if isinstance(item, dict):
            pending.extend((v, depth + 1) for v in (*item.keys(), *item.values()))
        elif isinstance(item, list):
            pending.extend((v, depth + 1) for v in item)
        elif isinstance(item, str):
            item.encode("utf-8")  # Reject escaped lone surrogates before payload hashing.


def decode(raw: bytes) -> dict[str, Any]:
    try:
        value = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique,
            parse_constant=_constant,
            parse_float=_float,
            parse_int=_integer,
        )
    except (OverflowError, RecursionError) as exc:
        raise ValueError("Receipt JSON exceeds parser limits") from exc
    if type(value) is not dict:
        raise ValueError("Receipt must be a JSON object")
    _structure(value)
    return value


def encode(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()


def digest(value: object) -> str:
    return hashlib.sha256(encode(value)).hexdigest()


def identity(info: os.stat_result) -> tuple[int, int]:
    return info.st_dev, info.st_ino


def _signature(info: os.stat_result) -> tuple[int, ...]:
    return (
        info.st_dev,
        info.st_ino,
        info.st_mode,
        info.st_uid,
        info.st_nlink,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def _regular(info: os.stat_result, links: int = 1) -> None:
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_uid != os.geteuid()
        or stat.S_IMODE(info.st_mode) != 0o600
        or info.st_nlink != links
    ):
        raise ValueError("Unsafe receipt type/owner/mode/link count")


class ReceiptDirectory:
    """Pin every ancestor and re-open the canonical chain at IO boundaries."""

    def __init__(
        self, path: Path, *, create: bool = False, guard: Callable[[], None] | None = None
    ) -> None:
        if not path.is_absolute() or ".." in path.parts:
            raise ValueError("Invalid receipt directory")
        self.path = path
        self.guard = guard
        self.create = create
        self.chain: list[tuple[Path, int]] = []
        self.fd = -1
        self._pid = os.getpid()
        self._valid = True
        self._authority_lost = False
        self._identities: dict[int, tuple[int, int]] = {}

    def __enter__(self) -> Self:
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        try:
            current = Path(self.path.anchor)
            self.chain.append((current, os.open(current, flags)))
            self._identities[self.chain[-1][1]] = identity(os.fstat(self.chain[-1][1]))
            for part in self.path.parts[1:]:
                parent = self.chain[-1][1]
                current = current / part
                try:
                    child = os.open(part, flags, dir_fd=parent)
                except FileNotFoundError:
                    if not self.create:
                        raise
                    self.check()
                    with suppress(FileExistsError):
                        os.mkdir(part, 0o700, dir_fd=parent)
                    child = os.open(part, flags, dir_fd=parent)
                self.chain.append((current, child))
                self._identities[child] = identity(os.fstat(child))
                self.check()
            self.fd = self.chain[-1][1]
            import fcntl

            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.check()
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *_exc: object) -> None:
        self._valid = False
        for _, fd in reversed(self.chain):
            with suppress(OSError):
                if identity(os.fstat(fd)) == self._identities[fd]:
                    os.close(fd)
        self.chain.clear()

    def _lock_owned(self) -> None:
        self._held_lock_owned()
        probe = os.open(self.path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            self._probe_identity(probe)
        finally:
            os.close(probe)

    def _cleanup_authority(self) -> None:
        if self._authority_lost:
            raise ValueError("Receipt owner authority lost")
        try:
            if self.guard is not None:
                self.guard()
            self._held_lock_owned()
        except BaseException:
            self._authority_lost = True
            raise

    def _held_lock_owned(self) -> None:
        """Prove existing ownership without reacquiring an explicitly lost lock."""
        import fcntl

        expected = self._identities[self.fd]
        if self._pid != os.getpid() or identity(os.fstat(self.fd)) != expected:
            raise ValueError("Receipt directory lock lost") from None
        probe = os.open(".", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=self.fd)
        try:
            if identity(os.fstat(probe)) != expected:
                raise ValueError("Receipt directory lock probe changed")
            try:
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                if identity(os.fstat(self.fd)) != expected:
                    raise ValueError("Receipt directory lock lost") from None
                fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if identity(os.fstat(self.fd)) != expected:
                    raise ValueError("Receipt directory lock lost") from None
            else:
                raise ValueError("Receipt directory lock lost") from None
        finally:
            os.close(probe)

    def _probe_identity(self, probe: int) -> None:
        expected = self._identities[self.fd]
        if any(
            identity(v) != expected for v in (os.fstat(self.fd), os.fstat(probe), self.path.lstat())
        ):
            raise ValueError("Receipt directory rotated during lock probe")

    def check(self) -> None:
        if not self._valid or self._pid != os.getpid():
            raise ValueError("Receipt directory context poisoned")
        try:
            self._check()
        except BaseException:
            self._valid = False
            raise

    def _check(self) -> None:
        if self.guard is not None:
            try:
                self.guard()
            except BaseException:
                self._authority_lost = True
                raise
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        for path, held in self.chain:
            expected = self._identities[held]
            old = os.fstat(held)
            current = path.lstat()
            if (
                not stat.S_ISDIR(current.st_mode)
                or identity(current) != expected
                or identity(old) != expected
            ):
                raise ValueError("Receipt directory rotated")
            probe = os.open(path, flags)
            try:
                if identity(os.fstat(probe)) != expected or identity(path.lstat()) != expected:
                    raise ValueError("Receipt directory rotated during open")
            finally:
                os.close(probe)
        if self.fd >= 0:
            try:
                self._lock_owned()
            except BaseException:
                self._authority_lost = True
                raise

    def inventory(self) -> dict[str, tuple[int, ...]]:
        """Observe all names and inode signatures under the held directory lock.

        Callers compare a final snapshot as well; this is a cooperating-writer
        boundary, not exclusion of arbitrary same-UID syscalls after observation.
        """
        self.check()
        result = {
            name: _signature(os.stat(name, dir_fd=self.fd, follow_symlinks=False))
            for name in os.listdir(self.fd)  # noqa: PTH208 -- pinned directory
        }
        self.check()
        return result

    def read(self, name: str) -> bytes | None:
        return self._read_file(name)

    def _read_file(self, name: str, *, links: int = 1, temporary: bool = False) -> bytes | None:
        pattern = r"\.receipt-[0-9a-f]{32}" if temporary else r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,239}"
        if not re.fullmatch(pattern, name) or ".." in name:
            raise ValueError("Invalid receipt filename")
        self.check()
        try:
            before = os.stat(name, dir_fd=self.fd, follow_symlinks=False)
        except FileNotFoundError:
            self.check()
            return None
        _regular(before, links)
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=self.fd)
        with os.fdopen(fd, "rb") as stream:
            opened = os.fstat(stream.fileno())
            _regular(opened, links)
            if _signature(before) != _signature(opened):
                raise ValueError("Receipt inode changed on open")
            raw = stream.read()
            after = os.fstat(stream.fileno())
            _regular(after, links)
            if _signature(after) != _signature(opened):
                raise ValueError("Receipt changed while reading")
        if _signature(os.stat(name, dir_fd=self.fd, follow_symlinks=False)) != _signature(opened):
            raise ValueError("Receipt replaced after read")
        self.check()
        return raw

    def _temporary(self, raw: bytes, *, checked: bool = True) -> tuple[str, tuple[int, int]]:
        if checked:
            self.check()
        name = ".receipt-" + secrets.token_hex(16)
        fd = os.open(
            name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=self.fd
        )
        inode = identity(os.fstat(fd))
        try:
            with os.fdopen(fd, "wb") as stream:
                if checked:
                    self.check()
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
                inode = identity(os.fstat(stream.fileno()))
                if checked:
                    self.check()
        except BaseException as exc:
            self._valid = False
            if isinstance(exc, ValueError) and "rotated" in str(exc):
                self._discard_temporary(name, inode)
            raise
        return name, inode

    def _unchanged(self, name: str, previous: bytes | None) -> None:
        if self.read(name) != previous:
            raise ValueError("Receipt concurrently changed")

    def _same_inode(self, name: str, inode: tuple[int, int]) -> None:
        if identity(os.stat(name, dir_fd=self.fd, follow_symlinks=False)) != inode:
            raise ValueError("Receipt replaced during commit")

    def write(
        self, name: str, raw: bytes, previous: bytes | None, *, exclusive: bool = False
    ) -> None:
        if exclusive and previous is not None:
            raise ValueError("Exclusive publication requires absent target")
        self._unchanged(name, previous)
        temporary, inode = self._temporary(raw)
        try:
            self.check()
            self._unchanged(name, previous)
            self.check()
            if exclusive:

                def fence() -> None:
                    self.check()
                    _regular(os.stat(temporary, dir_fd=self.fd, follow_symlinks=False))
                    self._same_inode(temporary, inode)
                    self.check()

                publish_exclusive(self.fd, temporary, name, fence)
            else:
                os.replace(temporary, name, src_dir_fd=self.fd, dst_dir_fd=self.fd)
            self.check()
            self._same_inode(name, inode)
            _regular(os.stat(name, dir_fd=self.fd, follow_symlinks=False))
            os.fsync(self.fd)
            self.check()
        except BaseException as exc:
            self._valid = False
            # An IO error after replace is an uncertain commit, never rollback
            # success. Leave canonical data for a fresh validated transaction.
            # Only remove a NEW receipt escaped into a moved directory, while
            # the held inode is still exclusively locked. Never restore bytes.
            if (
                isinstance(exc, ValueError)
                and "rotated" in str(exc)
                and previous is None
                and not exclusive
                and self._pid == os.getpid()
                and identity(os.fstat(self.fd)) == self._identities[self.fd]
            ):
                self._cleanup_authority()
                try:
                    self._same_inode(name, inode)
                except FileNotFoundError:
                    pass
                else:
                    self._cleanup_authority()
                    os.unlink(name, dir_fd=self.fd)
                    self._cleanup_authority()
                    os.fsync(self.fd)
            if isinstance(exc, ValueError) and "rotated" in str(exc):
                self._discard_temporary(temporary, inode)
            raise
        # Successful rename consumes the temporary name atomically. On any
        # uncertainty retain residue; a fresh owner may validate/recover it.

    def _discard_temporary(self, name: str, inode: tuple[int, int]) -> None:
        """Bounded moved-directory confinement only, with live owner/flock proof."""
        try:
            self._cleanup_authority()
            self._same_inode(name, inode)
            self._cleanup_authority()
        except (OSError, ValueError, RuntimeError):
            return
        with suppress(FileNotFoundError):
            os.unlink(name, dir_fd=self.fd)

    def read_publication(self, name: str, validate: Callable[[bytes, str], object]) -> bytes | None:
        """Read a queue; recognize only a bound historical link/temp pair.

        A two-link pair is pending payload, NEVER a delivery receipt. Keep both
        names immutable: no compare-and-unlink or replacement of queue bytes.
        Receipt reads elsewhere still require exactly one link.
        """
        if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,239}", name) or ".." in name:
            raise ValueError("Invalid publication filename")
        self.check()
        try:
            before = os.stat(name, dir_fd=self.fd, follow_symlinks=False)
        except FileNotFoundError:
            return self.read(name)
        if before.st_nlink != 2:
            return self.read(name)
        _regular(before, 2)
        aliases = []
        for candidate in os.listdir(self.fd):  # noqa: PTH208 -- pinned directory
            info = os.stat(candidate, dir_fd=self.fd, follow_symlinks=False)
            if identity(info) == identity(before):
                aliases.append(candidate)
        private = [v for v in aliases if re.fullmatch(r"\.receipt-[0-9a-f]{32}", v)]
        if len(aliases) != 2 or len(private) != 1 or name not in aliases:
            raise ValueError("Unbound historical publication hardlink")
        raw = self._read_file(name, links=2)
        other = self._read_file(private[0], links=2, temporary=True)
        if raw is None or raw != other:
            raise ValueError("Historical publication changed")
        validate(raw, name.removesuffix(".json"))
        for component in (name, private[0]):
            if _signature(os.stat(component, dir_fd=self.fd, follow_symlinks=False)) != _signature(
                before
            ):
                raise ValueError("Historical publication rotated")
        self.check()
        return raw

    def recover_publications(self, validate: Callable[[bytes, str], object]) -> None:
        """Publish complete private queue residues; leave partial/conflicting data.

        Old linked pairs are reconciled read-only by read_publication. A fully
        validated single-link private queue with absent final name can be moved
        atomically. Neither arbitrary receipts nor invalid/partial JSON qualify.
        No deletion, rollback or overwrite is performed, even after lock loss.
        """
        import logging

        for name in sorted(os.listdir(self.fd)):  # noqa: PTH208 -- pinned directory
            if not re.fullmatch(r"\.receipt-[0-9a-f]{32}", name):
                continue
            self.check()
            info = os.stat(name, dir_fd=self.fd, follow_symlinks=False)
            if info.st_nlink == 2:
                continue  # Only canonical queue reads may validate a linked pair.
            try:
                raw = self._read_file(name, temporary=True)
                if raw is None:
                    continue
                item = decode(raw)
                did = item.get("delivery_id")
                if type(did) is not str:
                    raise ValueError("Missing queue identity")  # noqa: TRY301 -- invalid private record
                validate(raw, did)
            except (ValueError, OSError):
                self.check()  # Never continue on lost authority/canonical rotation.
                logging.getLogger(__name__).warning(
                    "Retained invalid private publication: %s", name
                )
                continue
            target = did + ".json"
            if self.read_publication(target, validate) is not None:
                continue  # Existing canonical payload always wins; retain conflict.
            self._recover_one(name, raw, info, target)

    def _recover_one(self, name: str, raw: bytes, info: os.stat_result, target: str) -> None:
        def fence() -> None:
            self.check()
            if self._read_file(name, temporary=True) != raw:
                raise ValueError("Private publication changed before recovery")
            self._same_inode(name, identity(info))
            self.check()

        try:
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=self.fd)
            try:
                _regular(os.fstat(fd))
                if _signature(os.fstat(fd)) != _signature(info):
                    raise ValueError("Private publication changed")
                os.fsync(fd)
            finally:
                os.close(fd)

            publish_exclusive(self.fd, name, target, fence)
            self.check()
            self._same_inode(target, identity(info))
            _regular(os.stat(target, dir_fd=self.fd, follow_symlinks=False))
            os.fsync(self.fd)
            self.check()
        except BaseException:
            self._valid = False
            raise

    def delete(
        self, name: str, expected: bytes, *, proof: Callable[[], None] | None = None
    ) -> None:
        """No pathname compare-and-unlink can protect an uncooperative writer."""
        raise RuntimeError("Receipt deletion disabled; retain payload and exact sent proof")
