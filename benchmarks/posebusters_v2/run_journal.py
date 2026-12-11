"""Private durable journal that lets the PoseBusters v2 runner reopen an exact terminal-row prefix.

The journal is opt-in, lives next to the no-clobber receipts, and is never a result artifact.
Every frame is one line ``<sha256(body)> <canonical-json-body>\\n``; the trailing newline is the
commit marker, and each body carries a sequence number and the previous frame's checksum, so
truncation, reordering, splicing and edits are detected. A frame is fsynced before the runner
makes progress. Reopening accepts only an exact, in-order prefix of the planned
(target, seed) identities and never infers work that was started but not recorded.
"""
from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import os
import re
import stat

SCHEMA = "fd-pb-run-journal-v1"
JOURNAL_NAME = ".runs.journal"
MAX_FRAME_BYTES = 1024 * 1024
MAX_JOURNAL_BYTES = 256 * 1024 * 1024


def limits(planned: int) -> tuple[int, int]:
    """(max frames, max bytes) one run can legitimately produce; writer and reader share them.

    header + pb + (start,row) per identity + at most one helper restart per identity + final.
    """
    return 3 * planned + 3, MAX_JOURNAL_BYTES
TERMINAL_STATUSES = frozenset(
    {"completed", "prep_failed", "missing_source", "input_failed", "dock_failed", "timeout", "eval_failed"})
# Rows decided without launching dock; every other terminal row must follow a durable `start` frame.
NO_DOCK_STATUSES = frozenset({"prep_failed", "missing_source", "input_failed"})
REASONS = frozenset({
    "journal_exists", "journal_missing", "locked", "identity_mismatch", "corrupt", "duplicate_row",
    "foreign_row", "non_prefix_row", "unresolved_attempt", "committed_summary", "unproven_publication",
    "io_error", "too_large",
})
_TORN_TAIL_RE = re.compile(rb"[0-9a-f]{0,64}( [\x20-\x7e]*)?")


class JournalError(RuntimeError):
    """A typed refusal; `reason` is one of REASONS and no work is rerun or invented."""

    def __init__(self, reason: str, detail: str = ""):
        assert reason in REASONS, reason
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def digest_of(obj) -> str:
    return hashlib.sha256(canonical(obj)).hexdigest()


def _is_key(value) -> bool:
    return (isinstance(value, list) and len(value) == 2 and isinstance(value[0], str)
            and isinstance(value[1], int) and not isinstance(value[1], bool))


class Replay:
    """Committed state recovered from a journal (empty for a new one)."""

    def __init__(self):
        self.rows: dict[tuple[str, int], dict] = {}
        self.has_pb = False
        self.pb_version: str | None = None
        self.restarts = 0
        self.final: dict | None = None


def _reject_constant(name):
    raise ValueError(name)


def _scan(data: bytes, max_frames: int | None = None) -> tuple[list[dict], int]:
    """Return verified frames and the committed length; drop only a checked torn final frame.

    Frame size and count are checked before a frame is sliced, hashed or decoded.
    """
    frames: list[dict] = []
    offset = 0
    prev = ""
    while offset < len(data):
        end = data.find(b"\n", offset)
        if end < 0:
            if len(data) - offset > MAX_FRAME_BYTES or not _TORN_TAIL_RE.fullmatch(data[offset:]):
                raise JournalError("corrupt", "unterminated final bytes are not a torn frame")
            break
        if end - offset > MAX_FRAME_BYTES:
            raise JournalError("too_large", f"frame {len(frames)} exceeds {MAX_FRAME_BYTES} bytes")
        if max_frames is not None and len(frames) >= max_frames:
            raise JournalError("too_large", f"more than {max_frames} frames for the planned rows")
        line = data[offset:end]
        digest, sep, body = line.partition(b" ")
        if (not sep or len(digest) != 64
                or hashlib.sha256(body).hexdigest().encode("ascii") != digest):
            raise JournalError("corrupt", f"frame {len(frames)} fails its checksum")
        try:
            frame = json.loads(body.decode("ascii"), parse_constant=_reject_constant)
            canonical_ok = isinstance(frame, dict) and canonical(frame) == body
        except (ValueError, UnicodeDecodeError, RecursionError):
            raise JournalError("corrupt", f"frame {len(frames)} is not bounded finite JSON") from None
        if (not canonical_ok or type(frame.get("seq")) is not int or frame["seq"] != len(frames)
                or frame.get("prev") != prev or not isinstance(frame.get("kind"), str)):
            raise JournalError("corrupt", f"frame {len(frames)} breaks the sequence chain")
        frames.append(frame)
        prev = digest.decode("ascii")
        offset = end + 1
    return frames, offset


def _differing(a: dict, b: dict) -> list[str]:
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def _replay(frames: list[dict], identity: dict, plan: list[tuple[str, int]]) -> Replay:
    if not frames:
        raise JournalError("corrupt", "no committed header frame")
    header = frames[0]
    if header["kind"] != "header" or header.get("schema") != SCHEMA:
        raise JournalError("corrupt", "first frame is not a journal header")
    if header.get("planned_rows") != len(plan) or type(header.get("planned_rows")) is not int:
        raise JournalError("corrupt", "header row count differs from the plan")
    stored = header.get("identity")
    if (not isinstance(stored, dict) or header.get("policy_sha256") != digest_of(stored)
            or stored != identity):
        fields = _differing(stored, identity) if isinstance(stored, dict) else ["identity"]
        raise JournalError("identity_mismatch", "differs in: " + ", ".join(fields or ["policy_sha256"]))
    plan_set = set(plan)
    state = Replay()
    pending: tuple[str, int] | None = None
    for position, frame in enumerate(frames[1:], 1):
        kind = frame["kind"]
        if state.final is not None:
            raise JournalError("corrupt", "frame after the final marker")
        if kind == "pb":
            if position != 1 or state.has_pb or "version" not in frame or not (
                    frame["version"] is None or isinstance(frame["version"], str)):
                raise JournalError("corrupt", "misplaced or malformed pb frame")
            state.has_pb, state.pb_version = True, frame["version"]
            continue
        if not state.has_pb:
            raise JournalError("corrupt", "frame precedes the pb frame")
        if kind == "restart":
            state.restarts += 1
            if state.restarts > len(plan):
                raise JournalError("corrupt", "more helper restarts than planned identities")
            continue
        if kind in ("start", "row"):
            key = frame.get("key")
            if not _is_key(key):
                raise JournalError("corrupt", f"frame {position} has a malformed key")
            key = (key[0], key[1])
            if key in state.rows:
                raise JournalError("duplicate_row", f"{key[0]} seed {key[1]}")
            if key not in plan_set:
                raise JournalError("foreign_row", f"{key[0]} seed {key[1]} is not planned")
            if key != plan[len(state.rows)]:
                raise JournalError("non_prefix_row", f"{key[0]} seed {key[1]} is not the next planned identity")
            if kind == "start":
                if pending is not None:
                    raise JournalError("unresolved_attempt", f"{pending[0]} seed {pending[1]}")
                pending = key
                continue
            row = frame.get("row")
            if (not isinstance(row, dict) or row.get("target_id") != key[0]
                    or type(row.get("seed")) is not int or row["seed"] != key[1]
                    or not isinstance(row.get("status"), str) or row["status"] not in TERMINAL_STATUSES):
                raise JournalError("foreign_row", f"{key[0]} seed {key[1]} is not a terminal row of that identity")
            if pending is not None and pending != key:
                raise JournalError("unresolved_attempt", f"{pending[0]} seed {pending[1]}")
            if (pending is None) != (row["status"] in NO_DOCK_STATUSES):
                raise JournalError("corrupt", f"{key[0]} seed {key[1]}: row and started-attempt records disagree")
            pending = None
            state.rows[key] = row
            continue
        if kind == "final":
            if pending is not None or len(state.rows) != len(plan) or frame.get("rows") != len(plan):
                raise JournalError("corrupt", "final marker before every planned row is terminal")
            state.final = frame
            continue
        raise JournalError("corrupt", f"unknown frame kind {kind!r}")
    if pending is not None:
        raise JournalError("unresolved_attempt", f"{pending[0]} seed {pending[1]} started without a terminal row")
    return state


class RunJournal:
    """Exclusive, append-only, fsynced writer; use as a context manager."""

    def __init__(self, fd: int, planned: int):
        self._fd = fd
        self._max_frames, self._max_bytes = limits(planned)
        self._seq = 0
        self._bytes = 0
        self._prev = ""
        self._broken = False

    @classmethod
    def _open_locked(cls, path, flags: int, planned: int, mode: int = 0o600) -> "RunJournal":
        try:
            fd = os.open(path, flags | os.O_RDWR | os.O_APPEND | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0), mode)
        except FileExistsError:
            raise JournalError("journal_exists", "a journal already exists; resume it or use a fresh output directory") from None
        except FileNotFoundError:
            raise JournalError("journal_missing", "no journal to resume") from None
        except OSError as exc:
            raise JournalError("io_error", f"cannot open journal ({errno.errorcode.get(exc.errno, exc.errno)})") from None
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise JournalError("corrupt", "journal is not a regular file")
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise JournalError("locked", "another writer holds the journal") from None
        except BaseException:
            os.close(fd)
            raise
        return cls(fd, planned)

    @classmethod
    def create(cls, path, identity: dict, plan: list[tuple[str, int]]) -> "RunJournal":
        journal = cls._open_locked(path, os.O_CREAT | os.O_EXCL, len(plan))
        try:
            dir_fd = os.open(os.path.dirname(os.path.abspath(path)), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
            journal._append({"kind": "header", "schema": SCHEMA, "identity": identity,
                             "policy_sha256": digest_of(identity), "planned_rows": len(plan)})
        except BaseException:
            journal.close()
            raise
        return journal

    @classmethod
    def reopen(cls, path, identity: dict, plan: list[tuple[str, int]]) -> tuple["RunJournal", Replay]:
        journal = cls._open_locked(path, 0, len(plan))
        try:
            size = os.fstat(journal._fd).st_size
            if size > journal._max_bytes:
                raise JournalError("too_large", f"journal exceeds {journal._max_bytes} bytes")
            data = bytearray()
            while len(data) < size:
                chunk = os.pread(journal._fd, min(1 << 20, size - len(data)), len(data))
                if not chunk:
                    break
                data += chunk
            frames, good = _scan(data, journal._max_frames)
            state = _replay(frames, identity, plan)
            if good != len(data):  # checked torn final frame: it was never committed
                os.ftruncate(journal._fd, good)
                os.fsync(journal._fd)
            journal._seq = len(frames)
            journal._bytes = good
            journal._prev = hashlib.sha256(canonical(frames[-1])).hexdigest()
        except BaseException:
            journal.close()
            raise
        return journal, state

    def _append(self, frame: dict) -> None:
        if self._broken:
            raise JournalError("io_error", "journal write failed earlier; the run must stop")
        body = canonical({**frame, "seq": self._seq, "prev": self._prev})
        digest = hashlib.sha256(body).hexdigest()
        line = digest.encode("ascii") + b" " + body + b"\n"
        if (len(line) - 1 > MAX_FRAME_BYTES or self._seq >= self._max_frames
                or self._bytes + len(line) > self._max_bytes):
            self._broken = True
            raise JournalError("too_large", "journal frame exceeds the bounded replay limits")
        try:
            view = memoryview(line)
            while view:
                view = view[os.write(self._fd, view):]
            os.fsync(self._fd)
        except OSError as exc:
            self._broken = True
            raise JournalError("io_error", f"journal append failed ({errno.errorcode.get(exc.errno, exc.errno)})") from None
        self._seq += 1
        self._bytes += len(line)
        self._prev = digest

    def append_pb(self, version: str | None) -> None:
        self._append({"kind": "pb", "version": version})

    def append_restart(self) -> None:
        self._append({"kind": "restart"})

    def append_start(self, key: tuple[str, int]) -> None:
        self._append({"kind": "start", "key": list(key)})

    def append_row(self, key: tuple[str, int], row: dict) -> None:
        self._append({"kind": "row", "key": list(key), "row": row})

    def append_final(self, **fields) -> None:
        self._append({"kind": "final", **fields})

    def close(self) -> None:
        if self._fd >= 0:
            fd, self._fd = self._fd, -1
            os.close(fd)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
