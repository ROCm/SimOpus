"""POSIX process cleanup, file identities and crash-safe publication."""

import errno
import hashlib
import io
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import tempfile
from contextlib import suppress
from pathlib import Path


def terminate_command(signum, _frame):
    # Unwind the active container and lock contexts before exiting.
    signal.signal(signum, signal.SIG_IGN)
    raise SystemExit(128 + signum)


def stop_process(proc, *, group=False):
    """Give the sandbox time to remove its container before forcing the group down."""
    if proc.poll() is not None:
        return
    with suppress(ProcessLookupError):
        if group:
            os.killpg(proc.pid, signal.SIGTERM)
        else:
            proc.terminate()
    try:
        proc.wait(timeout=1 if group else 35)
    except subprocess.TimeoutExpired:
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


class InvalidReceipt(OSError):
    """A file of the wrong type cannot be repaired by retrying a read."""


def open_regular(path, *, follow=False):
    """Validate and read the same descriptor, including for removable scratch.

    A receipt is never a link. A model file may be one, as in a Hugging Face cache.
    """
    try:
        flags = os.O_RDONLY | os.O_NONBLOCK | (0 if follow else os.O_NOFOLLOW)
        fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENXIO, errno.ENODEV, errno.EISDIR):
            raise InvalidReceipt(
                exc.errno, f"invalid receipt type: {path.name}"
            ) from exc
        raise
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise InvalidReceipt(f"invalid receipt type: {path.name}")
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


def has_receipt(path, *, directory=False):
    """Only a missing entry proves absence. An unreadable or linked fence cannot."""
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return False
    if not (stat.S_ISDIR(mode) if directory else stat.S_ISREG(mode)):
        raise InvalidReceipt(f"invalid receipt type: {path.name}")
    return True


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def name(value):
    require(
        isinstance(value, str)
        and ".." not in value
        and not value.endswith((".", ".lock"))
        and re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}", value),
        "invalid identifier",
    )
    return value


def sha(value):
    require(re.fullmatch("[0-9a-f]{40}", value), "expected a full commit")
    return value


def encode(obj):
    return (
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def read(path):
    return json.loads(Path(path).read_bytes())


def stream_digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1048576), b""):
        h.update(block)
    return h.hexdigest()


def digest(path):
    with open_regular(Path(path)) as f:
        return stream_digest(f)


def sync(directory):
    fd = os.open(directory, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish(path, value):
    """Publish a path, open binary stream or JSON value without replacing a winner."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as f:
        if isinstance(value, Path):
            with value.open("rb") as source:
                shutil.copyfileobj(source, f)
        elif isinstance(value, io.BufferedIOBase):
            shutil.copyfileobj(value, f)
        else:
            f.write(encode(value))
        f.flush()
        os.fsync(f.fileno())
        try:
            os.link(f.name, path)
        except FileExistsError:
            require(digest(f.name) == digest(path), "immutable file conflict")
        sync(path.parent)
