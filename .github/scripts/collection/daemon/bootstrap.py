"""Run from the daemon over SSH, before any agent exists on the site.

Use only the Python standard library here. A release has four fixed files.
The daemon supplies their combined identity independently of the upload.
"""

import fcntl
import hashlib
import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

FILES = {
    "collection-agent": 0o700,
    "collection-worker.sh": 0o700,
    "allocated-devices": 0o700,
    "site.json": 0o600,
}
REQUEST = b"collection-agent serve\n"
MISSING = b"collection-agent release required\n"
MAX_FILE = 8 << 20


def identity(contents):
    digest = hashlib.sha256()
    for name, content in zip(FILES, contents, strict=True):
        digest.update(name.encode() + b"\0" + hashlib.sha256(content).digest())
    return digest.hexdigest()


def private_directory(path):
    info = path.lstat()
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.geteuid()
        or info.st_mode & 0o022
    ):
        raise OSError("unsafe agent directory")


def installed(release):
    try:
        private_directory(release)
        if set(os.listdir(release)) - FILES.keys():
            raise OSError("unexpected files in agent release")
        contents = []
        for name, mode in FILES.items():
            path = release / name
            info = path.lstat()
            if (
                info.st_mode != stat.S_IFREG | mode
                or info.st_uid != os.geteuid()
                or not 0 < info.st_size <= MAX_FILE
            ):
                return False
            contents.append(path.read_bytes())
        return identity(contents) == release.name
    except FileNotFoundError:
        return False


def unpack(stream, stage):
    for name, mode in FILES.items():
        length = int.from_bytes(stream.read(4))
        if not 0 < length <= MAX_FILE:
            raise ValueError("invalid agent file size")
        data = stream.read(length)
        if len(data) != length:
            raise ValueError("truncated agent file")
        with (stage / name).open("xb") as dest:
            dest.write(data)
            os.fchmod(dest.fileno(), mode)
            dest.flush()
            os.fsync(dest.fileno())
    if stream.read(1):
        raise ValueError("unexpected agent data")


def sync_directory(path):
    fd = os.open(path, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def install(release, stream):
    parent = release.parent
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        stage = Path(tmp) / release.name
        stage.mkdir(mode=0o700)
        unpack(stream, stage)
        if not installed(stage):
            raise ValueError("agent release digest mismatch")
        # Check imports and the site interpreter before publishing anything.
        subprocess.run(
            [stage / "collection-agent", "serve", "--help"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            check=True,
            timeout=15,
        )
        sync_directory(stage)
        # Shared filesystems can require a writable file for exclusive locks.
        lock = os.open(
            parent.parent / ".agent.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600
        )
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if installed(release):
                return
            if release.exists():
                release.rename(Path(tmp) / "damaged")
            stage.rename(release)
            sync_directory(parent)
        finally:
            os.close(lock)


def main():
    os.umask(0o077)
    action, target = sys.argv[1:]
    release = Path(target)
    root = release.parent.parent
    if root.resolve() != root:
        raise OSError("site root must be canonical")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    private_directory(root)
    release.parent.mkdir(mode=0o700, exist_ok=True)
    private_directory(release.parent)
    if action == "install":
        install(release, sys.stdin.buffer)
        return
    if not installed(release):
        # No request bytes have been consumed and no agent has run.
        sys.stderr.buffer.write(MISSING)
        sys.exit(os.EX_CONFIG)
    # A key with an older forced command must not mistake the first line
    # for a job. Read only that line, leaving the whole RPC for exec.
    if sys.stdin.buffer.raw.readline(len(REQUEST)) != REQUEST:
        raise ValueError("missing agent request header")
    agent = release / "collection-agent"
    os.execv(agent, [agent, "serve", release / "site.json"])


if __name__ == "__main__":
    main()
