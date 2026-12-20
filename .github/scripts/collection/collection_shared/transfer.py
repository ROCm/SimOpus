"""Bounded messages, verified files and plain archives for both hosts."""

import json
import os
import shutil
import tarfile
from pathlib import PurePosixPath

from .common import digest, require

MAX_HEADER = 1 << 20
MAX_ARCHIVE = 2 << 30
MAX_INPUT = 16 << 20
MAX_DATABASE = 64 << 30


def header(stream):
    line = stream.readline(MAX_HEADER)
    require(line.endswith(b"\n"), "invalid transfer header")
    return json.loads(line)


def receive(stream, obj, path, *, last=True, limit=MAX_ARCHIVE):
    """Take exactly the announced bytes. Only the last object must end the stream."""
    length = obj["size"]
    require(type(length) is int and 0 < length <= limit, "invalid archive size")
    with path.open("xb") as dest:
        while length:
            block = stream.read(min(length, 1 << 20))
            require(block, "truncated transfer")
            dest.write(block)
            length -= len(block)
    require(
        (not last or not stream.read(1)) and digest(path) == obj["digest"],
        "corrupt transfer",
    )


def extract(archive, candidate, limit):
    """Materialize plain files only. No link, device or path can leave the folder."""
    candidate.mkdir()
    with tarfile.open(archive, "r:") as files:
        total = 0
        for member in files:
            path = PurePosixPath(member.name)
            total += member.size
            require(
                member.isfile()
                and not path.is_absolute()
                and ".." not in path.parts
                and 0 <= member.size
                and total <= limit,
                "invalid bundle member",
            )
            dest = candidate.joinpath(*path.parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as out, files.extractfile(member) as src:
                shutil.copyfileobj(src, out)
                out.flush()
                os.fsync(out.fileno())
