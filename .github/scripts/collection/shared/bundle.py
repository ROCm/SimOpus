"""Pack, transfer and inspect collection bundles without exposing host paths."""

import os
import shutil
import tarfile
from pathlib import PurePosixPath

from .common import digest, name, read, receive, require
from .models import snapshot_revisions


def inventory(folder):
    files = {}
    for path in sorted(folder.rglob("*")):
        require(not path.is_symlink(), "bundle contains symlink")
        if path.is_file() and path != folder / "bundle.json":
            files[str(path.relative_to(folder))] = digest(path)
    return files


IMAGE = r"[a-zA-Z0-9./:_-]+@sha256:[0-9a-f]{64}"


def inspect_bundle(folder):
    meta = read(folder / "bundle.json")
    require(inventory(folder) == meta["files"], "changed bundle")
    for key, part in meta["parts"].items():
        name(key)
        path = part["input"]
        require(
            part["kind"] in ("plan", "config")
            and path in meta["files"]
            and meta["files"][path] == part["digest"],
            "unbound bundle input",
        )
    return meta


def describe_bundle(folder):
    meta = inspect_bundle(folder)
    # Keep host paths and the executable payload out of the bundle description.
    return {k: meta[k] for k in ("revision", "parts", "gpu", "framework", "image")} | {
        "models": meta.get("models", {}),
        "snapshots": snapshot_revisions(meta.get("model_paths", {})),
        "recipe": meta.get("recipe"),
        "tree": meta.get("tree"),
        "wheel": next(
            (v for k, v in meta["files"].items() if k.endswith(".whl")), None
        ),
        "bundle": digest(folder / "bundle.json"),
    }


def environment(root, home):
    return dict(
        PATH=os.environ["PATH"],
        HOME=str(home),
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=str(root / "lib"),
        SIMOPUS_PERFDB_DIR=str(root),
        HF_HUB_OFFLINE="1",
    )


def pack_bundle(folder, dest):
    with tarfile.open(dest, "x") as archive:
        for path in sorted(folder.rglob("*")):
            require(not path.is_symlink(), "unexpected bundle link")
            if path.is_dir():
                continue
            info = tarfile.TarInfo(path.relative_to(folder).as_posix())
            info.size = path.stat().st_size
            with path.open("rb") as src:
                archive.addfile(info, src)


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


def receive_bundle(stream, folder, spec, *, last):
    """Check the archive and its file inventory before trusting the bundle ID."""
    archive = folder / "bundle.tar"
    receive(stream, spec["package"], archive, last=last)
    candidate = folder / "bundle"
    extract(archive, candidate, spec["package"]["size"])
    description = describe_bundle(candidate)
    require(description["bundle"] == spec["bundle"], "wrong bundle contents")
    return candidate, description
