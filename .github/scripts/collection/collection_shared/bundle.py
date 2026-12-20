"""Read a collection bundle and describe it without exposing its host paths."""

import os

from .common import digest, name, read, require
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
