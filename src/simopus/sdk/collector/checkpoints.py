"""Inspect local checkpoints and materialize missing trained targets from the Hub."""

from __future__ import annotations

import json
from pathlib import Path
import re

from simopus.utils.files import read_bounded_regular_file


def indexed_shards(root: Path) -> tuple[int, list[str]]:
    """Count indexed shards and name missing or empty ones without reading weights."""
    index = root / "model.safetensors.index.json"
    data = json.loads(
        read_bounded_regular_file(
            # Cache snapshots link their files into the repository's blobs folder.
            index.resolve(),
            64 * 1024**2,
            label="checkpoint shard index",
        )
    )
    weights = data.get("weight_map") if isinstance(data, dict) else None
    if (
        not isinstance(weights, dict)
        or not weights
        or not all(
            isinstance(name, str) and name and Path(name).name == name
            for name in weights.values()
        )
    ):
        raise ValueError("empty or invalid weight_map")
    shards = set(weights.values())
    missing = [
        name
        for name in sorted(shards)
        if not (root / name).is_file() or (root / name).stat().st_size == 0
    ]
    return len(shards), missing


def has_weights(root: Path) -> bool:
    """Check a local target before importing a Hub client or asking for a download."""
    config = root / "config.json"
    if not config.is_file() or not config.stat().st_size:
        return False
    if (root / "model.safetensors.index.json").is_file():
        return not indexed_shards(root)[1]
    # Concurrent snapshot clients can see the first shard before the index.
    # Count numbered parts even in a checkpoint published without an index.
    files = [p for p in root.glob("*.safetensors") if p.is_file() and p.stat().st_size]
    parts: dict[tuple[str, int], set[int]] = {}
    for path in files:
        match = re.fullmatch(r"(.+)-(\d+)-of-(\d+)\.safetensors", path.name)
        if match:
            stem, number, count = match.groups()
            parts.setdefault((stem, int(count)), set()).add(int(number))
    return bool(files) and all(
        len(found) == count and min(found) == 1 and max(found) == count
        for (_, count), found in parts.items()
    )


def ensure_weights(model: str, directory: Path | None) -> Path:
    """Reuse a local target or fetch one snapshot, preserving a pinned Hub revision.

    A named Hub snapshot is completed in its cache. A nonempty custom directory
    with missing weights can host a separate Hub snapshot without changing or
    mixing in the user's loose files.
    """
    options = {}
    if directory is not None:
        if directory.exists() and not directory.is_dir():
            raise ValueError(f"{model}: the checkpoint {directory} is not a directory")
        if has_weights(directory):
            return directory
        if directory.parent.name == "snapshots":
            repo = directory.parent.parent
            if repo.name != "models--" + model.replace("/", "--") or not re.fullmatch(
                "[a-f0-9]{40}", directory.name
            ):
                raise ValueError(f"{model}: invalid Hub snapshot path {directory}")
            options = {"cache_dir": str(repo.parent), "revision": directory.name}
        elif not directory.exists() or not any(directory.iterdir()):
            options = {"local_dir": str(directory)}
        else:
            options = {"cache_dir": str(directory)}
            directory = None  # The resolved checkpoint is a snapshot inside this cache.
    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise ValueError(
            f"{model}: downloading weights requires huggingface_hub in the collector environment"
        ) from error

    try:
        if directory is None:
            # Reuse the cached default revision without contacting the Hub.
            from huggingface_hub import try_to_load_from_cache

            cached = try_to_load_from_cache(model, "config.json", **options)
            if isinstance(cached, str) and has_weights(Path(cached).parent):
                return Path(cached).absolute().parent
        result = Path(snapshot_download(repo_id=model, **options)).absolute()
    except Exception as error:
        # Hub exceptions can include signed URLs. Do not put them in job output.
        raise ValueError(
            f"{model}: could not download the checkpoint ({type(error).__name__}). "
            "Check Hub access, offline mode and free space in the model directory."
        ) from None
    if directory is not None and result.resolve() != directory.resolve():
        raise ValueError(f"{model}: Hub returned a different checkpoint directory")
    if not has_weights(result):
        raise ValueError(f"{model}: downloaded checkpoint is incomplete at {result}")
    return directory or result
