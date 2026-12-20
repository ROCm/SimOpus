"""Inspect site caches and prepare requested checkpoints on the assigned node."""

import fcntl
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

from collection_shared.common import encode, read, require, stop_process
from collection_shared.models import check_downloads, mount, snapshot_path


def client_environment():
    return {
        "HOME": str(Path.home()),
        "PATH": os.defpath,
        "HF_HUB_DISABLE_TELEMETRY": "1",
    }


# The reviewed site interpreter owns checkpoint inspection as well as downloads.
# Probing never imports the Hub client or reads the contents of trained weights.
CACHE_PROBE = """
import json, sys
from pathlib import Path
from simopus.sdk.collector.checkpoints import has_weights

result = {}
for model, paths in json.loads(sys.argv[1]).items():
    roots = list(map(Path, paths))
    try:
        result[model] = dict(
            weights=any(map(has_weights, roots)),
            files=any((root / "config.json").is_file() for root in roots),
        )
    except (OSError, ValueError):
        continue
print(json.dumps(result))
"""


def report_cache(site, node):
    """Refresh advisory observations on the allocated node, outside measurement."""
    policy = site.get("model_downloads")
    if not policy or node not in site.get("nodes", []):
        return
    roots = list(site.get("model_mounts", {}).values())
    if "private_cache" in policy:
        roots.append(policy["private_cache"])
    paths = {
        model: [str(Path(root) / snapshot_path(model, revision)) for root in roots]
        for model, revision in policy["snapshots"].items()
    }
    try:
        data = subprocess.check_output(
            [policy["python"], "-IB", "-c", CACHE_PROBE, json.dumps(paths)],
            cwd="/",
            env=client_environment(),
            stdin=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
        seen = {
            model: dict(info, revision=policy["snapshots"][model])
            for model, info in json.loads(data).items()
        }
        directory = Path(site["root"]) / "node-cache"
        directory.mkdir(exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as f:
            f.write(encode(seen))
        Path(f.name).replace(directory / (node + ".json"))
    except (OSError, ValueError, subprocess.SubprocessError):
        # A cache hint cannot invalidate an attempt or serve as model evidence.
        return


def cache_hints(site, node):
    """Use the initial inventory only until a worker observes this revision."""
    versions = site.get("model_downloads", {}).get("snapshots", {})
    hints = {
        model: dict(weights=True, files=True, revision=versions.get(model))
        for model, home in site.get("model_nodes", {}).items()
        if home == node
    }
    try:
        observed = read(Path(site["root"]) / "node-cache" / (node + ".json"))
        for model, info in observed.items():
            if model in versions and info["revision"] == versions[model]:
                hints[model] = info
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return hints


PREPARE_SNAPSHOT = """
import errno
import sys
from pathlib import Path
from simopus.sdk.collector.checkpoints import ensure_weights, has_weights

mode, model, path = sys.argv[1:]
try:
    if mode == "probe":
        sys.exit(0 if has_weights(Path(path)) else 3)
    ensure_weights(model, Path(path))
except Exception as error:
    # The SDK may wrap a Hub error containing a signed URL. Export only a code.
    cause = error.__context__ or error
    status = getattr(getattr(cause, "response", None), "status_code", None)
    if status in (401, 403, 404, 429):
        sys.exit(status - 300)
    if isinstance(cause, OSError):
        if cause.errno in (errno.EACCES, errno.EROFS, errno.EPERM):
            sys.exit(4)
        if cause.errno in (errno.ENOSPC, errno.EDQUOT):
            sys.exit(5)
    sys.exit(1)
"""


def checkpoint_client(cmd, cancel, **options):
    """A direct worker can be stopped while its site client downloads weights."""
    if cancel is None:
        return subprocess.run(cmd, **options).returncode
    require(not cancel.exists(), "cancelled before measurement")
    with subprocess.Popen(cmd, start_new_session=True, **options) as proc:
        try:
            while True:
                try:
                    return proc.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    require(not cancel.exists(), "cancelled before measurement")
        finally:
            stop_process(proc, group=True)


def site_snapshot(policy, model, cache, relative, *, probe=False, cancel=None):
    """Return False only for a cache miss during a read-only probe."""
    target = cache / relative
    require(
        target.resolve() == cache.resolve() / relative,
        "snapshot directory links outside its cache location",
    )
    try:
        code = checkpoint_client(
            [
                policy["python"],
                "-IB",
                "-c",
                PREPARE_SNAPSHOT,
                "probe" if probe else "prepare",
                model,
                str(target),
            ],
            cancel,
            cwd="/",
            env=client_environment(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        raise ValueError("site checkpoint client unavailable") from None
    if probe and code == 3:
        return False
    detail = {4: " (cache permissions)", 5: " (cache space or quota)"}.get(code, "")
    if code in (101, 103, 104, 129):
        detail = f" (Hub HTTP {code + 300})"
    require(
        code == 0,
        f"cannot prepare approved checkpoint for {model}{detail}",
    )
    return True


def writable_cache(cache, relative):
    repo = cache / relative.parts[0]
    directories = (
        cache,
        cache / "blobs",
        cache / ".locks",
        cache / ".locks" / repo.name,
        repo,
        repo / "blobs",
        repo / "snapshots",
        cache / relative,
    )
    return cache.is_dir() and all(
        not path.exists() or os.access(path, os.W_OK | os.X_OK) for path in directories
    )


def repository_mounts(meta, replacements):
    """Split a Hub mount by repository so no bind can shadow another input."""
    mounts = dict(meta["mounts"])
    for root in {inside.parent for inside in replacements}:
        primary = Path(mounts.pop(next(key for key in mounts if Path(key) == root)))
        for role, path in meta["model_paths"].items():
            if not Path(path).is_relative_to(root):
                continue
            parts = Path(path).relative_to(root).parts
            require(
                parts and parts[0] != "blobs", "cannot remap a model at the cache root"
            )
            inside = root / parts[0]
            local = primary / parts[0]
            if inside in replacements:
                require(
                    role not in meta.get("models", {}), "cannot remap a verified model"
                )
                local = replacements[inside]
                # Hub clients may share content across repositories. A link
                # in <repo>/blobs then points to ../../blobs/<prefix>/<id>.
                blobs = local.parent / "blobs"
                if blobs.is_dir():
                    require(blobs.resolve() == blobs, "unsafe shared Hub blobs")
                    mounts[str(root / "blobs")] = str(blobs)
            require(
                local.resolve() == local.parent.resolve() / local.name,
                "repository links outside its cache location",
            )
            mounts[str(inside)] = str(local)
    return mounts


def prepare_weights(meta, spec, policy, cancel=None):
    """Fill only approved node-local snapshots, outside the offline measurement.

    The isolated site interpreter imports the reviewed Collector installation.
    It sees the account's normal Hub token file. Neither the submitted wheel nor
    its working directory, environment or command line can supply client code.
    """
    if policy is None:
        return None
    check_downloads(policy)
    replacements = {}
    for model, revision in policy["snapshots"].items():
        role = "target/" + model
        if spec.get("checkpoints", {}).get(model) is not True or role in meta.get(
            "models", {}
        ):
            continue
        path = meta.get("model_paths", {}).get(role)
        if not path:
            continue
        mounted = mount(path, meta.get("mounts"))
        require(mounted, "unapproved site model mount")
        root, cache = map(Path, mounted)
        relative = snapshot_path(model, revision)
        if str(root / relative) != path:
            # Other paths remain strictly local, including custom checkpoints.
            continue
        private = Path(policy["private_cache"]) if "private_cache" in policy else None
        if private is None or (
            writable_cache(cache, relative) and not (private / relative).is_dir()
        ):
            site_snapshot(policy, model, cache, relative, cancel=cancel)
            continue
        if site_snapshot(policy, model, cache, relative, probe=True, cancel=cancel):
            continue
        try:
            private.mkdir(mode=0o700, exist_ok=True)
            info = private.stat()
            require(
                private.resolve() == private
                and info.st_uid == os.getuid()
                and not info.st_mode & 0o077
                and not (private / "blobs").is_symlink(),
                "unsafe private model cache",
            )
            # Concurrent shards share the download. Recheck after taking the lock.
            repo = relative.parts[0]
            with (private / (repo + ".lock")).open("a") as lock:
                while True:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        require(
                            cancel is None or not cancel.exists(),
                            "cancelled before measurement",
                        )
                        time.sleep(1)
                site_snapshot(policy, model, private, relative, cancel=cancel)
        except OSError:
            raise ValueError("private model cache unavailable") from None
        replacements[root / repo] = private / repo
    return repository_mounts(meta, replacements) if replacements else None
