"""Content identity for materialized, immutable model trees and separate drafts."""

import fcntl
import hashlib
import json
import os
import re
import shlex
import struct
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from .common import (
    encode,
    open_regular,
    publish,
    read,
    require,
    stop_process,
    stream_digest,
)


def fingerprint(value):
    return hashlib.sha256(encode(value)).hexdigest()


def inputs(launch):
    paths = {
        "target/" + model: path for model, path in launch.get("checkpoint", {}).items()
    }
    engine = launch.get("engine_arguments", {})
    draft = engine.get("speculative_draft_model_path")
    args = shlex.split(launch.get("server_arguments") or "")
    for i, arg in enumerate(args):
        flag, _, value = arg.partition("=")
        if flag.replace("_", "-") == "--speculative-draft-model-path":
            require(not draft and (value or i + 1 < len(args)), "ambiguous draft model")
            draft = value or args[i + 1]
    if draft:
        require(paths, "draft without target model")
        paths["draft"] = draft
    return paths


def verity_measurement(fd):
    """Read an existing fs-verity digest. Unsupported files must be hashed."""
    if sys.platform != "linux":
        return None
    # linux/fsverity.h, _IOWR('f', 134, struct fsverity_digest). The kernel
    # returns the digest of a verity descriptor, not a raw SHA-256 of the file.
    buf = bytearray(4 + 64)
    struct.pack_into("=HH", buf, 0, 0, 64)
    try:
        fcntl.ioctl(fd, 0xC0046686, buf, True)
    except OSError:
        return None
    algorithm, length = struct.unpack_from("=HH", buf)
    if (algorithm, length) not in ((1, 32), (2, 64)):
        return None
    return algorithm, buf[4 : 4 + length].hex()


def content_digest(file, observed, cache):
    # Measure and read the same descriptor even if a path is replaced.
    with open_regular(file, follow=True) as stream:
        fd = stream.fileno()
        info = os.fstat(fd)
        require(
            os.path.samestat(info, observed),
            "model file changed before hashing",
        )
        measured = verity_measurement(fd) if cache is not None else None
        if measured is None:
            return stream_digest(stream)
        # Only kernel-enforced immutable contents can use the trusted local
        # cache. Never consult legacy entries keyed by path and timestamps.
        key = fingerprint([measured, info.st_size])
        entry = cache / "fs-verity-v1" / key
        if entry.is_file():
            record = read(entry)
            require(
                record["key"] == key and re.fullmatch("[0-9a-f]{64}", record["digest"]),
                "invalid model cache",
            )
            return record["digest"]
        value = stream_digest(stream)
        publish(entry, {"key": key, "digest": value})
        return value


def hash_workers():
    value = os.getenv("SIMOPUS_COLLECTION_MODEL_HASH_WORKERS", "1")
    require(
        re.fullmatch("[1-9]|[12][0-9]|3[0-2]", value),
        "invalid SIMOPUS_COLLECTION_MODEL_HASH_WORKERS",
    )
    if value == "1" or not hasattr(os, "sched_getaffinity"):
        return 1
    return min(int(value), len(os.sched_getaffinity(0)))


def model_files(root, within=None):
    """List the files of a model tree in the order of their names.

    A link stands for the file or folder it names, as the collector reads it. A
    snapshot of a Hugging Face cache consists of such links. Where a site mounts
    `within` for the model, a link that leads out of it would name another file
    inside the container, or none.
    """
    bound = None if within is None else os.path.realpath(within)

    def walk(folder, above):
        info = folder.stat()
        here = (info.st_dev, info.st_ino)
        # A link to a folder above it would have no end.
        require(here not in above, "model folder links to itself")
        for entry in folder.iterdir():
            if entry.is_dir():
                yield from walk(entry, above | {here})
            else:
                require(entry.is_file(), "unexpected model file")
                require(
                    bound is None
                    or Path(os.path.realpath(entry)).is_relative_to(bound),
                    "model link leaves its mount",
                )
                yield entry

    for file in sorted(walk(root, frozenset())):
        yield file, file.stat()


def manifest(directory, *, hashes, cache=None, within=None):
    root = Path(directory)
    require(
        root.is_absolute()
        and ":" not in str(root)
        and root.is_dir()
        and root.parent != root,
        "invalid model directory",
    )

    def entry(item):
        file, info = item
        # Stamps can detect a change during traversal. Equal stamps cannot
        # authenticate bytes, even when both timestamps have nanosecond fields.
        value = (
            content_digest(file, info, cache)
            if hashes
            else (info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        )
        return [file.relative_to(root).as_posix(), value]

    workers = hash_workers() if hashes else 1
    if workers > 1:
        # Executor.map preserves manifest order even when later files finish first.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            entries = list(pool.map(entry, model_files(root, within)))
    else:
        entries = list(map(entry, model_files(root, within)))
    require(entries, "empty model directory")
    return fingerprint(entries)


def identities(paths, *, hashes=True, cache=None, within=None):
    """Return the identity of each model directory, by role.

    `within` names, for a directory, the directory a site mounts for it.
    """
    seen = {}
    for path in set(paths.values()):
        bound = (within or {}).get(path)
        if not hashes:
            seen[path] = manifest(path, hashes=False, within=bound)
            continue
        stamp = manifest(path, hashes=False, within=bound)
        seen[path] = manifest(path, hashes=True, cache=cache, within=bound)
        require(
            stamp == manifest(path, hashes=False, within=bound),
            "model changed while hashing",
        )
    return {role: seen[path] for role, path in paths.items()}


def check_mounts(mounts):
    """Require absolute directories on both sides, none of them inside another.

    A mount inside another would show the container other files than the outer
    directory holds on the host, where the models of the outer one are read.
    """
    require(
        isinstance(mounts, dict)
        and all(
            isinstance(path, str)
            and PurePosixPath(path).is_absolute()
            and ":" not in path
            and ".." not in PurePosixPath(path).parts
            for pair in mounts.items()
            for path in pair
        ),
        "invalid model_mounts",
    )
    roots = [PurePosixPath(root) for root in mounts]
    require(
        not any(a is not b and a.is_relative_to(b) for a in roots for b in roots),
        "model_mounts name a directory inside another",
    )


def mount(path, mounts):
    """Return the mounted directory a model path is in, and what a host mounts there.

    A host names a model directory itself or a directory above it. A Hugging Face
    cache is named whole, because its snapshots link into folders beside them.
    """
    here = PurePosixPath(path)
    # ".." would lead out of the directory the host named.
    if ".." not in here.parts:
        for root, local in (mounts or {}).items():
            if here.is_relative_to(root):
                return root, local
    return None


def approved(paths, allowed):
    """Tell whether every model path is a directory a host allows, or is in one."""
    return all(mount(path, dict.fromkeys(allowed)) for path in paths)


def replica(path, mounts):
    """Return where a host keeps the model directory a bundle names."""
    found = mount(path, mounts)
    if found is None:
        return path
    root, local = found
    rest = PurePosixPath(path).relative_to(root)
    return local if rest == PurePosixPath(".") else str(PurePosixPath(local) / rest)


def held(paths):
    """Return the model directories this host holds, of those a job names.

    A build records the identity of the models it is shown, and every site then
    checks its replica against it. A model that only a site holds is named by its
    path alone: nothing reads it before the collector does.
    """
    return {role: path for role, path in paths.items() if Path(path).is_dir()}


def model_paths(meta, mounts=None):
    """Return where this host keeps each model whose identity the bundle records."""
    paths = meta.get("model_paths", {})
    known = meta.get("models", {})
    require(known.keys() <= paths.keys(), "unbound model identity")
    translated = {role: replica(path, mounts) for role, path in paths.items()}
    require(
        meta.get("image") or translated == paths, "model remapping needs a container"
    )
    return {role: translated[role] for role in known}


def verify_models(meta, mounts=None, *, cache=None, proof=None):
    paths = model_paths(meta, mounts)
    if not paths:
        return {}
    # The collector reads a model inside what the site mounts for it.
    within = {
        paths[role]: (mount(meta["model_paths"][role], mounts) or (None, paths[role]))[
            1
        ]
        for role in paths
    }
    stamps = identities(paths, hashes=False, within=within)
    if proof is not None:
        require(stamps == proof, "model replica changed after admission")
    # This also applies to both worker checks, including an unchanged proof.
    expected = meta["models"]
    require(
        identities(paths, cache=cache, within=within) == expected
        and identities(paths, hashes=False, within=within) == stamps,
        "changed model or draft contents",
    )
    return stamps


def model_key(item):
    identities_ = item.get("models", {})
    require(
        all(
            isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v)
            for v in identities_.values()
        ),
        "invalid model digest",
    )
    require(
        item.get("facts", {}).get("models", {}) == identities_,
        "model evidence mismatch",
    )
    return fingerprint(identities_)


def check_downloads(policy):
    """Only a site can authorize a Hub repository, revision and client installation."""
    require(
        isinstance(policy, dict)
        and {"python", "snapshots"}
        <= policy.keys()
        <= {"python", "snapshots", "private_cache"}
        and isinstance(policy["python"], str)
        and Path(policy["python"]).is_absolute()
        and isinstance(policy["snapshots"], dict)
        and all(
            isinstance(model, str)
            and re.fullmatch(r"[\w-]+/[\w.-]+", model)
            and ".." not in model
            and isinstance(revision, str)
            and re.fullmatch("[a-f0-9]{40}", revision)
            for model, revision in policy["snapshots"].items()
        ),
        "invalid model_downloads",
    )
    if "private_cache" in policy:
        cache = policy["private_cache"]
        require(
            isinstance(cache, str)
            and Path(cache).is_absolute()
            and Path(cache).parent != Path(cache)
            and ":" not in cache
            and ".." not in Path(cache).parts,
            "invalid model_downloads private_cache",
        )


def snapshot_path(model, revision):
    return Path("models--" + model.replace("/", "--")) / "snapshots" / revision


def snapshot_revisions(paths):
    """Describe only pinned Hub targets. A different revision is a cache miss."""
    revisions = {}
    for role, path in paths.items():
        if role.startswith("target/"):
            model = role.removeprefix("target/")
            revision = Path(path).name
            if (
                re.fullmatch("[a-f0-9]{40}", revision)
                and Path(path).parts[-3:] == snapshot_path(model, revision).parts
            ):
                revisions[model] = revision
    return revisions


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
