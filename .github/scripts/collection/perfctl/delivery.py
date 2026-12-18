"""Offline bundle builder and data-only transfer over restricted stdin/stdout."""

import fcntl
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

from .build import InputError, describe_bundle, inspect_bundle, prepare
from .common import digest, encode, name, require, sha, sync
from .models import approved, fingerprint, held, identities, verify_models

MAX_HEADER = 1 << 20
MAX_ARCHIVE = 2 << 30
MAX_INPUT = 16 << 20
MAX_DATABASE = 64 << 30
# A directly submitted job keeps its own file name, which names its single part.
INPUT_SUFFIXES = {"config": (".yaml", ".yml", ".json"), "plan": (".json",)}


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


def ssh(endpoint, command):
    """Take routes and optional OpenSSH configuration only from controller policy."""
    options = [
        "ssh",
        "-T",
        "-oBatchMode=yes",
        "-oForwardAgent=no",
        "-oClearAllForwardings=yes",
        "-oStrictHostKeyChecking=yes",
        "-oConnectTimeout=10",
    ]
    if "ssh_config" in endpoint:
        path = endpoint["ssh_config"]
        require(
            isinstance(path, str) and Path(path).is_absolute(),
            "expected an absolute SSH configuration file",
        )
        if not Path(path).is_file():
            # A replacement runner may still be provisioning its gateway.
            raise OSError("SSH configuration unavailable")
        options += ["-F", path]
    return [*options, name(endpoint["ssh"]), command]


def send(cmd, message, file, *, timeout=300):
    with tempfile.TemporaryFile() as stdin:
        stdin.write(encode(message))
        with file.open("rb") as src:
            shutil.copyfileobj(src, stdin)
        stdin.seek(0)
        # Neither gateway output nor its stderr is a workflow command.
        return subprocess.run(
            cmd,
            stdin=stdin,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            check=True,
        ).stdout


def recipe_id(settings, profile):
    options = dict(settings["profiles"][name(profile)])
    for key in ("config", "plan"):
        if key in options:
            path = Path(options[key])
            options[key] = [path.name, digest(path)]
    paths = {k: options[k] for k in ("checkpoint", "draft") if options.get(k)}
    # Additional inputs of a config or external plan must also be declared here.
    paths.update(options.pop("extra_models", {}))
    cache = Path(settings["root"]) / "verified-models"
    # A model that only the sites hold has no identity here either.
    identity = identities(held(paths), cache=cache)
    return fingerprint({"options": options, "models": identity})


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


def direct_recipe(spec):
    """Identify a directly submitted input together with what it is measured on."""
    source, options = spec["input"], spec["options"]
    require(
        isinstance(source, dict)
        and source.keys() == {"kind", "name", "digest", "size"}
        and source["kind"] in INPUT_SUFFIXES
        and name(source["name"]).endswith(INPUT_SUFFIXES[source["kind"]])
        and isinstance(options, dict)
        and {"gpu", "framework"} <= options.keys() <= {"gpu", "framework", "image"}
        and all(isinstance(value, str) and value for value in options.values()),
        "invalid direct build request",
    )
    return fingerprint(
        {
            "input": {k: source[k] for k in ("kind", "name", "digest")},
            "options": options,
        }
    )


def builder(settings, source, out):
    """One invocation on an isolated host. No controller checkout or site credentials."""
    spec = header(source)
    # A profile names inputs kept on this host. A direct input arrives with the request.
    direct = "input" in spec
    sha(spec["revision"])
    root = Path(settings["root"])
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        packed = Path(tmp) / "input.pack"
        receive(source, spec["source_pack"], packed, last=not direct)
        if direct:
            policy = settings.get("inputs")
            require(isinstance(policy, dict), "direct inputs are not enabled here")
            require(direct_recipe(spec) == spec["recipe"], "changed build request")
            (Path(tmp) / "input").mkdir()
            job = Path(tmp) / "input" / spec["input"]["name"]
            receive(source, spec["input"], job, limit=MAX_INPUT)
            identity = {k: spec[k] for k in ("revision", "recipe")}
        else:
            profile = name(spec["profile"])
            identity = {k: spec[k] for k in ("profile", "revision", "recipe")}
        key = fingerprint(identity | {"tree": spec["source_pack"]["tree"]})
        bundle = root / key
        with (root / (key + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if direct and bundle.exists():
                # The key of a direct build does not name its models. A cached
                # bundle is served only while the same replica is still allowed.
                cached = inspect_bundle(bundle)
                paths = cached["model_paths"]
                if not approved(paths.values(), policy.get("models", [])):
                    out.write(encode({"error": "undeclared model files"}))
                    return
                if (
                    identities(held(paths), cache=root / "verified-models")
                    != cached["models"]
                ):
                    # Take it out in one step. A crash while deleting in place
                    # would leave half a bundle that no later build can read.
                    bundle.rename(Path(tmp) / "stale")
                    sync(root)
            if not bundle.exists():
                candidate = Path(tmp) / "candidate"
                if direct:
                    allowed = set(policy.get("models", []))
                    try:
                        prepare(
                            packed,
                            candidate,
                            captured=spec,
                            allowed_models=allowed,
                            model_cache=root / "verified-models",
                            split=True,
                            **{spec["input"]["kind"]: job},
                            **spec["options"],
                        )
                    except InputError as error:
                        # The planner read this input and refused it. Sending the
                        # same request again cannot produce another answer. Any
                        # other failure, such as model storage that is briefly
                        # away, ends this process and the build is tried again.
                        out.write(encode({"error": str(error)[:2000]}))
                        return
                else:
                    require(
                        recipe_id(settings, profile) == spec["recipe"],
                        "changed approved build inputs",
                    )
                    options = dict(settings["profiles"][profile])
                    allowed = set(options.pop("extra_models", {}).values())
                    allowed.update(
                        options[k] for k in ("checkpoint", "draft") if options.get(k)
                    )
                    for k in ("config", "plan"):
                        if k in options:
                            options[k] = Path(options[k])
                    prepare(
                        packed,
                        candidate,
                        captured=spec,
                        allowed_models=allowed,
                        model_cache=root / "verified-models",
                        **options,
                    )
                meta = inspect_bundle(candidate)
                require(
                    approved(meta["model_paths"].values(), allowed),
                    "undeclared model files",
                )
                require(
                    direct or recipe_id(settings, profile) == spec["recipe"],
                    "build inputs changed",
                )
                candidate.rename(bundle)
                sync(root)
            descriptor = describe_bundle(bundle)
            require(
                descriptor["revision"] == spec["revision"]
                and descriptor["recipe"] == spec["recipe"]
                and descriptor["tree"] == spec["source_pack"]["tree"],
                "wrong build cache",
            )
            package = Path(tmp) / "package.tar"
            pack_bundle(bundle, package)
        out.write(
            encode(
                dict(
                    meta=descriptor,
                    package=dict(digest=digest(package), size=package.stat().st_size),
                )
            )
        )
        with package.open("rb") as data:
            shutil.copyfileobj(data, out)


def merger(settings, source, out):
    """One invocation on an isolated host. Verified bytes in, one merged file out."""
    from . import snapshot

    spec = header(source)
    inputs = spec["inputs"]
    require(isinstance(inputs, list) and inputs, "nothing to merge")
    root = Path(settings["root"])
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        receive(source, spec["package"], folder / "bundle.tar", last=False)
        bundle = folder / "bundle"
        extract(folder / "bundle.tar", bundle, spec["package"]["size"])
        # The merger and its empty seed come from the very bundle that measured.
        require(
            describe_bundle(bundle)["bundle"] == spec["bundle"], "wrong bundle contents"
        )
        staged = folder / "staged"
        staged.mkdir()
        for item in inputs:
            require(
                isinstance(item, dict)
                and isinstance(item.get("digest"), str)
                and re.fullmatch("[0-9a-f]{64}", item["digest"]),
                "invalid merge input",
            )
        for index, item in enumerate(inputs):
            receive(
                source,
                item,
                staged / (item["digest"] + ".sqlite"),
                last=index + 1 == len(inputs),
                limit=MAX_DATABASE,
            )
        try:
            manifest = snapshot.merge(bundle, staged, folder / "snapshot", inputs)
        except (ValueError, KeyError, subprocess.CalledProcessError) as error:
            out.write(encode({"error": f"{type(error).__name__}: {error}"[:2000]}))
            return
        out.write(encode({"manifest": manifest}))
        with (folder / "snapshot/perfdb.sqlite").open("rb") as data:
            shutil.copyfileobj(data, out)


class BundleTransferError(ValueError):
    """The archive could not be authenticated. No placement decision is possible."""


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


def unpack_bundle(temporary, incoming, intent):
    archive = temporary / "bundle.tar"
    receive(incoming, intent["package"], archive)
    candidate = temporary / "bundle"
    extract(archive, candidate, intent["package"]["size"])
    check = describe_bundle(candidate)
    require(
        all(check[k] == intent[k] for k in ("bundle", "revision", "recipe", "models")),
        "wrong bundle contents",
    )
    meta = inspect_bundle(candidate)
    return candidate, check, meta


def check_installation(meta, settings, mounts):
    require(
        meta["image"] in settings.get("images", []) and meta["image"],
        "unapproved execution image",
    )
    require(
        approved(meta["model_paths"].values(), mounts),
        "unapproved model mount",
    )


def install(folder, intent, incoming, settings):
    """Materialize verified plain files in a private sibling, then publish once."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        try:
            candidate, check, meta = unpack_bundle(Path(tmp), incoming, intent)
        except (ValueError, TypeError, KeyError, EOFError, tarfile.TarError) as exc:
            raise BundleTransferError("unverified bundle transfer") from exc
        mounts = settings.get("model_mounts", {})
        check_installation(meta, settings, mounts)
        verify_models(meta, mounts, cache=Path(settings["root"]) / "verified-models")
        for root, _, _ in os.walk(candidate, topdown=False):
            sync(root)
        with (folder.parent / ".install.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if folder.exists():
                require(describe_bundle(folder) == check, "immutable build collision")
            else:
                candidate.rename(folder)
                sync(folder.parent)
        return {"bundle": check["bundle"]}
