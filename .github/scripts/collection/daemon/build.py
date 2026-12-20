"""Pin the source at admission and prepare its bundle on an isolated build host."""

import csv
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from shared.bundle import (
    IMAGE,
    describe_bundle,
    environment,
    inspect_bundle,
    inventory,
    pack_bundle,
)
from shared.common import (
    MAX_INPUT,
    digest,
    encode,
    header,
    name,
    publish,
    read,
    receive,
    require,
    sha,
    sync,
)
from shared.models import approved, fingerprint, held, identities, inputs

HELPERS = Path(__file__).parent / "helpers"
# A directly submitted job keeps its own file name, which names its single part.
INPUT_SUFFIXES = {"config": (".yaml", ".yml", ".json"), "plan": (".json",)}


class InputError(ValueError):
    """The planner read the input and refused it. Building again cannot help."""


def resolve_source(source, revision, ref="", *, capture=None):
    """Pin an authorized Git ref at admission and optionally capture its tree."""
    commit = bool(re.fullmatch("[0-9a-f]{40}", revision))
    require(commit or not ref, "simopus_ref qualifies a full SHA only")
    wanted = (ref or "main") if commit else revision
    require(
        re.fullmatch(r"(?:refs/(?:heads|tags)/)?[A-Za-z0-9][A-Za-z0-9._/-]*", wanted)
        and ".." not in wanted
        and "//" not in wanted,
        "invalid ref",
    )
    candidates = (
        [wanted]
        if wanted.startswith("refs/")
        else ["refs/heads/" + wanted, "refs/tags/" + wanted]
    )
    require(
        all(c.startswith(("refs/heads/", "refs/tags/")) for c in candidates),
        "invalid namespace",
    )
    location = os.fspath(source)
    if re.match(r"^(?:[^/@:]+@)?[^/:]+:(?!//)", location):
        protocol = "ssh"
    else:
        protocol = urlsplit(location).scheme or "file"
    require(protocol in ("https", "ssh", "file"), "unsupported source protocol")
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(
            PATH=os.environ["PATH"],
            HOME="/nonexistent",
            TMPDIR=tmp,
            GIT_CONFIG_GLOBAL=os.devnull,
            GIT_CONFIG_NOSYSTEM="1",
            GIT_ALLOW_PROTOCOL=protocol,
            GIT_TERMINAL_PROMPT="0",
        )

        def git(*args):
            return subprocess.check_output(
                ["git", "-C", tmp, *args], text=True, timeout=120, env=env
            ).strip()

        git("init", "-q")
        for c in candidates:
            git("check-ref-format", c)
        matches = [
            line.split("\t")
            for line in git("ls-remote", "--refs", source, *candidates).splitlines()
            if line.split("\t")[-1] in candidates
        ]
        require(len(matches) == 1, "missing or ambiguous SimOpus ref")
        oid, qualified = matches[0]
        git(
            "fetch",
            "-q",
            "--no-tags",
            "--update-shallow",
            *(["--depth=1"] if not commit or revision == oid else []),
            source,
            qualified,
        )
        require(git("rev-parse", "FETCH_HEAD") == oid, "ref moved during resolution")
        tip = sha(git("rev-parse", "FETCH_HEAD^{commit}"))
        if commit:
            require(git("cat-file", "-t", revision) == "commit", "expected commit")
            git("merge-base", "--is-ancestor", revision, tip)
        result = {"ref": qualified, "tip": tip, "revision": revision if commit else tip}
        if capture:
            # Retain the selected tree and blobs only. No history, author records,
            # remote URLs, working tree, hooks or credentials enter the archive.
            tree = sha(git("rev-parse", result["revision"] + "^{tree}"))
            with capture.open("wb") as output:
                subprocess.run(
                    ["git", "-C", tmp, "pack-objects", "-q", "--stdout", "--revs"],
                    input=(tree + "\n").encode(),
                    stdout=output,
                    env=env,
                    check=True,
                    timeout=120,
                )
            result["source_pack"] = dict(
                tree=tree, digest=digest(capture), size=capture.stat().st_size
            )
        return result


def unpack_source(source, record, src, env):
    """Restore only the approved tree inside the disposable build environment."""
    packed = record["source_pack"]
    require(
        source.stat().st_size == packed["size"] and digest(source) == packed["digest"],
        "corrupt source pack",
    )
    tree = sha(packed["tree"])
    git = ["git", "-C", src]
    with source.open("rb") as stream:
        subprocess.run(
            [*git, "index-pack", "--strict", "--stdin"],
            stdin=stream,
            stdout=subprocess.DEVNULL,
            env=env,
            check=True,
        )
    subprocess.run([*git, "read-tree", tree], env=env, check=True)
    subprocess.run([*git, "checkout-index", "--all"], env=env, check=True)
    for file in src.rglob("*"):
        if file.is_symlink():
            require(file.resolve().is_relative_to(src), "external build link")
    # ROCm/SimOpus supports the same explicit source record in image builds.
    # This temporary tree has no commit metadata or repository credentials.
    record_path = src / "src/simopus/_build_metadata.json"
    require(record_path.parent.resolve().is_relative_to(src), "invalid package path")
    with record_path.open("x") as output:
        json.dump({"source_revision": sha(record["revision"])}, output)


def portable_install(lib):
    """Discard installer-local paths, cache stamps and host-specific entrypoints."""
    (info,) = lib.glob("*.dist-info")
    shutil.rmtree(lib / "bin", ignore_errors=True)
    for filename in ("direct_url.json", "uv_cache.json"):
        (info / filename).unlink(missing_ok=True)
    record = info / "RECORD"
    with record.open(newline="") as src:
        rows = list(csv.reader(src))
    with record.open("w", newline="") as output:
        csv.writer(output).writerows(
            row
            for row in rows
            if (lib / row[0]).is_file() and (lib / row[0]).resolve().is_relative_to(lib)
        )


def checkpoint_needs(spec):
    """Pass the per-task model requirements through the isolated build boundary."""
    needs = spec.get("checkpoints", {})
    require(
        isinstance(needs, dict)
        and all(isinstance(k, str) and type(v) is bool for k, v in needs.items()),
        "invalid checkpoint requirements",
    )
    return {"checkpoints": needs} if needs else {}


def planned_parts(planned):
    return {
        name(key): {
            "input": f"plans/{key}.json",
            "kind": "plan",
            "gpus": spec["gpus"],
            "points": spec["points"],
            "seconds": spec["seconds"],
            **checkpoint_needs(spec),
        }
        for key, spec in planned["parts"].items()
    }


def keeps_models(root, launch, spec):
    """Tell whether the worker will accept the model inputs this part records."""
    expected, used = inputs(launch), inputs(read(root / spec["input"])["launch"])
    # Mirrors worker.validate(): only a part without GPUs may omit the draft.
    if "draft" not in used and spec["gpus"] == 0:
        expected.pop("draft", None)
    return used == expected


def prepare(
    source,
    output,
    *,
    config=None,
    plan=None,
    gpu="mi355x",
    framework="0.5.22",
    gpus=None,
    image=None,
    captured,
    allowed_models=None,
    model_cache=None,
    split=False,
):
    """Build a bundle. With split, a job or plan becomes one part per task."""
    source, output = source.resolve(), output.resolve()
    require(sum(map(bool, (config, plan))) == 1, "choose one input")
    require(not output.exists(), "bundle already exists")
    # The planner states the devices of each launch. One number cannot.
    require(
        not plan or split or gpus is not None,
        "supply --gpus for an external complete plan",
    )
    if image:
        require(
            re.fullmatch(IMAGE, image),
            "pin image by digest",
        )

    revision = sha(captured["revision"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "bundle"
        root.mkdir()
        # Build from the commit in an independent checkout, excluding even ignored files.
        src = Path(tmp) / "src"
        # The source's build hook runs without controller tokens or agent sockets.
        env = dict(
            PATH=os.environ["PATH"],
            HOME=tmp,
            PYTHONNOUSERSITE="1",
            PYTHONDONTWRITEBYTECODE="1",
            GIT_LFS_SKIP_SMUDGE="1",
            GIT_TERMINAL_PROMPT="0",
            GIT_ALLOW_PROTOCOL="file",
            GIT_CONFIG_NOSYSTEM="1",
        )
        subprocess.run(["git", "init", "-q", src], env=env, check=True)
        unpack_source(source, captured, src, env)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "hatchling",
                "build",
                "-t",
                "wheel",
                "-d",
                str(root),
            ],
            cwd=src,
            env=env,
            stdout=subprocess.DEVNULL,
            check=True,
        )
        (wheel,) = root.glob("*.whl")
        subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--offline",
                "--no-deps",
                "--python",
                sys.executable,
                "--target",
                root / "lib",
                wheel,
            ],
            cwd=tmp,
            env=env,
            stdout=subprocess.DEVNULL,
            check=True,
        )
        portable_install(root / "lib")
        (root / "scripts/perfdb").mkdir(parents=True)
        shutil.copyfile(
            HELPERS / "merge_release.py", root / "scripts/perfdb/merge_release.py"
        )
        for filename in ("planner.py", "bridge.py", "LICENSE.Apache-2.0"):
            shutil.copyfile(HELPERS / filename, root / filename)

        def run(*args):
            return subprocess.check_output(
                [sys.executable, "-B", *args],
                cwd=tmp,
                env=environment(root, tmp),
                text=True,
            )

        actual, installed = json.loads(
            run(
                "-c",
                "import json,simopus; print(json.dumps([simopus.__revision__,simopus.__file__]))",
            )
        )
        require(
            actual == revision
            and Path(installed).resolve().is_relative_to(root / "lib"),
            "wrong installed wheel or revision",
        )
        # Use only the wheel's schema and registry in a brand new file. Neither
        # a caller's PerfDB directory nor an existing database is opened.
        run(HELPERS / "seed.py", root / "perfdb.sqlite")

        def inspect(kind, argument):
            planner = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    root / "planner.py",
                    kind,
                    gpu,
                    framework,
                    argument,
                ],
                cwd=tmp,
                env=environment(root, tmp),
                capture_output=True,
                text=True,
                # A decoding error is a ValueError, which callers read as a refusal.
                errors="replace",
            )
            # Status 3 is the planner's verdict on the input, with the reason on
            # its last line. Any other failure says nothing about the input.
            if planner.returncode == 3:
                why = planner.stderr.strip().rpartition("\n")[2]
                raise InputError(why or "the planner refused the input")
            sys.stderr.write(planner.stderr)
            planner.check_returncode()
            return json.loads(planner.stdout)

        kind = "config" if config else "plan"
        job = config or plan
        path = "job" + job.suffix
        shutil.copyfile(job, root / path)
        planned = inspect("split-" + kind if split else kind, root / path)
        needed = planned["gpus"]
        require(gpus is None or gpus == needed, "requested devices differ from the job")
        parts = {
            name(job.stem): {
                "input": path,
                "kind": kind,
                "gpus": needed,
                **checkpoint_needs(planned),
            }
        }
        note = planned.get("split")
        if "parts" in planned:
            launches = planned_parts(planned)
            if all(
                keeps_models(root, planned["launch"], spec)
                for spec in launches.values()
            ):
                parts = launches
            else:
                # A site would measure such a part and then reject its result.
                shutil.rmtree(root / "plans")
                note = "a launch on GPUs would lose the draft model of the bundle"
                if "whole" in planned:
                    # The collect command would refuse the input as one part.
                    raise InputError(planned["whole"])
        require(parts, "empty plan")
        for spec in parts.values():
            require(
                type(spec["gpus"]) is int and spec["gpus"] >= 0, "invalid resources"
            )
            spec["digest"] = digest(root / spec["input"])
        try:
            paths = inputs(planned["launch"])
        except ValueError as error:
            # A draft without a target or an unreadable server argument is in
            # the input itself. Building again cannot change it.
            raise InputError(str(error)) from error
        if allowed_models is not None and not approved(paths.values(), allowed_models):
            # The input names a model this builder may not read. Trying again
            # cannot change that, so it is a verdict on the input.
            raise InputError("undeclared model files")
        meta = dict(
            tree=captured["source_pack"]["tree"],
            recipe=captured["recipe"],
            revision=revision,
            image=image,
            gpu=gpu,
            framework=framework,
            model_paths=paths,
            models=identities(held(paths), cache=model_cache),
            parts=parts,
            files=inventory(root),
        )
        publish(root / "bundle.json", meta)
        root.rename(output)
        sync(output.parent)
    result = {
        "revision": revision,
        "bundle": digest(output / "bundle.json"),
        "parts": list(parts),
    }
    if note:
        # Why a job or plan with several launches stayed one part.
        result["split"] = note
    return result


def recipe_id(settings, profile):
    options = dict(settings["profiles"][name(profile)])
    for key in ("config", "plan"):
        if key in options:
            path = Path(options[key])
            options[key] = [path.name, digest(path)]
    # The models a config or an external plan names are declared here.
    paths = options.pop("extra_models", {})
    cache = Path(settings["root"]) / "verified-models"
    # A model that only the sites hold has no identity here either.
    identity = identities(held(paths), cache=cache)
    return fingerprint({"options": options, "models": identity})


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
                    options = dict(spec["options"], split=True)
                    options[spec["input"]["kind"]] = job
                else:
                    require(
                        recipe_id(settings, profile) == spec["recipe"],
                        "changed approved build inputs",
                    )
                    options = dict(settings["profiles"][profile])
                    allowed = set(options.pop("extra_models", {}).values())
                    for k in ("config", "plan"):
                        if k in options:
                            options[k] = Path(options[k])
                try:
                    prepare(
                        packed,
                        candidate,
                        captured=spec,
                        allowed_models=allowed,
                        model_cache=root / "verified-models",
                        **options,
                    )
                except InputError as error:
                    if not direct:
                        raise
                    # Resending an invalid job cannot fix it. A failed profile
                    # build may succeed after its administrator repairs the inputs.
                    out.write(encode({"error": str(error)[:2000]}))
                    return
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
