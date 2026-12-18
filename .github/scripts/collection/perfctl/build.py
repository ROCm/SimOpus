"""Offline preparation. This command belongs on a credential-free build host."""

import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .common import digest, name, publish, read, require, sha, sync
from .models import approved, held, identities, inputs

HELPERS = Path(__file__).parent


class InputError(ValueError):
    """The planner read the input and refused it. Building again cannot help."""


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
        "recipe": meta.get("recipe"),
        "tree": meta.get("tree"),
        "wheel": next(
            (v for k, v in meta["files"].items() if k.endswith(".whl")), None
        ),
        "bundle": digest(folder / "bundle.json"),
    }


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


def planned_parts(planned):
    return {
        name(key): {
            "input": f"plans/{key}.json",
            "kind": "plan",
            "gpus": spec["gpus"],
            "points": spec["points"],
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
    family=False,
    gpu="mi355x",
    framework="0.5.22",
    checkpoint=None,
    draft=None,
    gpus=None,
    image=None,
    captured,
    allowed_models=None,
    model_cache=None,
    split=False,
):
    """Build a bundle. With split, a job or plan becomes one part per launch."""
    source, output = source.resolve(), output.resolve()
    require(sum(map(bool, (config, plan, family))) == 1, "choose one input")
    require(not output.exists(), "bundle already exists")
    require(not family or checkpoint, "use an absolute checkpoint path")
    require(
        not draft or (family and Path(draft).is_absolute()),
        "draft requires a family and an absolute path",
    )
    # The planner states the devices of each launch. One number cannot.
    require(
        not plan or split or gpus is not None,
        "supply --gpus for an external complete plan",
    )
    if checkpoint:
        require(
            Path(checkpoint).is_absolute() and ":" not in checkpoint,
            "use an absolute checkpoint path",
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
        run(
            "-c",
            """
import sqlite3, sys
from contextlib import closing
from pathlib import Path
from simopus.sdk.perfdb.schema.ddl import schema_sql, initial_data_sql
path = Path(sys.argv[1])
path.touch(exist_ok=False)
with closing(sqlite3.connect(path)) as db:
    db.executescript(schema_sql())
    db.executescript("BEGIN;\\n" + initial_data_sql() + "\\nCOMMIT;")
    if db.execute("pragma foreign_key_check").fetchone():
        raise ValueError("invalid seed")
""",
            root / "perfdb.sqlite",
        )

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
                    *([draft] if draft else []),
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

        runtime_env = {}
        note = None
        if family:
            planned = inspect("family", checkpoint)
            parts = planned_parts(planned)
            runtime_env = planned["runtime_env"]
            require(
                all(
                    k.startswith(
                        (
                            "AITER_",
                            "GPU_",
                            "HSA_",
                            "PYTHONNOUSERSITE",
                            "ROCM_",
                            "SGLANG_",
                            "TORCH_",
                            "TRITON_",
                        )
                    )
                    and re.fullmatch("[A-Z_0-9]+", k)
                    and isinstance(v, str)
                    for k, v in runtime_env.items()
                ),
                "unsupported launch environment",
            )
        else:
            kind = "config" if config else "plan"
            job = config or plan
            path = "job" + job.suffix
            shutil.copyfile(job, root / path)
            planned = inspect("split-" + kind if split else kind, root / path)
            needed = planned["gpus"]
            require(
                gpus is None or gpus == needed, "requested devices differ from the job"
            )
            parts = {name(job.stem): {"input": path, "kind": kind, "gpus": needed}}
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
        require(
            not checkpoint or checkpoint in paths.values(),
            "checkpoint outside the model plan",
        )
        meta = dict(
            tree=captured["source_pack"]["tree"],
            recipe=captured["recipe"],
            runtime_env=runtime_env,
            revision=revision,
            image=image,
            gpu=gpu,
            framework=framework,
            checkpoint=checkpoint,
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
