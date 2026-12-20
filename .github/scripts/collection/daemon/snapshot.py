"""Separate trusted retrieval from an offline, credential-free physical merge."""

import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from shared.bundle import environment, inspect_bundle, receive_bundle
from shared.common import (
    MAX_DATABASE,
    digest,
    durable,
    encode,
    header,
    receive,
    require,
    sync,
)
from shared.models import fingerprint, model_key
from shared.perfdb import database

IDENTITY = ("source", "revision", "gpu", "framework", "image")


def check(inputs):
    require(inputs, "empty snapshot")
    for obj in inputs:
        require(
            re.fullmatch("[a-f0-9]{64}", obj["digest"])
            and type(obj["size"]) is int
            and obj["size"] > 0,
            "invalid object",
        )
    require(
        len({model_key(obj) for obj in inputs}) == 1, "incompatible models or drafts"
    )
    for key in ("attempt", "digest"):
        require(len({x[key] for x in inputs}) == len(inputs), "overlapping sources")
    require(
        len({(x["request"], x["part"]) for x in inputs}) == len(inputs), "repeated part"
    )
    require(
        len({tuple(x[k] for k in IDENTITY) for x in inputs}) == 1,
        "incompatible sources",
    )


def check_facts(db, inputs):
    """Compare run-time observations after invocation IDs have been remapped."""
    facts = [row["facts"] for row in inputs if "facts" in row]
    require(len(facts) == len(inputs), "missing execution facts")
    plans = db.execute('select "plan" from invocation').fetchall()
    require(
        Counter(fingerprint(json.loads(p)) for (p,) in plans)
        == Counter(f["plan"] for f in facts),
        "merged invocation plan mismatch",
    )
    stacks = db.execute("select * from stack order by stack_id").fetchall()
    stack = fingerprint([list(row[1:]) for row in stacks])
    require(all(f["stack"] == stack for f in facts), "merged stack mismatch")
    for row in inputs:
        require(
            all(row["facts"][k] == row[k] for k in ("gpu", "framework", "image")),
            "inconsistent execution facts",
        )


def merge(bundle, staged, output, inputs):
    """Produce a new immutable directory, retaining all transitive leaf identities."""
    bundle, staged, output = map(Path.resolve, (bundle, staged, output))
    meta = inspect_bundle(bundle)
    script = bundle / "scripts/perfdb/merge_release.py"
    require(script.is_file(), "this pinned revision has no release merger")
    check(inputs)
    require(
        fingerprint(meta.get("models", {})) == model_key(inputs[0]),
        "merger model identity mismatch",
    )
    sources = [staged / (x["digest"] + ".sqlite") for x in inputs]
    for x, path in zip(inputs, sources, strict=True):
        require(digest(path) == x["digest"], "staged bytes changed")
    require(inputs[0]["revision"] == meta["revision"], "merger revision mismatch")
    require(not output.exists(), "never replace a published directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp)
        result = root / "snapshot"
        result.mkdir()
        path = result / "perfdb.sqlite"
        subprocess.run(
            [sys.executable, "-B", script, path, *sources],
            cwd=root,
            env=environment(bundle, tmp),
            check=True,
        )
        with database(path) as db:
            check_facts(db, inputs)
            require(
                db.execute("select count(distinct stack_id) from run").fetchone()
                == (1,),
                "a delivery requires one compatible software stack",
            )
            rows = db.execute(
                "select r.status,r.gpu,i.source_revision,s.framework_build,i.image from run r join invocation i using(invocation_id) join stack s using(stack_id)"
            ).fetchall()
            require(
                len(rows) == sum(len(x["runs"]) for x in inputs)
                and all(
                    (status, gpu, rev, fw)
                    == (
                        "completed",
                        inputs[0]["gpu"],
                        meta["revision"],
                        inputs[0]["framework"],
                    )
                    and (not inputs[0]["image"] or inputs[0]["image"] == image)
                    for status, gpu, rev, fw, image in rows
                ),
                "unexpected merged content",
            )
        durable(path)
        manifest = dict(
            inputs=inputs,
            merger=digest(script),
            revision=meta["revision"],
            digest=digest(path),
            size=path.stat().st_size,
        )
        result.rename(output)
        sync(output.parent)
    return manifest


def merger(settings, source, out):
    """One invocation on an isolated host. Verified bytes in, one merged file out."""
    spec = header(source)
    inputs = spec["inputs"]
    require(isinstance(inputs, list) and inputs, "nothing to merge")
    root = Path(settings["root"])
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        # The merger and its empty seed come from the bundle that measured.
        bundle, _ = receive_bundle(source, folder, spec, last=False)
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
            manifest = merge(bundle, staged, folder / "snapshot", inputs)
        except (ValueError, KeyError, subprocess.CalledProcessError) as error:
            out.write(encode({"error": f"{type(error).__name__}: {error}"[:2000]}))
            return
        out.write(encode({"manifest": manifest}))
        with (folder / "snapshot/perfdb.sqlite").open("rb") as data:
            shutil.copyfileobj(data, out)
