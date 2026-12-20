"""Aggregator: once every task of a request is accepted, build what is delivered.

A request delivers one merged PerfDB and a manifest that traces every run back
to its task, attempt, site and job. The physical merge is the bundle's own
merger and runs in the isolated environment. When the inputs cannot be merged
safely, the accepted databases are delivered as they are, each listed in the
manifest. A failed merge never touches the accepted task databases.
"""

import json
import logging
import os
import shutil
import time
from collections import Counter

from collection_shared.common import digest, encode, require, sync
from collection_shared.models import fingerprint
from collection_shared.perfdb import database
from collection_shared.transfer import MAX_DATABASE, receive

from .isolated import exchange
from .snapshot import check_facts
from .state import durable, matches
from .store import Conflict

log = logging.getLogger("collection_daemon")
RETRY_CAP = 600


def provenance(accepted):
    """Publish the same fields for each task and each input to a merge."""
    result = {k: accepted[k] for k in ("digest", "size", "runs", "attempt", "site")}
    if "facts" in accepted:
        result["facts"] = accepted["facts"]
    return result


class Aggregator:
    def __init__(self, cfg, store, paths, restore):
        self.cfg = cfg
        self.store = store
        self.paths = paths
        self.restore = restore
        self.after = {}

    def step(self):
        for request in self.store.requests(("READY",)):
            # A result nobody has saved yet must stay fetchable. If its files
            # are gone, for example after a restore from the database backup
            # alone, build it again from the copies sealed at the sites.
            folder = self.paths.request(request["id"])
            if not all(
                (path := folder.joinpath(*entry["name"].split("/"))).is_file()
                and path.stat().st_size == entry["size"]
                for entry in request["manifest"]["files"]
            ):
                try:
                    self.store.save_request(
                        dict(
                            request,
                            status="AGGREGATING",
                            detail="the result is being rebuilt from the sites",
                        )
                    )
                except Conflict:
                    continue
        for request in self.store.requests(("AGGREGATING", "NEEDS_ATTENTION")):
            ident = request["id"]
            tasks = self.store.tasks(ident)
            if not tasks or any(task["status"] != "ACCEPTED" for task in tasks):
                continue
            wait, delay = self.after.get(ident, (0, 0))
            if time.monotonic() < wait:
                continue
            try:
                try:
                    manifest = self.build(request, tasks)
                except Conflict:
                    raise
                except Exception as error:
                    log.warning("aggregation of %s failed: %s", ident, error)
                    delay = min(RETRY_CAP, max(self.cfg["interval"], 2 * delay))
                    self.after[ident] = (time.monotonic() + delay, delay)
                    self.store.save_request(
                        dict(
                            request,
                            failures=request["failures"] + 1,
                            detail=f"aggregation failed: {error}"[:500],
                        )
                    )
                    continue
                self.after.pop(ident, None)
                self.store.save_request(
                    dict(
                        request,
                        status="READY",
                        manifest=manifest,
                        detail=None,
                        failures=0,
                    )
                )
            except Conflict:
                continue

    def unmergeable(self, resolved, tasks):
        """Return why these inputs are delivered unmerged, or None to merge them."""
        isolation = self.cfg.get("isolation") or {}
        if not isolation.get("merger"):
            return "no isolated merger is configured"
        facts = [task["accepted"].get("facts") for task in tasks]
        if any(fact is None for fact in facts):
            return "a task recorded no execution facts"
        if len({fact["stack"] for fact in facts}) != 1:
            return "the tasks measured different software stacks"
        return None

    def leaf(self, request, task):
        """One merge input, in the form the existing merge wrapper checks."""
        resolved = request["resolved"]
        return provenance(task["accepted"]) | dict(
            request=request["id"],
            part=task["name"],
            bundle=resolved["bundle"],
            wheel=resolved.get("wheel"),
            ref=resolved["ref"],
            tip=resolved["tip"],
            models=resolved.get("models", {}),
            plan=task["spec"]["digest"],
            **{
                k: resolved[k]
                for k in ("source", "revision", "gpu", "framework", "image")
            },
        )

    def merge(self, request, tasks, sources, target):
        resolved = request["resolved"]
        archive = self.paths.bundle(resolved["bundle"])
        # A bundle staged at a site by hand is not here until someone copies it.
        # That is a gap in the deployment, not a reason to deliver unmerged.
        require(
            archive.is_file(),
            f"the merger needs the bundle archive {archive.name} in bundles/",
        )
        spec = dict(
            bundle=resolved["bundle"],
            # An archive the administrator copied here is identified on arrival.
            package=resolved.get("package")
            or dict(digest=digest(archive), size=archive.stat().st_size),
            inputs=[self.leaf(request, task) for task in tasks],
        )
        partial = target.with_name(target.name + ".partial")
        partial.unlink(missing_ok=True)
        try:
            with exchange(
                self.cfg["isolation"], "merger", spec, [archive, *sources]
            ) as (answer, stream):
                require("error" not in answer, f"merger refused: {answer.get('error')}")
                merged = answer["manifest"]
                # The answer comes from the environment that ran the tested code.
                # It must describe exactly the inputs that were sent, nothing else.
                require(
                    isinstance(merged, dict)
                    and merged.get("inputs") == spec["inputs"]
                    and merged.get("revision") == resolved["revision"],
                    "the merger answered for other inputs",
                )
                receive(stream, merged, partial, limit=MAX_DATABASE)
            self.check(partial, resolved, spec["inputs"])
            durable(partial)
            partial.replace(target)
        finally:
            partial.unlink(missing_ok=True)
        return merged

    def check(self, path, resolved, inputs):
        """Read the merged file as data: every input run is there, and nothing else."""
        with database(path) as db:
            require(
                db.execute("pragma quick_check").fetchall() == [("ok",)]
                and not db.execute("pragma foreign_key_check").fetchone(),
                "damaged merged PerfDB",
            )
            rows = db.execute(
                "select r.status, i.source_revision from run r "
                "join invocation i using (invocation_id)"
            ).fetchall()
            require(
                len(rows) == sum(len(item["runs"]) for item in inputs)
                and all(row == ("completed", resolved["revision"]) for row in rows),
                "the merged PerfDB does not hold exactly the accepted runs",
            )
            # Each accepted input is one invocation with its own plan and its
            # own number of runs. A file that repeats one input and drops
            # another has the right totals and still fails here.
            found = db.execute(
                'select i."plan", count(r.run_id) from invocation i '
                "left join run r using (invocation_id) group by i.invocation_id"
            ).fetchall()
            require(
                Counter((fingerprint(json.loads(plan)), runs) for plan, runs in found)
                == Counter(
                    (item["facts"]["plan"], len(item["runs"])) for item in inputs
                ),
                "the merged PerfDB does not hold each accepted input once",
            )
            check_facts(db, inputs)

    def build(self, request, tasks):
        resolved = request["resolved"]
        folder = self.paths.request(request["id"])
        sources = []
        for task in tasks:
            path = self.paths.task(request["id"], task["name"])
            if not matches(path, task["accepted"]):
                # The sealed copy outlives this directory. Fetch it once more.
                self.restore(request, task)
            sources.append(path)
        target = folder / "perfdb.sqlite"
        names = [task["name"] for task in tasks]
        note = merged = None
        if len(tasks) == 1:
            # One accepted database is already the result. Nothing is rewritten.
            partial = target.with_name(target.name + ".partial")
            partial.unlink(missing_ok=True)
            try:
                os.link(sources[0], partial)
            except OSError:
                shutil.copyfile(sources[0], partial)
                durable(partial)
            partial.replace(target)
            databases = [dict(file="perfdb.sqlite", merged=False, tasks=names)]
        elif note := self.unmergeable(resolved, tasks):
            target.unlink(missing_ok=True)
            databases = [
                dict(file=f"tasks/{name}.sqlite", merged=False, tasks=[name])
                for name in names
            ]
        else:
            merged = self.merge(request, tasks, sources, target)
            databases = [dict(file="perfdb.sqlite", merged=True, tasks=names)]
        for delivered in databases:
            path = folder.joinpath(*delivered["file"].split("/"))
            delivered.update(digest=digest(path), size=path.stat().st_size)
        manifest = dict(
            request=request["id"],
            input=resolved.get("profile") or resolved["input"],
            databases=databases,
            note=note,
            tasks=[
                dict(
                    task=task["name"],
                    gpus=task["gpus"],
                    plan=task["spec"]["digest"],
                    **provenance(task["accepted"]),
                )
                for task in tasks
            ],
            merge=merged,
            **{
                k: resolved.get(k)
                for k in (
                    "source",
                    "revision",
                    "ref",
                    "tip",
                    "bundle",
                    "wheel",
                    "image",
                    "gpu",
                    "framework",
                    "models",
                    "origin",
                )
            },
        )
        partial = folder / "manifest.json.partial"
        partial.write_bytes(encode(manifest))
        durable(partial)
        partial.replace(folder / "manifest.json")
        sync(folder)
        files = [dict(name="manifest.json")] + [dict(name=d["file"]) for d in databases]
        for entry in files:
            path = folder.joinpath(*entry["name"].split("/"))
            entry.update(digest=digest(path), size=path.stat().st_size)
        return dict(files=files, merged=merged is not None, note=note)
