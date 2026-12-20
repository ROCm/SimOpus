"""Planner: turn a newly admitted request of Queue A into tasks of Queue B.

The bundle fixes what is measured. It is either already staged at a site, or
built for the pinned commit in the isolated environment. Dividing a job into
tasks happens inside that build, with the pinned SimOpus itself. The Daemon
only reads the resulting description.
"""

import re
import subprocess
import tempfile
import uuid
from pathlib import Path

from shared.common import matches, name, publish, receive, require

from .build import checkpoint_needs
from .isolated import Unavailable, exchange
from .store import ALERT_AFTER


class Waiting(Exception):
    """Nothing is wrong with the request. Its bundle is just not available yet."""


class Invalid(Exception):
    """The input itself cannot be planned. Only a new request can change that."""


class Planner:
    def __init__(self, cfg, store, paths, sites):
        self.cfg = cfg
        self.store = store
        self.paths = paths
        self.sites = sites

    def staged(self, resolved):
        """Read the description of a bundle an administrator staged at a site."""
        reason = "no site answered"
        for alias in dict.fromkeys([resolved["site"], *resolved["routes"].values()]):
            try:
                return self.sites.client(alias).call(
                    "describe",
                    dict(profile=resolved["profile"], revision=resolved["revision"]),
                )
            except (OSError, subprocess.SubprocessError):
                reason = f"site {alias} is unavailable or has not staged this profile"
            except (ValueError, KeyError) as error:
                reason = f"site {alias}: {error}"
        raise Waiting(reason)

    def built(self, request):
        """Have the isolated environment build the bundle, and keep its archive."""
        resolved = request["resolved"]
        spec = {k: resolved[k] for k in ("revision", "source_pack", "recipe")}
        pack = self.paths.pack(resolved["source_pack"]["digest"])
        if not matches(pack, resolved["source_pack"]):
            raise Waiting(f"the pinned source {pack.name} is missing from bundles/")
        with tempfile.TemporaryDirectory(dir=self.paths.bundles) as tmp:
            files = [pack]
            if "profile" in resolved:
                spec["profile"] = resolved["profile"]
            else:
                spec.update(input=resolved["input"], options=resolved["conditions"])
                job = Path(tmp) / "input"
                job.write_bytes(request["submission"]["input"]["text"].encode())
                files.append(job)
            try:
                with exchange(self.cfg.get("isolation"), "builder", spec, files) as (
                    answer,
                    stream,
                ):
                    if "error" in answer:
                        raise Invalid(str(answer["error"]))
                    meta, package = answer["meta"], answer["package"]
                    require(
                        meta["recipe"] == spec["recipe"]
                        and meta["tree"] == spec["source_pack"]["tree"]
                        and meta["revision"] == spec["revision"],
                        "wrong prepared source",
                    )
                    if "conditions" in resolved:
                        require(
                            all(
                                meta[key] == resolved["conditions"].get(key)
                                for key in ("gpu", "framework", "image")
                            ),
                            "wrong measurement conditions",
                        )
                    archive = Path(tmp) / "package.tar"
                    receive(stream, package, archive)
                    publish(self.paths.bundle(meta["bundle"]), archive)
            except (ValueError, KeyError, TypeError) as error:
                raise Unavailable(
                    f"isolated builder answer rejected: {error}"
                ) from error
        return meta, package

    def tasks(self, request, meta):
        resolved = request["resolved"]
        require(
            meta["revision"] == resolved["revision"]
            and isinstance(meta["parts"], dict)
            and meta["parts"],
            "unprepared revision",
        )
        # The description is data from a site or from the isolated environment.
        # The site checks the real bundle again before it claims anything.
        for spec in meta["parts"].values():
            require(
                isinstance(spec, dict)
                and spec.get("kind") in ("plan", "config")
                and isinstance(spec.get("input"), str)
                and isinstance(spec.get("digest"), str)
                and re.fullmatch("[0-9a-f]{64}", spec["digest"])
                and type(spec.get("gpus")) is int
                and 0 <= spec["gpus"] <= 4096,
                "invalid task description",
            )
            checkpoint_needs(spec)
        for key in ("bundle", "gpu", "framework"):
            require(isinstance(meta.get(key), str) and meta[key], f"missing {key}")
        require(re.fullmatch("[0-9a-f]{64}", meta["bundle"]), "invalid bundle digest")
        if unknown := resolved["routes"].keys() - meta["parts"].keys():
            raise Invalid(
                f"Unknown tasks in routes ({', '.join(sorted(unknown))}). "
                f"Available tasks are {', '.join(sorted(meta['parts']))}."
            )
        return [
            dict(
                id=uuid.uuid4().hex,
                name=name(key),
                spec=spec,
                gpus=spec["gpus"],
                # Only an explicit route is stored. The rest follow the request.
                site=resolved["routes"].get(key),
                node="",
                remaining=resolved["retries"],
            )
            for key, spec in meta["parts"].items()
        ]

    def plan(self, request):
        if request["status"] == "SUBMITTED":
            request = self.store.save_request(dict(request, status="PLANNING"))
        resolved = request["resolved"]
        try:
            if "recipe" in resolved:
                meta, package = self.built(request)
            else:
                meta, package = self.staged(resolved), None
            tasks = self.tasks(request, meta)
            prepared = {k: meta[k] for k in ("bundle", "image", "gpu", "framework")}
        except (Waiting, OSError, ValueError, KeyError, TypeError) as error:
            # A missing source pack or a profile not yet staged can arrive later.
            # Persist consecutive build failures across restarts, then clear the
            # count before the aggregator takes ownership of it.
            building = "recipe" in resolved and not isinstance(error, Waiting)
            failures = request["failures"] + 1 if building else 0
            reason = (
                str(error)
                if isinstance(error, (Waiting, OSError))
                else f"bundle description rejected: {error}"
            )[:2000]
            if failures != request["failures"] or reason != request["detail"]:
                status = "NEEDS_ATTENTION" if failures >= ALERT_AFTER else "PLANNING"
                self.store.save_request(
                    dict(request, status=status, failures=failures, detail=reason)
                )
            return failures >= ALERT_AFTER
        except Invalid as invalid:
            refused = [*resolved.get("refused", []), f"{resolved['site']}: {invalid}"]
            if others := resolved.get("alternatives"):
                # What this site measures with cannot plan the input. The request
                # named no site, so the next one may take it with its own.
                chosen, *rest = others
                moved = dict(resolved, refused=refused, alternatives=rest) | chosen
                note = f"site {resolved['site']} cannot plan this input, trying site {chosen['site']}"
                return self.plan(
                    self.store.save_request(
                        dict(request, resolved=moved, detail=note, failures=0)
                    )
                )
            detail = str(invalid) if len(refused) == 1 else "; ".join(refused)
            self.store.save_request(
                dict(request, status="NEEDS_ATTENTION", detail=detail[:2000])
            )
            return True
        resolved = resolved | prepared
        resolved["wheel"] = meta.get("wheel")
        resolved["models"] = meta.get("models", {})
        resolved["snapshots"] = meta.get("snapshots", {})
        if package:
            resolved["package"] = package
        self.store.add_tasks(
            dict(request, resolved=resolved, status="ACTIVE", detail=None, failures=0),
            tasks,
        )
        return True
