"""Request Handler: admission, queries, and the registration of operator actions.

Admission pins everything a request will ever use: the full commit, the
source bytes, the input, and the Daemon's defaults at that moment. Operator
actions are only recorded here. The main loop carries them out.
"""

import hashlib
import json
import logging
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

from perfctl.build import IMAGE
from perfctl.common import name, publish, require
from perfctl.delivery import INPUT_SUFFIXES, direct_recipe
from perfctl.revision import resolve

from .state import alerting
from .store import IN_FLIGHT, Conflict

MAX_INPUT = 8 << 20
PARAMETERS = {
    "request",
    "input",
    "simopus_revision",
    "simopus_ref",
    "gpu",
    "framework",
    "image",
    "site",
    "routes",
    "node",
    "resources",
    "retries",
}
# What tells one measurement platform from another, in a request and in a site entry.
PLATFORM = ("gpu", "framework", "image")
TEXT = {
    "simopus_ref": r"[A-Za-z0-9][A-Za-z0-9._/-]{0,199}",
    "gpu": r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}",
    "framework": r"[0-9A-Za-z][0-9A-Za-z.+_-]{0,79}",
    "image": IMAGE,
}
ORIGIN = {
    "repository",
    "repository_id",
    "run_id",
    "run_attempt",
    "ref",
    "sha",
    "actor",
    "workflow",
}
DELIVERY = {"artifact", "artifact_id", "url", "repository", "run_id", "run_attempt"}


def placed(attempt):
    """The node that ran the attempt when the site reported it, else the one asked for."""
    return attempt["flags"].get("host") or attempt["node"]


def text(value, pattern, reason):
    require(isinstance(value, str) and re.fullmatch(pattern, value), reason)
    return value


def resources(value):
    """Shapes only. Whether a site allows a value is the site's own decision."""
    require(isinstance(value, dict), "resources is a mapping")
    out = {}
    for key, item in value.items():
        if key in ("partition", "reservation"):
            out[key] = name(item)
        elif key in ("cpus_per_task", "minutes"):
            require(type(item) is int and item > 0, f"invalid {key}")
            out[key] = item
        elif key == "mem":
            out[key] = text(item, r"[1-9][0-9]*[KMGT]?", "invalid mem")
        else:
            raise ValueError(f"unknown resource {key}")
    return out


def submission(params):
    """Keep exactly what the caller stated. A missing key lets the Daemon decide."""
    require(
        isinstance(params, dict) and params.keys() <= PARAMETERS,
        "unknown submission parameter",
    )
    source = params.get("input")
    require(
        isinstance(source, dict)
        and source.get("kind") in ("config", "plan", "profile"),
        "give exactly one of config, plan and profile",
    )
    if source["kind"] == "profile":
        require(source.keys() == {"kind", "name"}, "invalid profile input")
        out = {"input": {"kind": "profile", "name": name(source["name"])}}
    else:
        require(
            source.keys() == {"kind", "name", "text"}
            and isinstance(source["text"], str)
            and 0 < len(source["text"].encode()) <= MAX_INPUT
            and name(source["name"]).endswith(INPUT_SUFFIXES[source["kind"]])
            # A single launch becomes a task named after the file.
            and name(source["name"].rpartition(".")[0]),
            "invalid collection input",
        )
        out = {"input": dict(source)}
    out["simopus_revision"] = text(
        params.get("simopus_revision"),
        r"[A-Za-z0-9][A-Za-z0-9._/-]{0,199}",
        "invalid simopus_revision",
    )
    for key, pattern in TEXT.items():
        if key in params:
            out[key] = text(params[key], pattern, f"invalid {key}")
    for key in ("site", "node"):
        if key in params:
            out[key] = name(params[key])
    if params.get("routes"):
        require(isinstance(params["routes"], dict), "routes maps tasks to sites")
        out["routes"] = {name(k): name(v) for k, v in params["routes"].items()}
    if params.get("resources"):
        out["resources"] = resources(params["resources"])
    if "retries" in params:
        retries = params["retries"]
        require(type(retries) is int and 0 <= retries <= 5, "invalid retry budget")
        out["retries"] = retries
    return out


class Handler:
    def __init__(self, cfg, store, paths, sites, wake=lambda: None):
        self.cfg = cfg
        self.store = store
        self.paths = paths
        self.sites = sites
        self.wake = wake

    # -- admission --------------------------------------------------------

    def target(self, profile, site, node=""):
        """Daemon-side approval of a placement. The site checks again on its side."""
        name(site)
        policy, allowed = {}, list(self.cfg["sites"])
        if profile is not None:
            profiles = self.cfg.get("profiles")
            require(profiles is None or profile in profiles, "unapproved profile")
            policy = (profiles or {}).get(profile, {})
            allowed = policy.get("sites", allowed)
        require(site in self.cfg["sites"] and site in allowed, "unapproved site")
        if node != "":
            nodes = self.sites.settings(site).get("nodes")
            require(isinstance(nodes, list) and name(node) in nodes, "unapproved node")
        return policy, sorted(allowed)

    def capable(self, site, direct, resources):
        """An older site would look for a profile name, or drop an override unseen."""
        for feature, wanted, what in (
            ("direct", direct, "direct inputs"),
            ("resources", resources, "resource overrides"),
        ):
            require(
                not wanted or self.sites.supports(site, feature),
                f"site {site} is not set up for {what}",
            )

    def movable(self, resolved, site, node=""):
        """A move is judged by today's settings, so a site added later can take it."""
        self.target(resolved.get("profile"), site, node)
        self.capable(site, "profile" not in resolved, bool(resolved.get("resources")))
        # Where the Daemon knows what a site measures, a task does not move to
        # another GPU model. A site whose entry does not say checks by itself.
        gpu = self.sites.settings(site).get("gpu")
        require(
            gpu is None or resolved.get("gpu") in (None, gpu),
            f"site {site} measures {gpu}, the request needs {resolved.get('gpu')}",
        )

    def origin(self, origin):
        if origin is None:
            return None
        require(
            isinstance(origin, dict)
            and origin.keys() <= ORIGIN
            and all(isinstance(v, str) and len(v) <= 300 for v in origin.values()),
            "invalid origin",
        )
        trusted = self.cfg.get("trusted_repositories")
        require(
            trusted is None or origin.get("repository_id") in trusted,
            "this repository may not submit collections here",
        )
        return origin

    def planned(self, source):
        """The platform a complete plan states for itself. A job states none."""
        planned = {}
        if source["kind"] == "plan":
            try:
                document = json.loads(source["text"])
            except ValueError:
                raise ValueError("the plan is not a JSON document") from None
            require(isinstance(document, dict), "the plan is not a JSON object")
            platform = document.get("platform")
            if isinstance(platform, dict):
                for key, field in (("gpu", "gpu"), ("framework", "framework_build")):
                    if field in platform:
                        planned[key] = text(
                            platform[field], TEXT[key], f"invalid {key}"
                        )
        return planned

    def platform(self, site):
        """What a site measures with: what its entry states, else the defaults."""
        entry, defaults = self.sites.settings(site), self.cfg["defaults"]
        return {key: entry.get(key, defaults.get(key)) for key in PLATFORM}

    def conditions(self, given, planned, site):
        """Explicit input first, then what a plan states, then what the site measures with."""
        known = self.platform(site)
        out = {}
        for key in ("gpu", "framework"):
            value = given.get(key) or planned.get(key) or known.get(key)
            require(
                isinstance(value, str) and value,
                f"give {key} or configure a default",
            )
            require(
                key not in given or planned.get(key) in (None, value),
                f"{key} differs from the plan's own platform",
            )
            out[key] = value
        if image := given.get("image") or known.get("image"):
            out["image"] = image
        return out

    def choices(self, given, planned):
        """The sites that may take a direct input, the one to try first in front.

        A request that names a site, a node or routes has decided. Otherwise the
        Daemon decides: the default site comes first and the others follow in the
        order of the settings, as far as each is set up for the request and
        measures the GPU that the request or its plan names. The Planner gives
        the request to the first of them whose GPU and framework can plan it.
        """
        default = self.cfg["default_site"]
        if any(key in given for key in ("site", "node", "routes")):
            return [given.get("site", default)]
        wanted = given.get("gpu") or planned.get("gpu")
        found, unable = [], None
        for site in dict.fromkeys([default, *self.cfg["sites"]]):
            try:
                self.capable(site, True, bool(given.get("resources")))
            except ValueError as error:
                unable = unable or error
                continue
            # A site whose entry names no GPU checks the GPU by itself.
            if wanted is None or self.sites.settings(site).get("gpu") in (None, wanted):
                found.append(site)
        if not found:
            raise unable or ValueError(f"no site measures {wanted}")
        return found

    def pin(self, given, source, origin):
        cfg = self.cfg
        profile = source["name"] if source["kind"] == "profile" else None
        planned = self.planned(source)
        sites = [given.get("site", cfg["default_site"])]
        if profile is None:
            sites = self.choices(given, planned)
        site = sites[0]
        node = given.get("node", "")
        policy, _ = self.target(profile, site, node)
        routes = {**policy.get("routes", {}), **given.get("routes", {})}
        for alias in dict.fromkeys([site, *routes.values()]):
            self.target(profile, alias)
            self.capable(alias, profile is None, bool(given.get("resources")))
        resolved = dict(
            source=cfg["source_id"],
            site=site,
            node=node,
            routes=routes,
            retries=given.get("retries", cfg["defaults"]["retries"]),
            resources=given.get("resources", {}),
        )
        if profile is not None:
            require(
                not any(k in given for k in ("gpu", "framework", "image")),
                "a profile fixes its own measurement conditions",
            )
            resolved["profile"] = profile
            if "recipe" in policy:
                resolved["recipe"] = policy["recipe"]
        else:
            data = source["text"].encode()
            resolved["input"] = dict(
                kind=source["kind"],
                name=source["name"],
                digest=hashlib.sha256(data).hexdigest(),
                size=len(data),
            )
            resolved["conditions"] = self.conditions(given, planned, site)
            resolved["recipe"] = direct_recipe(
                dict(input=resolved["input"], options=resolved["conditions"])
            )
            # The other sites, for the Planner to turn to when what this one
            # measures with cannot plan the input. The same conditions plan the same.
            tried, others = [resolved["conditions"]], []
            for other in sites[1:]:
                try:
                    conditions = self.conditions(given, planned, other)
                except ValueError:
                    continue
                if conditions not in tried:
                    tried.append(conditions)
                    recipe = direct_recipe(
                        dict(input=resolved["input"], options=conditions)
                    )
                    others.append(
                        dict(site=other, conditions=conditions, recipe=recipe)
                    )
            if others:
                resolved["alternatives"] = others
        if origin:
            resolved["origin"] = origin
        build = "recipe" in resolved
        self.paths.bundles.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.paths.bundles) as tmp:
            capture = Path(tmp) / "source.pack" if build else None
            try:
                pinned = resolve(
                    cfg["source"],
                    given["simopus_revision"],
                    given.get("simopus_ref", ""),
                    capture=capture,
                )
            except (OSError, subprocess.SubprocessError):
                raise ValueError(
                    "the SimOpus source is unavailable, or the commit is not "
                    "reachable from the given ref"
                ) from None
            if build:
                # The pinned source stays here. A later build never asks upstream again.
                publish(self.paths.pack(pinned["source_pack"]["digest"]), capture)
        return resolved | pinned

    def submit(self, params):
        params = dict(params)
        origin = self.origin(params.pop("origin", None))
        ident = name(params.get("request"))
        given = submission(params | {"request": ident})
        given.pop("request", None)
        request = self.store.get_request(ident)
        created = False
        if request is None:
            resolved = self.pin(given, given["input"], origin)
            request, created = self.store.submit_request(ident, given, resolved)
            self.wake()
        else:
            require(request["submission"] == given, "request ID already bound")
        return self.status(ident) | {"created": created}

    # -- queries ----------------------------------------------------------

    def rows(self, request):
        tasks = self.store.tasks(request["id"])
        return [(task, self.store.attempts(task["id"])) for task in tasks]

    def status(self, request_id=None):
        if request_id is None:
            return {
                "requests": [
                    dict(
                        request=r["id"],
                        status=r["status"],
                        detail=r["detail"],
                        admitted=r["created"],
                        tasks=len(self.store.tasks(r["id"])),
                    )
                    for r in self.store.requests()
                ]
            }
        request = self.store.get_request(name(request_id))
        require(request, "unknown request")
        resolved = request["resolved"]
        paused = self.store.paused_sites()
        tasks = []
        for task, attempts in self.rows(request):
            last = attempts[-1] if attempts else None
            # A task that waits to be dispatched shows where it will go next,
            # not where its previous attempt was.
            ahead = task["reroute"] or task["site"] or resolved["site"]
            placed_at = last["site"] if last and task["status"] != "PENDING" else ahead
            tasks.append(
                dict(
                    task=task["name"],
                    status=task["status"],
                    gpus=task["gpus"],
                    site=placed_at,
                    node=placed(last) if last else task["node"],
                    job=last["job"] if last else None,
                    attempt=last["id"] if last else None,
                    attempts=len(attempts),
                    remaining=task["remaining"],
                    alert=bool(last and alerting(last)),
                    reason=last["error"] if last else None,
                    reroute=task["reroute"],
                )
            )
        return dict(
            request=request["id"],
            status=request["status"],
            detail=request["detail"],
            admitted=request["created"],
            updated=request["updated"],
            revision=resolved.get("revision"),
            ref=resolved.get("ref"),
            site=resolved["site"],
            input=resolved.get("profile") or resolved["input"]["name"],
            bundle=resolved.get("bundle"),
            counts=dict(Counter(task["status"] for task in tasks)),
            alerts=sum(task["alert"] for task in tasks),
            # Queued tasks do not start while their site is paused.
            paused=sorted(
                {
                    task["site"]
                    for task in tasks
                    if task["status"] == "PENDING" and task["site"] in paused
                }
            ),
            tasks=tasks,
            delivery=request["delivery"],
            files=(request["manifest"] or {}).get("files", []),
        )

    def failures(self, request_id=None):
        """Everything an operator needs to find the failed job and its logs."""
        if request_id is None:
            requests = self.store.requests()
        else:
            requests = [self.store.get_request(name(request_id))]
            require(requests[0], "unknown request")
        found = []
        for request in requests:
            if request["status"] == "NEEDS_ATTENTION" and request["detail"]:
                found.append(
                    dict(request=request["id"], task=None, reason=request["detail"])
                )
            for task, attempts in self.rows(request):
                last = attempts[-1] if attempts else None
                failed = task["status"] == "NEEDS_ATTENTION"
                if not failed and not (last and alerting(last)):
                    continue
                found.append(
                    dict(
                        request=request["id"],
                        task=task["name"],
                        status=task["status"],
                        attempt=last["id"] if last else None,
                        attempts=len(attempts),
                        remaining=task["remaining"],
                        site=last["site"] if last else task["site"],
                        node=placed(last) if last else task["node"],
                        job=last["job"] if last else None,
                        reason=last["error"] if last else None,
                        retryable=(last["flags"].get("retryable") if last else None),
                        logs=(
                            f"attempts/{last['id']}/ in the durable directory of site {last['site']}"
                            if last
                            else None
                        ),
                        action="retry" if failed else "the Daemon keeps checking",
                    )
                )
        return {"failures": found}

    # -- results ----------------------------------------------------------

    def manifest(self, request_id):
        request = self.store.get_request(name(request_id))
        require(request, "unknown request")
        require(
            request["status"] in ("READY", "DELIVERED"), "request has no result yet"
        )
        folder = self.paths.request(request["id"])
        for entry in request["manifest"]["files"]:
            path = folder.joinpath(*entry["name"].split("/"))
            # The size is checked here. The Client checks every byte it receives
            # and asks for a rebuild when the content turns out to be damaged.
            if not path.is_file() or path.stat().st_size != entry["size"]:
                self.rebuild(request_id)
                raise ValueError(
                    "the result is no longer kept here and is being rebuilt "
                    "from the sites. Wait for the request and fetch again."
                )
        return request["manifest"]

    def rebuild(self, request_id):
        """Build a result again that was lost or damaged here.

        This happens after a restore from the database backup alone, for
        example. The copies sealed at the sites are enough, and nothing is
        measured again.
        """
        request = self.store.get_request(name(request_id))
        require(request, "unknown request")
        if request["status"] in ("READY", "DELIVERED"):
            self.store.save_request(
                dict(
                    request,
                    status="AGGREGATING",
                    detail="the result is being rebuilt from the sites",
                )
            )
            self.wake()
        return dict(request=request["id"], status="AGGREGATING")

    def result(self, request_id, filename):
        """Only a file the manifest lists can leave the result directory."""
        manifest = self.manifest(request_id)
        entry = next((f for f in manifest["files"] if f["name"] == filename), None)
        require(entry, "not a file of this result")
        path = self.paths.request(request_id).joinpath(*filename.split("/"))
        require(path.is_file() and not path.is_symlink(), "result is no longer kept")
        return path, entry

    def confirm(self, request_id, entry):
        require(
            isinstance(entry, dict)
            and "artifact" in entry
            and entry.keys() <= DELIVERY
            and all(isinstance(v, str) and 0 < len(v) <= 500 for v in entry.values()),
            "invalid delivery record",
        )
        request = self.store.confirm_delivery(name(request_id), entry)
        return dict(request=request["id"], status=request["status"])

    # -- operator actions -------------------------------------------------

    def find(self, request_id, task_name):
        request = self.store.get_request(name(request_id))
        require(request, "unknown request")
        tasks = {task["name"]: task for task in self.store.tasks(request["id"])}
        require(task_name in tasks, "unknown task")
        return request, tasks[task_name]

    def retry(self, request_id, task_name, previous, node="", site=""):
        """A directed retry of a task that waits for a person. No accepted task reruns."""
        request, task = self.find(request_id, task_name)
        resolved = request["resolved"]
        last = self.store.latest_attempt(task["id"])
        require(
            task["status"] == "NEEDS_ATTENTION"
            and request["status"] != "CANCELLED"
            and (last["id"] if last else "") == previous,
            "obsolete or ineligible retry",
        )
        old = last["site"] if last else task["site"] or resolved["site"]
        target = site or old
        require(node or target != old, "choose a replacement site or node")
        self.movable(resolved, target, node)
        self.store.save_task(
            dict(task, site=target, node=node, reroute=None, status="PENDING")
        )
        request = self.store.get_request(request["id"])
        if request["detail"]:
            # The note described what this retry now answers.
            self.store.save_request(dict(request, detail=None))
        self.wake()
        return self.status(request_id)

    def reroute(self, request_id, site, names=None):
        """Ask for tasks that have not started to move. The main loop decides each."""
        request = self.store.get_request(name(request_id))
        require(request, "unknown request")
        resolved = request["resolved"]
        require(
            request["status"] in ("ACTIVE", "NEEDS_ATTENTION"), "request is not active"
        )
        self.movable(resolved, site)
        tasks = self.store.tasks(request["id"])
        known = {task["name"] for task in tasks}
        require(names is None or set(names) <= known, "unknown task")
        registered, unchanged = [], []
        for task in tasks:
            if names is not None and task["name"] not in names:
                continue
            last = self.store.latest_attempt(task["id"])
            current = last["site"] if last and task["status"] != "PENDING" else None
            current = current or task["site"] or resolved["site"]
            movable = task["status"] in (
                "PENDING",
                "INTENT",
                "WAITING_FOR_SLOT",
                "QUEUED",
                "UNKNOWN",
            )
            if not movable or task["reroute"] == site:
                unchanged.append(task["name"])
                continue
            if current == site:
                if not task["reroute"]:
                    unchanged.append(task["name"])
                    continue
                # Back to where it is. Unless its job is already being cancelled
                # for the earlier move, the task simply stays.
                asked = last and last["flags"].get("cancel_requested")
                self.store.save_task(dict(task, reroute=site if asked else None))
            else:
                self.store.save_task(dict(task, reroute=site))
            registered.append(task["name"])
        self.wake()
        return dict(request=request["id"], registered=registered, unchanged=unchanged)

    def cancel(self, request_id, task_name=None, previous=None):
        """Cancel a whole request, or one active attempt. Repeating changes nothing."""
        require(
            task_name is not None or previous is None,
            "name the task of that attempt, or neither to cancel the request",
        )
        if task_name is None:
            request = self.store.cancel_request(name(request_id))
            self.wake()
            return dict(request=request["id"], status=request["status"])
        request, task = self.find(request_id, task_name)
        last = self.store.latest_attempt(task["id"])
        require(last and last["id"] == previous, "no matching active receipt")
        if last["flags"].get("cancel_requested"):
            # Asked before, or the job is already being cancelled for a move or
            # because its site was aborted. Either way the task must not start
            # again somewhere else.
            if last["flags"].pop("requeue", None):
                last = self.store.update_attempt(last)
            # The main loop may have queued the task again since it was read.
            task = self.store.get_task(task["id"])
            if task["reroute"] or task["status"] == "PENDING":
                # The move, or the replacement it already queued, stops here.
                waiting = task["status"] == "PENDING"
                self.store.save_task(
                    dict(
                        task,
                        reroute=None,
                        status="NEEDS_ATTENTION" if waiting else task["status"],
                    )
                )
            return self.status(request_id)
        require(
            last["status"] in ("RUNNING", "QUEUED") and last["job"],
            "no matching active receipt",
        )
        last["flags"]["cancel_requested"] = True
        # An explicit cancellation outranks a move that was asked for earlier.
        self.store.update_attempt(last, dict(task, reroute=None))
        self.wake()
        return self.status(request_id)

    # -- sites ------------------------------------------------------------

    def site(self, alias):
        require(isinstance(alias, str) and alias in self.cfg["sites"], "unknown site")
        return alias

    def bound(self, task):
        """The site a queued task goes to next."""
        resolved = self.store.get_request(task["request"])["resolved"]
        return task["reroute"] or task["site"] or resolved["site"]

    def site_list(self):
        """Every configured site: whether it takes new work, and what it holds."""
        paused = self.store.paused_sites()
        queued = Counter(self.bound(task) for task in self.store.pending_tasks())
        return {
            "sites": [
                dict(
                    site=alias,
                    paused=alias in paused,
                    since=paused.get(alias),
                    in_flight=self.store.in_flight(alias),
                    limit=settings.get("max_in_flight"),
                    queued=queued[alias],
                )
                for alias, settings in self.cfg["sites"].items()
            ]
        }

    def nodes(self, alias, action="nodes", nodes=None):
        """Inspect live placement or change the durable exclusions without a restart."""
        site = self.site(alias)
        require(
            self.sites.supports(site, "placement"), "site does not enable placement"
        )
        inventory = self.sites.settings(site)["nodes"]
        live = {}
        if action == "nodes":
            try:
                live = self.sites.client(site).call("capacity", {})["nodes"]
            except (
                OSError,
                subprocess.SubprocessError,
                KeyError,
                TypeError,
                ValueError,
            ):
                # An operator must be able to see restrictions during an outage.
                live = {}
        else:
            require(
                action in ("include", "exclude")
                and isinstance(nodes, list)
                and nodes
                and all(name(node) in inventory for node in nodes),
                "choose one or more configured nodes",
            )
            self.store.set_excluded(site, nodes, action == "exclude")
            logging.getLogger("simopus_collection_daemon").info(
                "%s nodes at %s: %s", action, site, ", ".join(nodes)
            )
            self.wake()
        excluded = self.store.excluded_nodes()
        return dict(
            site=site,
            paused=site in self.store.paused_sites(),
            nodes=[
                dict(
                    node=node,
                    excluded=(site, node) in excluded,
                    since=excluded.get((site, node)),
                    capacity=live.get(node),
                )
                for node in inventory
            ],
        )

    def pause(self, alias):
        """Give the site no new work. What it already holds runs to its end."""
        self.store.pause_site(self.site(alias))
        self.wake()
        return self.site_list()

    def resume(self, alias):
        require(
            isinstance(alias, str)
            and (alias in self.cfg["sites"] or alias in self.store.paused_sites()),
            "unknown site",
        )
        self.store.resume_site(alias)
        self.wake()
        return self.site_list()

    def fits(self, resolved, site):
        try:
            self.movable(resolved, site)
        except ValueError:
            return False
        return True

    def stop(self, ident, to):
        """Ask for the end of one attempt and say where its task goes afterwards."""
        for _ in range(8):
            attempt = self.store.get_attempt(ident)
            task = self.store.get_task(attempt["task"])
            request = self.store.get_request(task["request"])
            entry = dict(request=request["id"], task=task["name"], attempt=ident)
            if attempt["status"] in ("STAGED", "SEALED"):
                # The measurement is done. Only its result is still collected.
                return entry | {"action": "kept"}
            if attempt["status"] not in IN_FLIGHT or request["status"] == "CANCELLED":
                return entry | {"action": "ended"}
            flags = attempt["flags"]
            target = task["reroute"]
            if flags.get("cancel_requested") and not (flags.get("requeue") or target):
                # An operator cancelled this attempt by itself before. Its task
                # still waits for that person and does not start again.
                return entry | {"action": "cancelled"}
            if to is not None and self.fits(request["resolved"], to):
                target = to
            entry |= {"action": "stopping", "next": target or attempt["site"]}
            if "sent" in flags or flags.get("claimed") or attempt["job"]:
                # The site may hold it. Only the site's word ends it.
                flags["cancel_requested"] = True
                if target is None:
                    flags["requeue"] = True
            elif target == task["reroute"]:
                # It never left the Daemon. The pause takes it back, and it
                # cannot be cancelled by itself, so it needs no mark.
                return entry
            try:
                self.store.update_attempt(attempt, dict(task, reroute=target))
            except Conflict:
                # The main loop moved the attempt on meanwhile. Decide again.
                continue
            return entry
        raise Conflict(f"attempts {ident} kept changing")

    def send(self, ident, site, to):
        """Give a queued task that waits for an aborted site its new site."""
        for _ in range(8):
            task = self.store.get_task(ident)
            request = self.store.get_request(task["request"])
            if (
                task["status"] != "PENDING"
                or self.bound(task) != site
                or not self.fits(request["resolved"], to)
            ):
                return None
            try:
                self.store.save_task(dict(task, reroute=to))
            except Conflict:
                continue
            return dict(request=request["id"], task=task["name"])
        raise Conflict(f"tasks {ident} kept changing")

    def abort(self, alias, to=None):
        """Stop everything a site holds and queue those tasks again.

        The site is paused first, so nothing goes back to it. An attempt ends
        only on the site's own word. Its task then waits in the queue, without
        spending a retry: for the same site, or for `to` where the request may
        run there. Repeating the command changes nothing, and finishes an
        abort that was interrupted.
        """
        site = self.site(alias)
        if to is not None:
            require(self.site(to) != site, "name another site to move the tasks to")
        self.store.pause_site(site)
        attempts = [
            self.stop(attempt["id"], to)
            for attempt in self.store.open_attempts()
            if attempt["site"] == site
        ]
        moved = []
        if to is not None:
            # Tasks that only waited for this site go with the others. The
            # site is paused, so no task can leave the queue for it meanwhile.
            for task in self.store.pending_tasks():
                if entry := self.send(task["id"], site, to):
                    moved.append(entry)
        self.wake()
        return dict(site=site, to=to, attempts=attempts, moved=moved) | self.site_list()
