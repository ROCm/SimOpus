"""Select sites and available nodes, then record one durable intent per task.

The site reports Slurm allocations and translates jobs into resource demands.
The daemon applies operator policy and cache preferences. Slurm owns the actual
allocation, including the choice of devices.
"""

import logging
import uuid
from collections import defaultdict
from datetime import datetime, timezone

from .store import ALL_SITES, Conflict

log = logging.getLogger("daemon")


def new_intent(request, task, site, node):
    """Everything a site needs to claim, run and later prove one attempt."""
    resolved = request["resolved"]
    intent = dict(
        id=request["id"], revision=resolved["revision"], bundle=resolved["bundle"]
    )
    if "profile" in resolved:
        intent["profile"] = resolved["profile"]
    if "package" in resolved:
        intent.update({k: resolved[k] for k in ("package", "recipe", "image")})
    intent.update(
        site=site,
        models=resolved.get("models", {}),
        part=task["name"],
        spec=task["spec"],
        # The task outlives its attempts. Sites and merges see it as the execution.
        execution=task["id"],
        attempt=uuid.uuid4().hex,
        node=node,
        submitted=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"),
    )
    if resolved.get("resources"):
        intent["resources"] = resolved["resources"]
    return intent


def fits(row, demand):
    if not row["available"] or demand["exclusive"] and not row["idle"]:
        return False
    if demand["partition"] and demand["partition"] not in row["partitions"]:
        return False
    memory = demand["memory"]
    return (
        demand["gpus"] <= row["gpus"]
        and demand["cpus"] <= row["cpus"]
        and (row["total_memory"] if memory is None else memory) <= row["memory"]
    )


def reserve(row, demand):
    """Budget a job not yet reflected in this round's Slurm counters."""
    row["idle"] = False
    row["gpus"] -= demand["gpus"]
    row["cpus"] -= demand["cpus"]
    row["memory"] -= (
        row["total_memory"] if demand["memory"] is None else demand["memory"]
    )
    if demand["exclusive"]:
        row["available"] = False


def choose(nodes, demand, request, intent):
    """Prefer the requested snapshot only among nodes with enough room now."""
    needs = intent["spec"].get("checkpoints", {})
    snapshots = request["resolved"].get("snapshots", {})

    def score(node):
        row = nodes[node]
        weights = files = 0
        for model, trained in needs.items():
            hint = row["cache"].get(model)
            if hint and hint["revision"] == snapshots.get(model):
                if trained:
                    weights += int(hint["weights"])
                else:
                    files += int(hint["files"])
        # Local-only inputs have no downloader. Spread otherwise equal work
        # across the least occupied nodes, including a completely cold site.
        return files, weights, row["gpus"], row["cpus"]

    candidates = (
        node
        for node, row in nodes.items()
        if (not intent["node"] or node == intent["node"]) and fits(row, demand)
    )
    return max(candidates, key=score, default=None)


def queue_nodes(nodes, demand):
    """Let Slurm wait for space on any enabled node that can hold this job."""
    return [
        node
        for node, row in nodes.items()
        if fits(
            dict(
                row,
                available=True,
                idle=True,
                gpus=row["total_gpus"],
                cpus=row["total_cpus"],
                memory=row["total_memory"],
            ),
            demand,
        )
    ]


class Dispatcher:
    def __init__(self, cfg, store, sites):
        self.cfg = cfg
        self.store = store
        self.sites = sites

    def place(self, request, task):
        """The task's explicit route, else the request's site and its node."""
        resolved = request["resolved"]
        site = task["site"] or resolved["site"]
        node = task["node"] or (resolved["node"] if site == resolved["site"] else "")
        return site, node

    def blocked(self, task, reason):
        self.store.save_task(dict(task, status="NEEDS_ATTENTION"))
        self.store.save_request(
            dict(self.store.get_request(task["request"]), detail=reason)
        )

    def full(self, site):
        limit = self.sites.settings(site).get("max_in_flight")
        return limit is not None and self.store.in_flight(site) >= limit

    def dispatch_site(self, site, pending, started):
        """Prefer immediate placement. Let a bounded Slurm queue see unmet demand."""
        held = [
            attempt
            for attempt in self.store.open_attempts()
            if attempt["site"] == site
            and attempt["node"]
            and attempt["status"] in ("INTENT", "QUEUED", "UNKNOWN", "WAITING_FOR_SLOT")
        ]
        jobs = {
            key: dict(
                spec={"gpus": intent["spec"]["gpus"]}, resources=intent.get("resources")
            )
            for key, intent in [
                *((task["id"], intent) for task, _, intent in pending),
                *((attempt["task"], attempt["intent"]) for attempt in held),
            ]
        }
        report = self.sites.client(site).call("capacity", {"jobs": jobs})
        excluded = self.store.excluded_nodes()
        nodes = {
            node: report["nodes"][node]
            for node in self.sites.settings(site)["nodes"]
            if (site, node) not in excluded
        }
        running = set(report["running"])
        for attempt in held:
            if attempt["node"] in nodes and attempt["id"] not in running:
                reserve(nodes[attempt["node"]], report["jobs"][attempt["task"]])
        for task, request, intent in pending:
            if self.full(site):
                break
            try:
                demand = report["jobs"][task["id"]]
                if "error" in demand:
                    self.blocked(
                        task, f"site {site} refused placement: {demand['error']}"
                    )
                    continue
                node = choose(nodes, demand, request, intent)
                if node is not None:
                    intent["node"] = node
                elif (
                    report.get("queue")
                    and not intent["node"]
                    and not (intent.get("resources") or {}).get("reservation")
                    and (pool := queue_nodes(nodes, demand))
                ):
                    # Otherwise a steady stream of smaller jobs can consume every
                    # free GPU before an entire node shows up in a poll.
                    intent["queue_nodes"] = pool
                else:
                    continue
                started.append(self.store.create_attempt(task, intent))
                if node is not None:
                    reserve(nodes[node], demand)
            except Conflict:
                continue

    def step(self):
        """A failed inventory query cannot fall through to unbounded submission."""
        started = []
        pending = defaultdict(list)
        paused = self.store.paused_sites()
        if ALL_SITES in paused:
            return []
        for task in self.store.pending_tasks():
            try:
                if task["reroute"]:
                    task = self.store.save_task(
                        dict(task, site=task["reroute"], node="", reroute=None)
                    )
                request = self.store.get_request(task["request"])
                site, node = self.place(request, task)
                if site not in self.cfg["sites"]:
                    self.blocked(
                        task,
                        f"task {task['name']} is routed to site {site}, "
                        "which is no longer configured. Retry it on another site.",
                    )
                    continue
                if site in paused or self.full(site):
                    continue
                intent = new_intent(request, task, site, node)
                if self.sites.supports(site, "placement"):
                    pending[site].append((task, request, intent))
                else:
                    started.append(self.store.create_attempt(task, intent))
            except Conflict:
                continue
            except Exception:
                log.exception("task %s could not be dispatched", task["id"])
        for site, tasks in pending.items():
            try:
                self.dispatch_site(site, tasks, started)
            except Exception:
                log.exception("cannot place work at site %s", site)
        return started
