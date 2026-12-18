"""Dispatcher: give every task without an active attempt a durable intent.

The Daemon chooses what to submit and to which site, nothing more. Which node
runs it, when, and on which GPUs is the site scheduler's decision. There is no
scoring and no packing: one task is one site job. Tasks go out in the order
of the GPUs they need, most first: a task of eight before those of four, of
two and of one.
"""

import logging

from .state import new_intent
from .store import Conflict

log = logging.getLogger("simopus_collection_daemon")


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

    def step(self):
        """Record intents only. Contacting a site is the Reconciler's first step."""
        started = []
        paused = self.store.paused_sites()
        for task in self.store.pending_tasks():
            try:
                if task["reroute"]:
                    # Nothing was submitted for this task, so it simply moves.
                    task = self.store.save_task(
                        dict(task, site=task["reroute"], node="", reroute=None)
                    )
                request = self.store.get_request(task["request"])
                site, node = self.place(request, task)
                if site not in self.cfg["sites"]:
                    # The site left the settings after admission. Only this task
                    # waits for a person. Later tasks and requests go on.
                    self.store.save_task(dict(task, status="NEEDS_ATTENTION"))
                    self.store.save_request(
                        dict(
                            self.store.get_request(task["request"]),
                            detail=f"task {task['name']} is routed to site {site}, "
                            "which is no longer configured. Retry it on another site.",
                        )
                    )
                    continue
                if site in paused:
                    # The task keeps its place in the queue until the site resumes.
                    continue
                limit = self.sites.settings(site).get("max_in_flight")
                if limit is not None and self.store.in_flight(site) >= limit:
                    continue
                started.append(
                    self.store.create_attempt(
                        task, new_intent(request, task, site, node)
                    )
                )
            except Conflict:
                continue
            except Exception:
                log.exception("task %s could not be dispatched", task["id"])
        return started
