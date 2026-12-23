"""Reconciler: compare each unfinished attempt with the site's receipts and move it on.

A site that has claimed an attempt is never asked to run it again.
An unclear answer keeps the attempt and its retry budget. Only a confirmed,
retryable compute failure spends a retry. A sealed result is accepted only
after its bytes arrive and match.
"""

import logging
import re
import subprocess
import time
from datetime import datetime, timezone

from shared.common import durable, matches, name, require, sync

from .store import ALERT_AFTER, Conflict, now, paused_since, placement_excluded

log = logging.getLogger("daemon")
SITE_ERRORS = (OSError, subprocess.SubprocessError)
# How long a submission that got no answer may still reach its claim. A site
# call is cut off after minutes. This bound is deliberately far above that.
QUIET = 3600

# What a site may answer for an attempt it has been asked about.
STATES = (
    "QUEUED",
    "RUNNING",
    "UNKNOWN",
    "FAILED",
    "STAGED",
    "SEALED",
    "WAITING_FOR_SLOT",
)


def investigate(attempt, reason):
    """Alert without discarding stronger evidence or authorizing a new attempt."""
    if attempt["status"] not in ("STAGED", "SEALED"):
        attempt["status"] = "UNKNOWN"
    attempt["error"] = reason[:240]
    flags = attempt["flags"]
    flags["checks"] = min(ALERT_AFTER, flags.get("checks", 0) + 1)
    return attempt


def clear_alert(attempt):
    attempt["flags"].pop("checks", None)
    attempt["error"] = None


def sealed_object(request, task, attempt, marker):
    """Check that a seal answers this task's attempt before any byte is trusted."""
    resolved = request["resolved"]
    intent = attempt["intent"]
    require(
        intent["id"] == request["id"]
        and intent["part"] == task["name"]
        and intent["execution"] == task["id"]
        and intent["spec"] == task["spec"]
        and all(intent[k] == resolved[k] for k in ("revision", "bundle"))
        and all(
            marker[k] == intent[k] for k in ("attempt", "part", "bundle", "revision")
        ),
        "foreign result",
    )
    obj = {k: marker[k] for k in ("digest", "size", "runs", "attempt")}
    require(
        isinstance(obj["digest"], str)
        and re.fullmatch("[a-f0-9]{64}", obj["digest"])
        and type(obj["size"]) is int
        and obj["size"] > 0,
        "invalid object",
    )
    runs = obj["runs"]
    require(
        isinstance(runs, list)
        and runs
        and all(type(run) is int for run in runs)
        and len(set(runs)) == len(runs),
        "invalid sealed runs",
    )
    if "facts" in marker:
        facts = obj["facts"] = marker["facts"]
        require(
            all(facts[k] == resolved[k] for k in ("gpu", "framework", "image")),
            "foreign execution evidence",
        )
    require(
        obj.get("facts", {}).get("models", {})
        == intent.get("models", {})
        == resolved.get("models", {}),
        "foreign model evidence",
    )
    return obj


def unreachable(error, client):
    """Tell a site that cannot be reached from one that answered with a failure.

    Only the first says something about the site's other attempts. A gateway
    that ran and refused, or an unreadable receipt, concerns one attempt.
    """
    if "ssh" not in client.config:
        return False
    if isinstance(error, subprocess.CalledProcessError):
        return error.returncode == 255
    return True


def age(stamp):
    then = datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%S.%fZ").replace(
        tzinfo=timezone.utc
    )
    return (datetime.now(timezone.utc) - then).total_seconds()


def following(task, attempt):
    """Uncertain observations must not erase an outstanding abort."""
    status = attempt["status"]
    if task["status"] == "ABORTING" and status not in ("STAGED", "SEALED"):
        return task
    return dict(task, status=status)


class Reconciler:
    def __init__(self, cfg, store, paths, sites):
        self.cfg = cfg
        self.store = store
        self.paths = paths
        self.sites = sites
        self.swept = {}
        self.paused = {}
        self.excluded = {}

    def step(self, first=()):
        """One bounded pass. An unreachable site only delays its own attempts."""
        moment = time.monotonic()
        due = {
            alias
            for alias in self.cfg["sites"]
            if moment - self.swept.get(alias, float("-inf"))
            >= self.sites.interval(alias)
        }
        down, seen = set(), set()
        self.paused = self.store.paused_sites()
        self.excluded = self.store.excluded_nodes()
        # Intents recorded in this round go first, each attempt at most once.
        for attempt in [*first, *self.store.open_attempts()]:
            site = attempt["site"]
            if attempt["id"] in seen:
                continue
            seen.add(attempt["id"])
            # Taking back what never left the Daemon needs no site, so it does
            # not wait for one that is unreachable in this round.
            if self.guarded(self.local, attempt) or site in down:
                continue
            if site not in self.cfg["sites"]:
                self.guarded(self.orphan, attempt)
                continue
            # A new intent goes out at once. Routine checks follow the site's period.
            if (
                site not in due
                and attempt["status"] != "INTENT"
                and not attempt["flags"].get("cancel_requested")
            ):
                continue
            if self.guarded(self.advance, attempt) is False:
                down.add(site)
        for alias in due:
            self.swept[alias] = moment

    def guarded(self, step, attempt):
        """One attempt that cannot be reconciled never stops the others."""
        try:
            return step(attempt)
        except Conflict:
            return None
        except Exception:
            log.exception("attempt %s could not be reconciled", attempt["id"])
            return None

    def local(self, attempt):
        """Withdraw an unwanted attempt that never left the Daemon. True if done."""
        flags = attempt["flags"]
        if "sent" in flags or flags.get("claimed") or attempt["job"]:
            return False
        task = self.store.get_task(attempt["task"])
        request = self.store.get_request(task["request"])
        if not self.unwanted(request, task, attempt):
            return False
        return self.withdraw(request, task, attempt)

    def held(self, attempt):
        return paused_since(self.paused, attempt["site"]) or placement_excluded(
            attempt["intent"], self.excluded
        )

    def unwanted(self, request, task, attempt):
        """Nothing new goes to a site for a cancelled request, a task that
        moves, or while the site is paused."""
        return bool(
            request["status"] == "CANCELLED"
            or task["status"] == "ABORTING"
            or task["reroute"]
            or self.held(attempt)
        )

    def commit(self, attempt, task, request, sending=False):
        """Record a decision before acting on it, unless something changed meanwhile.

        The task and the request are part of the condition, and for a
        submission the pause of the site is too. An operator action that
        landed during the last site call raises Conflict here, before the site
        is told anything, and the step is decided again next round.
        """
        attempt = self.store.update_attempt(attempt, task, request, sending)
        return attempt, self.store.get_task(task["id"])

    def orphan(self, attempt):
        """The attempt's site left the settings. Say so instead of skipping it."""
        task = self.store.get_task(attempt["task"])
        request = self.store.get_request(task["request"])
        flags = attempt["flags"]
        unsent = not ("sent" in flags or flags.get("claimed") or attempt["job"])
        if unsent and (request["status"] == "CANCELLED" or task["reroute"]):
            return self.withdraw(request, task, attempt)
        before = (attempt["status"], attempt["error"], flags.get("checks"))
        investigate(
            attempt,
            f"site {attempt['site']} is no longer configured. Restore it to "
            "continue. Its receipts are the only evidence of this attempt.",
        )
        if before != (attempt["status"], attempt["error"], flags.get("checks")):
            self.store.update_attempt(attempt, following(task, attempt))
        return True

    def advance(self, attempt):
        """One step for one attempt. False means its site did not answer at all."""
        task = self.store.get_task(attempt["task"])
        request = self.store.get_request(task["request"])
        client = self.sites.client(attempt["site"])
        try:
            if attempt["status"] == "SEALED":
                return self.deliver(request, task, attempt, client)
            return self.observe(request, task, attempt, client)
        except (ValueError, KeyError, TypeError) as error:
            # An answer that breaks the protocol proves nothing in either direction.
            attempt = self.store.get_attempt(attempt["id"])
            task = self.store.get_task(attempt["task"])
            investigate(attempt, f"invalid site answer: {error}")
            self.store.update_attempt(attempt, following(task, attempt))
            return True

    def submit(self, client, intent):
        """Let the site confirm placement under its claim lock, with a first install."""
        if "package" in intent:
            installed = client.call("installed", intent)
            if not installed["bundle"] and installed.get("can_install", True):
                archive = self.paths.bundle(intent["bundle"])
                if not matches(archive, intent["package"]):
                    return {
                        "state": "UNKNOWN",
                        "reason": "bundle archive missing or damaged",
                    }
                return client.call("submit-bundle", intent, archive)
        # Even an apparent conflict must be checked against the exact binding
        # at the site. An inventory response cannot authorize a new attempt.
        return client.call("submit", intent)

    def withdraw(self, request, task, attempt):
        """End an attempt that no site can have claimed, without a site verdict."""
        attempt["status"] = "CANCELLED"
        attempt["error"] = "withdrawn before a site claimed it"
        attempt["flags"].pop("checks", None)
        if request["status"] == "CANCELLED":
            task = dict(task, status="CANCELLED")
        elif task["status"] == "ABORTING":
            attempt["status"] = "ABORTED"
            task = dict(task, status="ABORTED")
        elif task["reroute"]:
            task = dict(
                task, site=task["reroute"], node="", reroute=None, status="PENDING"
            )
        elif attempt["flags"].get("cancel_requested"):
            # An operator cancelled this attempt by itself. A person decides
            # what happens to the task next.
            task = dict(task, status="NEEDS_ATTENTION")
        else:
            # An unsent intent waits in Queue B for dispatch to resume.
            task = dict(task, status="PENDING")
        self.store.update_attempt(attempt, task, request)
        return True

    def observe(self, request, task, attempt, client):
        intent, flags = attempt["intent"], attempt["flags"]
        cancelled = request["status"] == "CANCELLED"
        unsent = not ("sent" in flags or flags.get("claimed") or attempt["job"])
        held = self.held(attempt)
        if unsent and self.unwanted(request, task, attempt):
            # It never left the Daemon, so no site can claim it later. Whether
            # its site can be reached right now does not matter.
            return self.withdraw(request, task, attempt)
        unsure = {
            "state": "STAGED" if attempt["status"] == "STAGED" else "UNKNOWN",
            "reason": "site unavailable",
        }
        reachable = True
        try:
            reply = client.call("observe", intent)
        except SITE_ERRORS as error:
            reachable, reply = not unreachable(error, client), unsure
        else:
            try:
                if reply["state"] not in ("ABSENT", "FAILED"):
                    flags["claimed"] = True
                if reply["state"] == attempt["status"] == "STAGED":
                    reply = client.call("recover", intent)
                moving = task["reroute"] and reply["state"] == "QUEUED"
                if reply["state"] in ("QUEUED", "RUNNING") and (
                    cancelled or moving or flags.get("cancel_requested")
                ):
                    require(
                        reply.get("job") and attempt["job"] in (None, reply["job"]),
                        "wrong cancellation target",
                    )
                    if not flags.get("cancel_sent"):
                        if not flags.get("cancel_requested"):
                            # Record why before the site is told. After a crash
                            # the cancelled job must not look like a failure.
                            flags["cancel_requested"] = True
                            attempt["job"] = name(reply["job"])
                            attempt, task = self.commit(attempt, task, request)
                            flags = attempt["flags"]
                        response = client.call("cancel", intent)
                        require(
                            response["state"] == "CANCEL_REQUESTED",
                            "unconfirmed cancellation",
                        )
                        flags["cancel_sent"] = now()
                if reply["state"] == "ABSENT":
                    # A previous dispatch with a receipt must never see an empty site.
                    if (
                        flags.get("claimed")
                        or attempt["job"]
                        or attempt["status"] == "STAGED"
                    ):
                        investigate(
                            attempt,
                            "site lost a previously observed claim, verify the durable mount",
                        )
                        self.store.update_attempt(attempt, following(task, attempt))
                        return True
                    stopped = cancelled or held or flags.get("cancel_requested")
                    if stopped or task["reroute"]:
                        if stopped:
                            # A submission that got no answer may still reach its
                            # claim. Nothing new is sent for a cancelled request,
                            # for an attempt an operator stopped, or to a paused
                            # site. A late claim shows up here. It is cancelled,
                            # or goes on at a site that had it before the pause.
                            if age(flags["sent"]) > QUIET:
                                return self.withdraw(request, task, attempt)
                            return True
                        # A task that moves needs the site's own word that this
                        # attempt ended. Complete the submission, then cancel it.
                    # The time of the latest submission whose outcome is not
                    # known. It is recorded before every submission, and only
                    # if no operator action landed during the observation.
                    earlier = flags.get("sent")
                    flags["sent"] = now()
                    attempt, task = self.commit(attempt, task, request, sending=True)
                    flags = attempt["flags"]
                    reply = self.submit(client, intent)
                    if reply.get("claimed") or reply["state"] not in (
                        "UNKNOWN",
                        "WAITING_FOR_SLOT",
                        "FAILED",
                    ):
                        flags["claimed"] = True
                    elif reply["state"] == "WAITING_FOR_SLOT":
                        # This submission came back without a claim. Only an
                        # earlier one that got no answer can still be on its
                        # way. Without one, the attempt can be taken back at
                        # once while it waits for the slot.
                        if earlier is None:
                            del flags["sent"]
                        else:
                            flags["sent"] = earlier
                        # Keep this even if the final write below loses to an
                        # operator action that landed during the submission.
                        attempt = self.store.update_attempt(attempt)
                        flags = attempt["flags"]
            except SITE_ERRORS:
                # The site answered a moment ago. Only this operation is unclear.
                reply = unsure | {"reason": "site operation failed or timed out"}
        status = reply["state"]
        require(status in STATES, "unknown status")
        if job := reply.get("job"):
            require(attempt["job"] in (None, name(job)), "conflicting job")
            attempt["job"] = job
        if host := reply.get("host"):
            # Where the scheduler placed it. Older sites do not report this.
            flags["host"] = name(host)
        attempt["status"] = status
        if status in ("UNKNOWN", "STAGED"):
            investigate(attempt, reply.get("reason", "awaiting site evidence"))
        else:
            clear_alert(attempt)
        task = following(task, attempt)
        if status == "FAILED":
            require(
                reply.get("attempt", intent["attempt"]) == intent["attempt"],
                "foreign failure",
            )
            attempt["error"] = str(reply["reason"])[:240]
            if "audit" in reply:
                require(reply["audit"]["attempt"] == intent["attempt"], "foreign audit")
                flags["audit"] = reply["audit"]
            flags["retryable"] = bool(reply.get("retryable", True))
            if cancelled:
                task["status"] = "CANCELLED"
            elif task["status"] == "ABORTING":
                attempt["status"] = task["status"] = "ABORTED"
            elif flags.get("cancel_requested"):
                # Only an explicit move authorizes another placement.
                task["status"] = "PENDING" if task["reroute"] else "NEEDS_ATTENTION"
            elif task["remaining"] and flags["retryable"]:
                task["remaining"] -= 1
                task["status"] = "PENDING"
            else:
                task.update(status="NEEDS_ATTENTION", reroute=None)
        elif status == "SEALED":
            obj = sealed_object(request, task, attempt, reply)
            attempt["result"] = obj | {
                k: reply[k] for k in ("part", "bundle", "revision")
            }
        if cancelled and status in ("STAGED", "SEALED"):
            # Nobody waits for this result any more. It stays sealed at the site.
            attempt["status"] = task["status"] = "CANCELLED"
        # An attempt cancelled before this time was recorded has no stamp. Its
        # creation is earlier than its cancellation, so it bounds the wait.
        sent = flags.get("cancel_sent")
        sent = sent if isinstance(sent, str) else attempt["created"] if sent else None
        if (
            cancelled
            and task["status"] != "ABORTING"
            and status == "UNKNOWN"
            and reachable
            and sent is not None
            and age(sent) > QUIET
        ):
            # The cancellation went out long ago and the site can say nothing
            # more about the job. Nobody waits for it, so stop asking.
            attempt["status"] = task["status"] = "CANCELLED"
            flags.pop("checks", None)
        if (
            task["reroute"]
            and status in ("RUNNING", "STAGED", "SEALED")
            and not flags.get("cancel_sent")
        ):
            # It started before anything was cancelled. A running task stays put.
            task["reroute"] = None
        attempt = self.store.update_attempt(attempt, task, request)
        if attempt["status"] == "SEALED":
            task = self.store.get_task(task["id"])
            return self.deliver(request, task, attempt, client) and reachable
        return reachable

    def restore(self, request, task):
        """Fetch an accepted result again, for example after a restore from backup.

        The digest and size were fixed when the result was accepted. Only bytes
        that match them can take the place of the missing file.
        """
        accepted = task["accepted"]
        attempt = self.store.get_attempt(accepted["attempt"])
        dest = self.paths.task(request["id"], task["name"])
        partial = dest.with_name(dest.name + ".partial")
        dest.parent.mkdir(parents=True, exist_ok=True)
        partial.unlink(missing_ok=True)
        try:
            self.sites.client(attempt["site"]).call(
                "retrieve", attempt["intent"], partial
            )
            require(
                matches(partial, accepted),
                f"site {attempt['site']} no longer holds the accepted result "
                f"of task {task['name']}",
            )
            durable(partial)
            partial.replace(dest)
            sync(dest.parent)
        finally:
            partial.unlink(missing_ok=True)

    def deliver(self, request, task, attempt, client):
        """Fetch the sealed bytes, compare them with the seal, then accept."""
        intent = attempt["intent"]
        if request["status"] == "CANCELLED":
            self.store.update_attempt(
                dict(attempt, status="CANCELLED"), dict(task, status="CANCELLED")
            )
            return True
        obj = sealed_object(request, task, attempt, attempt["result"])
        dest = self.paths.task(request["id"], task["name"])
        reachable, reason = True, None
        # A crash after the copy and before the commit leaves verified bytes here.
        if not matches(dest, obj):
            partial = dest.with_name(dest.name + ".partial")
            try:
                reply = client.call("observe", intent)
            except SITE_ERRORS as error:
                reachable = not unreachable(error, client)
                reason = "site unavailable before retrieval"
            else:
                if reply["state"] != "SEALED":
                    reason = "recorded seal unavailable at site"
                else:
                    require(
                        sealed_object(request, task, attempt, reply) == obj,
                        "conflicting result",
                    )
                    if job := reply.get("job"):
                        require(attempt["job"] in (None, name(job)), "conflicting job")
                        attempt["job"] = job
                    if host := reply.get("host"):
                        attempt["flags"]["host"] = name(host)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    partial.unlink(missing_ok=True)
                    try:
                        client.call("retrieve", intent, partial)
                        if matches(partial, obj):
                            durable(partial)
                            partial.replace(dest)
                            sync(dest.parent)
                        else:
                            reason = "retrieved bytes differ from the seal"
                    except SITE_ERRORS:
                        # The site just answered. Only this transfer failed, so
                        # its other attempts are still worth asking about.
                        reason = "sealed result retrieval failed"
                    finally:
                        partial.unlink(missing_ok=True)
        if reason:
            investigate(attempt, reason)
            self.store.update_attempt(attempt, dict(task, status=attempt["status"]))
            return reachable
        self.store.accept_result(
            task,
            attempt,
            obj
            | dict(
                site=attempt["site"],
                node=attempt["flags"].get("host") or attempt["node"],
                job=attempt["job"],
            ),
        )
        return True
