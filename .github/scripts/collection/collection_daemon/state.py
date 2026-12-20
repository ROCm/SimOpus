"""Pure rules shared by the Dispatcher and the Reconciler.

An intent is complete before a site sees it, an unclear answer is
never a failure, and a result is bound to the exact task that asked for it.
"""

import os
import re
import uuid
from datetime import datetime, timezone

from collection_shared.common import digest, require

from .store import ALERT_AFTER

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


def alerting(attempt):
    return attempt["flags"].get("checks", 0) >= ALERT_AFTER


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


def matches(path, obj):
    """Size first: a truncated copy is cheap to recognize."""
    try:
        return path.stat().st_size == obj["size"] and digest(path) == obj["digest"]
    except OSError:
        return False


def durable(path):
    with path.open("rb") as stream:
        os.fsync(stream.fileno())
