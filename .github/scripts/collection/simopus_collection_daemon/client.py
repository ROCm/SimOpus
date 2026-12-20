"""Collection Client: turn a workflow job's or an operator's command into requests.

The Client keeps no state. Interrupted, the same command is simply run again.
"""

import hashlib
import json
import os
import re
import shutil
import socket
import sqlite3
import sys
import tempfile
import time
from contextlib import closing
from pathlib import Path

from perfctl.common import digest, encode, require
from perfctl.delivery import INPUT_SUFFIXES

# Exit statuses of `wait`, which a workflow turns into job results.
READY, ATTENTION, CANCELLED, WAITING = 0, 1, 2, 75
# A command line that is not valid, as `simopus collector --run` reports one.
USAGE = 2
# `collector-run` found no Daemon: `simopus collector --run` collects by itself.
NO_DAEMON = 3
# What `simopus collector --run` may state when a Daemon collects for it: the job
# and where its result goes. How the job runs is decided by the sites.
JOB_OPTIONS = {"--config": "config", "--plan": "plan"}
# Decisions about a submission that a workflow passes on from its inputs.
HINTS = (
    ("SIMOPUS_COLLECTION_SITE", "site", str),
    ("SIMOPUS_COLLECTION_GPU", "gpu", str),
    ("SIMOPUS_COLLECTION_FRAMEWORK", "framework", str),
    ("SIMOPUS_COLLECTION_IMAGE", "image", str),
    ("SIMOPUS_COLLECTION_RETRIES", "retries", int),
)
RESOURCE_HINTS = (
    ("SIMOPUS_COLLECTION_CPUS", "cpus_per_task", int),
    ("SIMOPUS_COLLECTION_MEM", "mem", str),
    ("SIMOPUS_COLLECTION_MINUTES", "minutes", int),
)
FINAL = {
    "READY": READY,
    "DELIVERED": READY,
    "NEEDS_ATTENTION": ATTENTION,
    "CANCELLED": CANCELLED,
}
SUMMARY = (
    ("Accepted", ("ACCEPTED",)),
    ("Running", ("RUNNING", "STAGED", "SEALED")),
    ("Queued", ("QUEUED", "WAITING_FOR_SLOT")),
    ("Pending", ("PENDING", "INTENT")),
    ("Unknown", ("UNKNOWN",)),
    ("Failed", ("NEEDS_ATTENTION",)),
    ("Aborting", ("ABORTING",)),
    ("Aborted", ("ABORTED",)),
    ("Cancelled", ("CANCELLED",)),
)


class Refused(Exception):
    """The Daemon answered and said no."""


class Unreachable(Exception):
    """No Daemon answered on the socket. It may be restarting."""


def in_actions(environ=os.environ):
    return environ.get("GITHUB_ACTIONS") == "true"


def call(path, message, sink=None, timeout=None):
    """One connection: a JSON request, a JSON answer, then optionally one file."""
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            # Admission pins the source over the network, which can take minutes.
            # Everything else answers at once. A Daemon that hangs is unreachable.
            sock.settimeout(timeout or (900 if message.get("op") == "submit" else 120))
            sock.connect(str(path))
            sock.sendall(encode(dict(message, operator=not in_actions())))
            sock.shutdown(socket.SHUT_WR)
            with sock.makefile("rb") as stream:
                line = stream.readline()
                if not line.endswith(b"\n"):
                    raise Unreachable("the Daemon closed the connection")
                answer = json.loads(line)
                if not answer.pop("ok", False):
                    raise Refused(answer.get("error", "refused"))
                if sink is not None:
                    shutil.copyfileobj(stream, sink)
                return answer
    except (ConnectionError, FileNotFoundError, PermissionError, TimeoutError) as error:
        if in_actions():
            raise Unreachable("cannot reach the Daemon") from error
        raise Unreachable(f"cannot reach the Daemon at {path}: {error}") from error


def origin(environ=os.environ):
    """Where a submission came from, when a workflow job runs the Client."""
    if not in_actions(environ):
        return None
    found = {
        key: environ.get("GITHUB_" + key.upper())
        for key in (
            "repository",
            "repository_id",
            "run_id",
            "run_attempt",
            "ref",
            "sha",
            "actor",
            "workflow",
        )
    }
    return {key: value for key, value in found.items() if value}


def plain(value):
    """Text from a site or from tested code, made safe to print in a workflow job.

    A runner executes an output line that starts with `::` as a workflow
    command. Such text is data. It stays on the line it is printed on, and it
    cannot close the code block of a job summary.
    """
    return " ".join(str(value).replace("`", "'").split())


def summary(status):
    """The progress block a waiting job prints."""
    counts = status["counts"]
    lines = [
        f"Request        {status['request']}",
        f"Status         {status['status']}",
    ]
    if status.get("detail") and not in_actions():
        lines.append(f"Detail         {plain(status['detail'])}")
    lines += ["", f"Tasks          {len(status['tasks']):>4}"]
    for label, states in SUMMARY:
        count = sum(counts.get(state, 0) for state in states)
        if count or label in ("Accepted", "Running", "Queued", "Failed"):
            lines.append(f"{label:<15}{count:>4}")
    if status.get("alerts"):
        lines.append(f"{'Alerts':<15}{status['alerts']:>4}")
    if status.get("paused"):
        lines.append(f"Paused sites   {', '.join(status['paused'])}")
    return "\n".join(lines)


def operator_hint(request):
    return f"On the daemon host, run simopus-collection-daemon failures {request}."


def describe(failures):
    """Every field an operator needs to find the failed job."""
    lines = []
    for item in failures:
        item = {key: plain(value) for key, value in item.items() if value is not None}
        if in_actions():
            if "task" in item:
                lines.append(
                    f"Task {item['task']} of {item['request']} is {item['status']} "
                    f"at site {item.get('site')} (attempt {item.get('attempt')})."
                )
            lines.append(operator_hint(item["request"]))
            continue
        if "task" not in item:
            lines.append(f"Request {item['request']}: {item.get('reason')}")
            continue
        lines.append(
            f"Task {item['task']} of {item['request']} is {item['status']}\n"
            f"  attempt   {item.get('attempt')} (number {item['attempts']}, "
            f"{item['remaining']} automatic retries left)\n"
            f"  site      {item.get('site')}\n"
            f"  node      {item.get('node') or 'chosen by the scheduler'}\n"
            f"  job       {item.get('job')}\n"
            f"  reason    {item.get('reason')}\n"
            f"  logs      {item.get('logs')}\n"
            f"  next      {item['action']}"
        )
    return "\n".join(lines)


def github(name, text):
    """Append to a file GitHub Actions reads, when a job runs the Client."""
    target = os.environ.get(name)
    if target:
        with open(target, "a", encoding="utf-8") as stream:
            stream.write(text + "\n")


def wait(
    path,
    request,
    *,
    timeout=None,
    interval=30,
    heartbeat=600,
    grace=600,
    out=sys.stdout,
):
    """Poll until the request is ready, needs a person, or was cancelled."""
    started = time.monotonic()
    deadline = None if timeout is None else started + timeout
    shown, last, code = None, 0.0, WAITING
    status = None
    while True:
        try:
            status = call(path, dict(op="status", request=request))
        except Unreachable as error:
            # A restarting Daemon must not fail a job that only waits. A Daemon
            # that never answered at all is a wrong socket or a missing
            # service, and waiting days for it would only hide that.
            if status is None and time.monotonic() - started >= grace:
                raise
            if shown != "unreachable":
                print(f"{error}. Still waiting.", file=out, flush=True)
                shown = "unreachable"
        else:
            text = summary(status)
            now = time.monotonic()
            if text != shown or now - last >= heartbeat:
                print(text + "\n", file=out, flush=True)
                shown, last = text, now
            if status["status"] in FINAL:
                code = FINAL[status["status"]]
                break
        if deadline is not None and time.monotonic() >= deadline:
            break
        time.sleep(interval)
    state = status["status"] if code != WAITING and status else "RUNNING"
    github("GITHUB_OUTPUT", f"status={state}")
    report = f"### Collection `{request}`: {state}\n"
    if code == ATTENTION:
        found = call(path, dict(op="failures", request=request))["failures"]
        text = describe(found)
        print(text, file=out, flush=True)
        report += "\n```text\n" + text + "\n```\n"
    elif code == WAITING:
        print("The collection is still running. Wait again to continue.", file=out)
    github("GITHUB_STEP_SUMMARY", report)
    return code


def fetch(path, request, output):
    """Copy the deliverables into a new directory, checking size and SHA-256.

    The files appear under `output` only when all of them arrived intact, so an
    interrupted fetch is simply run again.
    """
    output = Path(output).resolve()
    manifest = call(path, dict(op="manifest", request=request))

    def intact(folder):
        return all(
            (file := folder.joinpath(*entry["name"].split("/"))).is_file()
            and file.stat().st_size == entry["size"]
            and digest(file) == entry["digest"]
            for entry in manifest["files"]
        )

    if output.exists() and any(output.iterdir()):
        # The same command run again after it had finished changes nothing.
        require(intact(output), "choose a new or empty output directory")
        return manifest
    output.parent.mkdir(parents=True, exist_ok=True)
    # A directory of this call's own. Nothing else is ever removed.
    partial = Path(
        tempfile.mkdtemp(prefix=output.name + ".", suffix=".partial", dir=output.parent)
    )
    try:
        for entry in manifest["files"]:
            parts = entry["name"].split("/")
            require(
                all(part and part not in (".", "..") for part in parts),
                "invalid result name",
            )
            dest = partial.joinpath(*parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as sink:
                call(path, dict(op="fetch", request=request, file=entry["name"]), sink)
                sink.flush()
                os.fsync(sink.fileno())
        if not intact(partial):
            # The Daemon's own copy is damaged. It can build the result again.
            call(path, dict(op="rebuild", request=request))
            raise ValueError(
                "a result file arrived incomplete or changed. The Daemon is "
                "rebuilding the result. Wait for the request and fetch again."
            )
        if output.exists():
            output.rmdir()
        partial.rename(output)
    finally:
        shutil.rmtree(partial, ignore_errors=True)
    return manifest


def derived_request(params, output):
    """Name a `collect` request by what was asked, so the same command resumes it."""
    key = encode([params, str(Path(output).resolve())])
    return "c" + hashlib.sha256(key).hexdigest()[:24]


def site_table(answer):
    """What `sites` prints: one line for each site the Daemon schedules."""
    lines = [f"{'Site':<24}{'State':<10}{'In flight':>10}{'Limit':>8}{'Queued':>8}"]
    for row in answer["sites"]:
        limit = "-" if row["limit"] is None else row["limit"]
        lines.append(
            f"{row['site']:<24}{'paused' if row['paused'] else 'active':<10}"
            f"{row['in_flight']:>10}{limit:>8}{row['queued']:>8}"
        )
    if answer.get("dispatch_paused"):
        lines.append("Queue B dispatch is paused globally.")
    for site, count in answer.get("aborting", {}).items():
        lines.append(f"Waiting for {site} to confirm {count} stop(s).")
    return "\n".join(lines)


def node_table(answer):
    lines = [
        f"Site {answer['site']} ({'paused' if answer['paused'] else 'active'})",
        f"{'Node':<28}{'Policy':<12}{'Slurm':<24}{'Free GPUs':>10}  Cached weights",
    ]
    for row in answer["nodes"]:
        info = row["capacity"] or {}
        cached = sorted(
            model for model, entry in info.get("cache", {}).items() if entry["weights"]
        )
        lines.append(
            f"{row['node']:<28}{'excluded' if row['excluded'] else 'enabled':<12}"
            f"{info.get('state', '-'):<24}{info.get('gpus', '-'):>10}  {', '.join(cached) or '-'}"
        )
    return "\n".join(lines)


def abort(path, site, timeout):
    """Register once, then wait for evidence without repeating the operation."""
    require(timeout >= 0, "abort timeout cannot be negative")
    deadline = time.monotonic() + timeout
    answer = call(path, dict(op="abort", site=site))
    print(site_table(answer), flush=True)
    while any(site is None or alias == site for alias in answer["aborting"]):
        left = deadline - time.monotonic()
        if left <= 0:
            print(
                "Stop confirmation pending. The daemon will keep checking.",
                file=sys.stderr,
            )
            return WAITING
        time.sleep(min(left, 2))
        answer = call(path, dict(op="sites"))
    print("No outstanding stops in the selected scope.")
    return 0


def answering(path, grace, interval=2):
    """Whether a Daemon answers on the socket, allowing for one that restarts."""
    deadline = time.monotonic() + grace
    while True:
        try:
            call(path, dict(op="sites"), timeout=10)
        except Refused:
            # A Daemon that does not know the question is a Daemon all the same.
            return True
        except (Unreachable, OSError):
            # Also a path that is no socket at all: nothing answers there.
            if time.monotonic() >= deadline:
                return False
            time.sleep(interval)
        else:
            return True


def collector_options(options):
    """Read the arguments of `simopus collector --run` for a Daemon.

    An option the Daemon cannot honor is refused by name. Dropping it would
    collect something other than what the command asked for.
    """
    found = {}
    position = 0
    while position < len(options):
        key, equals, value = options[position].partition("=")
        require(
            key in JOB_OPTIONS or key == "--perfdb-dir",
            f"{key} is not available while a Collection Daemon collects. Put job "
            "parameters into the job file. The sites decide how a job runs.",
        )
        if not equals:
            position += 1
            require(position < len(options), f"{key} needs a value")
            value = options[position]
        require(key not in found and value, f"give {key} once, with a value")
        found[key] = value
        position += 1
    require(
        len(found.keys() & JOB_OPTIONS.keys()) == 1,
        "name the job with exactly one of --config and --plan",
    )
    return found


def input_name(path, kind):
    """The name a job file has for the Daemon, where it also names a task.

    The Daemon takes plain identifiers only. A file of this repository may be
    named more freely, so what is not a letter, a digit, `_` or `-` becomes `-`.
    """
    stem, dot, suffix = path.name.rpartition(".")
    require(
        dot and (dot + suffix).lower() in INPUT_SUFFIXES[kind],
        f"name the {kind} file {' or '.join(INPUT_SUFFIXES[kind])}",
    )
    stem = re.sub("[^A-Za-z0-9_-]+", "-", stem).strip("-_")[:64] or kind
    return stem + dot + suffix.lower()


def submission(found, revision, environ=os.environ):
    """The parameters of the request that stands for one collector command."""
    option = next(key for key in found if key in JOB_OPTIONS)
    kind, path = JOB_OPTIONS[option], Path(found[option]).expanduser()
    params = dict(
        input=dict(
            kind=kind,
            name=input_name(path, kind),
            text=path.read_text(encoding="utf-8"),
        ),
        simopus_revision=revision,
    )
    # The commit must be reachable from a branch or a tag of the source. A
    # workflow run names the one it runs on.
    ref = environ.get("GITHUB_REF", "") if in_actions(environ) else ""
    if ref.startswith(("refs/heads/", "refs/tags/")):
        params["simopus_ref"] = ref

    def given(hints):
        out = {}
        for variable, key, kind in hints:
            value = environ.get(variable, "").strip()
            if value:
                try:
                    out[key] = kind(value)
                except ValueError:
                    raise ValueError(f"{variable} is not a number") from None
        return out

    params.update(given(HINTS))
    if resources := given(RESOURCE_HINTS):
        params["resources"] = resources
    return params


def holds_runs(database):
    """Whether a PerfDB file has runs. A file that is no PerfDB cannot be replaced."""
    try:
        with closing(
            sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            return any(
                db.execute(f"select 1 from {table} limit 1").fetchone()
                for table in ("run", "invocation")
            )
    except sqlite3.Error:
        return True


def same(file, entry):
    return (
        file.is_file()
        and not file.is_symlink()
        and file.stat().st_size == entry["size"]
        and digest(file) == entry["digest"]
    )


def check_target(target, manifest=None):
    """Refuse a directory whose content a result must not replace.

    A result may take the place of a PerfDB without runs. Everything else it
    would overwrite must already be this result, as after a delivery that was
    cut off. Before the request has a result, `manifest` is None: a directory
    that holds runs and no earlier delivery is refused at once.
    """
    require(not target.exists() or target.is_dir(), f"{target} is not a directory")
    database = target / "perfdb.sqlite"
    expected = {}
    if manifest is not None:
        expected = {entry["name"]: entry for entry in manifest["files"]}
    elif (target / "manifest.json").exists():
        # An earlier delivery. Whether it is this request's shows at the end.
        return
    held = [database, target / "manifest.json"]
    if (target / "tasks").exists():
        held += sorted(p for p in (target / "tasks").rglob("*") if not p.is_dir())
    for file in held:
        if not file.exists() and not file.is_symlink():
            continue
        name = file.relative_to(target).as_posix()
        if name in expected and same(file, expected[name]):
            continue
        require(
            file == database and not holds_runs(database),
            f"{target} already holds runs or another result. A Collection Daemon "
            "delivers a PerfDB of its own. Name a new directory, or a PerfDB "
            "without runs.",
        )


def deliver(path, request, target):
    """Leave a result where `simopus collector --run` leaves its runs.

    The command collects into the PerfDB of a directory. A Daemon's result is a
    PerfDB of its own, so it takes the place of one that holds no run yet. Run
    again after it had finished, or after it was cut off, the same command
    completes the same delivery and changes nothing else.
    """
    target = Path(target)
    manifest = call(path, dict(op="manifest", request=request))
    for entry in manifest["files"]:
        require(
            all(part and part not in (".", "..") for part in entry["name"].split("/")),
            "invalid result name",
        )
    files = [target.joinpath(*entry["name"].split("/")) for entry in manifest["files"]]
    if all(map(same, files, manifest["files"])):
        return manifest
    check_target(target, manifest)
    target.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".collection.", dir=target))
    try:
        fetched = staging / "result"
        fetch(path, request, fetched)
        database = target / "perfdb.sqlite"
        if not any(
            file == database and same(file, entry)
            for file, entry in zip(files, manifest["files"])
        ):
            # A journal of the replaced PerfDB must never meet the new one.
            for suffix in ("-journal", "-wal", "-shm"):
                database.with_name(database.name + suffix).unlink(missing_ok=True)
        for file, entry in zip(files, manifest["files"]):
            file.parent.mkdir(parents=True, exist_ok=True)
            os.replace(fetched.joinpath(*entry["name"].split("/")), file)
        if database not in files:
            # Databases that could not be merged come without one PerfDB.
            database.unlink(missing_ok=True)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return manifest


def collector_run(
    path,
    options,
    revision,
    *,
    grace=30,
    interval=30,
    environ=os.environ,
    log=sys.stderr,
):
    """Collect what a `simopus collector --run` command asks for through the Daemon.

    The request is named after the workflow run and the job, so the same command
    run again, also in a re-run of its workflow job, continues the same request.
    """

    def say(text):
        print(text, file=log, flush=True)

    request = None
    try:
        if not answering(path, grace):
            say(
                "No Collection Daemon answers on its socket. Collecting on this machine."
            )
            return NO_DAEMON
        try:
            found = collector_options(options)
            output = found.get("--perfdb-dir") or environ.get("SIMOPUS_PERFDB_DIR")
            require(
                output and output.strip(),
                "name the PerfDB directory with --perfdb-dir or SIMOPUS_PERFDB_DIR",
            )
        except ValueError as error:
            # A command line that is not valid, as the command itself reports one.
            say(f"simopus collector --run: {error}")
            return USAGE
        folder = Path(output.strip()).expanduser().resolve()
        # Before any site measures for a directory that cannot take the result.
        check_target(folder)
        revision = revision or (
            environ.get("GITHUB_SHA") if in_actions(environ) else None
        )
        require(
            revision,
            "the commit of this SimOpus code is unknown. Run it from a Git checkout "
            "or from a build that records its commit.",
        )
        params = submission(found, revision, environ)
        if in_actions(environ) and environ.get("GITHUB_RUN_ID", "").isdecimal():
            # A re-run keeps the run ID, and the digest tells apart the
            # collections of one run that differ in anything they ask for.
            mark = hashlib.sha256(encode(params)).hexdigest()[:10]
            request = f"r{environ['GITHUB_RUN_ID']}-{mark}"
        else:
            request = derived_request(params, folder)
        message = dict(
            op="submit", request=request, params=params | {"request": request}
        )
        if found_origin := origin(environ):
            message["params"]["origin"] = found_origin
        say(f"Request {request} is {call(path, message)['status']}")
        timeout = environ.get("SIMOPUS_COLLECTION_WAIT_SECONDS", "").strip()
        code = wait(
            path,
            request,
            timeout=float(timeout) if timeout else None,
            interval=interval,
            out=log,
        )
        if code == WAITING and in_actions(environ):
            # The step fails, and the annotation says why on the run's own page.
            say(
                "::error::The collection is still in progress. Re-run this job to "
                "keep waiting for it."
            )
        if code != READY:
            return code
        names = [entry["name"] for entry in deliver(path, request, folder)["files"]]
        # The result has reached the directory the command named. Whoever called
        # the command saves it from there.
        delivery = dict(artifact=str(folder))
        if in_actions(environ):
            for key in ("repository", "run_id", "run_attempt"):
                if value := environ.get("GITHUB_" + key.upper()):
                    delivery[key] = value
        call(path, dict(op="confirm", request=request, entry=delivery))
    except KeyboardInterrupt:
        if request is not None:
            say(
                f"Stopped. Request {request} goes on under the Daemon. Run the same "
                "command again to wait for it, or cancel the request."
            )
        return 130
    result = dict(status="collection_complete", request=request, files=names)
    if "perfdb.sqlite" in names:
        result["database"] = str(folder / "perfdb.sqlite")
    # The last line of standard output, as a local collection ends with one.
    print(json.dumps(result, sort_keys=True), flush=True)
    return code
