"""Queue A and Queue B. The only module that reads or writes scheduler.sqlite.

Requests, tasks and attempts are plain dictionaries above this layer. Every
change is read, computed and written back only if the row is still the one
that was read, so an operator action and the main loop cannot overwrite each
other. PerfDB bytes never enter this database, only their location and digest.
"""

import json
import sqlite3
import threading
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path

from shared.common import name, require


def placement_excluded(intent, excluded):
    """Check every node that can receive an attempt, including a queued pool."""
    nodes = [intent["node"]] if intent["node"] else intent.get("queue_nodes")
    return any(
        alias == intent["site"] and (not nodes or node in nodes)
        for alias, node in excluded
    )


SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    request_id TEXT PRIMARY KEY,
    submission TEXT NOT NULL,
    resolved TEXT NOT NULL,
    status TEXT NOT NULL,
    detail TEXT,
    result_manifest TEXT,
    delivery TEXT NOT NULL DEFAULT '[]',
    failures INTEGER NOT NULL DEFAULT 0,
    version INTEGER NOT NULL DEFAULT 0,
    created TEXT NOT NULL,
    updated TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tasks (
    task_id TEXT PRIMARY KEY,
    request_id TEXT NOT NULL REFERENCES requests(request_id),
    name TEXT NOT NULL,
    position INTEGER NOT NULL,
    spec TEXT NOT NULL,
    gpu_count INTEGER NOT NULL,
    site TEXT,
    node TEXT NOT NULL DEFAULT '',
    reroute TEXT,
    status TEXT NOT NULL,
    retry_remaining INTEGER NOT NULL,
    accepted_result TEXT,
    version INTEGER NOT NULL DEFAULT 0,
    created TEXT NOT NULL,
    updated TEXT NOT NULL,
    UNIQUE (request_id, name)
);
CREATE TABLE IF NOT EXISTS attempts (
    attempt_id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL REFERENCES tasks(task_id),
    site TEXT NOT NULL,
    node TEXT NOT NULL,
    job_id TEXT,
    intent TEXT NOT NULL,
    status TEXT NOT NULL,
    result TEXT,
    error TEXT,
    flags TEXT NOT NULL DEFAULT '{}',
    version INTEGER NOT NULL DEFAULT 0,
    created TEXT NOT NULL,
    updated TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS paused_sites (
    site TEXT PRIMARY KEY,
    since TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS excluded_nodes (
    site TEXT NOT NULL,
    node TEXT NOT NULL,
    since TEXT NOT NULL,
    PRIMARY KEY (site, node)
);
CREATE INDEX IF NOT EXISTS tasks_by_status ON tasks(status);
CREATE INDEX IF NOT EXISTS attempts_by_status ON attempts(status);
CREATE INDEX IF NOT EXISTS attempts_by_task ON attempts(task_id);
"""
USER_VERSION = 1

# A request keeps the status the Planner, Aggregator or an operator gave it,
# except for these three, which only restate what its tasks say.
DERIVED = ("ACTIVE", "AGGREGATING", "NEEDS_ATTENTION")
# The site has, or may have, taken the work. SEALED results only wait for retrieval.
IN_FLIGHT = ("INTENT", "WAITING_FOR_SLOT", "QUEUED", "RUNNING", "UNKNOWN", "STAGED")
OPEN = (*IN_FLIGHT, "SEALED")
ALERT_AFTER = 3
DASHBOARD_REQUEST_LIMIT = 100
# A site alias cannot contain '*'. A single row also covers sites added later.
ALL_SITES = "*"


def alerting(attempt):
    return attempt["flags"].get("checks", 0) >= ALERT_AFTER


def paused_since(paused, site):
    """An independent site pause survives a global resume."""
    return paused.get(ALL_SITES) or paused.get(site)


REQUEST = (
    ("request_id", "id", False),
    ("submission", "submission", True),
    ("resolved", "resolved", True),
    ("status", "status", False),
    ("detail", "detail", False),
    ("result_manifest", "manifest", True),
    ("delivery", "delivery", True),
    ("failures", "failures", False),
)
TASK = (
    ("task_id", "id", False),
    ("request_id", "request", False),
    ("name", "name", False),
    ("position", "position", False),
    ("spec", "spec", True),
    ("gpu_count", "gpus", False),
    ("site", "site", False),
    ("node", "node", False),
    ("reroute", "reroute", False),
    ("status", "status", False),
    ("retry_remaining", "remaining", False),
    ("accepted_result", "accepted", True),
)
ATTEMPT = (
    ("attempt_id", "id", False),
    ("task_id", "task", False),
    ("site", "site", False),
    ("node", "node", False),
    ("job_id", "job", False),
    ("intent", "intent", True),
    ("status", "status", False),
    ("result", "result", True),
    ("error", "error", False),
    ("flags", "flags", True),
)
TABLES = {"requests": REQUEST, "tasks": TASK, "attempts": ATTEMPT}


class Conflict(Exception):
    """The row changed after it was read. Read again and decide again."""


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def dump(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def record(table, row):
    out = {
        key: (
            json.loads(row[column])
            if packed and row[column] is not None
            else row[column]
        )
        for column, key, packed in TABLES[table]
    }
    out.update(version=row["version"], created=row["created"], updated=row["updated"])
    return out


@contextmanager
def read_only(path):
    """Read a single snapshot without initializing or migrating the scheduler."""
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=5)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("BEGIN")
        if db.execute("PRAGMA user_version").fetchone()[0] != USER_VERSION:
            raise sqlite3.DatabaseError("Unsupported scheduler database version")
        db.execute("SELECT request_id FROM requests LIMIT 0")
        yield db


def read_queues(path):
    """Read the newest admissions, their descendants and current operator controls."""
    recent = "ORDER BY rowid DESC LIMIT ?"
    tasks = f"WHERE request_id IN (SELECT request_id FROM requests {recent})"
    attempts = f"WHERE task_id IN (SELECT task_id FROM tasks {tasks})"
    with read_only(path) as db:

        def rows(table, selection, omit):
            # The status page needs neither submitted inputs nor result manifests.
            columns = [
                f"NULL AS {column}" if key in omit else column
                for column, key, _ in TABLES[table]
            ]
            columns.extend(("version", "created", "updated"))
            sql = f"SELECT {', '.join(columns)} FROM {table} {selection}"
            return [
                record(table, row)
                for row in db.execute(sql, (DASHBOARD_REQUEST_LIMIT,))
            ]

        return (
            rows("requests", recent, {"submission", "manifest", "delivery"}),
            rows("tasks", f"{tasks} ORDER BY request_id, position", {"accepted"}),
            rows("attempts", f"{attempts} ORDER BY rowid", {"result"}),
            dict(db.execute("SELECT site, since FROM paused_sites")),
            {
                (site, node): since
                for site, node, since in db.execute(
                    "SELECT site, node, since FROM excluded_nodes"
                )
            },
        )


def derive(status, failures, states):
    """Restate what the tasks say. Explicitly set request states are left alone."""
    if status not in DERIVED or not states:
        return status
    if "NEEDS_ATTENTION" in states:
        return "NEEDS_ATTENTION"
    if all(state == "ACCEPTED" for state in states):
        return "NEEDS_ATTENTION" if failures >= ALERT_AFTER else "AGGREGATING"
    return "ACTIVE"


class SchedulerStore:
    def __init__(self, path):
        self.path = Path(path)
        self.local = threading.local()
        db = self.connection()
        version = db.execute("PRAGMA user_version").fetchone()[0]
        require(version in (0, USER_VERSION), "scheduler database from another version")
        # executescript commits by itself. Every statement is safe to repeat.
        db.executescript(SCHEMA)
        db.execute(f"PRAGMA user_version={USER_VERSION}")

    def connection(self):
        db = getattr(self.local, "db", None)
        if db is None:
            db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
            db.row_factory = sqlite3.Row
            # A committed transaction must survive power loss on the dedicated server.
            for pragma in ("journal_mode=WAL", "synchronous=FULL", "foreign_keys=ON"):
                db.execute("PRAGMA " + pragma)
            self.local.db = db
        return db

    @contextmanager
    def write(self):
        db = self.connection()
        db.execute("BEGIN IMMEDIATE")
        try:
            yield db
        except BaseException:
            db.execute("ROLLBACK")
            raise
        db.execute("COMMIT")

    def close(self):
        db = getattr(self.local, "db", None)
        if db is not None:
            db.close()
            self.local.db = None

    # -- generic rows -----------------------------------------------------

    def select(self, table, where="", args=(), order=""):
        key = TABLES[table][0][0]
        sql = f"SELECT * FROM {table} {where} ORDER BY {order or 'rowid'}, {key}"
        return [record(table, row) for row in self.connection().execute(sql, args)]

    def one(self, table, ident):
        key = TABLES[table][0][0]
        rows = self.select(table, f"WHERE {key}=?", (ident,))
        return rows[0] if rows else None

    def insert(self, db, table, value):
        columns = TABLES[table]
        stamp = now()
        db.execute(
            f"INSERT INTO {table} ({','.join(c for c, _, _ in columns)},version,created,updated) "
            f"VALUES ({','.join('?' * len(columns))},0,?,?)",
            [
                dump(value[key])
                if packed and value.get(key) is not None
                else value.get(key)
                for _, key, packed in columns
            ]
            + [stamp, stamp],
        )

    def update(self, db, table, value):
        """Write a row only if nobody changed it since it was read."""
        columns = TABLES[table][1:]
        key = TABLES[table][0][0]
        done = db.execute(
            f"UPDATE {table} SET {','.join(c + '=?' for c, _, _ in columns)},"
            f"version=version+1,updated=? WHERE {key}=? AND version=?",
            [
                dump(value[k]) if packed and value.get(k) is not None else value.get(k)
                for _, k, packed in columns
            ]
            + [now(), value["id"], value["version"]],
        )
        if done.rowcount != 1:
            raise Conflict(f"{table} {value['id']} changed")

    def refresh(self, db, request_id):
        """Keep the request's derived status in the same transaction as its tasks."""
        row = db.execute(
            "SELECT status,failures FROM requests WHERE request_id=?", (request_id,)
        ).fetchone()
        states = [
            s
            for (s,) in db.execute(
                "SELECT status FROM tasks WHERE request_id=?", (request_id,)
            )
        ]
        status = derive(row["status"], row["failures"], states)
        if status != row["status"]:
            db.execute(
                "UPDATE requests SET status=?,version=version+1,updated=? WHERE request_id=?",
                (status, now(), request_id),
            )

    # -- Queue A ----------------------------------------------------------

    def submit_request(self, request_id, submission, resolved):
        """Admit once. The same ID with the same parameters is the same request."""
        name(request_id)
        with self.write() as db:
            old = self.one("requests", request_id)
            if old:
                require(old["submission"] == submission, "request ID already bound")
                return old, False
            self.insert(
                db,
                "requests",
                dict(
                    id=request_id,
                    submission=submission,
                    resolved=resolved,
                    status="SUBMITTED",
                    delivery=[],
                    failures=0,
                ),
            )
            return self.one("requests", request_id), True

    def get_request(self, request_id):
        return self.one("requests", request_id)

    def requests(self, statuses=None):
        if statuses is None:
            return self.select("requests")
        marks = ",".join("?" * len(statuses))
        return self.select("requests", f"WHERE status IN ({marks})", tuple(statuses))

    def save_request(self, request):
        """Return the row as written. A later read could already be someone else's."""
        with self.write() as db:
            self.update(db, "requests", request)
            self.refresh(db, request["id"])
            return self.one("requests", request["id"])

    def confirm_delivery(self, request_id, entry):
        """Record where the result was saved. Repeating a confirmation changes nothing."""
        with self.write() as db:
            request = self.one("requests", request_id)
            require(request, "unknown request")
            require(
                request["status"] in ("READY", "DELIVERED"), "request has no result yet"
            )
            known = [
                {k: v for k, v in e.items() if k != "confirmed"}
                for e in request["delivery"]
            ]
            if entry in known and request["status"] == "DELIVERED":
                return request
            if entry not in known:
                request["delivery"].append(entry | {"confirmed": now()})
            request["status"] = "DELIVERED"
            self.update(db, "requests", request)
            return self.one("requests", request_id)

    # -- Queue B ----------------------------------------------------------

    def add_tasks(self, request, tasks):
        """Publish the tasks and the request's new state in one transaction."""
        with self.write() as db:
            for position, task in enumerate(tasks):
                self.insert(
                    db,
                    "tasks",
                    dict(
                        task, request=request["id"], position=position, status="PENDING"
                    ),
                )
            self.update(db, "requests", request)
            self.refresh(db, request["id"])
            return self.one("requests", request["id"])

    def tasks(self, request_id):
        return self.select("tasks", "WHERE request_id=?", (request_id,), "position")

    def get_task(self, task_id):
        return self.one("tasks", task_id)

    def pending_tasks(self):
        """Tasks without an active attempt: most GPUs first, then by admission."""
        rows = self.connection().execute(
            "SELECT t.* FROM tasks t JOIN requests r USING (request_id) "
            "WHERE t.status='PENDING' AND r.status IN ('ACTIVE','NEEDS_ATTENTION') "
            "ORDER BY t.gpu_count DESC, r.rowid, t.position"
        )
        return [record("tasks", row) for row in rows]

    def save_task(self, task):
        with self.write() as db:
            self.update(db, "tasks", task)
            self.refresh(db, task["request"])
            return self.one("tasks", task["id"])

    def in_flight(self, site):
        marks = ",".join("?" * len(IN_FLIGHT))
        return (
            self.connection()
            .execute(
                f"SELECT count(*) FROM attempts WHERE site=? AND status IN ({marks})",
                (site, *IN_FLIGHT),
            )
            .fetchone()[0]
        )

    # -- attempts ---------------------------------------------------------

    def open_site(self, db, intent):
        """Reject a new placement if the site or node was disabled meanwhile.

        A pause changes no row of a request. Asking in the transaction of the
        decision puts the two in one order: the pause came first and stops it,
        or the decision was made before the site was paused.
        """
        site = intent["site"]
        if db.execute(
            "SELECT 1 FROM paused_sites WHERE site IN (?,?)", (ALL_SITES, site)
        ).fetchone():
            raise Conflict(f"site {site} is paused")
        if placement_excluded(
            intent, db.execute("SELECT site,node FROM excluded_nodes")
        ):
            raise Conflict(f"placement includes an excluded node at {site}")

    def create_attempt(self, task, intent):
        """Record the complete intent before any site hears about it."""
        with self.write() as db:
            self.open_site(db, intent)
            self.insert(
                db,
                "attempts",
                dict(
                    id=intent["attempt"],
                    task=task["id"],
                    site=intent["site"],
                    node=intent["node"],
                    intent=intent,
                    status="INTENT",
                    flags={},
                ),
            )
            self.update(db, "tasks", dict(task, status="INTENT"))
            self.refresh(db, task["request"])
            return self.one("attempts", intent["attempt"])

    def attempts(self, task_id):
        return self.select("attempts", "WHERE task_id=?", (task_id,))

    def get_attempt(self, attempt_id):
        return self.one("attempts", attempt_id)

    def latest_attempt(self, task_id):
        found = self.attempts(task_id)
        return found[-1] if found else None

    def open_attempts(self):
        """Unfinished attempts in the order a scarce slot goes to them.

        Those of the most GPUs come first, then those of the oldest request.
        """
        marks = ",".join("?" * len(OPEN))
        rows = self.connection().execute(
            "SELECT a.* FROM attempts a JOIN tasks t USING (task_id) "
            "JOIN requests r USING (request_id) "
            f"WHERE a.status IN ({marks}) "
            "ORDER BY t.gpu_count DESC, r.rowid, t.position, a.rowid",
            OPEN,
        )
        return [record("attempts", row) for row in rows]

    def update_attempt(self, attempt, task=None, request=None, sending=False):
        """Write an attempt, and its task when the task follows it, atomically.

        With `request`, the write also requires that the request still has the
        status the caller decided on. A cancellation in between wins. With
        `sending`, it requires that the attempt's site is not paused.
        """
        with self.write() as db:
            if sending:
                self.open_site(db, attempt["intent"])
            if request is not None:
                status = db.execute(
                    "SELECT status FROM requests WHERE request_id=?", (request["id"],)
                ).fetchone()[0]
                if status != request["status"]:
                    raise Conflict(f"requests {request['id']} changed")
            self.update(db, "attempts", attempt)
            if task is not None:
                if task["status"] == "ABORTED":
                    # A resume and this confirmation serialize here. Whichever
                    # commits second releases the task, never the old attempt.
                    if attempt["flags"].get("cancel_only"):
                        task = dict(task, status="NEEDS_ATTENTION")
                    elif not paused_since(self.paused_sites(), attempt["site"]):
                        task = dict(task, status="PENDING")
                self.update(db, "tasks", task)
                self.refresh(db, task["request"])
            return self.one("attempts", attempt["id"])

    def accept_result(self, task, attempt, result):
        """A task has at most one accepted result, from its latest attempt."""
        with self.write() as db:
            latest = db.execute(
                "SELECT attempt_id FROM attempts WHERE task_id=? ORDER BY rowid DESC LIMIT 1",
                (task["id"],),
            ).fetchone()[0]
            require(
                latest == attempt["id"] == result["attempt"]
                and task.get("accepted") is None,
                "result does not belong to the task's current attempt",
            )
            flags = {
                k: v
                for k, v in attempt["flags"].items()
                if k not in ("checks", "alert")
            }
            self.update(
                db,
                "attempts",
                dict(attempt, status="ACCEPTED", error=None, flags=flags),
            )
            self.update(
                db,
                "tasks",
                dict(task, status="ACCEPTED", accepted=result, reroute=None),
            )
            self.refresh(db, task["request"])
            return self.one("tasks", task["id"])

    # -- operator actions -------------------------------------------------

    def cancel_request(self, request_id):
        """Stop new work at once. The main loop then withdraws what is in flight."""
        with self.write() as db:
            request = self.one("requests", request_id)
            require(request, "unknown request")
            if request["status"] == "CANCELLED":
                return request
            require(
                request["status"] not in ("READY", "DELIVERED"),
                "request already has its result",
            )
            self.update(db, "requests", dict(request, status="CANCELLED"))
            db.execute(
                "UPDATE tasks SET status='CANCELLED',version=version+1,updated=? "
                "WHERE request_id=? AND status IN ('PENDING','NEEDS_ATTENTION','ABORTED')",
                (now(), request_id),
            )
            return self.one("requests", request_id)

    # -- sites ------------------------------------------------------------

    def excluded_nodes(self):
        rows = self.connection().execute("SELECT site,node,since FROM excluded_nodes")
        return {(site, node): since for site, node, since in rows}

    def set_excluded(self, site, nodes, excluded):
        """Commit the entire operator change in one transaction, including repeats."""
        with self.write() as db:
            for node in nodes:
                if excluded:
                    db.execute(
                        "INSERT OR IGNORE INTO excluded_nodes (site,node,since) VALUES (?,?,?)",
                        (site, node, now()),
                    )
                else:
                    db.execute(
                        "DELETE FROM excluded_nodes WHERE site=? AND node=?",
                        (site, node),
                    )

    def pause_site(self, site=None, *, abort=False):
        """Close dispatch and, for abort, record every stop in the same commit.

        Keep the native attempt state for reconciliation. Queue B shows ABORTING
        until a site confirms the outcome, even if dispatch resumes meanwhile.
        """
        with self.write() as db:
            db.execute(
                "INSERT OR IGNORE INTO paused_sites (site,since) VALUES (?,?)",
                (ALL_SITES if site is None else name(site), now()),
            )
            if not abort:
                return
            for attempt in self.open_attempts():
                if site is not None and attempt["site"] != site:
                    continue
                if attempt["status"] in ("STAGED", "SEALED"):
                    continue
                flags = attempt["flags"]
                if not (
                    flags.get("sent")
                    or flags.get("claimed")
                    or attempt["job"]
                    or attempt["status"] == "WAITING_FOR_SLOT"
                ):
                    # A local intent has never reached a node. It stays pending.
                    continue
                task = self.get_task(attempt["task"])
                if task["status"] == "ABORTING":
                    continue
                if flags.get("cancel_requested") and not task["reroute"]:
                    # An individual cancellation must survive a later resume.
                    flags["cancel_only"] = True
                flags["cancel_requested"] = True
                self.update(db, "attempts", attempt)
                self.update(db, "tasks", dict(task, status="ABORTING", reroute=None))

    def resume_site(self, site=None):
        """Release confirmed aborts without reviving cancelled or finished work."""
        with self.write() as db:
            db.execute(
                "DELETE FROM paused_sites WHERE site=?",
                (ALL_SITES if site is None else name(site),),
            )

            paused = self.paused_sites()
            for task in self.select("tasks", "WHERE status='ABORTED'"):
                target = self.latest_attempt(task["id"])["site"]
                if site is not None and target != site:
                    continue
                if not paused_since(paused, target):
                    self.update(db, "tasks", dict(task, status="PENDING"))
                    self.refresh(db, task["request"])

    def aborting(self):
        """Include sites removed from the configuration while a stop is pending."""
        return dict(
            self.connection().execute(
                "SELECT a.site, count(*) FROM tasks t JOIN attempts a USING (task_id) "
                "WHERE t.status='ABORTING' AND a.rowid=(SELECT max(rowid) FROM attempts "
                "WHERE task_id=t.task_id) GROUP BY a.site"
            )
        )

    def paused_sites(self):
        """Each paused site and when it was paused. A restart keeps them paused."""
        rows = self.connection().execute("SELECT site,since FROM paused_sites")
        return {row["site"]: row["since"] for row in rows}

    # -- maintenance ------------------------------------------------------

    def checkpoint(self):
        """Fold the write-ahead log into the database file."""
        self.connection().execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def backup(self, dest):
        return copy(self.path, dest)


def copy(source, dest):
    """A consistent copy through SQLite's online backup, published atomically.

    It only reads the source, so it is safe beside a running Daemon and after
    one that died with transactions still in its write-ahead log.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".partial")
    partial.unlink(missing_ok=True)
    with closing(sqlite3.connect(source)) as origin:
        with closing(sqlite3.connect(partial)) as target:
            origin.backup(target)
            require(
                target.execute("PRAGMA integrity_check").fetchall() == [("ok",)],
                "damaged backup",
            )
    partial.replace(dest)
    return dest
