"""The resident process: one main loop and a local Unix socket.

Nothing the Daemon must keep lives in memory. Killed at any point, it starts
again from the scheduler database and the sites' receipts, and its first
round is like any other round.
"""

import fcntl
import json
import logging
import os
import shutil
import socketserver
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from collection_shared.common import encode, require

from .aggregator import Aggregator
from .client import operator_hint
from .config import Paths, Sites
from .dispatcher import Dispatcher
from .handler import MAX_INPUT, Handler
from .planner import Planner
from .reconciler import Reconciler
from .store import Conflict, SchedulerStore

log = logging.getLogger("collection_daemon")
MAX_LINE = 4 * MAX_INPUT
RETRY_CAP = 600


def workflow_reply(answer):
    """Keep placement and free-form site diagnostics off public output.

    Apply this before serialization so even a wait started before an upgrade
    receives safe status and failure records. This is display policy only.
    """
    for row in (answer, *answer.get("requests", [])):
        if "detail" in row:
            row["detail"] = None
    for row in (*answer.get("tasks", []), *answer.get("failures", [])):
        for key in ("node", "job", "logs", "reason"):
            row.pop(key, None)
    for row in answer.get("failures", []):
        row["reason"] = operator_hint(row["request"])


class Connection(socketserver.StreamRequestHandler):
    """One JSON request, one JSON answer, then at most one file."""

    # A client that stops reading or writing cannot hold a thread for ever.
    timeout = 120

    def handle(self):
        daemon = self.server.daemon
        path = None
        operator = False
        try:
            line = self.rfile.readline(MAX_LINE)
            require(line.endswith(b"\n"), "invalid request")
            message = json.loads(line)
            operator = isinstance(message, dict) and message.get("operator") is True
            answer, path = daemon.answer(message)
            if not operator:
                workflow_reply(answer)
            answer = {"ok": True} | answer
        except (ValueError, KeyError, TypeError, Conflict) as error:
            reason = str(error) or type(error).__name__
            if not operator:
                log.warning("workflow request refused: %s", reason)
                reason = "Request refused. Check the daemon log on the daemon host."
            answer = {"ok": False, "error": reason}
        except Exception:
            log.exception("request failed")
            answer = {"ok": False, "error": "internal error, see the daemon log"}
        finally:
            daemon.store.close()
        try:
            self.wfile.write(encode(answer))
            if answer["ok"] and path is not None:
                with path.open("rb") as source:
                    shutil.copyfileobj(source, self.wfile)
        except OSError:
            # The client went away. Every operation here can simply be repeated.
            pass


class Server(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True


class Daemon:
    def __init__(self, cfg):
        self.cfg = cfg
        self.paths = Paths(cfg["data"])
        self.paths.create()
        self.store = SchedulerStore(self.paths.database)
        self.sites = Sites(cfg)
        self.wake = threading.Event()
        self.handler = Handler(cfg, self.store, self.paths, self.sites, self.wake.set)
        self.planner = Planner(cfg, self.store, self.paths, self.sites)
        self.dispatcher = Dispatcher(cfg, self.store, self.sites)
        self.reconciler = Reconciler(cfg, self.store, self.paths, self.sites)
        self.aggregator = Aggregator(
            cfg, self.store, self.paths, self.reconciler.restore
        )
        self.planning = {}
        self.maintained = {}

    # -- the main loop ----------------------------------------------------

    def guarded(self, step, *args):
        """A failing step never stops the round. The next round does it again."""
        try:
            return step(*args)
        except Conflict:
            return None
        except Exception:
            log.exception("%s failed", getattr(step, "__qualname__", step))
            return None

    def plan(self):
        for request in self.store.requests(("SUBMITTED", "PLANNING")):
            ident = request["id"]
            wait, delay = self.planning.get(ident, (0, 0))
            if time.monotonic() < wait:
                continue
            if self.guarded(self.planner.plan, request):
                self.planning.pop(ident, None)
            else:
                # A build that cannot start now is not retried in a tight loop.
                delay = min(RETRY_CAP, max(self.cfg["interval"], 2 * delay))
                self.planning[ident] = (time.monotonic() + delay, delay)

    def round(self):
        """Plan, dispatch, reconcile, aggregate. Each step can be cut off anywhere."""
        # Give outstanding stops a pass before starting another isolated build.
        stopping = bool(self.store.aborting())
        if not stopping:
            self.plan()
        started = self.guarded(self.dispatcher.step) or []
        self.guarded(self.reconciler.step, started)
        self.guarded(self.aggregator.step)
        if stopping:
            self.plan()

    def due(self, key, period):
        now = time.monotonic()
        if now - self.maintained.get(key, float("-inf")) < period:
            return False
        self.maintained[key] = now
        return True

    def backup(self):
        """Keep recent consistent copies of the scheduler database."""
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.store.backup(self.paths.backups / f"scheduler-{stamp}.sqlite")
        copies = sorted(self.paths.backups.glob("scheduler-*.sqlite"))
        for old in copies[: -self.cfg["backup"]["keep"]]:
            old.unlink()

    def expire(self):
        """Drop delivered results after the configured period. The request stays."""
        days = self.cfg.get("retention_days")
        if days is None:
            return
        limit = (datetime.now(timezone.utc) - timedelta(days=days)).strftime(
            "%Y-%m-%dT%H:%M:%S.%fZ"
        )
        for request in self.store.requests(("DELIVERED",)):
            folder = self.paths.request(request["id"])
            confirmed = max(entry["confirmed"] for entry in request["delivery"])
            if confirmed < limit and folder.exists():
                shutil.rmtree(folder)

    def maintain(self):
        if self.due("backup", self.cfg["backup"]["interval"]):
            self.guarded(self.backup)
        if self.due("expire", 3600):
            self.guarded(self.expire)

    # -- the socket -------------------------------------------------------

    def answer(self, message):
        require(isinstance(message, dict), "invalid request")
        handler = self.handler
        op = message.get("op")
        request = message.get("request")
        if op == "submit":
            return handler.submit(message["params"]), None
        if op == "status":
            return handler.status(request), None
        if op == "failures":
            return handler.failures(request), None
        if op == "manifest":
            return handler.manifest(request), None
        if op == "fetch":
            path, entry = handler.result(request, message["file"])
            return dict(entry), path
        if op == "rebuild":
            return handler.rebuild(request), None
        if op == "confirm":
            return handler.confirm(request, message["entry"]), None
        if op == "retry":
            return handler.retry(
                request,
                message["task"],
                message.get("previous", ""),
                message.get("node", ""),
                message.get("site", ""),
            ), None
        if op == "reroute":
            return handler.reroute(request, message["site"], message.get("tasks")), None
        if op == "cancel":
            return handler.cancel(
                request, message.get("task"), message.get("attempt")
            ), None
        if op == "sites":
            return handler.site_list(), None
        if op in ("nodes", "exclude", "include"):
            require(
                message.get("operator") is True, "node controls require an operator"
            )
            return handler.nodes(message.get("site"), op, message.get("nodes")), None
        if op == "pause":
            return handler.pause(message.get("site")), None
        if op == "resume":
            return handler.resume(message.get("site")), None
        if op == "abort":
            require(message.get("to") is None, "abort no longer reroutes tasks")
            return handler.abort(message.get("site")), None
        raise ValueError("unknown operation")

    def serve(self):
        path = Path(self.cfg["socket"])
        path.parent.mkdir(parents=True, exist_ok=True)
        # The lock is held, so a leftover socket belongs to no living Daemon.
        path.unlink(missing_ok=True)
        server = Server(str(path), Connection)
        server.daemon = self
        # File permissions decide who may submit. There is no network port.
        os.chmod(path, 0o660)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server

    def run(self):
        with self.paths.lock.open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit("another Daemon already uses this data directory")
            server = self.serve()
            log.info("serving %s on %s", self.paths.data, self.cfg["socket"])
            try:
                while True:
                    self.wake.clear()
                    self.round()
                    self.maintain()
                    self.wake.wait(self.cfg["interval"])
            finally:
                server.shutdown()
                server.server_close()
                Path(self.cfg["socket"]).unlink(missing_ok=True)
                # After a clean stop the database file alone holds everything.
                self.guarded(self.store.checkpoint)
