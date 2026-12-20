"""Fault recovery at the boundaries between the daemon and its sites.

Every site here is simulated. A `manual` site queues a job until the test runs
its worker. A `slurm` site submits through stub commands whose answers the test
controls. Faults are injected where they happen in production: in the call to
a site, in the receipts a site keeps, and between two steps of the Daemon.
"""

import json
import os
import shutil
import sqlite3
import sys
import threading
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pytest
from agent import worker
from agent.site import Site
from daemon.gateway import Client
from shared.common import digest, publish, read
from conftest import OFFLINE, container_site, executable, fake_runtime

TINY = dict(input=dict(kind="profile", name="tiny"), simopus_revision="v1")
OPEN = (
    "INTENT",
    "WAITING_FOR_SLOT",
    "QUEUED",
    "RUNNING",
    "UNKNOWN",
    "STAGED",
    "SEALED",
)


# -- helpers shared by the Daemon tests ------------------------------------


def task(daemon, request="r1", name="gemm"):
    """One task of a request, as `status` shows it."""
    found = [t for t in daemon.handler.status(request)["tasks"] if t["task"] == name]
    assert len(found) == 1, f"no task {name} in {request}"
    return found[0]


def folders(site):
    """The attempts a site has ever heard of."""
    root = Path(site["root"]) / "attempts"
    return sorted(p.name for p in root.iterdir()) if root.exists() else []


def rows(daemon, query, *args):
    """Read the scheduler database as another process would."""
    with closing(sqlite3.connect(daemon.paths.database)) as db:
        return db.execute(query, args).fetchall()


def live_attempts(daemon, request="r1"):
    """Sites of the unfinished attempts of each task. Two would measure twice."""
    found = {}
    for name, site, status in rows(
        daemon,
        "SELECT t.name, a.site, a.status FROM attempts a JOIN tasks t USING (task_id) "
        "WHERE t.request_id=? ORDER BY a.rowid",
        request,
    ):
        if status in OPEN:
            found.setdefault(name, []).append(site)
    return found


def second_site(site, tmp_path, alias="host"):
    """Another site with the same staged bundles and its own durable directory."""
    other = dict(
        site,
        root=str(tmp_path / alias),
        scratch=str(tmp_path / (alias + "-scratch")),
    )
    shutil.copytree(site["root"], other["root"])
    return other


def add_parts(site, revision, *names):
    """Give the staged bundle more parts, so that a request has several tasks."""
    path = Path(site["root"]) / "builds" / revision / "tiny" / "bundle.json"
    meta = read(path)
    for name in names:
        meta["parts"][name] = dict(meta["parts"]["gemm"])
    path.write_text(json.dumps(meta))


def fail(site, attempt, reason="worker failed", **receipt):
    """The receipt a site worker leaves when the measurement itself failed."""
    publish(
        Site(site).folder(attempt) / "failed.json",
        dict(state="FAILED", reason=reason, attempt=attempt, **receipt),
    )


@contextmanager
def site_calls(monkeypatch, fault=None, answer=None):
    """Record every call to a site.

    `fault(client, action, payload)` runs before the site and may raise.
    `answer(client, action, payload, reply)` may replace what the site said.
    """
    seen = []
    real = Client.call

    def call(self, action, payload, path=None):
        seen.append((action, payload.get("attempt")))
        if fault is not None:
            fault(self, action, payload)
        reply = real(self, action, payload, path)
        return reply if answer is None else answer(self, action, payload, reply)

    with monkeypatch.context() as patch:
        patch.setattr(Client, "call", call)
        yield seen


def unreachable(*sites, actions=None):
    """A fault for `site_calls`: these sites time out, on all or on some actions."""
    roots = {site["root"] for site in sites}

    def fault(client, action, payload):
        if client.config["root"] in roots and (actions is None or action in actions):
            raise TimeoutError("site unreachable")

    return fault


class Slurm:
    """Stub scheduler commands on PATH. The test decides what the queue reports."""

    def __init__(self, root, monkeypatch):
        self.root = root
        (root / "jobs").mkdir(parents=True)
        fake_runtime(root, monkeypatch)
        executable(
            root / "sbatch",
            f"""[ ! -e {root}/sbatch.down ] || exit 1
for arg in "$@"; do
  case "$arg" in --job-name=*) label=${{arg#--job-name=}} ;; esac
done
job=$((300 + $(ls {root}/jobs | wc -l)))
echo "$job|$label|PENDING" > {root}/jobs/$job
echo "$*" >> {root}/sbatch.calls
echo "$job\"""",
        )
        executable(
            root / "sacct",
            f'echo "$*" >> {root}/sacct.calls\n'
            f"[ ! -e {root}/sacct.down ] || exit 1\n"
            f"cat {root}/jobs/* 2>/dev/null || true",
        )
        executable(root / "squeue", f'echo "$*" >> {root}/squeue.calls')
        executable(
            root / "scancel",
            f"""echo "$1" >> {root}/scancel.calls
[ -e {root}/scancel.hold ] || sed -i 's/|[A-Z_]*$/|CANCELLED/' {root}/jobs/$1""",
        )
        monkeypatch.setenv("PATH", f"{root}{os.pathsep}{os.environ['PATH']}")

    def site(self, site):
        return container_site(dict(site, backend="slurm", worker="/fake-worker"))

    def set(self, job, state):
        """What accounting reports for a job from now on."""
        path = self.root / "jobs" / str(job)
        number, label, _ = path.read_text().strip().split("|")
        path.write_text(f"{number}|{label}|{state}\n")

    def calls(self, command):
        path = self.root / (command + ".calls")
        return path.read_text().splitlines() if path.exists() else []

    def hold(self, flag, held=True):
        """`sbatch.down` and `sacct.down` fail a command. `scancel.hold` delays it."""
        path = self.root / flag
        path.touch() if held else path.unlink()


def as_operator(daemon, action, *args, **kwargs):
    """Register an action from a handler thread, as the socket server does."""
    outcome = []

    def run():
        try:
            outcome.append(getattr(daemon.handler, action)(*args, **kwargs))
        finally:
            daemon.store.close()

    thread = threading.Thread(target=run)
    thread.start()
    thread.join(30)
    assert outcome, f"{action} did not finish"
    return outcome[0]


def claim_without_job(site):
    """A fault for `site_calls`: the site claims, then dies before the scheduler."""

    def fault(client, action, payload):
        if action == "submit":
            folder = Site(site).folder(payload["attempt"])
            folder.mkdir(parents=True)
            publish(folder / "intent.json", payload)
            (folder / "claimed").mkdir()
            raise TimeoutError("reply lost")

    return fault


# -- submission ------------------------------------------------------------


def test_lost_submit_reply_finds_the_original_job(station, tmp_path, monkeypatch):
    start, site, *_ = station
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = queue.site(site)
    daemon = start(sites={"test": site})
    daemon.handler.submit(TINY | {"request": "r1"})
    real = Client.call

    def dropped(self, action, payload, path=None):
        value = real(self, action, payload, path)
        if action == "submit":
            # The scheduler took the job. The SSH reply never arrived.
            raise TimeoutError()
        return value

    with monkeypatch.context() as patch:
        patch.setattr(Client, "call", dropped)
        daemon.round()
    lost = task(daemon)
    assert (lost["status"], lost["job"], lost["attempts"]) == ("UNKNOWN", None, 1)
    assert lost["remaining"] == 1
    daemon.round()
    found = task(daemon)
    assert (found["status"], found["job"]) == ("QUEUED", "300")
    assert found["attempt"] == lost["attempt"] and found["remaining"] == 1
    assert len(queue.calls("sbatch")) == 1 and folders(site) == [lost["attempt"]]


def test_intent_is_durable_before_the_site_hears_of_it(station, monkeypatch):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    recorded = []

    def crash(client, action, payload):
        if action == "describe":
            return
        # Another process must already be able to read the complete intent.
        recorded.extend(rows(daemon, "SELECT attempt_id, status, intent FROM attempts"))
        raise KeyboardInterrupt("killed during the first call for this attempt")

    with site_calls(monkeypatch, crash) as seen, pytest.raises(KeyboardInterrupt):
        daemon.round()
    assert [action for action, _ in seen] == ["describe", "observe"]
    attempt = seen[-1][1]
    [(ident, status, intent)] = recorded
    assert (ident, status) == (attempt, "INTENT")
    assert json.loads(intent)["attempt"] == attempt and folders(site) == []
    daemon.store.close()
    daemon = start()
    daemon.round()
    resumed = task(daemon)
    assert (resumed["status"], resumed["attempt"], resumed["attempts"]) == (
        "QUEUED",
        attempt,
        1,
    )
    assert folders(site) == [attempt]


def test_new_daemon_for_every_round_submits_each_attempt_once(station, monkeypatch):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.store.close()

    def restarted():
        """Only the database and the site's receipts survive between rounds."""
        daemon = start()
        daemon.round()
        status = daemon.handler.status("r1")
        daemon.store.close()
        return status

    with site_calls(monkeypatch) as seen:
        [first] = restarted()["tasks"]
        fail(site, first["attempt"])
        restarted()
        [second] = restarted()["tasks"]
        assert second["status"] == "QUEUED" and second["attempt"] != first["attempt"]
        restarted()
        Site(site).work(second["attempt"])
        assert restarted()["status"] == "READY"
        restarted()
    assert [call for call in seen if call[0] == "submit"] == [
        ("submit", first["attempt"]),
        ("submit", second["attempt"]),
    ]
    assert folders(site) == sorted([first["attempt"], second["attempt"]])


# -- unclear answers -------------------------------------------------------


def test_unreachable_site_is_unknown_while_another_site_progresses(
    station, tmp_path, monkeypatch
):
    start, site, rev, _ = station
    add_parts(site, rev, "prompts")
    host = second_site(site, tmp_path)
    daemon = start(sites={"test": site, "host": host})
    daemon.handler.submit(TINY | {"request": "r1", "routes": {"prompts": "host"}})
    daemon.round()
    gemm, prompts = task(daemon), task(daemon, name="prompts")
    assert (gemm["site"], gemm["status"]) == ("test", "QUEUED")
    assert (prompts["site"], prompts["status"]) == ("host", "QUEUED")
    with site_calls(monkeypatch, unreachable(site)) as seen:
        for alert in (False, False, True, True):
            daemon.round()
            stuck = task(daemon)
            assert (stuck["status"], stuck["alert"]) == ("UNKNOWN", alert)
        Site(host).work(prompts["attempt"])
        daemon.round()
        assert task(daemon, name="prompts")["status"] == "ACCEPTED"
    assert "submit" not in [action for action, _ in seen]
    stuck = task(daemon)
    assert (stuck["attempt"], stuck["attempts"], stuck["remaining"]) == (
        gemm["attempt"],
        1,
        1,
    )
    status = daemon.handler.status("r1")
    assert (status["status"], status["alerts"]) == ("ACTIVE", 1)
    [alert] = daemon.handler.failures("r1")["failures"]
    assert (alert["task"], alert["attempt"], alert["site"]) == (
        "gemm",
        gemm["attempt"],
        "test",
    )
    assert "unavailable" in alert["reason"] and alert["action"] != "retry"
    # The site answers again. Nothing was lost and nothing is repeated.
    daemon.round()
    back = task(daemon)
    assert (back["status"], back["alert"], back["reason"]) == ("QUEUED", False, None)
    assert (back["attempt"], back["remaining"]) == (gemm["attempt"], 1)
    assert daemon.handler.failures("r1")["failures"] == []
    assert folders(site) == [gemm["attempt"]]


@pytest.mark.parametrize("evidence", ["receipt", "claim", "seal"])
def test_site_that_lost_a_claim_is_never_asked_to_run_it_again(
    station, tmp_path, monkeypatch, evidence
):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    if evidence == "claim":
        with site_calls(monkeypatch, claim_without_job(site)):
            daemon.round()
    daemon.round()
    attempt = task(daemon)["attempt"]
    if evidence == "seal":
        Site(site).work(attempt)
        with site_calls(monkeypatch, unreachable(site, actions={"retrieve"})):
            daemon.round()
    seen_once = {"receipt": "QUEUED", "claim": "UNKNOWN", "seal": "SEALED"}[evidence]
    assert task(daemon)["status"] == seen_once
    # An empty directory is mounted where the site's durable one was.
    folder = Site(site).folder(attempt)
    folder.rename(tmp_path / "unmounted")
    with site_calls(monkeypatch) as seen:
        for _ in range(4):
            daemon.round()
    assert "submit" not in [action for action, _ in seen] and not folder.exists()
    lost = task(daemon)
    assert lost["status"] == ("SEALED" if evidence == "seal" else "UNKNOWN")
    assert (lost["attempt"], lost["attempts"], lost["remaining"]) == (attempt, 1, 1)
    assert lost["alert"] and daemon.handler.status("r1")["status"] == "ACTIVE"
    (tmp_path / "unmounted").rename(folder)
    daemon.round()
    assert task(daemon)["attempts"] == 1
    if evidence == "seal":
        assert daemon.handler.status("r1")["status"] == "READY"
    else:
        assert task(daemon)["status"] == seen_once
        assert task(daemon)["alert"] is (evidence == "claim")


def test_claim_without_a_job_waits_for_the_site_operator(station, monkeypatch):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1", "retries": 2})
    with site_calls(monkeypatch, claim_without_job(site)):
        daemon.round()
    with site_calls(monkeypatch) as seen:
        for _ in range(4):
            daemon.round()
    stuck = task(daemon)
    assert (stuck["status"], stuck["alert"], stuck["job"]) == ("UNKNOWN", True, None)
    assert (stuck["attempts"], stuck["remaining"]) == (1, 2)
    assert "submit" not in [action for action, _ in seen]
    assert not (Site(site).folder(stuck["attempt"]) / "job.json").exists()
    with pytest.raises(ValueError, match="ineligible"):
        daemon.handler.retry("r1", "gemm", stuck["attempt"], "node2")
    # Only the site's own operator can say that nothing was ever submitted.
    Site(site).attest(stuck["attempt"], "not-submitted", "case-42")
    daemon.round()
    settled = task(daemon)
    assert (settled["status"], settled["remaining"]) == ("NEEDS_ATTENTION", 2)
    assert settled["attempts"] == 1 and "not-submitted" in settled["reason"]
    assert daemon.handler.status("r1")["status"] == "NEEDS_ATTENTION"
    daemon.handler.retry("r1", "gemm", stuck["attempt"], "node2")
    assert daemon.handler.status("r1")["status"] == "ACTIVE"


@pytest.mark.parametrize(
    "broken",
    [
        {"state": "EXPLODED"},
        {"state": "QUEUED", "job": "other-job"},
        {"job": "no-state"},
        "not a mapping",
    ],
)
def test_answer_that_breaks_the_protocol_is_not_a_failure(station, monkeypatch, broken):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    before = task(daemon)

    def garbled(client, action, payload, reply):
        return broken if action == "observe" else reply

    with site_calls(monkeypatch, answer=garbled) as seen:
        for _ in range(3):
            daemon.round()
    unclear = task(daemon)
    assert (unclear["status"], unclear["alert"]) == ("UNKNOWN", True)
    assert (unclear["attempts"], unclear["remaining"]) == (1, 1)
    assert unclear["job"] == before["job"] and unclear["reason"]
    assert "submit" not in [action for action, _ in seen]
    daemon.round()
    assert task(daemon)["status"] == "QUEUED" and not task(daemon)["alert"]


# -- confirmed failures ----------------------------------------------------


def test_retryable_failure_spends_one_retry_on_a_new_attempt(station):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1", "node": "node1"})
    daemon.round()
    first = task(daemon)
    fail(site, first["attempt"])
    daemon.round()
    daemon.round()
    second = task(daemon)
    assert (second["status"], second["attempts"], second["remaining"]) == (
        "QUEUED",
        2,
        0,
    )
    assert second["attempt"] != first["attempt"]
    assert (second["site"], second["node"]) == ("test", "node1")
    assert rows(
        daemon,
        "SELECT status, error FROM attempts WHERE attempt_id=?",
        first["attempt"],
    ) == [("FAILED", "worker failed")]
    intents = [
        read(Site(site).folder(a) / "intent.json")
        for a in (first["attempt"], second["attempt"])
    ]
    # The task is one execution, however many attempts it takes.
    assert intents[0]["execution"] == intents[1]["execution"]
    assert daemon.handler.status("r1")["status"] == "ACTIVE"


def test_exhausted_budget_stops_with_everything_needed_to_find_the_job(station):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1", "node": "node1"})
    daemon.round()
    first = task(daemon)["attempt"]
    fail(site, first)
    daemon.round()
    daemon.round()
    last = task(daemon)["attempt"]
    fail(site, last, reason="collector exit 7, see site stderr")
    for _ in range(3):
        daemon.round()
    assert daemon.handler.status("r1")["status"] == "NEEDS_ATTENTION"
    assert task(daemon)["attempts"] == 2 and folders(site) == sorted([first, last])
    [failure] = daemon.handler.failures("r1")["failures"]
    assert {
        key: failure[key]
        for key in (
            "request",
            "task",
            "status",
            "attempt",
            "attempts",
            "remaining",
            "site",
            "node",
            "job",
            "reason",
        )
    } == dict(
        request="r1",
        task="gemm",
        status="NEEDS_ATTENTION",
        attempt=last,
        attempts=2,
        remaining=0,
        site="test",
        node="node1",
        job=last,
        reason="collector exit 7, see site stderr",
    )
    # Where the logs are: the attempt's folder in that site's durable directory.
    assert last in failure["logs"] and "test" in failure["logs"]
    assert failure["action"] == "retry"
    assert daemon.handler.failures()["failures"] == [failure]


def test_failure_names_the_node_the_scheduler_chose(station, monkeypatch):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1", "retries": 0})
    daemon.round()
    attempt = task(daemon)["attempt"]
    fail(site, attempt)

    def placed(client, action, payload, reply):
        # What a site reports once it knows where the scheduler ran the job.
        return reply | {"host": "gpu-node-07"} if action == "observe" else reply

    with site_calls(monkeypatch, answer=placed):
        daemon.round()
    [failure] = daemon.handler.failures("r1")["failures"]
    assert failure["node"] == "gpu-node-07" and task(daemon)["node"] == "gpu-node-07"


def test_failure_that_cannot_be_retried_keeps_the_budget(station):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1", "retries": 2})
    daemon.round()
    attempt = task(daemon)["attempt"]
    fail(site, attempt, reason="container launch failed", retryable=False)
    for _ in range(3):
        daemon.round()
    stopped = task(daemon)
    assert (stopped["status"], stopped["attempts"], stopped["remaining"]) == (
        "NEEDS_ATTENTION",
        1,
        2,
    )
    [failure] = daemon.handler.failures("r1")["failures"]
    assert failure["retryable"] is False and failure["attempt"] == attempt
    assert folders(site) == [attempt]


def test_rejection_before_the_claim_keeps_the_budget(station, tmp_path, monkeypatch):
    start, site, *_ = station
    host = second_site(site, tmp_path)
    # The site's own policy is the last gate. It refuses this profile.
    refusing = dict(site, profiles=[])
    daemon = start(sites={"test": refusing, "host": host})
    daemon.handler.submit(TINY | {"request": "r1", "retries": 2})
    with site_calls(monkeypatch) as seen:
        for _ in range(3):
            daemon.round()
    refused = task(daemon)
    assert (refused["status"], refused["attempts"], refused["remaining"]) == (
        "NEEDS_ATTENTION",
        1,
        2,
    )
    assert refused["reason"] == "site rejected submission: unapproved site profile"
    assert refused["job"] is None
    assert [call for call in seen if call[0] == "submit"] == [
        ("submit", refused["attempt"])
    ]
    assert not (Site(site).folder(refused["attempt"]) / "claimed").exists()
    daemon.handler.retry("r1", "gemm", refused["attempt"], site="host")
    daemon.round()
    moved = task(daemon)
    assert (moved["status"], moved["site"], moved["remaining"]) == ("QUEUED", "host", 2)


@pytest.mark.parametrize("terminal", ["PREEMPTED", "NODE_FAIL", "TIMEOUT"])
def test_scheduler_terminal_state_is_retried_within_the_budget(
    station, tmp_path, monkeypatch, terminal
):
    start, site, *_ = station
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = queue.site(site)
    daemon = start(sites={"test": site})
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    first = task(daemon)
    assert (first["status"], first["job"]) == ("QUEUED", "300")
    queue.set(300, "RUNNING")
    daemon.round()
    assert task(daemon)["status"] == "RUNNING"
    # The job is preempted, loses its node, or reaches the wall-time limit.
    queue.set(300, terminal)
    daemon.round()
    daemon.round()
    second = task(daemon)
    assert (second["status"], second["job"], second["remaining"]) == (
        "QUEUED",
        "301",
        0,
    )
    assert second["attempt"] != first["attempt"]
    queue.set(301, terminal)
    for _ in range(3):
        daemon.round()
    assert daemon.handler.status("r1")["status"] == "NEEDS_ATTENTION"
    [failure] = daemon.handler.failures("r1")["failures"]
    assert (failure["job"], failure["attempts"], failure["attempt"]) == (
        "301",
        2,
        second["attempt"],
    )
    assert terminal in failure["reason"]
    assert len(queue.calls("sbatch")) == 2 and queue.calls("scancel") == []


def test_scheduler_that_cannot_be_queried_is_unknown_not_failed(
    station, tmp_path, monkeypatch
):
    start, site, *_ = station
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = queue.site(site)
    daemon = start(sites={"test": site})
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    queue.set(300, "RUNNING")
    queue.hold("sacct.down")
    for _ in range(4):
        daemon.round()
    unclear = task(daemon)
    assert (unclear["status"], unclear["alert"]) == ("UNKNOWN", True)
    assert (unclear["attempts"], unclear["remaining"], unclear["job"]) == (1, 1, "300")
    queue.hold("sacct.down", False)
    daemon.round()
    running = task(daemon)
    assert (running["status"], running["alert"]) == ("RUNNING", False)
    Site(site).work(running["attempt"])
    daemon.round()
    assert daemon.handler.status("r1")["status"] == "READY"
    assert len(queue.calls("sbatch")) == 1


def test_job_that_completed_without_a_result_is_never_run_again(
    station, tmp_path, monkeypatch
):
    start, site, *_ = station
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = queue.site(site)
    daemon = start(sites={"test": site})
    daemon.handler.submit(TINY | {"request": "r1", "retries": 2})
    daemon.round()
    attempt = task(daemon)["attempt"]
    queue.set(300, "COMPLETED")
    for _ in range(4):
        daemon.round()
    unclear = task(daemon)
    assert (unclear["status"], unclear["alert"]) == ("UNKNOWN", True)
    assert "COMPLETED" in unclear["reason"] and unclear["remaining"] == 2
    with pytest.raises(ValueError, match="ineligible"):
        daemon.handler.retry("r1", "gemm", attempt, "node2")
    Site(site).attest(attempt, "lost", "review-3")
    daemon.round()
    lost = task(daemon)
    assert (lost["status"], lost["attempts"], lost["remaining"]) == (
        "NEEDS_ATTENTION",
        1,
        2,
    )
    assert len(queue.calls("sbatch")) == 1


# -- results ---------------------------------------------------------------


def test_staged_result_is_recovered_without_measuring_again(station, monkeypatch):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    attempt = task(daemon)["attempt"]
    real = worker.publish

    def interrupted(path, value):
        if path.name == "perfdb.sqlite":
            raise OSError("link to the durable directory lost")
        return real(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(worker, "publish", interrupted)
        with pytest.raises(OSError):
            Site(site).work(attempt)
    monkeypatch.setattr(worker, "collect", lambda *args: pytest.fail("measured again"))
    daemon.round()
    assert (task(daemon)["status"], task(daemon)["attempts"]) == ("STAGED", 1)
    # Without a connection the evidence of a finished measurement still stands.
    with site_calls(monkeypatch, unreachable(site)):
        for _ in range(3):
            daemon.round()
    kept = task(daemon)
    assert (kept["status"], kept["alert"], kept["remaining"]) == ("STAGED", True, 1)
    with site_calls(monkeypatch) as seen:
        daemon.round()
    actions = [action for action, _ in seen]
    assert "recover" in actions and "submit" not in actions
    done = task(daemon)
    assert (done["status"], done["attempt"], done["remaining"]) == (
        "ACCEPTED",
        attempt,
        1,
    )
    assert daemon.handler.status("r1")["status"] == "READY"
    assert folders(site) == [attempt]


def test_failed_retrieval_repeats_only_the_retrieval(station, monkeypatch):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    attempt = task(daemon)["attempt"]
    Site(site).work(attempt)
    with site_calls(monkeypatch, unreachable(site, actions={"retrieve"})) as seen:
        for alert in (False, False, True):
            daemon.round()
            sealed = task(daemon)
            assert (sealed["status"], sealed["alert"]) == ("SEALED", alert)
            assert (sealed["attempts"], sealed["remaining"]) == (1, 1)
    assert {action for action, _ in seen} <= {"observe", "retrieve"}
    assert daemon.handler.status("r1")["status"] == "ACTIVE"
    assert not daemon.paths.task("r1", "gemm").exists()
    with site_calls(monkeypatch) as seen:
        daemon.round()
    assert {action for action, _ in seen} <= {"observe", "retrieve"}
    accepted = task(daemon)
    assert (accepted["status"], accepted["alert"], accepted["reason"]) == (
        "ACCEPTED",
        False,
        None,
    )
    assert daemon.handler.status("r1")["status"] == "READY"
    assert folders(site) == [attempt]


@pytest.mark.parametrize("damage", ["truncated", "altered"])
def test_bytes_that_differ_from_the_seal_are_not_accepted(station, damage):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    attempt = task(daemon)["attempt"]
    Site(site).work(attempt)
    sealed = Site(site).folder(attempt) / "perfdb.sqlite"
    genuine = sealed.read_bytes()
    damaged = genuine[:-1] if damage == "truncated" else genuine[:-1] + b"\xff"
    assert damaged != genuine
    sealed.write_bytes(damaged)
    for alert in (False, False, True):
        daemon.round()
        refused = task(daemon)
        assert (refused["status"], refused["alert"]) == ("SEALED", alert)
    assert "differ" in refused["reason"]
    assert daemon.handler.status("r1")["status"] == "ACTIVE"
    results = daemon.paths.request("r1")
    assert not results.exists() or not [p for p in results.rglob("*") if p.is_file()]
    # The site's copy is evidence. The Daemon leaves it exactly as it found it.
    assert sealed.read_bytes() == damaged
    sealed.write_bytes(genuine)
    daemon.round()
    assert task(daemon)["status"] == "ACCEPTED"
    assert digest(daemon.paths.task("r1", "gemm")) == digest(sealed)
    assert task(daemon)["attempts"] == 1


def test_crash_between_copy_and_commit_keeps_the_verified_copy(station, monkeypatch):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    attempt = task(daemon)["attempt"]
    Site(site).work(attempt)

    def killed(*args):
        raise KeyboardInterrupt("killed after the copy, before the commit")

    with monkeypatch.context() as patch:
        patch.setattr(daemon.store, "accept_result", killed)
        with pytest.raises(KeyboardInterrupt):
            daemon.round()
    copy = daemon.paths.task("r1", "gemm")
    assert copy.is_file() and task(daemon)["status"] == "SEALED"
    daemon.store.close()
    daemon = start()
    # The verified bytes are already here. The site is not even needed.
    with site_calls(monkeypatch, unreachable(site)) as seen:
        daemon.round()
    assert seen == []
    assert task(daemon)["status"] == "ACCEPTED"
    assert daemon.handler.status("r1")["status"] == "READY"
    assert digest(copy) == digest(Site(site).folder(attempt) / "perfdb.sqlite")


@pytest.mark.parametrize(
    "change",
    [
        {"attempt": "0" * 32},
        {"part": "another-task"},
        {"bundle": "0" * 64},
        {"revision": "0" * 40},
        {"facts": "another-gpu"},
    ],
    ids=["attempt", "part", "bundle", "revision", "facts"],
)
def test_seal_of_something_else_is_never_accepted(station, change):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    attempt = task(daemon)["attempt"]
    Site(site).work(attempt)
    seal = Site(site).folder(attempt) / "complete.json"
    genuine = seal.read_bytes()
    marker = read(seal)
    if "facts" in change:
        change = {"facts": dict(marker["facts"], gpu=change["facts"])}
    seal.write_text(json.dumps(marker | change))
    for _ in range(3):
        daemon.round()
    foreign = task(daemon)
    assert foreign["status"] not in ("ACCEPTED", "FAILED", "NEEDS_ATTENTION")
    assert foreign["alert"] and "foreign" in foreign["reason"]
    assert (foreign["attempts"], foreign["remaining"]) == (1, 1)
    assert daemon.handler.status("r1")["status"] == "ACTIVE"
    assert not daemon.paths.task("r1", "gemm").exists()
    seal.write_bytes(genuine)
    daemon.round()
    assert daemon.handler.status("r1")["status"] == "READY"


def test_late_result_of_a_superseded_attempt_is_ignored(station, monkeypatch):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    first = task(daemon)["attempt"]
    fail(site, first)
    daemon.round()
    daemon.round()
    second = task(daemon)["attempt"]
    assert second != first
    # The first attempt reports success after all, when nobody asks any more.
    late = dict(read(Site(site).folder(first) / "intent.json"))
    publish(
        Site(site).folder(first) / "complete.json",
        dict(
            state="SEALED",
            attempt=first,
            part="gemm",
            bundle=late["bundle"],
            revision=late["revision"],
            digest="a" * 64,
            size=1,
            runs=[1],
        ),
    )
    with site_calls(monkeypatch) as seen:
        daemon.round()
        Site(site).work(second)
        daemon.round()
        daemon.round()
    assert first not in [attempt for _, attempt in seen]
    assert daemon.handler.status("r1")["status"] == "READY"
    [accepted] = rows(daemon, "SELECT accepted_result FROM tasks")
    assert json.loads(accepted[0])["attempt"] == second
    assert rows(daemon, "SELECT status FROM attempts WHERE attempt_id=?", first) == [
        ("FAILED",)
    ]
    assert task(daemon)["attempts"] == 2


def test_task_has_at_most_one_accepted_result(station):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    attempt = task(daemon)["attempt"]
    Site(site).work(attempt)
    daemon.round()
    row = daemon.store.tasks("r1")[0]
    accepted = row["accepted"]
    assert accepted["attempt"] == attempt
    with pytest.raises(ValueError):
        daemon.store.accept_result(
            row, daemon.store.get_attempt(attempt), dict(accepted, digest="b" * 64)
        )
    assert daemon.store.tasks("r1")[0]["accepted"] == accepted


# -- a site behind the restricted SSH gateway ------------------------------


def gateway(site, tmp_path, monkeypatch):
    """Put the site behind a stand-in for its restricted SSH entry.

    Returns the Daemon's settings for the site, and a flag file: while it
    exists, `ssh` itself fails with status 255 and the gateway never runs.
    """
    settings, down = tmp_path / "site.json", tmp_path / "gateway-down"
    settings.write_text(json.dumps(site))
    (tmp_path / "gateway").mkdir()
    executable(
        tmp_path / "gateway" / "ssh",
        f"[ ! -e {down} ] || exit 255\n"
        f"exec {sys.executable} {OFFLINE} agent serve {settings}",
    )
    monkeypatch.setenv(
        "PATH", f"{tmp_path / 'gateway'}{os.pathsep}{os.environ['PATH']}"
    )
    return dict(site, ssh="gateway"), down


def test_site_behind_the_ssh_gateway_behaves_like_a_local_one(
    station, tmp_path, monkeypatch
):
    start, site, *_ = station
    remote, down = gateway(site, tmp_path, monkeypatch)
    daemon = start(sites={"test": remote})
    for name in ("r1", "r2"):
        daemon.handler.submit(TINY | {"request": name, "node": "node1"})
    daemon.round()
    queued = task(daemon)
    assert (queued["status"], queued["job"]) == ("QUEUED", queued["attempt"])
    down.touch()
    with site_calls(monkeypatch) as seen:
        for alert in (False, False, True):
            daemon.round()
            unclear = task(daemon)
            assert (unclear["status"], unclear["alert"]) == ("UNKNOWN", alert)
    assert (unclear["attempts"], unclear["remaining"]) == (1, 1)
    # A site that cannot be reached is asked once in a round, not once for
    # each of its attempts. The pass stays short, and nothing is concluded.
    assert seen == [("observe", queued["attempt"])] * 3
    assert task(daemon, "r2")["status"] == "QUEUED"
    down.unlink()
    sealed = Site(site).work(queued["attempt"])
    daemon.round()
    assert daemon.handler.status("r1")["status"] == "READY"
    assert digest(daemon.paths.task("r1", "gemm")) == sealed["digest"]
    assert task(daemon, "r2")["status"] == "QUEUED" and len(folders(site)) == 2


# -- a site that left the settings -----------------------------------------


def test_attempt_of_a_site_that_left_the_settings_is_kept_and_alerted(
    station, tmp_path, monkeypatch
):
    start, site, *_ = station
    host = second_site(site, tmp_path)
    both = {"test": site, "host": host}
    daemon = start(sites=both)
    daemon.handler.submit(TINY | {"request": "r1", "site": "host"})
    daemon.round()
    queued = task(daemon)
    assert (queued["status"], queued["site"]) == ("QUEUED", "host")
    daemon.store.close()
    daemon = start()
    with site_calls(monkeypatch) as seen:
        for alert in (False, False, True):
            daemon.round()
            kept = task(daemon)
            assert (kept["status"], kept["alert"]) == ("UNKNOWN", alert)
    # Nobody can be asked, and the claim at that site is never given up.
    assert seen == [] and "host" in kept["reason"]
    assert (kept["attempt"], kept["attempts"], kept["remaining"]) == (
        queued["attempt"],
        1,
        1,
    )
    [alert] = daemon.handler.failures("r1")["failures"]
    assert (alert["task"], alert["site"], alert["attempt"]) == (
        "gemm",
        "host",
        queued["attempt"],
    )
    daemon.store.close()
    # The site returns to the settings. Its receipts were there all along.
    daemon = start(sites=both)
    daemon.round()
    back = task(daemon)
    assert (back["status"], back["alert"], back["job"]) == (
        "QUEUED",
        False,
        queued["job"],
    )
    Site(host).work(queued["attempt"])
    daemon.round()
    assert daemon.handler.status("r1")["status"] == "READY"
    assert folders(host) == [queued["attempt"]]


def test_attempt_never_sent_to_a_site_that_left_the_settings_can_move(
    station, tmp_path, monkeypatch
):
    start, site, *_ = station
    host = second_site(site, tmp_path)
    daemon = start(sites={"test": site, "host": host})
    daemon.handler.submit(TINY | {"request": "r1", "site": "host"})
    with site_calls(monkeypatch, unreachable(host, actions={"observe", "submit"})):
        daemon.round()
    assert task(daemon)["status"] == "UNKNOWN"
    daemon.store.close()
    daemon = start()
    assert daemon.handler.reroute("r1", "test")["registered"] == ["gemm"]
    for _ in range(2):
        daemon.round()
    moved = task(daemon)
    assert (moved["status"], moved["site"], moved["remaining"]) == ("QUEUED", "test", 1)
    assert folders(host) == [] and folders(site) == [moved["attempt"]]


# -- one bad attempt and the rest of its site ------------------------------


@pytest.mark.parametrize("transport", ["local", "ssh"])
def test_attempt_the_site_cannot_read_does_not_stall_its_site(
    station, tmp_path, monkeypatch, transport
):
    start, site, *_ = station
    remote = site
    if transport == "ssh":
        remote, _ = gateway(site, tmp_path, monkeypatch)
    daemon = start(sites={"test": remote})
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    broken = task(daemon)["attempt"]
    # The site can no longer read this one attempt's claim. Its gateway runs
    # and fails for this attempt alone.
    claim = Site(site).folder(broken) / "claimed"
    claim.rename(claim.with_name("original-claim"))
    claim.symlink_to(claim.with_name("unavailable"))
    daemon.handler.submit(TINY | {"request": "r2"})
    daemon.round()
    later = task(daemon, "r2")
    assert later["status"] == "QUEUED"
    Site(site).work(later["attempt"])
    for _ in range(3):
        daemon.round()
    failed = task(daemon)
    assert (failed["status"], failed["attempts"], failed["remaining"]) == (
        "NEEDS_ATTENTION",
        1,
        1,
    )
    assert "claimed" in failed["reason"]
    # The other request used the same site and must not wait for this one.
    assert daemon.handler.status("r2")["status"] == "READY"


def test_long_site_period_spaces_checks_but_not_a_new_intent(station, monkeypatch):
    start, site, *_ = station
    slow = {"test": dict(site, interval=3600)}
    daemon = start(sites=slow)
    daemon.handler.submit(TINY | {"request": "r1"})
    with site_calls(monkeypatch) as seen:
        daemon.round()
        first = task(daemon)
        assert first["status"] == "QUEUED"
        Site(site).work(first["attempt"])
        calls = len(seen)
        daemon.round()
        # Not due yet. No routine check is made.
        assert len(seen) == calls and task(daemon)["status"] == "QUEUED"
        daemon.handler.submit(TINY | {"request": "r2"})
        daemon.round()
        assert task(daemon, "r2")["status"] == "QUEUED"
        assert first["attempt"] not in [attempt for _, attempt in seen[calls:]]
    # A restarted Daemon begins with a complete pass over every open attempt.
    daemon.store.close()
    daemon = start(sites=slow)
    daemon.round()
    assert daemon.handler.status("r1")["status"] == "READY"


@pytest.mark.parametrize("bad_type", ["link", "directory", "fifo"])
def test_malformed_snapshot_ends_in_operator_attention(station, tmp_path, bad_type):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    aid = task(daemon)["attempt"]
    folder = Site(site).folder(aid)
    work = Path(site["scratch"]) / aid
    work.mkdir(parents=True)
    (work / "perfdb.sqlite").touch()
    publish(
        folder / "transfer",
        {
            "result": {
                "runs": [{"run_id": 1, "status": "completed"}],
                "status": "collection_complete",
                "invocation_id": 1,
            }
        },
    )
    snapshot = work / "snapshot.sqlite"
    if bad_type == "link":
        snapshot.symlink_to(tmp_path / "unrelated")
    elif bad_type == "directory":
        snapshot.mkdir()
    else:
        os.mkfifo(snapshot)
    for _ in range(3):
        daemon.round()
    result = task(daemon)
    assert (result["status"], result["attempts"], result["remaining"]) == (
        "NEEDS_ATTENTION",
        1,
        1,
    )
    assert "snapshot.sqlite" in result["reason"]
    assert daemon.handler.status("r1")["status"] == "NEEDS_ATTENTION"
    assert read(folder / "failed.json")["retryable"] is False
    assert (work / "perfdb.sqlite").exists()


def test_restart_recovers_job_by_name_and_cancels_that_job(
    station, tmp_path, monkeypatch
):
    import agent.site as gateway

    start, site, *_ = station
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = queue.site(site)
    daemon = start(sites={"test": site})
    daemon.handler.submit(TINY | {"request": "r1", "retries": 2})

    def lost_receipt(path, value):
        if path.name == "job.json":
            raise OSError("lost the scheduler receipt")
        publish(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(gateway, "publish", lost_receipt)
        daemon.round()
    before = task(daemon)
    aid = before["attempt"]
    folder = Site(site).folder(aid)
    intent = read(folder / "intent.json")
    assert not (folder / "job.json").exists()
    assert (
        before["status"],
        before["job"],
        before["attempts"],
        before["remaining"],
    ) == ("UNKNOWN", None, 1, 2)
    daemon.store.close()
    daemon = start(sites={"test": site})
    daemon.round()
    found = task(daemon)
    assert (
        found["status"],
        found["attempt"],
        found["job"],
        found["attempts"],
        found["remaining"],
    ) == ("QUEUED", aid, "300", 1, 2)
    assert read(folder / "job.json") == "300"
    prefix = "-X -n -P -o JobIDRaw,JobName,State"
    [call] = queue.calls("sacct")
    args, start = call.rsplit(" ", 1)
    assert args == f"{prefix} --name pc-{aid} --starttime"
    submitted = datetime.fromisoformat(intent["submitted"]).replace(tzinfo=timezone.utc)
    assert datetime.fromisoformat(start).astimezone(timezone.utc) <= submitted
    assert queue.calls("squeue") == []
    daemon.handler.cancel("r1")
    for _ in range(3):
        daemon.round()
    after = task(daemon)
    assert (after["status"], after["attempts"], after["remaining"]) == (
        "CANCELLED",
        1,
        2,
    )
    assert queue.calls("scancel") == ["300"]
    assert queue.calls("sbatch") == [
        f"--parsable --no-requeue --export=NONE --chdir=/ --output={folder}/worker.log --job-name=pc-{aid} --comment=collection-agent-{aid} --nodes=1 --ntasks=1 --gpus=1 /fake-worker {aid}"
    ]
    assert queue.calls("squeue") == [f"--noheader --name=pc-{aid} --format=%i|%j|%T"]


def test_restart_after_transfer_marker_failure_and_loss_of_allocation_scratch(
    station, tmp_path, monkeypatch
):
    start, site, *_ = station
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = dict(queue.site(site), scratch_lifetime="allocation")
    daemon = start(sites={"test": site})
    daemon.handler.submit(TINY | {"request": "r1", "retries": 2})
    daemon.round()
    aid = task(daemon)["attempt"]
    gate = Site(site)
    folder = gate.folder(aid)
    work = Path(site["scratch"]) / aid

    def lost_marker(path, value):
        if path == folder / "transfer":
            raise OSError("unavailable transfer storage")
        publish(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(worker, "publish", lost_marker)
        with pytest.raises(OSError, match="transfer storage"):
            gate.work(aid)
    assert not (folder / "transfer").exists() and (work / "result.json").is_file()
    daemon.round()
    assert task(daemon)["status"] == "STAGED" and (folder / "staged.json").is_file()
    daemon.store.close()
    shutil.rmtree(work)
    # Accounting still has the original PENDING record when the daemon returns.
    daemon = start(sites={"test": site})
    daemon.round()
    waiting = task(daemon)
    assert (waiting["status"], waiting["attempts"], waiting["remaining"]) == (
        "STAGED",
        1,
        2,
    )
    assert not (folder / "failed.json").exists()
    queue.set(300, "FAILED")
    daemon.round()
    after = task(daemon)
    assert (after["status"], after["attempts"], after["remaining"]) == (
        "NEEDS_ATTENTION",
        1,
        2,
    )
    assert after["reason"] == "missing collector report"
    assert folders(site) == [aid] and not read(folder / "failed.json")["retryable"]
    assert len(queue.calls("sbatch")) == 1 and queue.calls("scancel") == []
    assert queue.calls("sacct") == ["-X -n -P -o JobIDRaw,JobName,State -j 300"] * 3
    assert queue.calls("squeue") == [f"--noheader --name=pc-{aid} --format=%i|%j|%T"]


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        ("corrupt", "database"),
        ("column", "column"),
        ("plan", "invocation.plan"),
        ("result.json", "result.json"),
        ("collector.json", "collector.json"),
    ],
)
def test_bad_collector_content_frees_the_site_without_retry(
    station, lab, tmp_path, monkeypatch, damage, reason
):
    if damage == "collector.json":
        from test_models import with_models

        with_models(lab, tmp_path)
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    aid = task(daemon)["attempt"]
    gate = Site(site)
    work = Path(site["scratch"]) / aid
    if damage.endswith(".json"):
        work.mkdir(parents=True)
        (work / damage).write_text("{")
    else:
        collect = worker.collect

        def malformed(*args):
            code = collect(*args)
            path = work / "perfdb.sqlite"
            if damage == "corrupt":
                path.write_bytes(b"not a database" * 20)
            else:
                with closing(sqlite3.connect(path)) as db:
                    db.execute(
                        "alter table run drop column ended_at"
                        if damage == "column"
                        else "update invocation set plan='[]'"
                    )
                    db.commit()
            return code

        monkeypatch.setattr(worker, "collect", malformed)
        gate.work(aid)
    for _ in range(3):
        daemon.round()
    item = task(daemon)
    assert (item["status"], item["attempts"], item["remaining"]) == (
        "NEEDS_ATTENTION",
        1,
        1,
    )
    assert daemon.handler.status("r1")["status"] == "NEEDS_ATTENTION"
    assert reason in item["reason"] and not live_attempts(daemon)
    assert read(gate.folder(aid) / "failed.json")["retryable"] is False


@pytest.mark.parametrize(
    "code",
    [
        sqlite3.SQLITE_BUSY,
        sqlite3.SQLITE_LOCKED,
        sqlite3.SQLITE_IOERR_READ,
        sqlite3.SQLITE_CANTOPEN,
        sqlite3.SQLITE_NOMEM,
        None,
    ],
)
def test_sqlite_storage_outage_recovers_without_remeasurement(
    station, monkeypatch, code
):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    aid = task(daemon)["attempt"]
    gate = Site(site)
    connect = sqlite3.connect

    def unavailable(path, *args, **kwargs):
        if str(path).endswith("perfdb.sqlite?mode=ro"):
            if code is None:
                raise MemoryError
            error = sqlite3.DatabaseError("temporary failure")
            error.sqlite_errorcode = code
            raise error
        return connect(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", unavailable)
        assert gate.work(aid)["state"] == "STAGED"
        daemon.round()
        daemon.round()
        assert task(daemon)["status"] == "STAGED"
        assert not (gate.folder(aid) / "failed.json").exists()
    monkeypatch.setattr(
        worker, "collect", lambda *a: pytest.fail("repeated measurement")
    )
    daemon.round()
    assert daemon.handler.status("r1")["status"] == "READY"
    assert task(daemon)["attempts"] == task(daemon)["remaining"] == 1
