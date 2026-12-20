"""Operator actions of the Collection Daemon: retry, reroute and cancel.

The Request Handler only registers an action. The main loop carries it out.
A job that a site may hold is given up only on that site's own word, and an
attempt that never left the Daemon needs nobody's word. Every action here is also given twice.
"""

import fcntl
import json
import sys
import time
from pathlib import Path

import pytest
from collection_agent.site import Site
from collection_daemon import reconciler
from collection_shared.common import digest
from conftest import container_site, executable, fake_runtime
from test_daemon_faults import (
    TINY,
    Slurm,
    add_parts,
    as_operator,
    fail,
    folders,
    live_attempts,
    rows,
    second_site,
    site_calls,
    task,
    unreachable,
)


def failed(daemon, site, **submission):
    """A request whose only task has used its budget and waits for a person."""
    daemon.handler.submit(TINY | {"request": "r1", "retries": 0} | submission)
    daemon.round()
    attempt = task(daemon)["attempt"]
    fail(site, attempt)
    daemon.round()
    assert daemon.handler.status("r1")["status"] == "NEEDS_ATTENTION"
    return attempt


# -- retry -----------------------------------------------------------------


def test_retry_must_name_the_latest_failed_attempt(station):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    first = task(daemon)["attempt"]
    with pytest.raises(ValueError, match="ineligible"):
        daemon.handler.retry("r1", "gemm", first, "node2")
    fail(site, first)
    daemon.round()
    daemon.round()
    last = task(daemon)["attempt"]
    fail(site, last)
    daemon.round()
    for stale in (first, "", "0" * 32):
        with pytest.raises(ValueError, match="obsolete"):
            daemon.handler.retry("r1", "gemm", stale, "node2")
    with pytest.raises(ValueError, match="unknown task"):
        daemon.handler.retry("r1", "other", last, "node2")
    with pytest.raises(ValueError, match="unknown request"):
        daemon.handler.retry("r9", "gemm", last, "node2")
    assert task(daemon)["attempts"] == 2
    daemon.handler.retry("r1", "gemm", last, "node2")
    daemon.round()
    again = task(daemon)
    assert (again["status"], again["attempts"], again["node"]) == ("QUEUED", 3, "node2")


def test_retry_needs_a_new_node_or_another_approved_site(station, tmp_path):
    start, site, *_ = station
    host = second_site(site, tmp_path)
    daemon = start(
        sites={"test": site, "host": host, "denied": host},
        profiles={"tiny": {"sites": ["test", "host"]}},
    )
    attempt = failed(daemon, site, node="node1")
    with pytest.raises(ValueError, match="replacement site or node"):
        daemon.handler.retry("r1", "gemm", attempt)
    with pytest.raises(ValueError, match="replacement site or node"):
        daemon.handler.retry("r1", "gemm", attempt, site="test")
    with pytest.raises(ValueError, match="unapproved node"):
        daemon.handler.retry("r1", "gemm", attempt, "node9")
    with pytest.raises(ValueError, match="unapproved site"):
        daemon.handler.retry("r1", "gemm", attempt, site="denied")
    with pytest.raises(ValueError):
        daemon.handler.retry("r1", "gemm", attempt, site="nowhere")
    assert task(daemon)["status"] == "NEEDS_ATTENTION" and task(daemon)["attempts"] == 1
    # Another site needs no node. The scheduler there chooses one.
    answer = daemon.handler.retry("r1", "gemm", attempt, site="host")
    assert answer["status"] == "ACTIVE"
    daemon.round()
    moved = task(daemon)
    assert (moved["status"], moved["site"], moved["node"]) == ("QUEUED", "host", "")
    assert folders(host) == [moved["attempt"]] and folders(site) == [attempt]
    intents = [
        json.loads(intent)
        for (intent,) in rows(daemon, "SELECT intent FROM attempts ORDER BY rowid")
    ]
    assert intents[0]["execution"] == intents[1]["execution"]


def test_retry_runs_only_the_failed_task(station):
    start, site, rev, _ = station
    add_parts(site, rev, "second")
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1", "retries": 0})
    daemon.round()
    broken, healthy = task(daemon), task(daemon, name="second")
    fail(site, broken["attempt"])
    Site(site).work(healthy["attempt"])
    daemon.round()
    assert daemon.handler.status("r1")["status"] == "NEEDS_ATTENTION"
    kept = task(daemon, name="second")
    assert kept["status"] == "ACCEPTED"
    with pytest.raises(ValueError, match="ineligible"):
        daemon.handler.retry("r1", "second", healthy["attempt"], "node2")
    daemon.handler.retry("r1", "gemm", broken["attempt"], "node2")
    assert daemon.handler.status("r1")["status"] == "ACTIVE"
    daemon.round()
    retried = task(daemon)
    assert (retried["status"], retried["attempts"]) == ("QUEUED", 2)
    assert task(daemon, name="second") == kept
    Site(site).work(retried["attempt"])
    daemon.round()
    assert daemon.handler.status("r1")["status"] == "READY"
    # Three attempts in all: the accepted task was measured exactly once.
    assert len(folders(site)) == 3


def test_retry_given_twice_starts_one_attempt(station):
    start, site, *_ = station
    daemon = start()
    attempt = failed(daemon, site)
    daemon.handler.retry("r1", "gemm", attempt, "node2")
    with pytest.raises(ValueError, match="ineligible"):
        daemon.handler.retry("r1", "gemm", attempt, "node2")
    daemon.round()
    with pytest.raises(ValueError, match="ineligible"):
        daemon.handler.retry("r1", "gemm", attempt, "node1")
    daemon.round()
    again = task(daemon)
    assert (again["status"], again["attempts"], again["node"]) == ("QUEUED", 2, "node2")
    assert len(folders(site)) == 2


def test_retry_is_refused_once_the_request_is_cancelled(station):
    start, site, *_ = station
    daemon = start()
    attempt = failed(daemon, site)
    daemon.handler.cancel("r1")
    with pytest.raises(ValueError, match="ineligible"):
        daemon.handler.retry("r1", "gemm", attempt, "node2")
    daemon.round()
    assert folders(site) == [attempt]


# -- reroute ---------------------------------------------------------------


def test_task_that_waits_for_a_slot_simply_moves(station, tmp_path):
    start, site, *_ = station
    host = second_site(site, tmp_path)
    daemon = start(sites={"test": dict(site, max_in_flight=1), "host": host})
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.handler.submit(TINY | {"request": "r2"})
    daemon.round()
    kept = task(daemon, "r1")
    waiting = task(daemon, "r2")
    assert kept["status"] == "QUEUED"
    assert (waiting["status"], waiting["attempts"]) == ("PENDING", 0)
    answer = daemon.handler.reroute("r2", "host")
    assert (answer["registered"], answer["unchanged"]) == (["gemm"], [])
    daemon.round()
    moved = task(daemon, "r2")
    assert (moved["status"], moved["site"], moved["attempts"]) == ("QUEUED", "host", 1)
    assert moved["reroute"] is None
    assert folders(host) == [moved["attempt"]] and folders(site) == [kept["attempt"]]
    assert task(daemon, "r1") == kept


def test_task_that_waits_for_the_slot_of_a_direct_host_can_move(
    station, tmp_path, monkeypatch
):
    start, site, *_ = station
    container_site(site)
    fake_runtime(tmp_path, monkeypatch)
    host = second_site(site, tmp_path)
    go, settings, worker = (tmp_path / n for n in ("go", "direct.json", "worker"))
    direct = dict(
        site,
        backend="direct",
        worker=str(worker),
        gpu_count=4,
        isolated=True,
        direct_node="node1",
    )
    settings.write_text(json.dumps(direct))
    # The worker of the first task keeps the host's only slot until it is let go.
    executable(
        worker,
        f"while [ ! -f {go} ]; do sleep 0.02; done\n"
        f'exec {sys.executable} -m collection_agent work {settings} "$1"',
    )
    daemon = start(sites={"test": direct, "host": host})
    try:
        daemon.handler.submit(TINY | {"request": "r1"})
        daemon.round()
        assert task(daemon, "r1")["status"] == "RUNNING"
        daemon.handler.submit(TINY | {"request": "r2"})
        daemon.round()
        waiting = task(daemon, "r2")
        assert waiting["status"] == "WAITING_FOR_SLOT"
        claim = Site(direct).folder(waiting["attempt"]) / "claimed"
        assert not claim.exists()
        # It has not started and no scheduler holds it. It can simply go.
        assert daemon.handler.reroute("r2", "host")["registered"] == ["gemm"]
        for _ in range(3):
            daemon.round()
            assert len(live_attempts(daemon, "r2").get("gemm", [])) <= 1
        moved = task(daemon, "r2")
        assert (moved["status"], moved["site"]) == ("QUEUED", "host")
        assert moved["remaining"] == 1 and not claim.exists()
        assert task(daemon, "r1")["status"] == "RUNNING"
    finally:
        go.touch()
        # Leave only when the detached worker has let go of the host.
        with (Path(direct["root"]) / "slot.lock").open("a") as slot:
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                try:
                    fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(0.02)


def test_queued_job_is_cancelled_and_moves_only_after_the_site_confirms(
    station, tmp_path, monkeypatch
):
    start, site, *_ = station
    container_site(site)
    host = second_site(site, tmp_path)
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = queue.site(site)
    daemon = start(sites={"test": site, "host": host})
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    first = task(daemon)
    assert (first["status"], first["job"]) == ("QUEUED", "300")
    queue.hold("scancel.hold")
    answer = daemon.handler.reroute("r1", "host")
    assert answer["registered"] == ["gemm"]
    for _ in range(3):
        daemon.round()
        # The scheduler has not confirmed yet, so nothing may start elsewhere.
        waiting = task(daemon)
        assert (waiting["site"], waiting["attempts"]) == ("test", 1)
        assert waiting["reroute"] == "host" and folders(host) == []
        assert live_attempts(daemon) == {"gemm": ["test"]}
    assert queue.calls("scancel") == ["300"]
    queue.set(300, "CANCELLED")
    daemon.round()
    assert live_attempts(daemon) == {} and folders(host) == []
    daemon.round()
    moved = task(daemon)
    assert (moved["status"], moved["site"], moved["attempts"]) == ("QUEUED", "host", 2)
    # A cancellation the operator asked for is not a failed measurement.
    assert moved["remaining"] == 1 and moved["reroute"] is None
    assert live_attempts(daemon) == {"gemm": ["host"]}
    assert folders(host) == [moved["attempt"]]
    assert len(queue.calls("sbatch")) == 1 and queue.calls("scancel") == ["300"]
    Site(host).work(moved["attempt"])
    daemon.round()
    assert daemon.handler.status("r1")["status"] == "READY"


@pytest.mark.parametrize("seen_running", [True, False])
def test_running_job_stays_where_it_is(station, tmp_path, monkeypatch, seen_running):
    start, site, *_ = station
    container_site(site)
    host = second_site(site, tmp_path)
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = queue.site(site)
    daemon = start(sites={"test": site, "host": host})
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    queue.set(300, "RUNNING")
    if seen_running:
        daemon.round()
    answer = daemon.handler.reroute("r1", "host")
    # A job that started before the Daemon noticed is found running in time.
    assert answer["unchanged" if seen_running else "registered"] == ["gemm"]
    for _ in range(3):
        daemon.round()
    running = task(daemon)
    assert (running["status"], running["site"], running["attempts"]) == (
        "RUNNING",
        "test",
        1,
    )
    assert running["reroute"] is None
    assert queue.calls("scancel") == [] and folders(host) == []
    Site(site).work(running["attempt"])
    daemon.round()
    assert daemon.handler.status("r1")["status"] == "READY"
    assert folders(host) == []


def test_task_stays_while_its_original_site_cannot_confirm(
    station, tmp_path, monkeypatch
):
    start, site, *_ = station
    container_site(site)
    host = second_site(site, tmp_path)
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = queue.site(site)
    daemon = start(sites={"test": site, "host": host})
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    first = task(daemon)["attempt"]
    with site_calls(monkeypatch, unreachable(site)):
        assert daemon.handler.reroute("r1", "host")["registered"] == ["gemm"]
        for _ in range(4):
            daemon.round()
            kept = task(daemon)
            assert (kept["site"], kept["attempt"], kept["attempts"]) == (
                "test",
                first,
                1,
            )
            assert kept["reroute"] == "host" and folders(host) == []
            assert live_attempts(daemon) == {"gemm": ["test"]}
    assert queue.calls("scancel") == []
    # The connection is back. Now the job can be cancelled and the task moves.
    daemon.round()
    assert queue.calls("scancel") == ["300"] and folders(host) == []
    daemon.round()
    daemon.round()
    moved = task(daemon)
    assert (moved["status"], moved["site"], moved["remaining"]) == ("QUEUED", "host", 1)
    assert live_attempts(daemon) == {"gemm": ["host"]}
    assert len(queue.calls("sbatch")) == 1


def lost_on_the_way(site):
    """A fault for `site_calls`: a submission leaves the Daemon and gets no answer."""

    def fault(client, action, payload):
        if client.config["root"] == site["root"] and action == "submit":
            raise TimeoutError("no answer to the submission")

    return fault


def test_attempt_that_never_left_the_daemon_moves_once_its_site_answers(
    station, tmp_path, monkeypatch
):
    start, site, *_ = station
    host = second_site(site, tmp_path)
    daemon = start(sites={"test": site, "host": host})
    daemon.handler.submit(TINY | {"request": "r1"})
    with site_calls(monkeypatch, unreachable(site, actions={"observe", "submit"})):
        daemon.round()
        unsent = task(daemon)
        assert (unsent["status"], unsent["site"]) == ("UNKNOWN", "test")
        assert daemon.handler.reroute("r1", "host")["registered"] == ["gemm"]
    # The site answers: it never saw the attempt. Nothing is left to cancel.
    with site_calls(monkeypatch) as seen:
        daemon.round()
        daemon.round()
    assert "submit" not in [a for a, attempt in seen if attempt == unsent["attempt"]]
    moved = task(daemon)
    assert (moved["status"], moved["site"], moved["attempts"]) == ("QUEUED", "host", 2)
    assert moved["remaining"] == 1
    assert folders(site) == [] and folders(host) == [moved["attempt"]]
    assert live_attempts(daemon) == {"gemm": ["host"]}


def test_attempt_that_never_left_the_daemon_moves_while_its_site_is_unreachable(
    station, tmp_path, monkeypatch
):
    start, site, *_ = station
    host = second_site(site, tmp_path)
    daemon = start(sites={"test": site, "host": host})
    daemon.handler.submit(TINY | {"request": "r1"})
    with site_calls(monkeypatch, unreachable(site, actions={"observe", "submit"})):
        daemon.round()
        unsent = task(daemon)
        assert (unsent["status"], unsent["site"]) == ("UNKNOWN", "test")
        assert daemon.handler.reroute("r1", "host")["registered"] == ["gemm"]
        # Nothing was ever sent, so there is nothing the silent site could
        # still run. The task need not wait for it.
        for _ in range(2):
            daemon.round()
        moved = task(daemon)
        assert (moved["status"], moved["site"]) == ("QUEUED", "host")
        assert (moved["attempts"], moved["remaining"]) == (2, 1)
    assert folders(site) == [] and folders(host) == [moved["attempt"]]
    assert live_attempts(daemon) == {"gemm": ["host"]}


def test_submission_without_an_answer_is_completed_and_cancelled_before_a_move(
    station, tmp_path, monkeypatch
):
    start, site, *_ = station
    container_site(site)
    host = second_site(site, tmp_path)
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = queue.site(site)
    daemon = start(sites={"test": site, "host": host})
    daemon.handler.submit(TINY | {"request": "r1"})
    with site_calls(monkeypatch, lost_on_the_way(site)):
        daemon.round()
    sent = task(daemon)
    assert (sent["status"], sent["job"]) == ("UNKNOWN", None)
    assert daemon.handler.reroute("r1", "host")["registered"] == ["gemm"]
    # The site shows no claim, but the submission may still be on its way. Only
    # the site's own word that this attempt ended lets the task go elsewhere.
    daemon.round()
    claimed = task(daemon)
    assert (claimed["attempt"], claimed["site"]) == (sent["attempt"], "test")
    assert folders(site) == [sent["attempt"]] and folders(host) == []
    assert live_attempts(daemon) == {"gemm": ["test"]}
    for _ in range(3):
        daemon.round()
        assert len(live_attempts(daemon).get("gemm", [])) <= 1
    moved = task(daemon)
    assert (moved["status"], moved["site"], moved["attempts"]) == ("QUEUED", "host", 2)
    assert moved["remaining"] == 1
    assert len(queue.calls("sbatch")) == 1 and queue.calls("scancel") == ["300"]


@pytest.mark.parametrize("began", [False, True])
def test_reroute_back_to_where_the_task_is_takes_the_move_back(
    station, tmp_path, monkeypatch, began
):
    start, site, *_ = station
    container_site(site)
    host = second_site(site, tmp_path)
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = queue.site(site)
    daemon = start(sites={"test": site, "host": host})
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    first = task(daemon)
    assert daemon.handler.reroute("r1", "host")["registered"] == ["gemm"]
    if began:
        # The queued job is already being cancelled for the move.
        daemon.round()
        assert queue.calls("scancel") == ["300"]
    assert daemon.handler.reroute("r1", "test")["registered"] == ["gemm"]
    for _ in range(4):
        daemon.round()
        assert len(live_attempts(daemon).get("gemm", [])) <= 1
    stayed = task(daemon)
    assert (stayed["status"], stayed["site"], stayed["reroute"]) == (
        "QUEUED",
        "test",
        None,
    )
    assert stayed["remaining"] == 1 and folders(host) == []
    if began:
        # Its job was gone already, so it queues again where it was.
        assert (stayed["attempts"], stayed["job"]) == (2, "301")
    else:
        assert stayed == first and queue.calls("scancel") == []


def test_reroute_given_twice_changes_nothing_more(station, tmp_path, monkeypatch):
    start, site, *_ = station
    container_site(site)
    host = second_site(site, tmp_path)
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = queue.site(site)
    daemon = start(sites={"test": site, "host": host})
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()

    def reroute():
        """The same command again. It may or may not have anything left to note."""
        answer = daemon.handler.reroute("r1", "host")
        assert sorted(answer["registered"] + answer["unchanged"]) == ["gemm"]
        return answer

    assert reroute()["registered"] == ["gemm"]
    reroute()
    daemon.round()
    reroute()
    daemon.round()
    daemon.round()
    moved = task(daemon)
    assert (moved["status"], moved["site"], moved["attempts"]) == ("QUEUED", "host", 2)
    for _ in range(2):
        assert reroute()["unchanged"] == ["gemm"]
        daemon.round()
    assert task(daemon) == moved
    assert queue.calls("scancel") == ["300"] and len(folders(host)) == 1
    assert live_attempts(daemon) == {"gemm": ["host"]}


def test_move_changed_during_the_cancellation_costs_no_retry(
    station, tmp_path, monkeypatch
):
    start, site, *_ = station
    container_site(site)
    host, spare = (second_site(site, tmp_path, alias) for alias in ("host", "spare"))
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = queue.site(site)
    daemon = start(sites={"test": site, "host": host, "spare": spare})
    daemon.handler.submit(TINY | {"request": "r1", "retries": 0})
    daemon.round()
    daemon.handler.reroute("r1", "host")
    changed = []

    def operator(client, action, payload, reply):
        if action == "cancel":
            # The scheduler has cancelled the job. Before the main loop can note
            # that, the operator names another destination for the same task.
            changed.append(as_operator(daemon, "reroute", "r1", "spare"))
        return reply

    with site_calls(monkeypatch, answer=operator):
        daemon.round()
    assert queue.calls("scancel") == ["300"]
    assert [answer["registered"] for answer in changed] == [["gemm"]]
    for _ in range(3):
        daemon.round()
    moved = task(daemon)
    # The Daemon cancelled this job itself in order to move the task. That is
    # no failed measurement, so the task moves although it has no retry left.
    assert (moved["status"], moved["site"]) == ("QUEUED", "spare")
    assert (moved["remaining"], moved["attempts"]) == (0, 2)
    assert daemon.handler.status("r1")["status"] == "ACTIVE"
    assert queue.calls("scancel") == ["300"] and folders(host) == []
    assert live_attempts(daemon) == {"gemm": ["spare"]}


def test_reroute_is_refused_for_unapproved_sites_and_finished_requests(
    station, tmp_path
):
    start, site, *_ = station
    host = second_site(site, tmp_path)
    daemon = start(
        sites={"test": site, "host": host, "denied": host},
        profiles={"tiny": {"sites": ["test", "host"]}},
    )
    daemon.handler.submit(TINY | {"request": "r1"})
    with pytest.raises(ValueError, match="not active"):
        daemon.handler.reroute("r1", "host")
    daemon.round()
    attempt = task(daemon)["attempt"]
    with pytest.raises(ValueError, match="unapproved site"):
        daemon.handler.reroute("r1", "denied")
    with pytest.raises(ValueError):
        daemon.handler.reroute("r1", "nowhere")
    with pytest.raises(ValueError, match="unknown task"):
        daemon.handler.reroute("r1", "host", ["other"])
    with pytest.raises(ValueError, match="unknown request"):
        daemon.handler.reroute("r9", "host")
    # Already there: nothing to move.
    assert daemon.handler.reroute("r1", "test")["unchanged"] == ["gemm"]
    Site(site).work(attempt)
    daemon.round()
    with pytest.raises(ValueError, match="not active"):
        daemon.handler.reroute("r1", "host")
    assert folders(host) == [] and task(daemon)["attempts"] == 1


def test_only_the_named_tasks_move(station, tmp_path):
    start, site, rev, _ = station
    add_parts(site, rev, "second")
    host = second_site(site, tmp_path)
    daemon = start(sites={"test": dict(site, max_in_flight=1), "host": host})
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    assert task(daemon, name="second")["status"] == "PENDING"
    answer = daemon.handler.reroute("r1", "host", ["second"])
    assert answer["registered"] == ["second"]
    daemon.round()
    assert (
        task(daemon)["site"] == "test" and task(daemon, name="second")["site"] == "host"
    )
    assert len(folders(site)) == len(folders(host)) == 1


def test_tasks_can_move_to_a_site_added_after_admission(station, tmp_path):
    start, site, *_ = station
    host = second_site(site, tmp_path)
    busy = dict(site, max_in_flight=1)
    daemon = start(sites={"test": busy})
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.handler.submit(TINY | {"request": "r2"})
    daemon.round()
    assert task(daemon, "r2")["status"] == "PENDING"
    daemon.store.close()
    # More compute arrives: the administrator adds a site and restarts.
    daemon = start(sites={"test": busy, "host": host})
    answer = daemon.handler.reroute("r2", "host")
    assert answer["registered"] == ["gemm"]
    daemon.round()
    moved = task(daemon, "r2")
    assert (moved["status"], moved["site"]) == ("QUEUED", "host")
    assert folders(host) == [moved["attempt"]]


# -- cancel ----------------------------------------------------------------


@pytest.mark.parametrize("state", ["PENDING", "RUNNING"])
def test_cancelled_attempt_is_stopped_and_not_retried(
    station, tmp_path, monkeypatch, state
):
    start, site, *_ = station
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = queue.site(site)
    daemon = start(sites={"test": site})
    daemon.handler.submit(TINY | {"request": "r1", "retries": 2})
    daemon.round()
    queue.set(300, state)
    daemon.round()
    attempt = task(daemon)["attempt"]
    for _ in range(2):
        daemon.handler.cancel("r1", "gemm", attempt)
    assert queue.calls("scancel") == []
    for _ in range(4):
        daemon.round()
    stopped = task(daemon)
    assert (stopped["status"], stopped["attempts"], stopped["remaining"]) == (
        "NEEDS_ATTENTION",
        1,
        2,
    )
    assert "CANCELLED" in stopped["reason"]
    assert daemon.handler.status("r1")["status"] == "NEEDS_ATTENTION"
    assert queue.calls("scancel") == ["300"] and len(queue.calls("sbatch")) == 1
    # A person decides what happens to the task next.
    daemon.handler.retry("r1", "gemm", attempt, "node2")
    daemon.round()
    assert task(daemon)["status"] == "QUEUED" and task(daemon)["remaining"] == 2


@pytest.mark.parametrize("began", [False, True])
def test_cancelling_an_attempt_outranks_a_move_asked_for_earlier(
    station, tmp_path, monkeypatch, began
):
    start, site, *_ = station
    container_site(site)
    host = second_site(site, tmp_path)
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = queue.site(site)
    daemon = start(sites={"test": site, "host": host})
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    attempt = task(daemon)["attempt"]
    queue.hold("scancel.hold")
    assert daemon.handler.reroute("r1", "host")["registered"] == ["gemm"]
    if began:
        # The move has asked the scheduler to cancel. The site has not confirmed.
        daemon.round()
        assert queue.calls("scancel") == ["300"]
    daemon.handler.cancel("r1", "gemm", attempt)
    queue.hold("scancel.hold", False)
    if began:
        # The scheduler now confirms the cancellation it was asked for earlier.
        queue.set(300, "CANCELLED")
    for _ in range(4):
        daemon.round()
    stopped = task(daemon)
    # A cancelled attempt is never followed by another one on its own.
    assert (stopped["status"], stopped["site"], stopped["attempts"]) == (
        "NEEDS_ATTENTION",
        "test",
        1,
    )
    assert stopped["reroute"] is None and stopped["remaining"] == 1
    assert queue.calls("scancel") == ["300"] and folders(host) == []


def test_cancel_must_name_the_task_s_active_attempt(station, tmp_path, monkeypatch):
    start, site, *_ = station
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = queue.site(site)
    daemon = start(sites={"test": site})
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    attempt = task(daemon)["attempt"]
    for wrong in ("0" * 32, "", None):
        with pytest.raises(ValueError, match="no matching active receipt"):
            daemon.handler.cancel("r1", "gemm", wrong)
    with pytest.raises(ValueError, match="unknown task"):
        daemon.handler.cancel("r1", "other", attempt)
    Site(site).work(attempt)
    daemon.round()
    with pytest.raises(ValueError):
        daemon.handler.cancel("r1", "gemm", attempt)
    assert queue.calls("scancel") == []
    assert daemon.handler.status("r1")["status"] == "READY"


def test_cancelling_an_attempt_again_after_it_stopped_changes_nothing(
    station, tmp_path, monkeypatch
):
    start, site, *_ = station
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = queue.site(site)
    daemon = start(sites={"test": site})
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    attempt = task(daemon)["attempt"]
    daemon.handler.cancel("r1", "gemm", attempt)
    daemon.round()
    daemon.round()
    stopped = daemon.handler.status("r1")
    assert task(daemon)["status"] == "NEEDS_ATTENTION"
    # The same command once more, for example from a re-run job.
    daemon.handler.cancel("r1", "gemm", attempt)
    daemon.round()
    assert daemon.handler.status("r1") == stopped
    assert queue.calls("scancel") == ["300"]


def test_cancelled_request_stops_dispatch_and_site_jobs_and_keeps_results(
    station, tmp_path, monkeypatch
):
    start, site, rev, _ = station
    add_parts(site, rev, "second", "third")
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = dict(queue.site(site), max_in_flight=2)
    daemon = start(sites={"test": site})
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    done, active, waiting = (task(daemon, name=n) for n in ("gemm", "second", "third"))
    assert (done["job"], active["job"], waiting["status"]) == ("300", "301", "PENDING")
    Site(site).work(done["attempt"])
    queue.set(301, "RUNNING")
    daemon.round()
    assert task(daemon)["status"] == "ACCEPTED"
    assert task(daemon, name="second")["status"] == "RUNNING"
    assert task(daemon, name="third")["status"] == "PENDING"
    accepted = daemon.paths.task("r1", "gemm")
    kept = digest(accepted)
    for _ in range(2):
        answer = daemon.handler.cancel("r1")
        assert answer == dict(request="r1", status="CANCELLED")
    for _ in range(4):
        daemon.round()
    status = daemon.handler.status("r1")
    assert status["status"] == "CANCELLED"
    assert {t["task"]: t["status"] for t in status["tasks"]} == dict(
        gemm="ACCEPTED", second="CANCELLED", third="CANCELLED"
    )
    # Nothing new was submitted, the running job was withdrawn exactly once,
    # and the result that was already accepted is still there.
    assert len(queue.calls("sbatch")) == 2 and queue.calls("scancel") == ["301"]
    assert task(daemon, name="third")["attempts"] == 0
    assert digest(accepted) == kept and live_attempts(daemon) == {}
    assert daemon.handler.cancel("r1") == dict(request="r1", status="CANCELLED")
    daemon.round()
    assert queue.calls("scancel") == ["301"]
    with pytest.raises(ValueError):
        daemon.handler.manifest("r1")


def test_request_cancelled_before_planning_never_reaches_a_site(station, monkeypatch):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    assert daemon.handler.cancel("r1")["status"] == "CANCELLED"
    with site_calls(monkeypatch) as seen:
        for _ in range(2):
            daemon.round()
    assert seen == [] and folders(site) == []
    status = daemon.handler.status("r1")
    assert (status["status"], status["tasks"]) == ("CANCELLED", [])
    with pytest.raises(ValueError, match="unknown request"):
        daemon.handler.cancel("r9")


def test_attempt_that_never_left_the_daemon_ends_once_its_site_answers(
    station, monkeypatch
):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    with site_calls(monkeypatch, unreachable(site, actions={"observe", "submit"})):
        daemon.round()
        assert task(daemon)["status"] == "UNKNOWN"
        daemon.handler.cancel("r1")
    with site_calls(monkeypatch) as seen:
        for _ in range(2):
            daemon.round()
    assert "submit" not in [action for action, _ in seen]
    assert task(daemon)["status"] == "CANCELLED" and folders(site) == []
    assert live_attempts(daemon) == {}


def test_attempt_that_never_left_the_daemon_ends_while_its_site_is_unreachable(
    station, monkeypatch
):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    with site_calls(monkeypatch, unreachable(site, actions={"observe", "submit"})):
        daemon.round()
        assert task(daemon)["status"] == "UNKNOWN"
        daemon.handler.cancel("r1")
        daemon.round()
        # Nothing was sent. The cancelled request need not wait for the site.
        assert task(daemon)["status"] == "CANCELLED"
        assert live_attempts(daemon) == {}
    daemon.round()
    assert folders(site) == []


@pytest.mark.parametrize("arrives", [False, True])
def test_cancelled_request_sends_nothing_more_and_waits_out_a_lost_submission(
    station, tmp_path, monkeypatch, arrives
):
    start, site, *_ = station
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = queue.site(site)
    daemon = start(sites={"test": site})
    daemon.handler.submit(TINY | {"request": "r1"})
    with site_calls(monkeypatch, lost_on_the_way(site)):
        daemon.round()
    sent = task(daemon)
    assert (sent["status"], sent["job"]) == ("UNKNOWN", None)
    daemon.handler.cancel("r1")
    with site_calls(monkeypatch) as seen:
        for _ in range(3):
            daemon.round()
    # Nothing new is sent for a cancelled request. The attempt stays open,
    # because the submission that got no answer may still reach the site.
    assert "submit" not in [action for action, _ in seen]
    assert live_attempts(daemon) == {"gemm": ["test"]} and queue.calls("sbatch") == []
    if arrives:
        [(intent,)] = rows(daemon, "SELECT intent FROM attempts")
        assert Site(site).submit(json.loads(intent))["state"] == "QUEUED"
        for _ in range(3):
            daemon.round()
        assert queue.calls("scancel") == ["300"]
    else:
        # Long after any site call would have been cut off, it is given up.
        monkeypatch.setattr(reconciler, "QUIET", 0)
        daemon.round()
    assert task(daemon)["status"] == "CANCELLED" and live_attempts(daemon) == {}
    assert daemon.handler.status("r1")["status"] == "CANCELLED"
    assert len(queue.calls("sbatch")) == (1 if arrives else 0)


def test_request_with_its_result_cannot_be_cancelled(station):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    Site(site).work(task(daemon)["attempt"])
    daemon.round()
    with pytest.raises(ValueError, match="already has its result"):
        daemon.handler.cancel("r1")
    assert daemon.handler.status("r1")["status"] == "READY"


# -- an action registered while the main loop talks to a site --------------


def test_cancel_registered_during_a_site_call_is_not_overwritten(
    station, tmp_path, monkeypatch
):
    start, site, *_ = station
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = queue.site(site)
    daemon = start(sites={"test": site})
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    attempt = task(daemon)["attempt"]
    registered = []

    def operator(client, action, payload):
        if action == "observe" and not registered:
            # The main loop has read the attempt and now waits for the site.
            registered.append(as_operator(daemon, "cancel", "r1", "gemm", attempt))

    with site_calls(monkeypatch, operator):
        daemon.round()
    assert registered
    [(flags,)] = rows(daemon, "SELECT flags FROM attempts")
    assert json.loads(flags).get("cancel_requested") is True
    daemon.round()
    assert queue.calls("scancel") == ["300"]
    daemon.round()
    assert task(daemon)["status"] == "NEEDS_ATTENTION"
    assert task(daemon)["remaining"] == 1


def test_cancel_registered_during_the_first_submission_withdraws_the_job(
    station, tmp_path, monkeypatch
):
    start, site, *_ = station
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = queue.site(site)
    daemon = start(sites={"test": site})
    daemon.handler.submit(TINY | {"request": "r1"})
    answers = []

    def operator(client, action, payload):
        if action == "submit" and not answers:
            # The intent is on its way to the scheduler when the request ends.
            answers.append(as_operator(daemon, "cancel", "r1"))

    with site_calls(monkeypatch, operator):
        daemon.round()
    assert answers == [dict(request="r1", status="CANCELLED")]
    for _ in range(3):
        daemon.round()
    # The one job that did reach the scheduler is withdrawn, exactly once.
    assert len(queue.calls("sbatch")) == 1 and queue.calls("scancel") == ["300"]
    assert daemon.handler.status("r1")["status"] == "CANCELLED"
    assert task(daemon)["status"] == "CANCELLED" and live_attempts(daemon) == {}


def test_reroute_registered_during_the_first_submission_is_not_lost(
    station, tmp_path, monkeypatch
):
    start, site, *_ = station
    container_site(site)
    host = second_site(site, tmp_path)
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = queue.site(site)
    daemon = start(sites={"test": site, "host": host})
    daemon.handler.submit(TINY | {"request": "r1"})
    registered = []

    def operator(client, action, payload):
        if action == "submit" and not registered:
            # The intent is on its way to the scheduler when the operator acts.
            registered.append(as_operator(daemon, "reroute", "r1", "host"))

    with site_calls(monkeypatch, operator):
        daemon.round()
    assert registered[0]["registered"] == ["gemm"]
    assert len(queue.calls("sbatch")) == 1
    for _ in range(4):
        daemon.round()
        assert all(len(sites) == 1 for sites in live_attempts(daemon).values())
    moved = task(daemon)
    assert (moved["status"], moved["site"], moved["attempts"]) == ("QUEUED", "host", 2)
    # The job that did reach the scheduler was withdrawn first, exactly once.
    assert queue.calls("scancel") == ["300"] and len(queue.calls("sbatch")) == 1
    assert moved["remaining"] == 1
