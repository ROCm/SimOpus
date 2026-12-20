"""Queue B dispatch, cancellation confirmation, recovery and operator commands."""

import json
import time
from pathlib import Path

import pytest
from conftest import container_site, executable, fake_runtime
from perfctl.site import Site
from simopus_collection_daemon import client, reconciler
from simopus_collection_daemon.dashboard import read_snapshot
from test_daemon_delivery import cli, operating, serving
from test_daemon_faults import (
    TINY,
    Slurm,
    add_parts,
    as_operator,
    folders,
    live_attempts,
    rows,
    second_site,
    site_calls,
    task,
    unreachable,
)


def site_row(daemon, alias="test"):
    [row] = [r for r in daemon.handler.site_list()["sites"] if r["site"] == alias]
    return row


# -- pause and resume ------------------------------------------------------


def test_paused_site_keeps_its_work_and_gets_no_new_one(station):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    held = task(daemon, "r1")
    assert held["status"] == "QUEUED"
    for _ in range(2):
        answer = daemon.handler.pause("test")
        assert [(r["site"], r["paused"]) for r in answer["sites"]] == [("test", True)]
    # A paused site does not keep a new collection from being accepted.
    assert daemon.handler.submit(TINY | {"request": "r2"})["created"]
    for _ in range(3):
        daemon.round()
        waiting = task(daemon, "r2")
        assert (waiting["status"], waiting["attempts"]) == ("PENDING", 0)
    assert daemon.handler.status("r2")["status"] == "ACTIVE"
    assert daemon.handler.status("r2")["paused"] == ["test"]
    assert daemon.handler.status("r1")["paused"] == []
    assert folders(site) == [held["attempt"]]
    row = site_row(daemon)
    assert (row["in_flight"], row["queued"], row["since"] is not None) == (1, 1, True)
    # What the site held before the pause runs to its end and is collected.
    Site(site).work(held["attempt"])
    daemon.round()
    assert daemon.handler.status("r1")["status"] == "READY"
    assert task(daemon, "r2")["attempts"] == 0
    for _ in range(2):
        answer = daemon.handler.resume("test")
        assert [r["paused"] for r in answer["sites"]] == [False]
    daemon.round()
    started = task(daemon, "r2")
    assert (started["status"], started["attempts"], started["remaining"]) == (
        "QUEUED",
        1,
        1,
    )
    assert daemon.handler.status("r2")["paused"] == []


def test_pause_outlives_a_restart_of_the_daemon(station):
    start, site, *_ = station
    daemon = start()
    daemon.handler.pause("test")
    daemon.store.close()
    again = start()
    assert site_row(again)["paused"]
    again.handler.submit(TINY | {"request": "r1"})
    again.round()
    assert task(again)["status"] == "PENDING" and folders(site) == []


def test_only_a_configured_site_can_be_paused(station):
    start, *_ = station
    daemon = start()
    for alias in ("nowhere", "", "*", "a/b"):
        with pytest.raises(ValueError, match="unknown site"):
            daemon.handler.pause(alias)
        with pytest.raises(ValueError, match="unknown site"):
            daemon.handler.resume(alias)
    assert not site_row(daemon)["paused"]


def test_site_removed_while_paused_can_still_be_resumed(station, tmp_path):
    start, site, *_ = station
    host = second_site(site, tmp_path)
    daemon = start(sites={"test": site, "host": host})
    daemon.handler.pause("host")
    daemon.store.close()
    daemon = start()
    assert daemon.store.paused_sites().keys() == {"host"}
    daemon.handler.resume("host")
    assert daemon.store.paused_sites() == {}


def test_pause_takes_back_an_attempt_that_never_left_the_daemon(station):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.plan()
    [attempt] = daemon.dispatcher.step()
    # The intent is recorded. The pause lands before any site hears of it.
    daemon.handler.pause("test")
    daemon.round()
    waiting = task(daemon)
    assert (waiting["status"], waiting["attempts"], waiting["remaining"]) == (
        "PENDING",
        1,
        1,
    )
    assert folders(site) == [] and live_attempts(daemon) == {}
    [(status, error)] = rows(
        daemon, "SELECT status, error FROM attempts WHERE attempt_id=?", attempt["id"]
    )
    assert status == "CANCELLED" and "withdrawn" in error
    daemon.handler.resume("test")
    daemon.round()
    again = task(daemon)
    assert (again["status"], again["attempts"], again["remaining"]) == ("QUEUED", 2, 1)
    assert again["node"] == waiting["node"]


def test_pause_keeps_the_node_an_operator_chose(station):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1", "node": "node2"})
    daemon.plan()
    daemon.dispatcher.step()
    daemon.handler.pause("test")
    daemon.round()
    assert task(daemon)["status"] == "PENDING"
    daemon.handler.resume("test")
    daemon.round()
    again = task(daemon)
    assert (again["status"], again["node"], again["site"]) == (
        "QUEUED",
        "node2",
        "test",
    )


def test_paused_site_is_sent_no_submission_again(station, monkeypatch):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    with site_calls(monkeypatch, unreachable(site, actions=["submit"])) as seen:
        daemon.round()
    assert ("submit", task(daemon)["attempt"]) in seen
    daemon.handler.pause("test")
    with site_calls(monkeypatch) as seen:
        for _ in range(3):
            daemon.round()
    # The lost submission may still arrive, so the attempt is not given up yet.
    assert {action for action, _ in seen} == {"observe"}
    assert task(daemon)["attempts"] == 1 and live_attempts(daemon) == {"gemm": ["test"]}
    monkeypatch.setattr(reconciler, "QUIET", 0)
    daemon.round()
    assert task(daemon)["status"] == "PENDING" and live_attempts(daemon) == {}
    assert folders(site) == []
    daemon.handler.resume("test")
    daemon.round()
    again = task(daemon)
    assert (again["status"], again["attempts"], again["remaining"]) == ("QUEUED", 2, 1)


def test_late_claim_at_a_paused_site_goes_on(station, monkeypatch):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    with site_calls(monkeypatch, unreachable(site, actions=["submit"])):
        daemon.round()
    attempt = task(daemon)["attempt"]
    daemon.handler.pause("test")
    daemon.round()
    # The site had the work before the pause. Only its answer was late.
    daemon.reconciler.sites.client("test").call(
        "submit", daemon.store.get_attempt(attempt)["intent"]
    )
    daemon.round()
    assert task(daemon)["status"] == "QUEUED" and task(daemon)["attempts"] == 1
    Site(site).work(attempt)
    daemon.round()
    assert daemon.handler.status("r1")["status"] == "READY"


def test_only_the_paused_site_waits(station, tmp_path):
    start, site, *_ = station
    host = second_site(site, tmp_path)
    daemon = start(sites={"test": site, "host": host})
    daemon.handler.pause("test")
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.handler.submit(TINY | {"request": "r2", "site": "host"})
    daemon.round()
    assert task(daemon, "r1")["status"] == "PENDING"
    assert task(daemon, "r2")["status"] == "QUEUED"
    assert [r["queued"] for r in daemon.handler.site_list()["sites"]] == [1, 0]
    # A person can still send a waiting task somewhere else.
    daemon.handler.reroute("r1", "host")
    daemon.round()
    moved = task(daemon, "r1")
    assert (moved["status"], moved["site"]) == ("QUEUED", "host")


# -- abort -----------------------------------------------------------------


def test_global_pause_covers_new_sites_and_preserves_local_controls(station, tmp_path):
    start, site, *_ = station
    host = second_site(site, tmp_path)
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    before = task(daemon)
    for _ in range(2):
        assert daemon.handler.pause()["dispatch_paused"]
    daemon.store.close()
    daemon = start(sites={"test": site, "host": host})
    daemon.handler.submit(TINY | {"request": "r2", "site": "host"})
    daemon.handler.submit(TINY | {"request": "r3"})
    daemon.round()
    assert task(daemon) == before
    assert task(daemon, "r2")["status"] == task(daemon, "r3")["status"] == "PENDING"
    assert daemon.handler.status("r2")["paused"] == ["host"]
    assert all(s["paused"] for s in daemon.handler.site_list()["sites"])
    Site(site).work(before["attempt"])
    daemon.round()
    assert daemon.handler.status("r1")["status"] == "READY"
    daemon.handler.pause("host")
    daemon.store.set_excluded("test", ["node2"], True)
    daemon.handler.resume("test")
    assert site_row(daemon)["paused"]
    for _ in range(2):
        assert not daemon.handler.resume()["dispatch_paused"]
    assert site_row(daemon, "host")["paused"]
    assert ("test", "node2") in daemon.store.excluded_nodes()
    daemon.handler.resume("host")
    daemon.round()
    assert task(daemon, "r2")["status"] == "QUEUED"


def test_abort_all_sites_waits_for_receipts_then_resumes_once(
    station, tmp_path, monkeypatch
):
    start, site, rev, _ = station
    add_parts(site, rev, "second")
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = queue.site(site)
    host = second_site(site, tmp_path)
    sites = {
        alias: dict(settings, max_in_flight=1, interval=3600)
        for alias, settings in [("test", site), ("host", host)]
    }
    daemon = start(sites=sites)
    daemon.handler.submit(TINY | {"request": "r1", "routes": {"second": "host"}})
    daemon.round()
    queue.set(301, "RUNNING")
    daemon.reconciler.swept.clear()
    daemon.round()
    assert [t["status"] for t in daemon.handler.status("r1")["tasks"]] == [
        "QUEUED",
        "RUNNING",
    ]
    queue.hold("scancel.hold")
    for _ in range(2):
        answer = daemon.handler.abort()
        assert answer["dispatch_paused"] and answer["aborting"] == {
            "test": 1,
            "host": 1,
        }
        assert all(s["paused"] for s in answer["sites"])
        daemon.round()
    assert sorted(queue.calls("scancel")) == ["300", "301"]
    assert daemon.handler.status("r1")["counts"] == {"ABORTING": 2}
    assert live_attempts(daemon) == {"gemm": ["test"], "second": ["host"]}
    daemon.store.close()
    daemon = start(sites=sites)
    daemon.handler.submit(TINY | {"request": "r2"})
    daemon.round()
    assert task(daemon, "r2")["attempts"] == 0
    queue.set(300, "CANCELLED")
    queue.set(301, "CANCELLED")
    daemon.round()
    assert daemon.handler.site_list()["aborting"] == {}
    assert live_attempts(daemon) == {}
    assert daemon.handler.status("r1")["status"] == "ACTIVE"
    assert daemon.handler.status("r1")["counts"] == {"ABORTED": 2}
    assert "Aborted" in client.summary(daemon.handler.status("r1"))
    assert {f["status"] for f in daemon.handler.failures()["failures"]} == {"ABORTED"}
    for item in daemon.handler.status("r1")["tasks"]:
        assert item["remaining"] == 1 and item["attempts"] == 1
        assert daemon.store.get_attempt(item["attempt"])["status"] == "ABORTED"
    daemon.handler.abort()
    for _ in range(2):
        daemon.handler.resume()
    assert daemon.handler.status("r1")["counts"] == {"PENDING": 2}
    daemon.round()
    assert daemon.handler.status("r1")["counts"] == {"QUEUED": 2}
    assert task(daemon, "r2")["status"] == "PENDING"  # original request has priority
    for item in daemon.handler.status("r1")["tasks"]:
        assert item["remaining"] == 1 and item["attempts"] == 2
        assert daemon.store.get_attempt(item["attempt"])["status"] == "QUEUED"
    assert len(queue.calls("sbatch")) == 4
    assert sorted(queue.calls("scancel")) == ["300", "301"]


def test_resume_before_confirmation_does_not_duplicate_a_job_or_spend_a_retry(
    station, tmp_path, monkeypatch
):
    start, site, *_ = station
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = queue.site(site)
    host = second_site(site, tmp_path)
    daemon = start(sites={"test": site, "host": host})
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    old = task(daemon)["attempt"]
    daemon.handler.reroute("r1", "host")
    queue.hold("scancel.hold")
    daemon.handler.abort()
    daemon.handler.resume()
    for _ in range(3):
        daemon.round()
    assert task(daemon)["status"] == "ABORTING" and task(daemon)["reroute"] is None
    assert queue.calls("scancel") == ["300"] and len(queue.calls("sbatch")) == 1
    daemon.store.close()
    daemon = start(sites={"test": site, "host": host})
    queue.set(300, "CANCELLED")
    daemon.round()
    daemon.round()
    current = task(daemon)
    assert current["status"] == "QUEUED" and current["attempts"] == 2
    assert current["site"] == "test" and current["remaining"] == 1
    assert len(queue.calls("sbatch")) == 2 and current["attempt"] != old
    assert daemon.store.get_attempt(old)["status"] == "ABORTED"


def test_abort_keeps_a_measurement_that_has_finished(station):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    attempt = task(daemon)["attempt"]
    Site(site).work(attempt)
    daemon.handler.abort()
    daemon.round()
    assert daemon.handler.status("r1")["status"] == "READY"
    assert task(daemon)["attempts"] == 1
    assert daemon.handler.site_list()["aborting"] == {}


@pytest.mark.parametrize("status", ["STAGED", "SEALED"])
def test_abort_leaves_completed_measurements_to_be_collected(station, status):
    start, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    attempt = daemon.store.get_attempt(task(daemon)["attempt"])
    found = daemon.store.get_task(attempt["task"])
    daemon.store.update_attempt(
        dict(attempt, status=status), dict(found, status=status)
    )
    assert daemon.handler.abort()["aborting"] == {}
    assert task(daemon)["status"] == status
    assert "cancel_requested" not in task_flags(daemon)


def test_abort_while_site_offline_remains_pending_even_after_resume(
    station, tmp_path, monkeypatch
):
    start, site, *_ = station
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = queue.site(site)
    daemon = start(sites={"test": site})
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    daemon.handler.abort()
    daemon.handler.resume()
    with site_calls(monkeypatch, unreachable(site)):
        for _ in range(3):
            daemon.round()
            assert live_attempts(daemon) == {"gemm": ["test"]}
            assert task(daemon)["status"] == "ABORTING"
    assert queue.calls("scancel") == []
    for _ in range(3):
        daemon.round()
    assert queue.calls("scancel") == ["300"] and len(queue.calls("sbatch")) == 2
    assert task(daemon)["status"] == "QUEUED" and task(daemon)["remaining"] == 1


@pytest.mark.parametrize("action", ["observe", "submit"])
def test_abort_registered_during_site_call_is_not_overwritten(
    station, tmp_path, monkeypatch, action
):
    start, site, *_ = station
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    daemon = start(sites={"test": queue.site(site)})
    daemon.handler.submit(TINY | {"request": "r1"})
    if action == "observe":
        daemon.round()
    done = []

    def during(client, op, payload):
        if op == action and not done:
            done.append(as_operator(daemon, "abort"))

    with site_calls(monkeypatch, during):
        daemon.round()
    assert done[0]["aborting"] == {"test": 1}
    for _ in range(3):
        daemon.round()
    assert queue.calls("scancel") == ["300"]
    assert task(daemon)["status"] == "ABORTED" and task(daemon)["remaining"] == 1


def test_abort_transaction_rolls_back_every_site_on_error(
    station, tmp_path, monkeypatch
):
    start, site, *_ = station
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    daemon = start(sites={"test": queue.site(site)})
    for request in ("r1", "r2"):
        daemon.handler.submit(TINY | {"request": request})
    daemon.round()
    update = daemon.store.update

    def interrupted(db, table, value):
        if table == "tasks" and value["request"] == "r2":
            raise RuntimeError("interrupted")
        update(db, table, value)

    with monkeypatch.context() as patch:
        patch.setattr(daemon.store, "update", interrupted)
        with pytest.raises(RuntimeError, match="interrupted"):
            daemon.handler.abort()
    assert not site_row(daemon)["paused"]
    for request in ("r1", "r2"):
        assert task(daemon, request)["status"] == "QUEUED"
        assert "cancel_requested" not in task_flags(daemon, request)


def test_abort_withdraws_direct_worker_and_slot_waiter(station, tmp_path, monkeypatch):
    start, site, *_ = station
    fake_runtime(tmp_path, monkeypatch)
    release = Path(__file__).resolve().parents[1]
    settings = tmp_path / "direct.json"
    worker = tmp_path / "worker"
    marker = tmp_path / "started"
    executable(
        worker,
        f'exec "{release}/simopus-collection-daemon" site work "{settings}" "$1"',
    )
    executable(tmp_path / "podman", f'touch "{marker}"\nexec sleep 30')
    direct = dict(
        container_site(site),
        backend="direct",
        worker=str(worker),
        gpu_count=1,
        isolated=True,
        direct_node="node1",
    )
    settings.write_text(json.dumps(direct))
    daemon = start(sites={"test": direct})
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    deadline = time.monotonic() + 15
    try:
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert marker.exists()
        daemon.handler.submit(TINY | {"request": "r2"})
        daemon.round()
        assert task(daemon)["status"] == "RUNNING"
        assert task(daemon, "r2")["status"] == "WAITING_FOR_SLOT"
    finally:
        daemon.handler.abort()
        daemon.round()
    while daemon.store.aborting() and time.monotonic() < deadline:
        time.sleep(0.03)
        daemon.round()
    assert not daemon.store.aborting()
    for request in ("r1", "r2"):
        assert task(daemon, request)["status"] == "ABORTED"
        assert task(daemon, request)["attempts"] == 1
    daemon.handler.resume()
    assert {t["request"] for t in daemon.store.pending_tasks()} == {"r1", "r2"}


# -- actions that land between two steps of the main loop ------------------


def test_pause_during_a_pass_stops_the_submission_it_precedes(station, monkeypatch):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.plan()
    started = daemon.dispatcher.step()
    listed = daemon.store.open_attempts

    def pause_first():
        # The pass has read which sites are paused. The pause lands now.
        as_operator(daemon, "pause")
        return listed()

    monkeypatch.setattr(daemon.store, "open_attempts", pause_first)
    with site_calls(monkeypatch) as seen:
        daemon.reconciler.step(started)
    monkeypatch.undo()
    assert "submit" not in {action for action, _ in seen}
    assert folders(site) == [] and "sent" not in task_flags(daemon)
    daemon.round()
    waiting = task(daemon)
    assert (waiting["status"], waiting["attempts"], waiting["remaining"]) == (
        "PENDING",
        1,
        1,
    )


def task_flags(daemon, request="r1", name="gemm"):
    return daemon.store.get_attempt(task(daemon, request, name)["attempt"])["flags"]


def test_pause_during_dispatch_leaves_the_task_in_the_queue(station, monkeypatch):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.plan()
    listed, paused = daemon.store.pending_tasks, []

    def pause_first():
        found = listed()
        if not paused:
            # The dispatcher has read which sites are paused. The pause lands now.
            paused.append(True)
            as_operator(daemon, "pause")
        return found

    monkeypatch.setattr(daemon.store, "pending_tasks", pause_first)
    assert daemon.dispatcher.step() == []
    monkeypatch.undo()
    waiting = task(daemon)
    assert (waiting["status"], waiting["attempts"]) == ("PENDING", 0)


def test_attempt_that_never_left_the_daemon_cannot_be_cancelled_by_itself(station):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.plan()
    [attempt] = daemon.dispatcher.step()
    daemon.handler.abort("test")
    # Nothing is at a site to cancel, with or without the abort.
    with pytest.raises(ValueError, match="no matching active receipt"):
        daemon.handler.cancel("r1", "gemm", attempt["id"])
    assert daemon.store.get_attempt(attempt["id"])["flags"] == {}
    daemon.round()
    assert task(daemon)["status"] == "PENDING" and folders(site) == []


def test_resume_does_not_repeat_a_submission_with_a_lost_reply(station, monkeypatch):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    with site_calls(monkeypatch, unreachable(site, actions=["submit"])):
        daemon.round()
    daemon.handler.abort()
    daemon.handler.resume()
    with site_calls(monkeypatch) as seen:
        for _ in range(3):
            daemon.round()
    assert {action for action, _ in seen} == {"observe"}
    assert task(daemon)["status"] == "ABORTING" and folders(site) == []
    monkeypatch.setattr(reconciler, "QUIET", 0)
    old = task(daemon)["attempt"]
    daemon.round()
    assert daemon.store.get_attempt(old)["status"] == "ABORTED"
    daemon.round()
    assert task(daemon)["status"] == "QUEUED" and task(daemon)["attempts"] == 2
    assert folders(site) == [task(daemon)["attempt"]] and task(daemon)["attempt"] != old


def test_control_commands_over_the_socket_do_not_expose_job_or_node(
    station, sock, tmp_path, monkeypatch, capsys
):
    start, site, *_ = station
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    daemon = start(sites={"test": queue.site(site)}, socket=sock)
    daemon.handler.submit(TINY | {"request": "r1", "node": "node2"})
    daemon.round()
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    with serving(daemon):
        assert cli(sock, "pause") == 0 and site_row(daemon)["paused"]
        assert cli(sock, "resume") == 0 and not site_row(daemon)["paused"]
        assert cli(sock, "abort", "--timeout", -1) == 1
        assert not site_row(daemon)["paused"]
        assert cli(sock, "abort", "--timeout", 0) == client.WAITING
        assert daemon.store.aborting() == {"test": 1}
        out = capsys.readouterr()
        assert "Stop confirmation pending" in out.err
        assert "node2" not in out.out and "300" not in out.out
        assert "paused globally" in out.out
        daemon.round()
        daemon.round()
        assert cli(sock, "abort") == 0
        assert task(daemon)["status"] == "ABORTED"
        assert cli(sock, "wait", "r1", "--timeout", 0) == client.WAITING
        assert cli(sock, "resume") == 0
        assert task(daemon)["status"] == "PENDING"
    with pytest.raises(ValueError, match="no longer reroutes"):
        daemon.answer(dict(op="abort", site="test", to="host"))
    assert not site_row(daemon)["paused"]


def test_client_waits_for_confirmation_from_the_running_daemon(
    station, sock, tmp_path, monkeypatch
):
    start, site, *_ = station
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    daemon = start(sites={"test": queue.site(site)}, socket=sock)
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    with operating(daemon):
        assert cli(sock, "abort", "--timeout", 15) == 0
        assert task(daemon)["status"] == "ABORTED"
        assert queue.calls("scancel") == ["300"]
    snapshot = read_snapshot(daemon.paths.database, tmp_path / "daemon.json")
    assert snapshot["summary"]["dispatch_paused"]
    assert [s["alias"] for s in snapshot["sites"]] == ["test"]
    assert snapshot["sites"][0]["paused"]
    assert snapshot["queue_b"][0]["status"] == "ABORTED"
    assert "非正常中止" in snapshot["queue_b"][0]["wait_reason"]


@pytest.mark.parametrize("when", ["before", "during", "after"])
@pytest.mark.parametrize("whole", [True, False])
def test_resume_respects_explicit_cancellations(
    station, tmp_path, monkeypatch, when, whole
):
    start, site, *_ = station
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    daemon = start(sites={"test": queue.site(site)})
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()

    def cancel():
        if whole:
            daemon.handler.cancel("r1")
        else:
            daemon.handler.cancel("r1", "gemm", task(daemon)["attempt"])

    if when == "before":
        cancel()
    daemon.handler.abort()
    if when == "during":
        cancel()
    daemon.round()
    daemon.round()
    if when == "after":
        cancel()
    daemon.handler.resume()
    daemon.round()
    assert task(daemon)["status"] == ("CANCELLED" if whole else "NEEDS_ATTENTION")
    assert queue.calls("scancel") == ["300"] and len(queue.calls("sbatch")) == 1


def test_site_resume_cannot_bypass_global_pause_and_global_resume_keeps_site_pause(
    station, tmp_path, monkeypatch
):
    start, site, *_ = station
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = queue.site(site)
    host = second_site(site, tmp_path)
    daemon = start(sites={"test": site, "host": host})
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.handler.submit(TINY | {"request": "r2", "site": "host"})
    daemon.round()
    daemon.handler.abort()
    daemon.round()
    daemon.round()
    daemon.handler.pause("host")
    daemon.handler.resume("test")
    with pytest.raises(ValueError, match="unknown site"):
        daemon.handler.resume("*")
    assert task(daemon)["status"] == "ABORTED"
    daemon.handler.resume()
    daemon.round()
    assert task(daemon)["status"] == "QUEUED"
    assert task(daemon, "r2")["status"] == "ABORTED"
    daemon.handler.resume("host")
    daemon.round()
    assert task(daemon, "r2")["status"] == "QUEUED"
    assert len(queue.calls("sbatch")) == 4


def test_resume_finishes_the_original_request_without_repeating_accepted_work(
    station, sock, tmp_path, monkeypatch
):
    start, site, rev, _ = station
    add_parts(site, rev, "second")
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = queue.site(site)
    daemon = start(sites={"test": site}, socket=sock)
    daemon.handler.submit(TINY | {"request": "r1", "node": "node2", "retries": 0})
    daemon.round()
    first, second = daemon.handler.status("r1")["tasks"]
    Site(site).work(first["attempt"])
    queue.set(301, "RUNNING")
    daemon.round()
    accepted = daemon.paths.task("r1", first["task"]).read_bytes()
    daemon.handler.abort()
    daemon.round()
    snapshot = read_snapshot(daemon.paths.database, tmp_path / "daemon.json")
    assert snapshot["summary"]["running_gpus"] == second["gpus"]
    assert snapshot["summary"]["queue_b_by_status"] == {"ABORTING": 1, "ACCEPTED": 1}
    assert sum(n["running_tasks"] for n in snapshot["sites"][0]["nodes"]) == 1
    daemon.round()
    assert daemon.handler.status("r1")["counts"] == {"ABORTED": 1, "ACCEPTED": 1}
    assert daemon.handler.failures()["failures"][0]["action"] == "resume"
    daemon.store.close()
    daemon = start(sites={"test": site}, socket=sock)
    with serving(daemon):
        assert cli(sock, "wait", "r1", "--timeout", 0) == client.WAITING
        assert cli(sock, "resume") == 0
        daemon.round()
        restarted = task(daemon, name="second")
        assert (restarted["attempts"], restarted["remaining"], restarted["node"]) == (
            2,
            0,
            "node2",
        )
        assert restarted["attempt"] != second["attempt"]
        Site(site).work(restarted["attempt"])
        daemon.round()
        assert cli(sock, "wait", "r1", "--timeout", 0) == client.READY
        out = tmp_path / "out"
        client.fetch(sock, "r1", out)
        assert cli(sock, "confirm", "r1", "--artifact", "offline") == 0
    assert queue.calls("scancel") == ["301"] and len(queue.calls("sbatch")) == 3
    assert (out / "tasks/gemm.sqlite").read_bytes() == accepted
    manifest = json.loads((out / "manifest.json").read_bytes())
    assert [item["attempt"] for item in manifest["tasks"]] == [
        first["attempt"],
        restarted["attempt"],
    ]
    assert daemon.handler.status("r1")["status"] == "DELIVERED"


def test_abort_waits_for_a_valid_cancellation_receipt(station, tmp_path, monkeypatch):
    start, site, *_ = station
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    daemon = start(sites={"test": queue.site(site)})
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    queue.hold("scancel.hold")
    daemon.handler.abort()

    def broken(client, action, payload, reply):
        return {"state": "UNKNOWN"} if action == "cancel" else reply

    with site_calls(monkeypatch, answer=broken):
        daemon.round()
    assert task(daemon)["status"] == "ABORTING" and not task_flags(daemon).get(
        "cancel_sent"
    )
    queue.hold("scancel.hold", False)
    daemon.round()
    daemon.round()
    assert queue.calls("scancel") == ["300", "300"]
    assert task(daemon)["status"] == "ABORTED"
