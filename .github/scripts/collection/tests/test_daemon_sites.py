"""Operator actions on a whole site: pause, resume and abort.

A paused site gets no new work, keeps what it already holds and has its
results collected. An aborted site is paused, and what it holds ends on the
site's own word before the task waits in the queue again. Neither spends a
retry, and every action here is also given twice.
"""

import pytest
from conftest import container_site
from perfctl.site import Site
from simopus_collection_daemon import client, reconciler
from simopus_collection_daemon.daemon import workflow_reply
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
    for alias in ("nowhere", "", None, "a/b"):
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


def test_abort_stops_queued_and_running_jobs_and_queues_their_tasks_again(
    station, tmp_path, monkeypatch
):
    start, site, rev, _ = station
    add_parts(site, rev, "second")
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = queue.site(site)
    daemon = start(sites={"test": site})
    daemon.handler.submit(TINY | {"request": "r1", "node": "node2"})
    daemon.round()
    queue.set(301, "RUNNING")
    daemon.round()
    first, second = task(daemon), task(daemon, name="second")
    assert (first["status"], second["status"]) == ("QUEUED", "RUNNING")
    queue.hold("scancel.hold")
    answer = daemon.handler.abort("test")
    assert answer["to"] is None and answer["moved"] == []
    assert [
        (item["task"], item["action"], item["next"]) for item in answer["attempts"]
    ] == [("gemm", "stopping", "test"), ("second", "stopping", "test")]
    assert site_row(daemon)["paused"]
    for _ in range(3):
        daemon.round()
        # The scheduler has not confirmed yet. Nothing ends on a guess.
        assert live_attempts(daemon) == {"gemm": ["test"], "second": ["test"]}
        assert task(daemon)["attempts"] == 1
    assert sorted(queue.calls("scancel")) == ["300", "301"]
    queue.set(300, "CANCELLED")
    queue.set(301, "CANCELLED")
    for _ in range(3):
        daemon.round()
    for name in ("gemm", "second"):
        waiting = task(daemon, name=name)
        # Stopping a site is not a failed measurement.
        assert (waiting["status"], waiting["attempts"], waiting["remaining"]) == (
            "PENDING",
            1,
            1,
        )
    assert live_attempts(daemon) == {} and len(queue.calls("sbatch")) == 2
    assert daemon.handler.status("r1")["status"] == "ACTIVE"
    assert daemon.handler.status("r1")["paused"] == ["test"]
    daemon.handler.resume("test")
    daemon.round()
    for name in ("gemm", "second"):
        again = task(daemon, name=name)
        assert (again["status"], again["attempts"], again["remaining"]) == (
            "QUEUED",
            2,
            1,
        )
        # The task goes back where its request sent it, node included.
        assert (again["site"], again["node"]) == ("test", "node2")
    assert len(queue.calls("sbatch")) == 4


def test_abort_given_twice_changes_nothing_more(station, tmp_path, monkeypatch):
    start, site, *_ = station
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = queue.site(site)
    daemon = start(sites={"test": site})
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    for _ in range(2):
        daemon.handler.abort("test")
        daemon.round()
    assert queue.calls("scancel") == ["300"]
    daemon.round()
    daemon.handler.abort("test")
    daemon.round()
    waiting = task(daemon)
    assert (waiting["status"], waiting["attempts"], waiting["remaining"]) == (
        "PENDING",
        1,
        1,
    )
    assert daemon.handler.abort("test")["attempts"] == []
    assert queue.calls("scancel") == ["300"] and len(queue.calls("sbatch")) == 1


def test_abort_keeps_a_measurement_that_has_finished(station):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    attempt = task(daemon)["attempt"]
    # The worker finishes before the Daemon looks again.
    Site(site).work(attempt)
    daemon.handler.abort("test")
    daemon.round()
    assert daemon.handler.status("r1")["status"] == "READY"
    assert task(daemon)["attempts"] == 1


def test_abort_leaves_a_staged_result_to_be_collected(station):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    attempt = daemon.store.get_attempt(task(daemon)["attempt"])
    found = daemon.store.get_task(attempt["task"])
    daemon.store.update_attempt(
        dict(attempt, status="STAGED"), dict(found, status="STAGED")
    )
    [item] = daemon.handler.abort("test")["attempts"]
    assert item["action"] == "kept"
    flags = daemon.store.get_attempt(attempt["id"])["flags"]
    assert "cancel_requested" not in flags and "requeue" not in flags


def test_abort_takes_back_what_never_left_the_daemon(station):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.plan()
    daemon.dispatcher.step()
    [item] = daemon.handler.abort("test")["attempts"]
    assert item["action"] == "stopping"
    daemon.round()
    waiting = task(daemon)
    assert (waiting["status"], waiting["attempts"], waiting["remaining"]) == (
        "PENDING",
        1,
        1,
    )
    assert folders(site) == [] and live_attempts(daemon) == {}


def test_abort_waits_for_a_site_that_cannot_answer(station, tmp_path, monkeypatch):
    start, site, *_ = station
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = queue.site(site)
    daemon = start(sites={"test": site})
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    daemon.handler.abort("test")
    with site_calls(monkeypatch, unreachable(site)):
        for _ in range(3):
            daemon.round()
            # Without the site's word its job may still run.
            assert live_attempts(daemon) == {"gemm": ["test"]}
            assert task(daemon)["attempts"] == 1
    assert queue.calls("scancel") == []
    for _ in range(3):
        daemon.round()
    assert queue.calls("scancel") == ["300"]
    assert task(daemon)["status"] == "PENDING" and task(daemon)["remaining"] == 1


def test_abort_moves_tasks_to_a_site_that_may_run_them(station, tmp_path, monkeypatch):
    start, site, *_ = station
    container_site(site)
    host = second_site(site, tmp_path)
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = queue.site(site)
    daemon = start(
        sites={"test": dict(site, max_in_flight=1), "host": host, "third": host},
        profiles={"tiny": {"sites": ["test", "host"]}},
    )
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.handler.submit(TINY | {"request": "r2"})
    daemon.round()
    assert task(daemon, "r1")["status"] == "QUEUED"
    assert task(daemon, "r2")["status"] == "PENDING"
    with pytest.raises(ValueError, match="another site"):
        daemon.handler.abort("test", "test")
    with pytest.raises(ValueError, match="unknown site"):
        daemon.handler.abort("test", "nowhere")
    assert not site_row(daemon)["paused"]
    # The profile does not allow the third site. Everything stays for `test`.
    answer = daemon.handler.abort("test", "third")
    assert answer["moved"] == [] and answer["attempts"][0]["next"] == "test"
    daemon.handler.resume("test")
    answer = daemon.handler.abort("test", "host")
    assert answer["attempts"][0]["next"] == "host"
    assert answer["moved"] == [dict(request="r2", task="gemm")]
    for _ in range(4):
        daemon.round()
        assert all(len(v) == 1 for v in live_attempts(daemon, "r1").values())
    for request in ("r1", "r2"):
        moved = task(daemon, request)
        assert (moved["status"], moved["site"], moved["remaining"]) == (
            "QUEUED",
            "host",
            1,
        )
        assert moved["reroute"] is None
    assert queue.calls("scancel") == ["300"] and len(queue.calls("sbatch")) == 1
    for request in ("r1", "r2"):
        Site(host).work(task(daemon, request)["attempt"])
    daemon.round()
    assert daemon.handler.status("r1")["status"] == "READY"
    assert daemon.handler.status("r2")["status"] == "READY"


def test_no_task_moves_to_a_site_of_another_gpu_model(station, tmp_path):
    start, site, *_ = station
    host = dict(second_site(site, tmp_path), gpu="mi325x")
    daemon = start(sites={"test": site, "host": host})
    daemon.handler.submit(TINY | {"request": "r1", "retries": 0})
    daemon.handler.pause("test")
    daemon.round()
    assert daemon.store.get_request("r1")["resolved"]["gpu"] == "mi355x"
    answer = daemon.handler.abort("test", "host")
    assert answer["moved"] == [] and answer["attempts"] == []
    with pytest.raises(ValueError, match="measures mi325x"):
        daemon.handler.reroute("r1", "host")
    daemon.round()
    assert task(daemon)["status"] == "PENDING" and folders(host) == []


def test_attempt_cancelled_by_itself_is_not_queued_again_by_abort(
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
    [item] = daemon.handler.abort("test")["attempts"]
    assert item["action"] == "cancelled"
    for _ in range(4):
        daemon.round()
    assert task(daemon)["status"] == "NEEDS_ATTENTION" and task(daemon)["attempts"] == 1


def test_cancelling_an_attempt_outranks_an_abort(station, tmp_path, monkeypatch):
    start, site, *_ = station
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = queue.site(site)
    daemon = start(sites={"test": site})
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    attempt = task(daemon)["attempt"]
    queue.hold("scancel.hold")
    daemon.handler.abort("test")
    daemon.round()
    daemon.handler.cancel("r1", "gemm", attempt)
    queue.set(300, "CANCELLED")
    for _ in range(4):
        daemon.round()
    stopped = task(daemon)
    assert (stopped["status"], stopped["attempts"], stopped["remaining"]) == (
        "NEEDS_ATTENTION",
        1,
        1,
    )


def test_abort_of_a_cancelled_request_leaves_it_cancelled(
    station, tmp_path, monkeypatch
):
    start, site, *_ = station
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = queue.site(site)
    daemon = start(sites={"test": site})
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    daemon.handler.cancel("r1")
    [item] = daemon.handler.abort("test")["attempts"]
    assert item["action"] == "ended"
    for _ in range(4):
        daemon.round()
    assert daemon.handler.status("r1")["status"] == "CANCELLED"
    assert task(daemon)["status"] == "CANCELLED"


def test_abort_registered_during_a_site_call_is_not_overwritten(
    station, tmp_path, monkeypatch
):
    start, site, *_ = station
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = queue.site(site)
    daemon = start(sites={"test": site})
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    done = []

    def during(client, action, payload):
        if action == "observe" and not done:
            done.append(as_operator(daemon, "abort", "test"))

    with site_calls(monkeypatch, during):
        daemon.round()
    assert done[0]["attempts"][0]["action"] == "stopping"
    for _ in range(4):
        daemon.round()
    assert queue.calls("scancel") == ["300"]
    assert task(daemon)["status"] == "PENDING" and task(daemon)["remaining"] == 1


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
        as_operator(daemon, "pause", "test")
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
            as_operator(daemon, "pause", "test")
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


@pytest.mark.parametrize("to", [None, "host"])
def test_cancel_after_abort_keeps_a_lost_submission_from_starting_again(
    station, tmp_path, monkeypatch, to
):
    start, site, *_ = station
    host = second_site(site, tmp_path)
    daemon = start(sites={"test": site, "host": host})
    daemon.handler.submit(TINY | {"request": "r1"})
    with site_calls(monkeypatch, unreachable(site, actions=["submit"])):
        daemon.round()
    attempt = task(daemon)["attempt"]
    daemon.handler.abort("test", to)
    daemon.handler.cancel("r1", "gemm", attempt)
    monkeypatch.setattr(reconciler, "QUIET", 0)
    daemon.round()
    daemon.handler.resume("test")
    for _ in range(3):
        daemon.round()
    stopped = task(daemon)
    assert (stopped["status"], stopped["attempts"], stopped["remaining"]) == (
        "NEEDS_ATTENTION",
        1,
        1,
    )
    assert folders(site) == [] and folders(host) == []


@pytest.mark.parametrize("to", [None, "host"])
def test_resume_does_not_send_an_aborted_submission_again(
    station, tmp_path, monkeypatch, to
):
    start, site, *_ = station
    host = second_site(site, tmp_path)
    daemon = start(sites={"test": site, "host": host})
    daemon.handler.submit(TINY | {"request": "r1"})
    with site_calls(monkeypatch, unreachable(site, actions=["submit"])):
        daemon.round()
    daemon.handler.abort("test", to)
    daemon.handler.resume("test")
    with site_calls(monkeypatch) as seen:
        for _ in range(3):
            daemon.round()
    # The lost submission may still arrive. It is waited out, never repeated.
    assert {action for action, _ in seen} == {"observe"}
    assert live_attempts(daemon) == {"gemm": ["test"]} and folders(site) == []
    monkeypatch.setattr(reconciler, "QUIET", 0)
    daemon.round()
    assert task(daemon)["status"] == "PENDING" and live_attempts(daemon) == {}
    daemon.round()
    again = task(daemon)
    assert (again["status"], again["site"], again["attempts"], again["remaining"]) == (
        "QUEUED",
        to or "test",
        2,
        1,
    )


def test_cancel_after_the_aborted_task_is_queued_again_still_holds(
    station, tmp_path, monkeypatch
):
    start, site, *_ = station
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = queue.site(site)
    daemon = start(sites={"test": site})
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    attempt = task(daemon)["attempt"]
    daemon.handler.abort("test")
    for _ in range(3):
        daemon.round()
    assert task(daemon)["status"] == "PENDING"
    # The cancellation names the attempt. The task it stopped must not start again.
    daemon.handler.cancel("r1", "gemm", attempt)
    daemon.handler.resume("test")
    for _ in range(3):
        daemon.round()
    stopped = task(daemon)
    assert (stopped["status"], stopped["attempts"]) == ("NEEDS_ATTENTION", 1)
    assert len(queue.calls("sbatch")) == 1


def test_abort_moves_a_queued_task_that_changes_under_it(station, tmp_path):
    from simopus_collection_daemon.store import Conflict

    start, site, *_ = station
    host = second_site(site, tmp_path)
    daemon = start(sites={"test": site, "host": host})
    daemon.handler.pause("test")
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    save, lost = daemon.store.save_task, []

    def once(found):
        if not lost:
            lost.append(found["id"])
            raise Conflict("tasks changed")
        return save(found)

    daemon.store.save_task = once
    answer = daemon.handler.abort("test", "host")
    daemon.store.save_task = save
    assert lost and answer["moved"] == [dict(request="r1", task="gemm")]
    daemon.round()
    assert (task(daemon)["status"], task(daemon)["site"]) == ("QUEUED", "host")


# -- the socket and the client ---------------------------------------------


def test_site_operations_answer_on_the_socket_as_they_do_for_an_operator(station):
    start, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    for op, fields in (
        ("pause", dict(site="test")),
        ("sites", {}),
        ("abort", dict(site="test")),
        ("resume", dict(site="test")),
    ):
        answer, path = daemon.answer(dict(op=op, **fields))
        assert path is None and [r["site"] for r in answer["sites"]] == ["test"]
        shown = dict(answer)
        workflow_reply(shown)
        # Aliases, counts and public identifiers. Nothing a workflow must not see.
        assert shown == answer
    with pytest.raises(ValueError, match="unknown site"):
        daemon.answer(dict(op="pause"))


def test_client_shows_the_sites_and_what_an_abort_did(station, tmp_path, monkeypatch):
    start, site, *_ = station
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = queue.site(site)
    daemon = start(sites={"test": dict(site, max_in_flight=2)})
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    attempt = task(daemon)["attempt"]
    table = client.site_table(daemon.handler.site_list()).splitlines()
    assert table[0].split() == ["Site", "State", "In", "flight", "Limit", "Queued"]
    assert table[1].split() == ["test", "active", "1", "2", "0"]
    answer = daemon.handler.abort("test")
    shown = client.aborted(answer)
    assert shown.startswith("Site test is paused.")
    assert f"Attempt {attempt} of task gemm of r1 is being stopped" in shown
    assert "queued again for site test" in shown
    assert client.site_table(answer).splitlines()[1].split()[1] == "paused"
    for _ in range(3):
        daemon.round()
    assert "held no unfinished attempt" in client.aborted(daemon.handler.abort("test"))
    summary = client.summary(daemon.handler.status("r1"))
    assert "Paused sites   test" in summary.splitlines()
