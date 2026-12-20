"""Concurrent operator actions and validation of site responses.

An operator action can arrive in the middle of a site call. A reply with
the expected shape can still carry the wrong content.
"""

import json
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path

import pytest
from collection_agent.site import Site
from collection_daemon import client, reconciler, store
from collection_daemon.gateway import Client
from collection_shared.models import fingerprint
from conftest import container_site, fake_runtime
from test_daemon_delivery import complete, serving
from test_daemon_faults import (
    TINY,
    Slurm,
    as_operator,
    folders,
    live_attempts,
    rows,
    second_site,
    site_calls,
    task,
)


def flags(daemon):
    [(found,)] = rows(daemon, "SELECT flags FROM attempts ORDER BY rowid DESC LIMIT 1")
    return json.loads(found)


def test_unsent_attempt_is_withdrawn_behind_an_older_one_that_cannot_reach_the_site(
    station, monkeypatch
):
    """The oldest attempt of an unreachable site must not hide later local work."""
    start, site, *_ = station
    daemon = start(sites={"test": dict(ssh="gateway", nodes=site["nodes"])})

    def gateway(self, action, payload, path=None):
        if action == "describe":
            return Site(site).request(action, payload)
        raise subprocess.TimeoutExpired("ssh", 10)

    monkeypatch.setattr(Client, "call", gateway)
    for request in ("old", "new"):
        daemon.handler.submit(TINY | {"request": request})
    daemon.round()
    # The first timeout ends the round for this site. The second attempt was
    # recorded, and nothing of it was ever sent.
    assert task(daemon, "old")["status"] == "UNKNOWN"
    assert task(daemon, "new")["status"] == "INTENT"
    daemon.handler.cancel("new")
    daemon.round()
    assert task(daemon, "new")["status"] == "CANCELLED"
    assert live_attempts(daemon, "new") == {}
    assert live_attempts(daemon, "old") == {"gemm": ["test"]}
    assert task(daemon, "old")["attempts"] == 1


def test_request_cancelled_during_the_first_observation_is_never_submitted(
    station, monkeypatch
):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    answers = []

    def operator(_, action, payload):
        if action == "observe" and not answers:
            # The main loop has decided nothing yet. The site says ABSENT next.
            answers.append(as_operator(daemon, "cancel", "r1"))

    with site_calls(monkeypatch, operator) as seen:
        daemon.round()
        daemon.round()
    assert answers == [dict(request="r1", status="CANCELLED")]
    assert "submit" not in {action for action, _ in seen}
    assert folders(site) == [] and live_attempts(daemon) == {}
    assert task(daemon)["status"] == "CANCELLED"


def test_every_submission_restarts_the_wait_for_a_late_claim(station, monkeypatch):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})

    def lost(_, action, payload):
        if action == "submit":
            # No answer, and no way to tell whether the site got it.
            raise TimeoutError()

    with site_calls(monkeypatch, lost):
        daemon.round()
        # The first unanswered submission is long ago by now.
        [attempt] = daemon.store.open_attempts()
        attempt["flags"]["sent"] = "2001-01-01T00:00:00.000000Z"
        daemon.store.update_attempt(attempt)
        daemon.round()
    assert reconciler.age(flags(daemon)["sent"]) < 60
    daemon.handler.cancel("r1")
    for _ in range(3):
        daemon.round()
    # The second submission may still reach its claim. The attempt stays open
    # so that a claim would be seen and cancelled, and nothing more is sent.
    assert live_attempts(daemon) == {"gemm": ["test"]}
    assert folders(site) == []


def test_move_taken_back_during_the_observation_cancels_nothing(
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
    assert daemon.handler.reroute("r1", "host")["registered"] == ["gemm"]
    taken_back = []

    def operator(_, action, payload):
        if action == "observe" and not taken_back:
            taken_back.append(as_operator(daemon, "reroute", "r1", "test"))

    with site_calls(monkeypatch, operator):
        daemon.round()
    assert taken_back[0]["registered"] == ["gemm"]
    for _ in range(3):
        daemon.round()
    stayed = task(daemon)
    assert queue.calls("scancel") == [] and "cancel_requested" not in flags(daemon)
    assert (stayed["status"], stayed["site"], stayed["attempts"]) == (
        "QUEUED",
        "test",
        1,
    )
    assert stayed["reroute"] is None and folders(host) == []


def test_explicit_cancel_stops_the_replacement_a_move_had_queued(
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
    attempt = task(daemon)["attempt"]
    daemon.handler.reroute("r1", "host")
    daemon.round()
    assert queue.calls("scancel") == ["300"]
    daemon.round()
    # The site confirmed. The task waits to be dispatched at its new site.
    assert task(daemon)["status"] == "PENDING"
    daemon.handler.cancel("r1", "gemm", attempt)
    for _ in range(3):
        daemon.round()
    stopped = task(daemon)
    assert (stopped["status"], stopped["attempts"]) == ("NEEDS_ATTENTION", 1)
    assert stopped["remaining"] == 1 and folders(host) == []
    assert len(queue.calls("sbatch")) == 1


def test_fetch_only_removes_the_directory_it_created(station, sock, tmp_path):
    start, site, *_ = station
    daemon = start(socket=sock)
    complete(daemon, {"test": site})
    theirs = tmp_path / "out.partial"
    theirs.mkdir()
    (theirs / "notes.txt").write_text("not a download")
    with serving(daemon):
        client.fetch(sock, "r1", tmp_path / "out")
    assert (theirs / "notes.txt").read_text() == "not a download"
    assert {p.name for p in (tmp_path / "out").iterdir()} == {
        "manifest.json",
        "perfdb.sqlite",
    }
    assert sorted(p.name for p in tmp_path.glob("out*")) == ["out", "out.partial"]


def merged(path, plans):
    """A merged PerfDB as data: one invocation and its runs for each plan given."""
    with closing(sqlite3.connect(path)) as db:
        db.executescript(
            """
            create table invocation(invocation_id integer primary key,
                source_revision text, "plan" text);
            create table stack(stack_id integer primary key, framework_build text);
            create table run(run_id integer primary key, status text,
                stack_id integer, invocation_id integer);
            insert into stack values (1, '0.5.22');
            """
        )
        for number, plan in enumerate(plans, 1):
            db.execute(
                "insert into invocation values (?, ?, ?)",
                (number, "a" * 40, json.dumps(plan)),
            )
            db.execute(
                "insert into run values (?, 'completed', 1, ?)", (number, number)
            )
        db.commit()


def test_merged_file_must_hold_every_accepted_input_once(station, tmp_path):
    """The right totals are not enough when one input is repeated for another."""
    start, *_ = station
    aggregator = start().aggregator
    first, second = {"work": "first"}, {"work": "second"}
    stack = fingerprint([["0.5.22"]])
    inputs = [
        dict(
            runs=[1],
            gpu="mi355x",
            framework="0.5.22",
            image=None,
            facts=dict(
                plan=fingerprint(plan),
                stack=stack,
                gpu="mi355x",
                framework="0.5.22",
                image=None,
            ),
        )
        for plan in (first, second)
    ]
    resolved = dict(revision="a" * 40)
    merged(tmp_path / "right.sqlite", [first, second])
    aggregator.check(tmp_path / "right.sqlite", resolved, inputs)
    merged(tmp_path / "repeated.sqlite", [first, first])
    with pytest.raises(ValueError, match="each accepted input once"):
        aggregator.check(tmp_path / "repeated.sqlite", resolved, inputs)
    merged(tmp_path / "short.sqlite", [first])
    with pytest.raises(ValueError, match="exactly the accepted runs"):
        aggregator.check(tmp_path / "short.sqlite", resolved, inputs)


@pytest.mark.parametrize(
    "filename", ["job.lock.yaml", "job..yaml", ".yaml", "a/b.yaml"]
)
def test_input_whose_file_name_cannot_name_a_task_is_refused_at_admission(
    station, filename
):
    start, *_ = station
    daemon = start(
        sites={"test": dict(station[1], features=["direct"])},
        defaults=dict(gpu="mi355x", framework="0.5.22"),
    )
    job = dict(
        kind="config",
        name=filename,
        text=Path(__file__).with_name("gemm.yaml").read_text(),
    )
    with pytest.raises(ValueError):
        daemon.handler.submit(dict(request="r1", input=job, simopus_revision="v1"))
    assert daemon.store.get_request("r1") is None


def test_store_refuses_an_attempt_write_once_its_request_changed(station):
    start, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    [attempt] = daemon.store.open_attempts()
    known = daemon.store.get_request("r1")
    daemon.handler.cancel("r1")
    with pytest.raises(store.Conflict):
        daemon.store.update_attempt(attempt, request=known)
    assert daemon.store.get_attempt(attempt["id"])["version"] == attempt["version"]


def test_site_text_cannot_become_a_workflow_command_in_a_job_log():
    """A runner executes an output line that starts with `::`. Site text is data."""
    reason = "collector exit 1\n::add-mask::x\r\n  ::error::forged\n```\n::set-output"
    failure = dict(
        request="r1",
        task="gemm",
        status="NEEDS_ATTENTION",
        attempt="a" * 32,
        attempts=2,
        remaining=0,
        site="test",
        node="",
        job="12",
        reason=reason,
        logs="attempts/x",
        action="retry",
    )
    waiting = dict(
        request="r1", status="PLANNING", detail=reason, counts={}, tasks=[], alerts=0
    )
    for text in (
        client.describe([failure]),
        client.describe([dict(request="r1", task=None, reason=reason)]),
        client.summary(waiting),
    ):
        assert "forged" in text and "`" not in text
        assert not any(line.lstrip().startswith("::") for line in text.splitlines())


def test_wait_gives_up_on_a_daemon_that_never_answered(tmp_path, capsys):
    """A wrong socket must not look like a healthy wait for days."""
    from collection_daemon.__main__ import main

    nowhere = str(tmp_path / "no-daemon.sock")
    with pytest.raises(client.Unreachable):
        client.wait(
            nowhere, "r1", interval=0.01, grace=0.05, out=open("/dev/null", "w")
        )
    # Within the grace period it is still an ordinary wait that can time out.
    waited = client.wait(nowhere, "r1", timeout=0, grace=60, out=open("/dev/null", "w"))
    assert waited == client.WAITING
    # The command line tells a missing service apart from an answer about a request.
    assert main(["--socket", nowhere, "status", "r1"]) == 69
    assert "cannot reach the Daemon" in capsys.readouterr().err


def test_status_of_an_unknown_request_is_an_answer_not_an_outage(station, sock):
    from collection_daemon.__main__ import main

    start, *_ = station
    daemon = start(socket=sock)
    with serving(daemon):
        assert main(["--socket", sock, "status", "missing"]) == 1


def test_move_asked_while_a_slot_is_refused_still_takes_the_waiting_task(
    station, tmp_path, monkeypatch
):
    """The proof that nothing is on its way must survive a lost final write."""
    import fcntl
    import sys
    import time

    from conftest import executable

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
        asked = []

        def operator(_, action, payload):
            if action == "submit" and not asked:
                # The host is about to answer that its slot is taken.
                asked.append(as_operator(daemon, "reroute", "r2", "host"))

        with site_calls(monkeypatch, operator):
            daemon.round()
        assert asked[0]["registered"] == ["gemm"]
        [(found,)] = rows(
            daemon,
            "SELECT a.flags FROM attempts a JOIN tasks t USING (task_id) "
            "WHERE t.request_id='r2'",
        )
        assert "sent" not in json.loads(found)
        daemon.round()
        # Taken back without asking the busy host again, and due at its new site.
        waiting = task(daemon, "r2")
        assert (waiting["status"], waiting["site"]) == ("PENDING", "host")
        daemon.round()
        moved = task(daemon, "r2")
        assert (moved["status"], moved["site"], moved["attempts"]) == (
            "QUEUED",
            "host",
            2,
        )
        assert not Site(direct).folder(moved["attempt"]).exists()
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


@pytest.mark.parametrize("key", ["gpu", "image", "framework"])
def test_builder_cannot_change_request_conditions(station, monkeypatch, key):
    import io
    from contextlib import contextmanager

    from collection_daemon import planner

    start, site, *_ = station
    daemon = start(sites={"test": dict(site, features=["direct"])})
    params = dict(
        request="r1",
        simopus_revision="main",
        gpu="mi355x",
        framework="0.5.22",
        image="fixture@sha256:" + "a" * 64,
        input={"kind": "config", "name": "job.yaml", "text": "job"},
    )
    daemon.handler.submit(params)

    @contextmanager
    def answer(isolation, entry, spec, files):
        meta = dict(
            spec["options"],
            revision=spec["revision"],
            tree=spec["source_pack"]["tree"],
            recipe=spec["recipe"],
            bundle="c" * 64,
        )
        meta[key] = "other"
        yield {"meta": meta, "package": {}}, io.BytesIO()

    monkeypatch.setattr(planner, "exchange", answer)
    daemon.round()
    status = daemon.handler.status("r1")
    assert status["status"] == "PLANNING" and not status["tasks"]
    assert "wrong measurement conditions" in status["detail"]
    assert not list(daemon.paths.bundles.glob("*.tar"))
