"""Delivery, the Client, maintenance and the scheduler database of the Daemon.

A workflow job only ever talks to the Daemon through the Client and the local
socket, so these tests use the real socket. The Aggregator builds the
deliverables. The tests also exercise backup, migration and retention.
"""

import io
import json
import os
import shutil
import socket
import sqlite3
import stat
import subprocess
import sys
import threading
import time
from contextlib import closing, contextmanager, suppress
from unittest.mock import patch
from pathlib import Path

import pytest
from conftest import OFFLINE, container_site
from perfctl.common import digest, read
from perfctl.site import Site
from simopus_collection_daemon import client, store
from simopus_collection_daemon.__main__ import main
from simopus_collection_daemon.store import Conflict
from test_daemon_faults import (
    TINY,
    Slurm,
    add_parts,
    fail,
    folders,
    rows,
    second_site,
    site_calls,
    task,
)

MERGER = """
import hashlib, json, shutil, sqlite3, sys, tempfile
from pathlib import Path

control = Path(sys.argv[1])
stream = sys.stdin.buffer
spec = json.loads(stream.readline())
archive = stream.read(spec["package"]["size"])
assert hashlib.sha256(archive).hexdigest() == spec["package"]["digest"]
work = Path(tempfile.mkdtemp())
sources = []
for index, item in enumerate(spec["inputs"]):
    data = stream.read(item["size"])
    assert hashlib.sha256(data).hexdigest() == item["digest"], "input changed"
    sources.append(work / f"{index}.sqlite")
    sources[-1].write_bytes(data)
assert not stream.read(1)
with (control / "calls").open("a") as calls:
    calls.write("merge\\n")
fault = (control / "fault").read_text() if (control / "fault").exists() else ""
if fault == "crash":
    sys.exit(3)
if fault == "refusal":
    print(json.dumps({"error": "incompatible sources"}))
    sys.exit(0)
# The first input becomes the merged database. Runs of the others get new keys.
db = sqlite3.connect(sources[0])
for shift, source in enumerate(sources[1:] if fault != "incomplete" else [], 1):
    db.execute("attach ? as other", (str(source),))
    db.execute(
        "insert into invocation select invocation_id + ?, source_revision, image,"
        ' "plan" from other.invocation',
        (shift,),
    )
    db.execute(
        "insert into run select run_id + ?, status, gpu, stack_id,"
        " invocation_id + ?, ended_at from other.run",
        (shift, shift),
    )
    db.execute("insert into gemm select run_id + ?, latency from other.gemm", (shift,))
    db.commit()
    db.execute("detach other")
db.close()
merged = sources[0].read_bytes()
shutil.rmtree(work)
answer = dict(
    inputs=spec["inputs"],
    revision=spec["inputs"][0]["revision"],
    digest=hashlib.sha256(merged).hexdigest(),
    size=len(merged),
)
if fault == "foreign":
    answer["inputs"] = answer["inputs"][:1]
if fault == "damaged":
    merged = merged[:-1] + b"?"
sys.stdout.buffer.write(json.dumps({"manifest": answer}).encode() + b"\\n" + merged)
"""


@pytest.fixture
def merger(tmp_path):
    """A stand-in for the bundle's merger, run as the isolated command would be."""
    control = tmp_path / "merger"
    control.mkdir()
    (control / "merger.py").write_text(MERGER)
    return control, [sys.executable, str(control / "merger.py"), str(control)]


def knock(path):
    """Connect once, so that a server thread looks up from its poll at once."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
        try:
            probe.connect(path)
        except OSError:
            pass


def ended(thread, path):
    """Wait for a thread that is shutting the socket server down."""
    deadline = time.monotonic() + 30
    while thread.is_alive() and time.monotonic() < deadline:
        knock(path)
        thread.join(0.01)
    assert not thread.is_alive()


@contextmanager
def serving(daemon):
    """Answer on the Daemon's real socket while the test steps the main loop."""
    server = daemon.serve()
    try:
        yield server
    finally:
        closer = threading.Thread(target=server.shutdown)
        closer.start()
        ended(closer, daemon.cfg["socket"])
        server.server_close()


@contextmanager
def operating(daemon, sites=None):
    """The real main loop on the real socket. `sites` also plays their workers."""
    stop = threading.Event()
    wait = daemon.wake.wait

    def pause(interval):
        if not stop.is_set():
            wait(interval)
        if stop.is_set():
            raise SystemExit

    def run():
        # The executable exits the service loop with SystemExit on SIGTERM.
        with patch.object(daemon.wake, "wait", pause), suppress(SystemExit):
            daemon.run()

    loop = threading.Thread(target=run, daemon=True)

    def workers():
        worked = set()
        try:
            while not stop.is_set():
                for request in daemon.store.requests(("ACTIVE", "NEEDS_ATTENTION")):
                    for found in daemon.handler.status(request["id"])["tasks"]:
                        if (
                            found["status"] == "QUEUED"
                            and found["attempt"] not in worked
                        ):
                            worked.add(found["attempt"])
                            Site(sites[found["site"]]).work(found["attempt"])
                time.sleep(0.01)
        finally:
            daemon.store.close()

    helper = threading.Thread(target=workers, daemon=True)
    loop.start()
    if sites:
        helper.start()
    try:
        until(lambda: answers(daemon.cfg["socket"]))
        yield
    finally:
        stop.set()
        daemon.wake.set()
        ended(loop, daemon.cfg["socket"])
        if sites:
            helper.join(30)


def answers(path):
    try:
        return bool(client.call(path, dict(op="status")))
    except client.Unreachable:
        return False


def until(done, seconds=30):
    deadline = time.monotonic() + seconds
    while not done():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def complete(daemon, sites, request="r1", **submission):
    """Take a request as far as its tasks' results allow in two rounds."""
    daemon.handler.submit(TINY | {"request": request} | submission)
    daemon.round()
    for found in daemon.handler.status(request)["tasks"]:
        Site(sites[found["site"]]).work(found["attempt"])
    daemon.round()
    return daemon.handler.status(request)


def waited(path, request, monkeypatch, tmp_path, **options):
    """Wait as a workflow job does. Return what the job and GitHub would see."""
    files = {}
    for name in ("GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY"):
        files[name] = tmp_path / name.lower()
        files[name].write_text("")
        monkeypatch.setenv(name, str(files[name]))
    shown = io.StringIO()
    code = client.wait(path, request, interval=0.01, out=shown, **options)
    return (
        code,
        shown.getvalue(),
        files["GITHUB_OUTPUT"].read_text(),
        files["GITHUB_STEP_SUMMARY"].read_text(),
    )


def cli(path, *arguments):
    return main(["--socket", path, *map(str, arguments)])


def rows_of(database, query):
    with closing(sqlite3.connect(database)) as db:
        return db.execute(query).fetchall()


# -- what is delivered -----------------------------------------------------


def test_single_task_is_delivered_as_accepted_with_its_origin(
    station, sock, tmp_path, monkeypatch
):
    start, site, rev, _ = station
    daemon = start(socket=sock)

    def placed(client, action, payload, reply):
        if action in ("observe", "resume") and reply.get("state") == "SEALED":
            return reply | {"host": "private-worker-07"}
        return reply

    with site_calls(monkeypatch, answer=placed):
        status = complete(daemon, {"test": site}, node="node1")
    assert status["status"] == "READY"
    attempt = task(daemon)["attempt"]
    out = tmp_path / "out"
    with serving(daemon):
        manifest = client.fetch(sock, "r1", out)
    assert sorted(p.name for p in out.iterdir()) == ["manifest.json", "perfdb.sqlite"]
    sealed = Site(site).folder(attempt) / "perfdb.sqlite"
    assert digest(out / "perfdb.sqlite") == digest(sealed)
    for entry in manifest["files"]:
        assert (out / entry["name"]).stat().st_size == entry["size"]
        assert digest(out / entry["name"]) == entry["digest"]
    assert status["files"] == manifest["files"]
    delivered = read(out / "manifest.json")
    assert (delivered["request"], delivered["revision"]) == ("r1", rev)
    assert (delivered["source"], delivered["input"]) == ("authorized", "tiny")
    assert delivered["databases"] == [
        dict(
            file="perfdb.sqlite",
            merged=False,
            tasks=["gemm"],
            digest=digest(sealed),
            size=sealed.stat().st_size,
        )
    ]
    [private] = status["tasks"]
    assert private["node"] == "private-worker-07" and private["job"] == attempt
    assert private["node"] not in json.dumps(delivered)
    assert "node1" not in json.dumps(delivered)
    [origin] = delivered["tasks"]
    assert not {"node", "job"} & origin.keys()
    assert {
        key: origin[key] for key in ("task", "attempt", "site", "digest", "runs")
    } == dict(
        task="gemm",
        attempt=attempt,
        site="test",
        digest=digest(sealed),
        runs=[1],
    )


def test_tasks_that_cannot_be_merged_are_delivered_side_by_side(
    station, sock, tmp_path
):
    start, site, rev, _ = station
    add_parts(site, rev, "prompts")
    sites = {"test": site, "host": second_site(site, tmp_path)}
    daemon = start(sites=sites, socket=sock)
    status = complete(daemon, sites, routes={"prompts": "host"})
    assert status["status"] == "READY"
    out = tmp_path / "out"
    with serving(daemon):
        manifest = client.fetch(sock, "r1", out)
    names = ["manifest.json", "tasks/gemm.sqlite", "tasks/prompts.sqlite"]
    assert [entry["name"] for entry in manifest["files"]] == names
    assert not manifest["merged"] and "merger" in manifest["note"]
    assert (
        sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()) == names
    )
    delivered = read(out / "manifest.json")
    assert delivered["note"] == manifest["note"] and delivered["merge"] is None
    for found, alias in (
        (task(daemon), "test"),
        (task(daemon, name="prompts"), "host"),
    ):
        sealed = Site(sites[alias]).folder(found["attempt"]) / "perfdb.sqlite"
        assert digest(out / "tasks" / (found["task"] + ".sqlite")) == digest(sealed)
        [origin] = [t for t in delivered["tasks"] if t["task"] == found["task"]]
        assert (origin["attempt"], origin["site"]) == (found["attempt"], alias)
        [database] = [
            d for d in delivered["databases"] if d["tasks"] == [found["task"]]
        ]
        assert (database["merged"], database["digest"]) == (False, digest(sealed))


def test_several_tasks_are_merged_by_the_isolated_merger(
    station, sock, tmp_path, merger
):
    start, site, rev, _ = station
    control, command = merger
    add_parts(site, rev, "prompts")
    sites = {"test": site, "host": second_site(site, tmp_path)}
    daemon = start(
        sites=sites, socket=sock, interval=0.01, isolation={"merger": command}
    )
    status = complete(daemon, sites, routes={"prompts": "host"})
    # The bundle was staged at the sites by hand. Its archive is not here yet.
    archive = daemon.paths.bundle(status["bundle"])
    assert status["status"] == "AGGREGATING" and archive.name in status["detail"]
    assert not (control / "calls").exists()
    archive.write_bytes(b"the bundle archive")
    time.sleep(0.05)
    daemon.round()
    status = daemon.handler.status("r1")
    assert (status["status"], status["detail"]) == ("READY", None)
    out = tmp_path / "out"
    with serving(daemon):
        manifest = client.fetch(sock, "r1", out)
    assert [e["name"] for e in manifest["files"]] == ["manifest.json", "perfdb.sqlite"]
    assert manifest["merged"] and manifest["note"] is None
    accepted = [daemon.paths.task("r1", name) for name in ("gemm", "prompts")]
    merged = out / "perfdb.sqlite"
    # One database holds the runs of both tasks, under new keys.
    with closing(sqlite3.connect(merged)) as db:
        assert db.execute("SELECT run_id, invocation_id FROM run").fetchall() == [
            (1, 1),
            (2, 2),
        ]
    delivered = read(out / "manifest.json")
    assert delivered["databases"] == [
        dict(
            file="perfdb.sqlite",
            merged=True,
            tasks=["gemm", "prompts"],
            digest=digest(merged),
            size=merged.stat().st_size,
        )
    ]
    gemm, prompts = task(daemon), task(daemon, name="prompts")
    assert "parent" not in delivered["merge"]
    for item in delivered["tasks"] + delivered["merge"]["inputs"]:
        assert not {"node", "job"} & item.keys()
    for item in delivered["merge"]["inputs"]:
        assert not {"lane", "control", "checkpoint"} & item.keys()
        for key in ("revision", "ref", "tip"):
            assert item[key] == delivered[key]
    # The merger's own record says which accepted results went in.
    assert [
        (item["part"], item["attempt"], item["site"], item["digest"])
        for item in delivered["merge"]["inputs"]
    ] == [
        ("gemm", gemm["attempt"], "test", digest(accepted[0])),
        ("prompts", prompts["attempt"], "host", digest(accepted[1])),
    ]
    assert [(t["task"], t["site"], t["digest"]) for t in delivered["tasks"]] == [
        ("gemm", "test", digest(accepted[0])),
        ("prompts", "host", digest(accepted[1])),
    ]
    assert (control / "calls").read_text() == "merge\n"


@pytest.mark.parametrize("fault", ["crash", "refusal", "damaged", "incomplete"])
def test_failed_merge_is_repeated_and_never_touches_accepted_results(
    station, tmp_path, merger, fault
):
    start, site, rev, _ = station
    control, command = merger
    add_parts(site, rev, "prompts")
    sites = {"test": site, "host": second_site(site, tmp_path)}
    daemon = start(sites=sites, interval=0.01, isolation={"merger": command})
    daemon.handler.submit(TINY | {"request": "r1", "routes": {"prompts": "host"}})
    daemon.round()
    daemon.paths.bundle(daemon.handler.status("r1")["bundle"]).write_bytes(b"archive")
    (control / "fault").write_text(fault)
    for found in daemon.handler.status("r1")["tasks"]:
        Site(sites[found["site"]]).work(found["attempt"])
    daemon.round()
    failing = daemon.handler.status("r1")
    assert failing["status"] == "AGGREGATING"
    assert failing["detail"].startswith("aggregation failed")
    accepted = {
        name: digest(daemon.paths.task("r1", name)) for name in ("gemm", "prompts")
    }
    for _ in range(2):
        time.sleep(0.05)
        daemon.round()
    # Three failures in a row are worth a person's attention.
    alerted = daemon.handler.status("r1")
    assert alerted["status"] == "NEEDS_ATTENTION"
    assert daemon.handler.failures("r1")["failures"] == [
        dict(request="r1", task=None, reason=alerted["detail"])
    ]
    assert alerted["counts"] == {"ACCEPTED": 2} and alerted["files"] == []
    kept = sorted(
        str(p.relative_to(daemon.paths.request("r1")))
        for p in daemon.paths.request("r1").rglob("*")
        if p.is_file()
    )
    assert kept == ["tasks/gemm.sqlite", "tasks/prompts.sqlite"]
    with pytest.raises(ValueError, match="no result yet"):
        daemon.handler.manifest("r1")
    # The cause is repaired. The next attempt delivers without anyone asking.
    (control / "fault").unlink()
    time.sleep(0.05)
    daemon.round()
    ready = daemon.handler.status("r1")
    assert (ready["status"], ready["detail"]) == ("READY", None)
    assert daemon.handler.failures("r1")["failures"] == []
    assert accepted == {
        name: digest(daemon.paths.task("r1", name)) for name in ("gemm", "prompts")
    }
    assert (control / "calls").read_text() == "merge\n" * 4
    assert [t["attempts"] for t in ready["tasks"]] == [1, 1]
    assert len(folders(sites["test"])) == len(folders(sites["host"])) == 1


# -- status and wait -------------------------------------------------------


def test_wait_ends_with_the_status_a_workflow_job_needs(
    station, sock, monkeypatch, tmp_path
):
    start, site, *_ = station
    daemon = start(socket=sock)
    given = TINY | {"request": "r1", "node": "node1", "retries": 0}

    def wait(request="r1", **options):
        return waited(sock, request, monkeypatch, tmp_path, **options)

    with serving(daemon):
        daemon.handler.submit(given)
        code, shown, output, summary = wait(timeout=0)
        assert (code, output) == (75, "status=RUNNING\n")
        assert "Status         SUBMITTED" in shown and "Wait again" in shown
        assert "`r1`: RUNNING" in summary
        daemon.round()
        attempt = task(daemon)["attempt"]
        code, shown, output, _ = wait(timeout=0)
        assert (code, output) == (75, "status=RUNNING\n")
        # The progress block in the run summary.
        assert (
            "Request        r1\n"
            "Status         ACTIVE\n"
            "\n"
            "Tasks             1\n"
            "Accepted          0\n"
            "Running           0\n"
            "Queued            1\n"
            "Failed            0\n"
        ) in shown
        fail(site, attempt, reason="collector exit 7, see site stderr")
        daemon.round()
        code, shown, output, summary = wait()
        assert (code, output) == (1, "status=NEEDS_ATTENTION\n")
        # Both the log and the run summary say where to look.
        for text in (shown, summary):
            assert "Task gemm of r1 is NEEDS_ATTENTION" in text
            for value in (attempt, "node1", "collector exit 7, see site stderr"):
                assert value in text
            assert "site      test" in text and f"job       {attempt}" in text
            assert f"attempts/{attempt}/" in text
        assert "`r1`: NEEDS_ATTENTION" in summary
        daemon.handler.retry("r1", "gemm", attempt, "node2")
        code, _, output, _ = wait(timeout=0)
        assert (code, output) == (75, "status=RUNNING\n")
        daemon.round()
        Site(site).work(task(daemon)["attempt"])
        daemon.round()
        code, shown, output, summary = wait()
        assert (code, output) == (0, "status=READY\n")
        assert "Accepted          1" in shown and "`r1`: READY" in summary
        daemon.handler.confirm("r1", dict(artifact="perfdb-r1-7-1"))
        code, _, output, _ = wait()
        assert (code, output) == (0, "status=DELIVERED\n")
        daemon.handler.submit(TINY | {"request": "r2"})
        daemon.handler.cancel("r2")
        code, _, output, summary = wait("r2")
        assert (code, output) == (2, "status=CANCELLED\n")
        assert "`r2`: CANCELLED" in summary
        with pytest.raises(client.Refused, match="unknown request"):
            wait("r9", timeout=0)


def test_wait_outlives_a_daemon_restart(station, sock):
    start, site, *_ = station
    daemon = start(socket=sock)
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    attempt = task(daemon)["attempt"]
    shown, codes = io.StringIO(), []
    waiter = threading.Thread(
        target=lambda: codes.append(
            client.wait(sock, "r1", timeout=60, interval=0.02, out=shown)
        ),
        daemon=True,
    )
    with serving(daemon):
        waiter.start()
        until(lambda: "Queued            1" in shown.getvalue())
    Path(sock).unlink()
    daemon.store.close()
    # The Daemon is gone. The job that waits must neither fail nor finish.
    until(lambda: "Still waiting" in shown.getvalue())
    assert waiter.is_alive() and codes == []
    Site(site).work(attempt)
    daemon = start(socket=sock)
    with serving(daemon):
        daemon.round()
        waiter.join(30)
    assert codes == [0] and "Status         READY" in shown.getvalue()
    assert shown.getvalue().count("Still waiting") == 1


def test_wait_without_any_daemon_reports_that_it_is_still_waiting(
    sock, monkeypatch, tmp_path
):
    code, shown, output, summary = waited(
        sock, "r1", monkeypatch, tmp_path, timeout=0.05
    )
    assert (code, output) == (75, "status=RUNNING\n")
    assert shown.count("Still waiting") == 1 and "`r1`: RUNNING" in summary


def test_socket_answers_a_broken_request_and_goes_on(station, sock):
    start, *_ = station
    daemon = start(socket=sock)
    with serving(daemon):
        for line in (
            b"not json\n",
            b"[1, 2]\n",
            b'{"op": "explode"}\n',
            b'{"op": "submit"}\n',
            b'{"op": "status", "request": "../scheduler"}\n',
            b'{"op": "fetch", "request": "r1"}\n',
            b'{"op": "ping"}\n',
            b'{"op": "status"}',
        ):
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as raw:
                raw.connect(sock)
                raw.sendall(line)
                raw.shutdown(socket.SHUT_WR)
                with raw.makefile("rb") as stream:
                    answer = json.loads(stream.readline())
            assert answer["ok"] is False and answer["error"], line
        assert client.call(sock, dict(op="status")) == {"requests": []}
        # File permissions decide who may submit: the owner and one group.
        assert stat.S_IMODE(os.stat(sock).st_mode) == 0o660


# -- fetch and confirm -----------------------------------------------------


def test_fetch_checks_every_file_and_only_writes_a_new_directory(
    station, sock, tmp_path
):
    start, site, *_ = station
    daemon = start(socket=sock)
    with serving(daemon):
        daemon.handler.submit(TINY | {"request": "r1"})
        with pytest.raises(client.Refused, match="no result yet"):
            client.fetch(sock, "r1", tmp_path / "early")
        assert not (tmp_path / "early").exists()
        assert complete(daemon, {"test": site})["status"] == "READY"
        out = tmp_path / "out"
        manifest = client.fetch(sock, "r1", out)
        kept = {p.name: p.read_bytes() for p in out.iterdir()}
        assert sorted(kept) == ["manifest.json", "perfdb.sqlite"]
        # A directory that holds anything else is never written into.
        for name, content in (
            ("notes.txt", b"someone's notes"),
            ("perfdb.sqlite", b"another database"),
        ):
            taken = tmp_path / ("taken-by-" + name)
            taken.mkdir()
            (taken / name).write_bytes(content)
            with pytest.raises(ValueError, match="new or empty"):
                client.fetch(sock, "r1", taken)
            assert {p.name: p.read_bytes() for p in taken.iterdir()} == {name: content}
        # Where the complete result already is, the same command changes nothing.
        try:
            assert client.fetch(sock, "r1", out) == manifest
        except ValueError as refused:
            assert "new or empty" in str(refused)
        assert {p.name: p.read_bytes() for p in out.iterdir()} == kept
        empty = tmp_path / "empty"
        empty.mkdir()
        assert client.fetch(sock, "r1", empty) == manifest
        # Only what the manifest lists can leave the result directory.
        for name in (
            "../scheduler.sqlite",
            "tasks/gemm.sqlite",
            "/etc/hostname",
            "perfdb.sqlite/..",
            "",
        ):
            with pytest.raises(client.Refused):
                client.call(sock, dict(op="fetch", request="r1", file=name))
        # A delivered result can be fetched again, for example by a later run.
        daemon.handler.confirm("r1", dict(artifact="perfdb-r1-7-1"))
        again = tmp_path / "again"
        assert client.fetch(sock, "r1", again) == manifest
        assert {p.name: p.read_bytes() for p in again.iterdir()} == kept


@pytest.mark.parametrize("damage", ["truncated", "altered", "grown"])
def test_fetch_refuses_a_file_that_differs_from_the_manifest(
    station, sock, tmp_path, damage
):
    start, site, *_ = station
    daemon = start(socket=sock)
    complete(daemon, {"test": site})
    delivered = daemon.paths.request("r1") / "perfdb.sqlite"
    genuine = delivered.read_bytes()
    delivered.unlink()
    delivered.write_bytes(
        dict(
            truncated=genuine[:-1],
            altered=genuine[:-1] + b"\xff",
            grown=genuine + b"\x00",
        )[damage]
    )
    with serving(daemon):
        # A wrong size is seen by the Daemon before it sends anything. A wrong
        # byte is seen by the Client, which then asks for the same rebuild.
        with pytest.raises((client.Refused, ValueError), match="rebuil"):
            client.fetch(sock, "r1", tmp_path / "out")
        assert not (tmp_path / "out").exists()
        assert daemon.handler.status("r1")["status"] == "AGGREGATING"
        daemon.round()
        # Rebuilt from the accepted copy, the result is the genuine one again.
        client.fetch(sock, "r1", tmp_path / "out")
    assert (tmp_path / "out" / "perfdb.sqlite").read_bytes() == genuine


def test_confirmation_is_recorded_once_and_a_later_run_adds_its_own(station):
    start, site, *_ = station
    daemon = start()
    saved = dict(
        artifact="perfdb-r1-7001-1",
        artifact_id="11",
        url="https://github.invalid/artifacts/11",
        repository="example/collections",
        run_id="7001",
        run_attempt="1",
    )
    daemon.handler.submit(TINY | {"request": "r1"})
    with pytest.raises(ValueError, match="no result yet"):
        daemon.handler.confirm("r1", saved)
    with pytest.raises(ValueError, match="unknown request"):
        daemon.handler.confirm("r9", saved)
    assert complete(daemon, {"test": site})["status"] == "READY"
    for invalid in (
        {},
        {"run_id": "7001"},
        {"artifact": ""},
        {"artifact": 11},
        {"artifact": "perfdb", "note": "unknown key"},
        "perfdb-r1-7001-1",
    ):
        with pytest.raises(ValueError, match="invalid delivery record"):
            daemon.handler.confirm("r1", invalid)
    assert daemon.handler.status("r1")["delivery"] == []
    for _ in range(2):
        assert daemon.handler.confirm("r1", saved) == dict(
            request="r1", status="DELIVERED"
        )
    [entry] = daemon.handler.status("r1")["delivery"]
    assert {k: v for k, v in entry.items() if k != "confirmed"} == saved
    assert entry["confirmed"]
    # The save job is re-run, or a later run follows the request. Each saves
    # under its own artifact name and says so.
    rerun = saved | {"artifact": "perfdb-r1-7001-2", "run_attempt": "2"}
    other = saved | {"artifact": "perfdb-r1-7002-1", "run_id": "7002"}
    for record in (rerun, other, rerun, saved):
        assert daemon.handler.confirm("r1", record)["status"] == "DELIVERED"
    assert [e["artifact"] for e in daemon.handler.status("r1")["delivery"]] == [
        saved["artifact"],
        rerun["artifact"],
        other["artifact"],
    ]
    assert daemon.handler.manifest("r1")["files"]


# -- the command line ------------------------------------------------------


def test_command_line_takes_a_request_from_submission_to_confirmation(
    station, sock, tmp_path, monkeypatch, capsys
):
    start, site, *_ = station
    daemon = start(socket=sock, trusted_repositories=["42"])
    for name, value in dict(
        GITHUB_ACTIONS="true",
        GITHUB_REPOSITORY="example/collections",
        GITHUB_REPOSITORY_ID="42",
        GITHUB_RUN_ID="7001",
        GITHUB_RUN_ATTEMPT="1",
        GITHUB_OUTPUT=str(tmp_path / "output"),
        GITHUB_STEP_SUMMARY=str(tmp_path / "summary"),
    ).items():
        monkeypatch.setenv(name, value)
    submit = ("submit", "--request", "r7001", "--profile", "tiny")
    version = ("--simopus-revision", "v1")

    def printed():
        return capsys.readouterr()

    with serving(daemon):
        assert cli(sock, *submit, *version, "--node", "node1") == 0
        answer = json.loads(printed().out)
        assert answer == dict(
            request="r7001", status="SUBMITTED", created=True, detail=None
        )
        assert cli(sock, *submit, *version, "--node", "node1") == 0
        assert json.loads(printed().out)["created"] is False
        assert cli(sock, *submit, *version, "--node", "node2") == 1
        assert "Request refused" in printed().err
        [request] = daemon.store.requests()
        assert request["resolved"]["origin"]["run_id"] == "7001"
        assert request["submission"] == dict(
            input=dict(kind="profile", name="tiny"),
            simopus_revision="v1",
            node="node1",
        )
        assert cli(sock, "wait", "r7001", "--timeout", 0, "--interval", 0.01) == 75
        daemon.round()
        assert cli(sock, "status", "r7001") == 0
        assert "Status         ACTIVE" in printed().out
        assert cli(sock, "status", "r7001", "--json") == 0
        shown = json.loads(printed().out)
        assert shown["tasks"][0]["status"] == "QUEUED"
        assert cli(sock, "status") == 0
        assert [r["request"] for r in json.loads(printed().out)["requests"]] == [
            "r7001"
        ]
        assert cli(sock, "fetch", "r7001", "--output", tmp_path / "early") == 1
        assert "Request refused" in printed().err
        Site(site).work(shown["tasks"][0]["attempt"])
        daemon.round()
        assert cli(sock, "wait", "r7001", "--interval", 0.01) == 0
        assert (tmp_path / "output").read_text().splitlines() == [
            "status=RUNNING",
            "status=READY",
        ]
        out = tmp_path / "result"
        assert cli(sock, "fetch", "r7001", "--output", out) == 0
        listed = json.loads(printed().out)
        assert sorted(p.name for p in out.iterdir()) == sorted(
            entry["name"] for entry in listed["files"]
        )
        taken = tmp_path / "taken"
        taken.mkdir()
        (taken / "notes.txt").write_text("someone's notes")
        assert cli(sock, "fetch", "r7001", "--output", taken) == 1
        assert "new or empty" in printed().err
        saved = (
            "confirm",
            "r7001",
            "--artifact",
            "perfdb-r7001-7001-1",
            "--artifact-id",
            "11",
            "--artifact-url",
            "https://github.invalid/artifacts/11",
        )
        for _ in range(2):
            assert cli(sock, *saved) == 0
            assert json.loads(printed().out) == dict(
                request="r7001", status="DELIVERED"
            )
        [entry] = daemon.handler.status("r7001")["delivery"]
        assert {k: v for k, v in entry.items() if k != "confirmed"} == dict(
            artifact="perfdb-r7001-7001-1",
            artifact_id="11",
            url="https://github.invalid/artifacts/11",
            repository="example/collections",
            run_id="7001",
            run_attempt="1",
        )
        assert cli(sock, "wait", "r7001", "--interval", 0.01) == 0
        # A repository the Daemon does not trust is told so, not ignored.
        monkeypatch.setenv("GITHUB_REPOSITORY_ID", "43")
        assert cli(sock, "submit", "--request", "r7002", "--profile", "tiny", *version)
        assert "Request refused" in printed().err
        assert cli(sock, "status", "r7002") == 1
        assert "Request refused" in printed().err
    # Without a Daemon every command but `wait` fails at once, and says why.
    # Its exit status differs from an answer about a request.
    assert cli(sock, "status", "r7001") == 69
    assert "cannot reach the Daemon" in printed().err


def test_command_line_reports_failures_and_carries_operator_actions(
    station, sock, tmp_path, monkeypatch, capsys
):
    start, site, *_ = station
    container_site(site)
    host = second_site(site, tmp_path)
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = queue.site(site)
    daemon = start(sites={"test": site, "host": host}, socket=sock)
    monkeypatch.setenv("SIMOPUS_COLLECTION_SOCKET", sock)

    def printed():
        return capsys.readouterr()

    with serving(daemon):
        assert (
            main(
                ["submit", "--request", "r1", "--profile", "tiny"]
                + ["--simopus-revision", "v1", "--retries", "2"]
            )
            == 0
        )
        daemon.round()
        first = task(daemon)["attempt"]
        assert main(["failures", "r1"]) == 0
        assert printed().out.strip().endswith("Nothing failed.")
        # One attempt is cancelled by name. Both parts of the name are needed.
        assert main(["cancel", "r1", "--task", "gemm"]) == 1
        assert "both the task and its attempt" in printed().err
        assert main(["cancel", "r1", "--task", "gemm", "--attempt", first]) == 0
        printed()
        daemon.round()
        daemon.round()
        assert main(["wait", "r1", "--interval", "0.01"]) == 1
        assert main(["failures", "r1"]) == 0
        report = printed().out
        for value in ("gemm", first, "300", "CANCELLED", "test", f"attempts/{first}/"):
            assert value in report
        assert main(["failures", "r1", "--json"]) == 0
        [failure] = json.loads(printed().out)
        assert (failure["attempt"], failure["job"], failure["site"]) == (
            first,
            "300",
            "test",
        )
        assert main(["failures", "--json"]) == 0
        assert json.loads(printed().out) == [failure]
        # A directed retry names the failed attempt and a node.
        assert main(["retry", "r1", "gemm", first]) == 1
        assert "replacement site or node" in printed().err
        assert main(["retry", "r1", "gemm", first, "--node", "node2"]) == 0
        assert "Status         ACTIVE" in printed().out
        assert main(["retry", "r1", "gemm", first, "--node", "node2"]) == 1
        assert "obsolete or ineligible" in printed().err
        daemon.round()
        assert "--nodelist=node2" in queue.calls("sbatch")[-1].split()
        # The queued job is moved to the other site.
        assert main(["reroute", "r1", "--site", "nowhere"]) == 1
        printed()
        assert main(["reroute", "r1", "--site", "host", "--task", "gemm"]) == 0
        assert json.loads(printed().out) == dict(
            request="r1", registered=["gemm"], unchanged=[]
        )
        for _ in range(3):
            daemon.round()
        moved = task(daemon)
        assert (moved["status"], moved["site"]) == ("QUEUED", "host")
        assert queue.calls("scancel") == ["300", "301"]
        # The whole request is cancelled, twice.
        for _ in range(2):
            assert main(["cancel", "r1"]) == 0
            assert json.loads(printed().out) == dict(request="r1", status="CANCELLED")
        assert main(["wait", "r1", "--interval", "0.01"]) == 2
        assert main(["reroute", "r1", "--site", "host"]) == 1
        assert "not active" in printed().err


def test_submit_of_a_request_that_can_never_be_planned_is_not_a_success(
    station, sock, capsys
):
    start, *_ = station
    daemon = start(socket=sock)
    command = ("submit", "--request", "r1", "--profile", "tiny")
    command += ("--simopus-revision", "v1", "--routes", '{"typo": "test"}')
    with serving(daemon):
        assert cli(sock, *command) == 0
        daemon.round()
        assert cli(sock, *command) == 1
        shown = json.loads(capsys.readouterr().out.split("}\n", 1)[1])
        assert shown["status"] == "NEEDS_ATTENTION" and "typo" in shown["detail"]
        assert cli(sock, "wait", "r1", "--interval", 0.01) == 1


def test_rerunning_the_three_jobs_at_any_stage_never_measures_again(
    station, sock, tmp_path, monkeypatch
):
    start, site, *_ = station
    daemon = start(socket=sock)
    monkeypatch.setenv("GITHUB_RUN_ID", "7001")
    submit = ("submit", "--request", "r7001", "--profile", "tiny")

    def workflow(attempt):
        """One run attempt: submit, wait one segment, save when there is a result."""
        monkeypatch.setenv("GITHUB_RUN_ATTEMPT", str(attempt))
        assert cli(sock, *submit, "--simopus-revision", "v1") == 0
        code = cli(sock, "wait", "r7001", "--timeout", 0, "--interval", 0.01)
        if code:
            return code
        saved = tmp_path / f"artifact-{attempt}"
        assert cli(sock, "fetch", "r7001", "--output", saved) == 0
        name = f"perfdb-r7001-7001-{attempt}"
        assert cli(sock, "confirm", "r7001", "--artifact", name) == 0
        return saved

    with serving(daemon):
        assert workflow(1) == 75
        daemon.round()
        assert workflow(2) == 75
        Site(site).work(task(daemon, "r7001")["attempt"])
        daemon.round()
        first = workflow(3)
        # The upload is repeated, or a finished run is simply run once more.
        second = workflow(4)
    assert digest(first / "perfdb.sqlite") == digest(second / "perfdb.sqlite")
    status = daemon.handler.status("r7001")
    assert status["status"] == "DELIVERED"
    assert [entry["run_attempt"] for entry in status["delivery"]] == ["3", "4"]
    assert rows(daemon, "SELECT count(*) FROM requests") == [(1,)]
    assert task(daemon, "r7001")["attempts"] == 1 and len(folders(site)) == 1


def test_collect_run_again_follows_the_same_request(
    station, sock, tmp_path, monkeypatch
):
    start, site, *_ = station
    daemon = start(socket=sock, interval=0.02)
    out = tmp_path / "results"
    command = ("collect", "--profile", "tiny", "--simopus-revision", "v1")
    command += ("--output", out, "--interval", 0.02)

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt("the terminal was closed while waiting")

    with serving(daemon):
        with monkeypatch.context() as patch:
            patch.setattr(client, "wait", interrupted)
            with pytest.raises(KeyboardInterrupt):
                cli(sock, *command)
        [request] = daemon.handler.status()["requests"]
        assert request["request"].startswith("c") and not out.exists()
    with operating(daemon, {"test": site}):
        assert cli(sock, *command) == 0
    assert sorted(p.name for p in out.iterdir()) == ["manifest.json", "perfdb.sqlite"]
    assert read(out / "manifest.json")["request"] == request["request"]
    assert [r["request"] for r in daemon.handler.status()["requests"]] == [
        request["request"]
    ]
    assert len(folders(site)) == 1
    # Another output directory asks for another collection.
    params = dict(input=dict(kind="profile", name="tiny"), simopus_revision="v1")
    assert client.derived_request(params, out) == request["request"]
    assert client.derived_request(params, tmp_path / "other") != request["request"]
    assert client.derived_request(params | {"retries": 2}, out) != request["request"]


def test_collect_run_again_after_an_interrupted_fetch_completes_the_result(
    station, sock, tmp_path, monkeypatch
):
    start, site, *_ = station
    daemon = start(socket=sock, interval=0.02)
    out = tmp_path / "results"
    command = ("collect", "--profile", "tiny", "--simopus-revision", "v1")
    command += ("--output", out, "--interval", 0.02)
    real = client.call

    def cut(path, message, sink=None):
        if message.get("op") == "fetch" and message.get("file") == "perfdb.sqlite":
            raise KeyboardInterrupt("interrupted while the database was on its way")
        return real(path, message, sink)

    with operating(daemon, {"test": site}):
        with monkeypatch.context() as patch:
            patch.setattr(client, "call", cut)
            with pytest.raises(KeyboardInterrupt):
                cli(sock, *command)
        # The Client keeps no state. The same command is simply run again.
        assert cli(sock, *command) == 0
    sealed = Site(site).folder(folders(site)[0]) / "perfdb.sqlite"
    assert digest(out / "perfdb.sqlite") == digest(sealed)
    assert len(daemon.handler.status()["requests"]) == 1 and len(folders(site)) == 1


# -- the running Daemon and its maintenance --------------------------------


def test_running_daemon_takes_a_request_from_submission_to_delivery(
    station, sock, tmp_path
):
    start, site, *_ = station
    daemon = start(socket=sock, interval=0.02)

    def status():
        return client.call(sock, dict(op="status", request="r1"))

    with operating(daemon):
        answer = client.call(sock, dict(op="submit", params=TINY | {"request": "r1"}))
        assert answer["created"]
        until(lambda: [t["status"] for t in status()["tasks"]] == ["QUEUED"])
        Site(site).work(status()["tasks"][0]["attempt"])
        shown = io.StringIO()
        assert client.wait(sock, "r1", timeout=30, interval=0.02, out=shown) == 0
        client.fetch(sock, "r1", tmp_path / "out")
        entry = dict(artifact="perfdb-r1-1-1")
        assert client.call(sock, dict(op="confirm", request="r1", entry=entry)) == dict(
            request="r1", status="DELIVERED"
        )
    assert not Path(sock).exists()
    assert (tmp_path / "out" / "perfdb.sqlite").is_file() and len(folders(site)) == 1
    # The loop also keeps a backup of the scheduler database.
    assert list(daemon.paths.backups.glob("scheduler-*.sqlite"))


def test_service_stops_cleanly_and_a_killed_one_is_replaced(station, sock, tmp_path):
    start, site, *_ = station
    daemon = start(socket=sock, interval=0.05)
    daemon.store.close()
    # Only the settings file is used from here on. The service creates the rest.
    data = daemon.paths.data
    shutil.rmtree(data)
    services = []

    def serve():
        log = (tmp_path / f"service-{len(services)}.log").open("wb")
        service = subprocess.Popen(
            [sys.executable, OFFLINE, "simopus_collection_daemon", "serve"]
            + ["--config", str(tmp_path / "daemon.json")],
            stdout=log,
            stderr=log,
        )
        services.append(service)
        until(lambda: answers(sock))
        return service

    def status():
        return client.call(sock, dict(op="status", request="r1"))

    try:
        first = serve()
        client.call(sock, dict(op="submit", params=TINY | {"request": "r1"}))
        until(lambda: status()["counts"] == {"QUEUED": 1})
        attempt = status()["tasks"][0]["attempt"]
        # Nobody but the service account reads the state or the results.
        assert stat.S_IMODE(data.stat().st_mode) == 0o700
        assert stat.S_IMODE((data / "scheduler.sqlite").stat().st_mode) == 0o600
        assert stat.S_IMODE(os.stat(sock).st_mode) == 0o660
        first.kill()
        first.wait(30)
        # What it committed may still sit in the write-ahead log. The backup
        # command reads through it, and never writes over an earlier copy.
        settings, copy = tmp_path / "daemon.json", tmp_path / "killed.sqlite"
        assert main(["backup", str(copy), "--config", str(settings)]) == 0
        assert rows_of(copy, "SELECT status FROM attempts") == [("QUEUED",)]
        assert main(["backup", str(copy), "--config", str(settings)]) == 1
        # Killed outright, it leaves its socket behind. The next one takes over.
        assert Path(sock).exists()
        second = serve()
        assert status()["tasks"][0]["attempt"] == attempt
        Site(site).work(attempt)
        shown = io.StringIO()
        assert client.wait(sock, "r1", timeout=30, interval=0.02, out=shown) == 0
        second.terminate()
        assert second.wait(30) == 0
    finally:
        for service in services:
            if service.poll() is None:
                service.kill()
                service.wait(30)
    assert not Path(sock).exists() and len(folders(site)) == 1
    # After a clean stop the database file alone holds everything.
    shutil.copy2(data / "scheduler.sqlite", tmp_path / "copied.sqlite")
    assert rows_of(
        tmp_path / "copied.sqlite", "SELECT request_id, status FROM requests"
    ) == [("r1", "READY")]


def test_new_request_wakes_the_main_loop(station, sock):
    start, *_ = station
    daemon = start(socket=sock, interval=600)
    with operating(daemon):
        client.call(sock, dict(op="submit", params=TINY | {"request": "r1"}))
        until(
            lambda: (
                client.call(sock, dict(op="status", request="r1"))["counts"]
                == {"QUEUED": 1}
            )
        )


def test_second_daemon_on_the_same_data_refuses_to_run(station, sock):
    start, *_ = station
    daemon = start(socket=sock, interval=0.02)
    with operating(daemon):
        with pytest.raises(SystemExit, match="another Daemon"):
            start(socket=sock).run()
        # The one that runs is not disturbed. Its socket is still its own.
        assert client.call(sock, dict(op="status")) == {"requests": []}
    assert not Path(sock).exists()
    # Once it has stopped, another may take the data directory over.
    with operating(start(socket=sock, interval=0.02)):
        assert answers(sock)


def test_backups_are_consistent_copies_and_old_ones_are_pruned(station):
    start, *_ = station
    daemon = start(backup={"interval": 3600, "keep": 2})
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    old = [f"scheduler-200{n}0101T000000Z.sqlite" for n in (1, 2, 3)]
    for name in old:
        (daemon.paths.backups / name).write_bytes(b"an older copy")
    (daemon.paths.backups / "notes.txt").write_text("not a backup")
    daemon.maintain()
    # Not due again within the backup interval.
    daemon.handler.submit(TINY | {"request": "r2"})
    daemon.maintain()
    kept = sorted(p.name for p in daemon.paths.backups.iterdir())
    assert len(kept) == 3 and kept[:2] == ["notes.txt", old[-1]]
    with closing(sqlite3.connect(daemon.paths.backups / kept[2])) as copy:
        assert copy.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert copy.execute("SELECT request_id, status FROM requests").fetchall() == [
            ("r1", "ACTIVE")
        ]
        assert copy.execute("SELECT status FROM attempts").fetchall() == [("QUEUED",)]


@pytest.mark.parametrize("copy", ["file", "backup"])
def test_daemon_moved_to_another_directory_continues_without_resubmitting(
    station, tmp_path, monkeypatch, copy
):
    start, site, rev, _ = station
    add_parts(site, rev, "second")
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    done, pending = task(daemon), task(daemon, name="second")
    Site(site).work(done["attempt"])
    daemon.round()
    assert task(daemon)["status"] == "ACCEPTED"
    old, moved = daemon.paths, tmp_path / "new-server"
    moved.mkdir()
    if copy == "backup":
        # The migration step: a consistent copy, whatever state the old Daemon
        # left its files in. Here its write-ahead log is still in use.
        command = ["backup", str(moved / "scheduler.sqlite")]
        assert main([*command, "--config", str(tmp_path / "daemon.json")]) == 0
    daemon.store.close()
    if copy == "file":
        # After a clean stop the database file alone holds everything.
        shutil.copy2(old.database, moved / "scheduler.sqlite")
    shutil.copytree(old.bundles, moved / "bundles")
    shutil.copytree(old.results, moved / "results")
    shutil.rmtree(old.data)
    daemon = start(data=str(moved))
    with site_calls(monkeypatch) as seen:
        daemon.round()
        same = task(daemon, name="second")
        assert (same["status"], same["attempt"], same["job"]) == (
            "QUEUED",
            pending["attempt"],
            pending["job"],
        )
        Site(site).work(pending["attempt"])
        daemon.round()
    assert "submit" not in [action for action, _ in seen]
    # The result accepted before the move came along. It is not fetched again.
    assert done["attempt"] not in [attempt for _, attempt in seen]
    assert daemon.handler.status("r1")["status"] == "READY"
    assert len(folders(site)) == 2


def test_daemon_restored_from_a_backup_alone_fetches_accepted_results_again(
    station, tmp_path
):
    start, site, rev, _ = station
    add_parts(site, rev, "second")
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    done, pending = task(daemon), task(daemon, name="second")
    Site(site).work(done["attempt"])
    daemon.round()
    assert task(daemon)["status"] == "ACCEPTED"
    daemon.backup()
    [copy] = daemon.paths.backups.glob("scheduler-*.sqlite")
    # The server is lost with its disk. Only the copy kept elsewhere survives.
    restored = tmp_path / "restored"
    restored.mkdir()
    shutil.copy2(copy, restored / "scheduler.sqlite")
    daemon.store.close()
    shutil.rmtree(daemon.paths.data)
    daemon = start(data=str(restored), interval=0.01)
    daemon.round()
    same = task(daemon, name="second")
    assert (same["status"], same["attempt"]) == ("QUEUED", pending["attempt"])
    Site(site).work(pending["attempt"])
    for _ in range(4):
        daemon.round()
        time.sleep(0.05)
    # Both results are still sealed at the site. Nothing is measured again.
    assert len(folders(site)) == 2
    assert daemon.handler.status("r1")["status"] == "READY"
    for found in (done, pending):
        sealed = Site(site).folder(found["attempt"]) / "perfdb.sqlite"
        assert digest(daemon.paths.task("r1", found["task"])) == digest(sealed)


def test_daemon_restored_from_a_backup_alone_still_delivers_a_ready_request(
    station, sock, tmp_path
):
    start, site, *_ = station
    daemon = start()
    assert complete(daemon, {"test": site})["status"] == "READY"
    attempt = task(daemon)["attempt"]
    daemon.backup()
    [copy] = daemon.paths.backups.glob("scheduler-*.sqlite")
    # The server is lost before any workflow saved the result.
    restored = tmp_path / "restored"
    restored.mkdir()
    shutil.copy2(copy, restored / "scheduler.sqlite")
    daemon.store.close()
    shutil.rmtree(daemon.paths.data)
    daemon = start(data=str(restored), socket=sock, interval=0.01)
    for _ in range(3):
        daemon.round()
        time.sleep(0.03)
    # The result is still sealed at the site. The workflow's save job, run
    # again, must get it without a new measurement.
    with serving(daemon):
        assert client.wait(sock, "r1", timeout=0, interval=0.01, out=io.StringIO()) == 0
        client.fetch(sock, "r1", tmp_path / "out")
    sealed = Site(site).folder(attempt) / "perfdb.sqlite"
    assert digest(tmp_path / "out" / "perfdb.sqlite") == digest(sealed)
    assert len(folders(site)) == 1


def test_results_are_kept_until_delivery_and_expire_after_the_period(
    station, monkeypatch
):
    start, site, *_ = station
    daemon = start()
    sites = {"test": site}
    for name in ("old", "renewed", "recent", "unsaved"):
        assert complete(daemon, sites, name)["status"] == "READY"
    with monkeypatch.context() as patch:
        patch.setattr(store, "now", lambda: "2001-01-01T00:00:00.000000Z")
        for name in ("old", "renewed"):
            daemon.handler.confirm(name, dict(artifact=f"perfdb-{name}-1-1"))
    daemon.handler.confirm("renewed", dict(artifact="perfdb-renewed-1-2"))
    daemon.handler.confirm("recent", dict(artifact="perfdb-recent-1-1"))
    folder = daemon.paths.request
    # Without a retention period nothing is ever removed.
    daemon.maintain()
    assert all(folder(name).is_dir() for name in ("old", "renewed", "recent"))
    daemon.store.close()
    daemon = start(retention_days=7)
    daemon.maintain()
    assert not folder("old").exists()
    assert all(folder(name).is_dir() for name in ("renewed", "recent", "unsaved"))
    # The request itself stays, and says plainly that its files are gone.
    assert daemon.handler.status("old")["status"] == "DELIVERED"
    with pytest.raises(ValueError, match="no longer kept"):
        daemon.handler.result("old", "perfdb.sqlite")
    assert daemon.handler.result("recent", "perfdb.sqlite")[0].is_file()
    assert daemon.handler.status("unsaved")["status"] == "READY"


# -- the scheduler database ------------------------------------------------


def test_every_connection_syncs_fully_and_checks_foreign_keys(station):
    start, *_ = station
    daemon = start()
    seen = []

    def settings():
        db = daemon.store.connection()
        seen.append(
            tuple(
                db.execute("PRAGMA " + name).fetchone()[0]
                for name in ("journal_mode", "synchronous", "foreign_keys")
            )
        )
        daemon.store.close()

    settings()
    handler = threading.Thread(target=settings)
    handler.start()
    handler.join(30)
    # WAL, synchronous=FULL and foreign keys, on the main loop and a handler.
    assert seen == [("wal", 2, 1)] * 2
    daemon.handler.submit(TINY | {"request": "r1"})
    request = daemon.store.get_request("r1")
    orphan = dict(id="t1", name="gemm", spec={}, gpus=1, node="", remaining=1)
    with pytest.raises(sqlite3.IntegrityError):
        daemon.store.add_tasks(dict(request, id="nobody"), [orphan])
    intent = dict(attempt="a" * 32, site="test", node="")
    with pytest.raises(sqlite3.IntegrityError):
        daemon.store.create_attempt(dict(orphan, request="r1", version=0), intent)
    assert rows(daemon, "SELECT count(*) FROM tasks") == [(0,)]
    assert rows(daemon, "SELECT count(*) FROM attempts") == [(0,)]
    assert daemon.store.get_request("r1") == request


def test_only_one_of_several_stale_writers_wins(station):
    start, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    stale = daemon.store.get_request("r1")
    ready = threading.Barrier(4, timeout=30)
    outcomes = []

    def writer(number):
        ready.wait()
        try:
            daemon.store.save_request(dict(stale, detail=f"writer {number}"))
            outcomes.append(number)
        except Conflict:
            outcomes.append(None)
        finally:
            daemon.store.close()

    threads = [threading.Thread(target=writer, args=(n,)) for n in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    [winner] = [number for number in outcomes if number is not None]
    assert len(outcomes) == 4
    assert daemon.store.get_request("r1")["detail"] == f"writer {winner}"


def test_no_transaction_is_open_while_the_daemon_waits_for_a_site(station, monkeypatch):
    start, site, *_ = station
    daemon = start()
    checked = []

    def other_writer(client, action, payload):
        assert not daemon.store.connection().in_transaction
        # Another connection can write at once: nothing holds the database.
        with closing(sqlite3.connect(daemon.paths.database, timeout=0)) as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("ROLLBACK")
        checked.append(action)

    with site_calls(monkeypatch, other_writer):
        assert complete(daemon, {"test": site})["status"] == "READY"
    assert {"describe", "observe", "submit", "retrieve"} <= set(checked)


def test_scheduler_database_holds_no_perfdb_bytes(station):
    start, site, *_ = station
    daemon = start()
    complete(daemon, {"test": site})
    daemon.handler.confirm("r1", dict(artifact="perfdb-r1-1-1"))
    sealed = Site(site).folder(task(daemon)["attempt"]) / "perfdb.sqlite"
    assert b"latency real" in sealed.read_bytes()
    with closing(sqlite3.connect(daemon.paths.database)) as db:
        for table in ("requests", "tasks", "attempts"):
            for row in db.execute(f"SELECT * FROM {table}"):
                assert all(value is None or type(value) in (int, str) for value in row)
    daemon.store.close()
    # Only where the result is, how large it is and how to recognise it.
    assert b"latency real" not in daemon.paths.database.read_bytes()
    [(accepted,)] = rows(daemon, "SELECT accepted_result FROM tasks")
    accepted = json.loads(accepted)
    assert (accepted["digest"], accepted["size"]) == (
        digest(sealed),
        sealed.stat().st_size,
    )


def test_database_of_another_version_is_not_opened(station):
    start, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.store.close()
    with closing(sqlite3.connect(daemon.paths.database)) as db:
        db.execute("PRAGMA user_version=2")
    with pytest.raises(ValueError, match="another version"):
        start()
    assert rows(daemon, "SELECT request_id FROM requests") == [("r1",)]


def test_actions_omit_private_diagnostics_and_keep_operator_details(
    station, sock, monkeypatch, tmp_path, capsys
):
    start, site, *_ = station
    daemon = start(socket=sock)
    given = TINY | {"request": "r1", "node": "node1", "retries": 0}
    daemon.handler.submit(given)
    daemon.round()
    attempt = task(daemon)["attempt"]
    reason = "node1 reported scheduler-918 at /private/worker/log"
    fail(site, attempt, reason=reason)
    daemon.round()
    request = daemon.store.get_request("r1")
    daemon.store.save_request(dict(request, detail=reason))
    with serving(daemon):
        assert cli(sock, "failures", "r1") == 0
        private = capsys.readouterr().out
        assert reason in private and f"attempts/{attempt}/" in private
        assert f"job       {attempt}" in private
        assert cli(sock, "status", "--json", "r1") == 0
        assert json.loads(capsys.readouterr().out)["tasks"][0]["node"] == "node1"

        monkeypatch.setenv("GITHUB_ACTIONS", "true")
        code, shown, output, summary = waited(sock, "r1", monkeypatch, tmp_path)
        assert (code, output) == (1, "status=NEEDS_ATTENTION\n")
        for text in (shown, summary):
            assert "test" in text and attempt in text
            assert "simopus-collection-daemon failures r1" in text
            assert "daemon host" in text
            assert "job       " not in text and "node      " not in text
        messages = [shown, summary]
        for args in (
            ("status",),
            ("status", "r1"),
            ("status", "--json", "r1"),
            ("failures", "r1"),
            ("failures", "--json"),
            (
                "submit",
                "--request",
                "r1",
                "--profile",
                "tiny",
                "--node",
                "node1",
                "--simopus-revision",
                "v1",
                "--retries",
                "0",
            ),
        ):
            assert cli(sock, *args) == 0
            messages.append(capsys.readouterr().out)
        # Wait clients already running at upgrade time send no display preference.
        for op in ("failures", "status"):
            with socket.socket(socket.AF_UNIX) as connection:
                connection.connect(sock)
                connection.sendall(
                    json.dumps(dict(op=op, request="r1")).encode() + b"\n"
                )
                messages.append(connection.makefile().readline())
        for text in messages:
            assert not any(
                key in text
                for key in (
                    "node1",
                    "scheduler-918",
                    "/private/",
                    "attempts/",
                    '"node"',
                    '"job"',
                    '"logs"',
                )
            )

        def refused(_):
            raise ValueError(reason)

        monkeypatch.setattr(daemon.handler, "status", refused)
        assert cli(sock, "status", "r1") == 1
        assert reason not in capsys.readouterr().err
    assert cli(sock, "status", "r1") == 69
    assert sock not in capsys.readouterr().err
