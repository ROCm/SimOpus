"""`collector-run`: a `simopus collector --run` command that a Daemon collects.

The command names a job and a PerfDB directory. The Client turns it into one
request, waits for it and leaves the result in that directory, where the
command itself would have left its runs. Without a Daemon it says so, and the
command collects on its own machine.
"""

import io
import json
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from simopus_collection_daemon import client
from simopus_collection_daemon.__main__ import main
from test_daemon_delivery import operating
from test_daemon_faults import TINY

REVISION = "a" * 40


def empty_perfdb(folder):
    """A PerfDB as `simopus perfdb --init` leaves it, as far as the Client reads it."""
    folder.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(folder / "perfdb.sqlite")) as db:
        db.executescript(
            "create table invocation(invocation_id integer);"
            "create table run(run_id integer);"
        )
    return folder


def runs(folder):
    with closing(sqlite3.connect(folder / "perfdb.sqlite")) as db:
        return db.execute("select count(*) from run").fetchone()[0]


@pytest.fixture
def collecting(station, sock, tmp_path, monkeypatch):
    """A Daemon with its main loop and its site's worker, and a staged profile.

    The staged profile stands for the job. Building a job file needs a SimOpus
    wheel, which `test_daemon_direct` covers.
    """
    start, site, *_ = station
    daemon = start(socket=sock)
    job = tmp_path / "gemm.yaml"
    job.write_text("job")
    monkeypatch.setattr(
        client,
        "submission",
        lambda found, revision, environ: TINY | {"simopus_revision": "v1"},
    )
    with operating(daemon, {"test": site}):
        yield daemon, job


def collect(path, *options, environ=None, **keywords):
    log = io.StringIO()
    code = client.collector_run(
        path,
        list(map(str, options)),
        REVISION,
        grace=0,
        interval=0.01,
        environ=environ or {},
        log=log,
        **keywords,
    )
    return code, log.getvalue()


# -- what the command may say ----------------------------------------------


@pytest.mark.parametrize(
    "options, found",
    [
        (
            ["--config", "a.yaml", "--perfdb-dir", "out"],
            {"--config": "a.yaml", "--perfdb-dir": "out"},
        ),
        (["--plan=p.json"], {"--plan": "p.json"}),
        (
            ["--perfdb-dir=out", "--config=a=b.yaml"],
            {"--perfdb-dir": "out", "--config": "a=b.yaml"},
        ),
    ],
)
def test_job_and_perfdb_directory_are_read_from_the_command(options, found):
    assert client.collector_options(options) == found


@pytest.mark.parametrize(
    "options, reason",
    [
        (["--config", "a.yaml", "--parallel-workers", "4"], "--parallel-workers"),
        (["--config", "a.yaml", "--collect", "{}"], "--collect"),
        (["--config", "a.yaml", "--image=x"], "--image"),
        (["--config", "a.yaml", "--write-plan", "p.json"], "--write-plan"),
        (["--config", "a.yaml", "extra"], "extra"),
        (["--config"], "needs a value"),
        (["--config="], "once, with a value"),
        (["--config", "a.yaml", "--config", "b.yaml"], "once, with a value"),
        (["--config", "a.yaml", "--plan", "p.json"], "exactly one"),
        (["--perfdb-dir", "out"], "exactly one"),
        ([], "exactly one"),
    ],
)
def test_what_a_daemon_cannot_honor_is_refused_by_name(options, reason):
    with pytest.raises(ValueError, match=reason):
        client.collector_options(options)


def test_submission_carries_the_job_and_the_inputs_of_the_workflow(tmp_path):
    job = tmp_path / "gemm.yaml"
    job.write_text("collect: {}\n")
    plain = client.submission({"--config": str(job)}, REVISION, {})
    assert plain == dict(
        input=dict(kind="config", name="gemm.yaml", text="collect: {}\n"),
        simopus_revision=REVISION,
    )
    environ = dict(
        GITHUB_ACTIONS="true",
        GITHUB_REF="refs/heads/feature/x",
        SIMOPUS_COLLECTION_SITE="cluster",
        SIMOPUS_COLLECTION_GPU="mi355x",
        SIMOPUS_COLLECTION_FRAMEWORK="0.5.22",
        SIMOPUS_COLLECTION_IMAGE="",
        SIMOPUS_COLLECTION_RETRIES="2",
        SIMOPUS_COLLECTION_CPUS=" 8 ",
        SIMOPUS_COLLECTION_MEM="64G",
        SIMOPUS_COLLECTION_MINUTES="30",
    )
    plan = tmp_path / "A plan.json"
    plan.write_text("{}")
    given = client.submission({"--plan": str(plan)}, REVISION, environ)
    assert given == dict(
        input=dict(kind="plan", name="A-plan.json", text="{}"),
        simopus_revision=REVISION,
        simopus_ref="refs/heads/feature/x",
        site="cluster",
        gpu="mi355x",
        framework="0.5.22",
        retries=2,
        resources=dict(cpus_per_task=8, mem="64G", minutes=30),
    )
    # A pull request ref is no branch of the source. The Daemon looks on main.
    merge = environ | {"GITHUB_REF": "refs/pull/7/merge"}
    assert "simopus_ref" not in client.submission({"--config": str(job)}, "b", merge)
    # Outside a workflow run nothing says which branch holds the commit.
    local = environ | {"GITHUB_ACTIONS": ""}
    assert "simopus_ref" not in client.submission({"--config": str(job)}, "b", local)
    with pytest.raises(ValueError, match="SIMOPUS_COLLECTION_MINUTES is not a number"):
        client.submission(
            {"--config": str(job)}, "b", {"SIMOPUS_COLLECTION_MINUTES": "ten"}
        )


# -- no Daemon -------------------------------------------------------------


def test_command_collects_by_itself_when_no_daemon_answers(tmp_path, capsys):
    nowhere = str(tmp_path / "missing.sock")
    # Nothing about the command is judged. Its own parser does that.
    code, log = collect(nowhere, "--collect", "{}", "--parallel-workers", "4")
    assert code == client.NO_DAEMON == 3
    assert "No Collection Daemon answers" in log
    # A path that is no socket at all has no Daemon behind it either.
    (tmp_path / "file").write_text("")
    assert collect(str(tmp_path / "file"), "--config", "a.yaml")[0] == 3
    assert collect(str(tmp_path / "file" / "below"), "--config", "a.yaml")[0] == 3
    assert collect(str(tmp_path / ("long" * 40)), "--config", "a.yaml")[0] == 3
    arguments = ["--socket", nowhere, "collector-run", "--revision", REVISION]
    assert main([*arguments, "--grace", "0", "--", "--config", "a.yaml"]) == 3
    assert capsys.readouterr().out == ""


def test_daemon_that_starts_late_is_waited_for(station, sock, monkeypatch):
    start, *_ = station
    daemon = start(socket=sock)
    naps = []

    def nap(seconds):
        naps.append(seconds)
        if len(naps) == 2:
            server.append(daemon.serve())

    server = []
    monkeypatch.setattr(client.time, "sleep", nap)
    try:
        assert client.answering(sock, grace=30)
        assert len(naps) == 2
    finally:
        server[0].shutdown()
        server[0].server_close()


# -- with a Daemon ---------------------------------------------------------


def test_result_takes_the_place_of_the_empty_perfdb(collecting, tmp_path, capsys):
    daemon, job = collecting
    out = empty_perfdb(tmp_path / "out")
    # A log of the replaced file must never be applied to the new one.
    (out / "perfdb.sqlite-wal").write_bytes(b"stale")
    (out / "cache").mkdir()
    (out / "cache/kept").write_text("x")
    sock = daemon.cfg["socket"]
    code, log = collect(sock, "--config", job, "--perfdb-dir", out)
    assert code == 0, log
    request = client.derived_request(TINY | {"simopus_revision": "v1"}, str(out))
    assert f"Request {request} is" in log and "Status         READY" in log
    assert runs(out) == 1 and not (out / "perfdb.sqlite-wal").exists()
    assert sorted(p.name for p in out.iterdir()) == [
        "cache",
        "manifest.json",
        "perfdb.sqlite",
    ]
    assert (out / "cache/kept").read_text() == "x"
    assert json.loads((out / "manifest.json").read_text())["request"] == request
    # The last line of standard output is the result, as after a local collection.
    result = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert result == dict(
        status="collection_complete",
        request=request,
        database=str(out / "perfdb.sqlite"),
        files=["manifest.json", "perfdb.sqlite"],
    )
    status = daemon.handler.status(request)
    assert status["status"] == "DELIVERED"
    assert [entry["artifact"] for entry in status["delivery"]] == [str(out)]
    # The same command again finds its request and its result, and changes nothing.
    before = (out / "perfdb.sqlite").stat().st_mtime_ns
    code, _ = collect(sock, "--config", job, "--perfdb-dir", out)
    assert code == 0 and (out / "perfdb.sqlite").stat().st_mtime_ns == before
    assert len(daemon.handler.status()["requests"]) == 1
    assert len(daemon.handler.status(request)["delivery"]) == 1


def test_perfdb_directory_can_come_from_the_environment(collecting, tmp_path):
    daemon, job = collecting
    out = tmp_path / "new"
    environ = {"SIMOPUS_PERFDB_DIR": str(out)}
    code, log = collect(daemon.cfg["socket"], "--config", job, environ=environ)
    assert code == 0, log
    assert runs(out) == 1


def test_command_line_a_daemon_cannot_take_ends_as_a_usage_error(collecting):
    daemon, job = collecting
    sock = daemon.cfg["socket"]
    for options, reason in (
        (["--config", job], "name the PerfDB directory"),
        (["--config", job, "--perfdb-dir", " "], "name the PerfDB directory"),
        (["--config", job, "--perfdb-dir", "out", "--collect", "{}"], "--collect"),
        (["--perfdb-dir", "out"], "exactly one"),
    ):
        code, log = collect(sock, *options)
        assert code == 2 and "simopus collector --run: " in log and reason in log
    # Nothing was asked of the sites for a command that could not be read.
    assert daemon.handler.status()["requests"] == []


def test_perfdb_that_holds_runs_is_not_replaced(collecting, tmp_path):
    daemon, job = collecting
    out = empty_perfdb(tmp_path / "out")
    with closing(sqlite3.connect(out / "perfdb.sqlite")) as db:
        db.execute("insert into run values (7)")
        db.commit()
    kept = (out / "perfdb.sqlite").read_bytes()
    with pytest.raises(ValueError, match="already holds runs"):
        collect(daemon.cfg["socket"], "--config", job, "--perfdb-dir", out)
    assert (out / "perfdb.sqlite").read_bytes() == kept
    assert sorted(p.name for p in out.iterdir()) == ["perfdb.sqlite"]
    # A file that is no PerfDB is not replaced either.
    other = tmp_path / "other"
    other.mkdir()
    (other / "perfdb.sqlite").write_text("not a database")
    with pytest.raises(ValueError, match="already holds runs"):
        collect(daemon.cfg["socket"], "--config", job, "--perfdb-dir", other)
    assert (other / "perfdb.sqlite").read_text() == "not a database"
    with pytest.raises(ValueError, match="is not a directory"):
        collect(daemon.cfg["socket"], "--config", job, "--perfdb-dir", job)
    # No site measured for a directory that could not have taken the result.
    assert daemon.handler.status()["requests"] == []


def test_directory_of_another_result_is_not_mixed_with_this_one(collecting, tmp_path):
    daemon, job = collecting
    sock = daemon.cfg["socket"]
    first = tmp_path / "first"
    assert collect(sock, "--config", job, "--perfdb-dir", first)[0] == 0
    [request] = [r["request"] for r in daemon.handler.status()["requests"]]
    for name, content in (
        ("manifest.json", "{}"),
        ("tasks/old.sqlite", "earlier"),
    ):
        out = tmp_path / name.replace("/", "-")
        (out / name).parent.mkdir(parents=True)
        (out / name).write_text(content)
        with pytest.raises(ValueError, match="another result"):
            client.deliver(sock, request, out)
        assert (out / name).read_text() == content
        assert not (out / "perfdb.sqlite").exists()


def test_delivery_that_was_cut_off_is_completed(collecting, tmp_path):
    daemon, job = collecting
    sock = daemon.cfg["socket"]
    out = empty_perfdb(tmp_path / "out")
    assert collect(sock, "--config", job, "--perfdb-dir", out)[0] == 0
    [request] = [r["request"] for r in daemon.handler.status()["requests"]]
    delivered = (out / "perfdb.sqlite").read_bytes()
    # The PerfDB arrived. The command ended before the manifest did.
    (out / "manifest.json").unlink()
    (out / "perfdb.sqlite-journal").write_bytes(b"of the delivered file")
    client.deliver(sock, request, out)
    assert (out / "perfdb.sqlite").read_bytes() == delivered
    assert json.loads((out / "manifest.json").read_text())["request"] == request
    # The journal belongs to the file that stays, so it stays with it.
    assert (out / "perfdb.sqlite-journal").exists()
    # Nothing was replaced while the other half was still an empty PerfDB.
    half = empty_perfdb(tmp_path / "half")
    (half / "perfdb.sqlite-journal").write_bytes(b"")
    shutil.copy(out / "manifest.json", half / "manifest.json")
    client.deliver(sock, request, half)
    assert (half / "perfdb.sqlite").read_bytes() == delivered
    assert not (half / "perfdb.sqlite-journal").exists()


def test_databases_that_were_not_merged_take_the_place_of_the_perfdb(
    station, sock, tmp_path, monkeypatch
):
    from test_daemon_faults import add_parts

    start, site, rev, _ = station
    add_parts(site, rev, "second")
    daemon = start(socket=sock)
    job = tmp_path / "gemm.yaml"
    job.write_text("job")
    monkeypatch.setattr(
        client, "submission", lambda found, revision, environ: dict(TINY)
    )
    out = empty_perfdb(tmp_path / "out")
    with operating(daemon, {"test": site}):
        code, log = collect(sock, "--config", job, "--perfdb-dir", out)
    assert code == 0, log
    # No merger is configured here, so each task's database is delivered.
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*")) == [
        "manifest.json",
        "tasks",
        "tasks/gemm.sqlite",
        "tasks/second.sqlite",
    ]


def test_interrupted_wait_leaves_the_request_with_the_daemon(
    collecting, tmp_path, monkeypatch
):
    daemon, job = collecting

    def interrupted(*args, **keywords):
        raise KeyboardInterrupt

    monkeypatch.setattr(client, "wait", interrupted)
    out = tmp_path / "out"
    code, log = collect(daemon.cfg["socket"], "--config", job, "--perfdb-dir", out)
    assert code == 130 and "goes on under the Daemon" in log
    [request] = daemon.handler.status()["requests"]
    assert request["request"] in log and request["status"] != "CANCELLED"
    assert not out.exists()


@pytest.mark.parametrize(
    "path, kind, name",
    [
        ("jobs/gemm.yaml", "config", "gemm.yaml"),
        ("a b/é plan.v2.JSON", "plan", "plan-v2.json"),
        ("..jobs/a..b.yml", "config", "a-b.yml"),
        ("_-.yaml", "config", "config.yaml"),
        ("x" * 90 + ".json", "plan", "x" * 64 + ".json"),
    ],
)
def test_job_file_gets_a_name_the_daemon_takes(path, kind, name):
    from perfctl.common import name as identifier

    assert client.input_name(Path(path), kind) == name
    assert identifier(name) and identifier(name.rpartition(".")[0])


@pytest.mark.parametrize(
    "path, kind", [("plan.yaml", "plan"), ("job.txt", "config"), ("job", "config")]
)
def test_job_file_of_another_kind_is_refused_by_name(path, kind):
    with pytest.raises(ValueError, match=f"name the {kind} file"):
        client.input_name(Path(path), kind)


def test_request_is_named_after_the_workflow_run(collecting, tmp_path):
    daemon, job = collecting
    environ = dict(
        GITHUB_ACTIONS="true",
        GITHUB_RUN_ID="77",
        GITHUB_RUN_ATTEMPT="1",
        GITHUB_REPOSITORY="owner/repo",
    )
    sock = daemon.cfg["socket"]
    code, log = collect(
        sock, "--config", job, "--perfdb-dir", tmp_path / "a", environ=environ
    )
    assert code == 0, log
    [request] = [r["request"] for r in daemon.handler.status()["requests"]]
    assert request.startswith("r77-") and len(request) == 14
    # A re-run of the job is another attempt of the same run, in a new directory.
    again = environ | {"GITHUB_RUN_ATTEMPT": "2"}
    code, log = collect(
        sock, "--config", job, "--perfdb-dir", tmp_path / "b", environ=again
    )
    assert code == 0, log
    assert [r["request"] for r in daemon.handler.status()["requests"]] == [request]
    assert runs(tmp_path / "b") == 1
    record = daemon.store.get_request(request)
    assert record["resolved"]["origin"]["run_attempt"] == "1"
    assert [
        (entry["repository"], entry["run_id"], entry["run_attempt"])
        for entry in record["delivery"]
    ] == [("owner/repo", "77", "1"), ("owner/repo", "77", "2")]


def test_wait_that_runs_out_says_how_to_go_on(station, sock, tmp_path, monkeypatch):
    start, site, *_ = station
    daemon = start(socket=sock)
    job = tmp_path / "gemm.yaml"
    job.write_text("job")
    monkeypatch.setattr(
        client, "submission", lambda found, revision, environ: dict(TINY)
    )
    out = tmp_path / "out"
    environ = {"SIMOPUS_COLLECTION_WAIT_SECONDS": "0", "GITHUB_ACTIONS": "true"}
    # No worker runs here, so the request stays in progress.
    with operating(daemon):
        code, log = collect(sock, "--config", job, "--perfdb-dir", out, environ=environ)
    assert code == 75 and not out.exists()
    assert "::error::" in log and "Re-run this job" in log
    [request] = daemon.handler.status()["requests"]
    assert request["status"] == "ACTIVE"
