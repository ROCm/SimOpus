"""Scheduler evidence, controller fallback and operator recovery without a live queue."""

import os
import shutil
import time
from datetime import datetime, timezone

import pytest
from agent import batch, worker
from agent.site import Site
from conftest import container_site, executable, fake_runtime, staged
from daemon import reconciler
from shared.common import publish, read
from test_daemon_faults import TINY, Slurm, task


@pytest.fixture
def slurm(lab, tmp_path, monkeypatch):
    cfg, site, *_ = lab
    container_site(site)
    fake_runtime(tmp_path, monkeypatch)
    site.update(backend="slurm", worker="/fake-worker")
    bin = tmp_path / "commands"
    bin.mkdir()
    monkeypatch.setenv("PATH", str(bin) + ":" + os.environ["PATH"])
    executable(bin / "sbatch", f'echo "$*" >> {bin}/calls\necho 320')
    executable(bin / "sacct", "exit 0")
    executable(bin / "squeue", "exit 0")
    intent = staged(lab)
    gate = Site(site)
    assert gate.request("submit", intent)["state"] == "UNKNOWN"
    return gate, intent, bin


@pytest.mark.parametrize(
    "terminal",
    [
        "PREEMPTED",
        "NODE_FAIL",
        "BOOT_FAIL",
        "TIMEOUT",
        "FAILED",
        "CANCELLED",
        "OUT_OF_MEMORY",
        "DEADLINE",
    ],
)
def test_native_requeue_then_final_loss(slurm, terminal):
    gate, intent, bin = slurm
    aid = intent["attempt"]
    assert gate.observe(intent)["state"] == "UNKNOWN"
    executable(bin / "sacct", f'echo "320|pc-{aid}|{terminal}"')
    executable(bin / "squeue", f'echo "320|pc-{aid}|REQUEUED"')
    assert gate.observe(intent)["state"] == "QUEUED"
    folder = gate.folder(aid)
    assert not (folder / "failed.json").exists()
    executable(bin / "squeue", f'echo "321|pc-{aid}|RUNNING"')
    assert gate.observe(intent)["state"] == "UNKNOWN"
    executable(
        bin / "squeue",
        f'echo "320|pc-{aid}|REQUEUED"\necho "321|pc-{aid}|RUNNING"',
    )
    assert gate.observe(intent)["state"] == "UNKNOWN"
    executable(bin / "squeue", "exit 2")
    assert gate.observe(intent)["state"] == "UNKNOWN"
    assert not (folder / "failed.json").exists()
    executable(bin / "squeue", "exit 0")
    r = gate.observe(intent)
    assert r["state"] == "FAILED"
    assert terminal in r["reason"]
    assert len((bin / "calls").read_text().splitlines()) == 1


@pytest.mark.parametrize("terminal", ["TIMEOUT", "CANCELLED"])
@pytest.mark.parametrize(
    "zone, submitted",
    [
        ("UTC+6", "2026-01-01T00:01:00"),
        ("UTC-8", "2026-01-01T19:30:00"),
        # First occurrence of the repeated hour at the end of daylight saving.
        ("EST5EDT,M3.2.0,M11.1.0", "2026-11-01T05:30:00"),
    ],
)
def test_slurm_recovers_by_name_in_local_time_without_stored_comments(
    monkeypatch, zone, submitted, terminal
):
    aid = "b" * 32
    intent = dict(attempt=aid, submitted=submitted)
    instant = datetime.fromisoformat(submitted).replace(tzinfo=timezone.utc).timestamp()
    row = dict(JobIDRaw="320", JobName="pc-" + aid, Comment="", State=terminal)

    def native(args):
        if args[0] == "squeue":
            assert "--format=%i|%j|%T" in args
            return ""
        assert args[0] == "sacct"
        if "-j" in args:
            assert args[args.index("-j") + 1] == row["JobIDRaw"]
        else:
            assert args[args.index("--name") + 1] == row["JobName"]
            start = datetime.strptime(
                args[args.index("--starttime") + 1], "%Y-%m-%dT%H:%M:%S"
            )
            # Slurm sees a wall clock without a fold bit. Either interpretation
            # must include a job that already finished at the time of recovery.
            for fold in (0, 1):
                local = start.replace(fold=fold).timestamp()
                if local > instant:
                    return ""
                assert instant - local <= 2 * 3600
        return "|".join(row[k] for k in args[args.index("-o") + 1].split(","))

    try:
        with monkeypatch.context() as env:
            env.setenv("TZ", zone)
            time.tzset()
            env.setattr(batch, "native", native)
            for job in (None, "320"):
                receipt = batch.observe_batch(intent, job)
                assert receipt["state"] == "FAILED" and receipt["job"] == "320"
                assert receipt["reason"] == "scheduler terminal " + terminal
            row["JobName"] += "-other"
            assert batch.observe_batch(intent, "320")["state"] == "UNKNOWN"
    finally:
        time.tzset()


def test_unknown_claim_requires_explicit_evidence(lab):
    cfg, s, *_ = lab
    site = Site(s)
    intent = staged(lab)
    aid = intent["attempt"]
    folder = site.folder(aid)
    folder.mkdir(parents=True)
    publish(folder / "intent.json", intent)
    (folder / "claimed").mkdir()
    assert not (folder / "job.json").exists()
    assert site.observe(intent)["state"] == "UNKNOWN"
    audit = site.attest(aid, "not-submitted", "case-42")
    assert site.attest(aid, "not-submitted", "case-42") == audit
    with pytest.raises(ValueError):
        site.attest(aid, "lost", "case-43")
    assert read(folder / "audit.json") == audit
    assert site.submit(intent)["state"] == "FAILED"
    assert not (folder / "job.json").exists()


def test_lost_scratch_requires_site_confirmation(lab, monkeypatch):
    cfg, s, *_ = lab
    site = Site(s)
    intent = staged(lab)
    aid = intent["attempt"]
    site.submit(intent)
    publish_file = worker.publish

    def fail(path, value):
        if path.name == "perfdb.sqlite":
            raise ConnectionError()
        publish_file(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(worker, "publish", fail)
        with pytest.raises(ConnectionError):
            site.work(aid)
    with pytest.raises(ValueError, match="recover"):
        site.attest(aid, "lost", "check-copy")
    shutil.rmtree(s["scratch"])
    assert site.recover(intent)["state"] == "STAGED"
    site.attest(aid, "lost", "case-51")
    assert site.work(aid)["state"] == "FAILED"


def test_scheduler_cannot_overtake_an_active_transfer(slurm, lab):
    import fcntl

    gate, intent, bin = slurm
    site = Site(lab[1])
    aid = intent["attempt"]
    folder = site.folder(aid)
    executable(bin / "sacct", f'echo "320|pc-{aid}|PREEMPTED"')
    with (folder / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert gate.observe(intent)["state"] in (
            "RUNNING",
            "UNKNOWN",
        )
    assert gate.observe(intent)["state"] == "FAILED"


def test_confirmed_expired_allocation_copy_is_a_storage_failure(slurm, lab):
    gate, intent, bin = slurm
    lab[1]["scratch_lifetime"] = "allocation"
    site = Site(lab[1])
    aid = intent["attempt"]
    folder = site.folder(aid)
    (folder / "started").mkdir()
    publish(folder / "transfer", {"result": {"status": "collection_complete"}})
    executable(bin / "sacct", f'echo "320|pc-{aid}|COMPLETED"')
    assert gate.observe(intent)["state"] == "STAGED"
    p = gate.recover(intent)
    assert p["state"] == "FAILED"
    assert "missing measurement" in p["reason"]
    assert read(folder / "failed.json")["retryable"] is False


# Some sites retain completed jobs in the controller after accounting loses them.
def record(aid, state, job="320", **changes):
    """One line of `scontrol -o show job`, as the controller prints it."""
    fields = dict(
        JobId=job,
        JobName="pc-" + aid,
        UserId="collector(1000)",
        JobState=state,
        Reason="None",
        Comment="collection-agent-" + aid,
        Command="/fake-worker " + aid,
    )
    fields.update(changes)
    return " ".join(f"{key}={value}" for key, value in fields.items())


def test_controller_is_not_asked_unless_the_site_says_so(slurm):
    gate, intent, commands = slurm
    # No `scontrol` stub exists. A call would hit the blocked command and fail.
    assert gate.observe(intent)["state"] == "UNKNOWN"
    gate.config["scontrol_status"] = "yes"
    assert gate.observe(intent)["state"] == "UNKNOWN"


@pytest.mark.parametrize(
    "ended", ["TIMEOUT", "CANCELLED", "NODE_FAIL", "FAILED", "OUT_OF_MEMORY"]
)
def test_job_ended_by_the_scheduler_is_a_confirmed_failure(slurm, ended):
    gate, intent, commands = slurm
    aid = intent["attempt"]
    gate.config["scontrol_status"] = True
    executable(commands / "scontrol", f'echo "{record(aid, ended)}"')
    only = gate.observe(intent)
    assert (only["state"], only["job"]) == ("FAILED", "320")
    assert only["reason"] == "scheduler terminal " + ended


def test_controller_answer_must_name_this_attempt_and_job(slurm):
    gate, intent, commands = slurm
    aid = intent["attempt"]
    gate.config["scontrol_status"] = True
    for line in (
        record("f" * 32, "TIMEOUT"),
        record(aid, "TIMEOUT", job="321"),
        record(aid, "TIMEOUT", Comment="other"),
        record(aid, "TIMEOUT") + "\\n" + record(aid, "FAILED"),
        record(aid, "TIMEOUT") + " JobState=RUNNING",
        "slurm_load_jobs error: Invalid job id specified",
    ):
        executable(commands / "scontrol", f'printf "%s\\n" "{line}"')
        assert gate.observe(intent)["state"] == "UNKNOWN", line
    executable(commands / "scontrol", "exit 1")
    assert gate.observe(intent)["state"] == "UNKNOWN"


def test_site_reports_unknown_for_completion_without_a_result(slurm):
    gate, intent, commands = slurm
    gate.config["scontrol_status"] = True
    executable(
        commands / "scontrol", f'echo "{record(intent["attempt"], "COMPLETED")}"'
    )
    assert gate.observe(intent)["state"] == "UNKNOWN"


def test_job_the_queue_missed_is_still_seen_running(slurm):
    gate, intent, commands = slurm
    gate.config["scontrol_status"] = True
    executable(commands / "scontrol", f'echo "{record(intent["attempt"], "RUNNING")}"')
    assert gate.observe(intent)["state"] == "RUNNING"


def test_daemon_ends_a_cancelled_job_that_only_the_controller_remembers(
    station, tmp_path, monkeypatch
):
    start, site, *_ = station
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = dict(queue.site(site), scontrol_status=True)
    # Accounting lists nothing on this cluster, whatever happens to a job.
    executable(queue.root / "sacct", "exit 0")
    executable(queue.root / "squeue", f"cat {queue.root}/queue 2>/dev/null || true")
    # Before the job exists the controller has nothing to say either.
    executable(queue.root / "scontrol", "exit 1")
    daemon = start(sites={"test": site})
    daemon.handler.submit(TINY | {"request": "r1"})
    (queue.root / "queue").write_text("")
    daemon.round()
    attempt = task(daemon)["attempt"]
    (queue.root / "queue").write_text(f"300|pc-{attempt}|PENDING\n")
    daemon.round()
    assert task(daemon)["status"] == "QUEUED"
    daemon.handler.cancel("r1")
    daemon.round()
    assert queue.calls("scancel") == ["300"]
    # The job left the queue. Only the controller can still say how it ended.
    (queue.root / "queue").write_text("")
    executable(
        queue.root / "scontrol", f'echo "{record(attempt, "CANCELLED", job="300")}"'
    )
    daemon.round()
    assert task(daemon)["status"] == "CANCELLED"
    assert daemon.store.open_attempts() == []


def test_daemon_stops_asking_about_a_cancelled_job_nobody_can_describe(
    station, tmp_path, monkeypatch
):
    start, site, *_ = station
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = queue.site(site)
    executable(queue.root / "sacct", "exit 0")
    executable(queue.root / "squeue", f"cat {queue.root}/queue 2>/dev/null || true")
    daemon = start(sites={"test": site})
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    attempt = task(daemon)["attempt"]
    (queue.root / "queue").write_text(f"300|pc-{attempt}|RUNNING\n")
    daemon.round()
    daemon.handler.cancel("r1")
    daemon.round()
    assert queue.calls("scancel") == ["300"]
    (queue.root / "queue").write_text("")
    for _ in range(4):
        daemon.round()
    # Without any record the attempt stays open, so a late answer would be seen.
    assert (
        task(daemon)["status"] == "UNKNOWN" and len(daemon.store.open_attempts()) == 1
    )
    monkeypatch.setattr(reconciler, "QUIET", 0)
    daemon.round()
    assert task(daemon)["status"] == "CANCELLED"
    assert daemon.store.open_attempts() == [] and queue.calls("scancel") == ["300"]
