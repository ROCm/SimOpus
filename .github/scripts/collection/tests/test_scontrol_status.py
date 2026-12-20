"""A Slurm site whose accounting database returns no record for finished jobs.

Found on a real cluster: `sacct` listed nothing, so a job the scheduler ended
without the worker's receipt, after a time limit or a cancellation, stayed
unknown for ever. A site can let the controller answer while it still remembers.
"""

import os

import pytest
from collection_agent.site import Site
from collection_daemon import reconciler
from conftest import container_site, executable, staged
from test_daemon_faults import TINY, Slurm, task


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


@pytest.fixture
def silent(lab, tmp_path, monkeypatch):
    """A queued attempt on a site where accounting and the queue say nothing."""
    cfg, site, *_ = lab
    container_site(site)
    site.update(backend="slurm", worker="/fake-worker")
    commands = tmp_path / "commands"
    commands.mkdir()
    monkeypatch.setenv("PATH", str(commands) + ":" + os.environ["PATH"])
    executable(commands / "sbatch", "echo 320")
    executable(commands / "sacct", "exit 0")
    executable(commands / "squeue", "exit 0")
    intent = staged(lab)
    gate = Site(site)
    assert gate.request("submit", intent)["state"] == "UNKNOWN"
    return gate, intent, commands, site


def test_controller_is_not_asked_unless_the_site_says_so(silent):
    gate, intent, commands, site = silent
    # No `scontrol` stub exists. A call would hit the blocked command and fail.
    assert gate.observe(intent)["state"] == "UNKNOWN"
    site["scontrol_status"] = "yes"
    assert gate.observe(intent)["state"] == "UNKNOWN"


@pytest.mark.parametrize(
    "ended", ["TIMEOUT", "CANCELLED", "NODE_FAIL", "FAILED", "OUT_OF_MEMORY"]
)
def test_job_ended_by_the_scheduler_is_a_confirmed_failure(silent, ended):
    gate, intent, commands, site = silent
    aid = intent["attempt"]
    site["scontrol_status"] = True
    executable(commands / "scontrol", f'echo "{record(aid, ended)}"')
    only = gate.observe(intent)
    assert (only["state"], only["job"]) == ("FAILED", "320")
    assert only["reason"] == "scheduler terminal " + ended


def test_controller_answer_must_name_this_attempt_and_job(silent):
    gate, intent, commands, site = silent
    aid = intent["attempt"]
    site["scontrol_status"] = True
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


def test_site_reports_unknown_for_completion_without_a_result(silent):
    gate, intent, commands, site = silent
    site["scontrol_status"] = True
    executable(
        commands / "scontrol", f'echo "{record(intent["attempt"], "COMPLETED")}"'
    )
    assert gate.observe(intent)["state"] == "UNKNOWN"


def test_job_the_queue_missed_is_still_seen_running(silent):
    gate, intent, commands, site = silent
    site["scontrol_status"] = True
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
    (queue.root / "queue").write_text(f"300|collection-agent-{attempt}|PENDING\n")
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
    (queue.root / "queue").write_text(f"300|collection-agent-{attempt}|RUNNING\n")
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
