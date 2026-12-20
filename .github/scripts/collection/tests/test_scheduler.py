"""Black-box scheduler evidence and operator recovery, without a live queue."""

import os
import shutil

import pytest
from collection_agent import worker
from collection_agent.site import Site
from collection_shared.common import publish, read
from conftest import container_site, executable, fake_runtime, staged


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
    gate.submit(intent)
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
    executable(bin / "sacct", f'echo "320|collection-agent-{aid}|{terminal}"')
    executable(bin / "squeue", f'echo "320|collection-agent-{aid}|REQUEUED"')
    assert gate.observe(intent)["state"] == "QUEUED"
    folder = gate.folder(aid)
    assert not (folder / "failed.json").exists()
    executable(bin / "squeue", f'echo "321|collection-agent-{aid}|RUNNING"')
    assert gate.observe(intent)["state"] == "UNKNOWN"
    executable(
        bin / "squeue",
        f'echo "320|collection-agent-{aid}|REQUEUED"\necho "321|collection-agent-{aid}|RUNNING"',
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
    executable(bin / "sacct", f'echo "320|collection-agent-{aid}|PREEMPTED"')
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
    executable(bin / "sacct", f'echo "320|collection-agent-{aid}|COMPLETED"')
    assert gate.observe(intent)["state"] == "STAGED"
    p = gate.recover(intent)
    assert p["state"] == "FAILED"
    assert "missing measurement" in p["reason"]
    assert read(folder / "failed.json")["retryable"] is False
