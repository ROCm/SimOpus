"""Site claims, refusals and recovery of existing measurements."""

import fcntl
import json
import shutil
import sqlite3
import sys
from pathlib import Path

import pytest
from agent import worker
from agent.site import Site
from conftest import staged
from daemon.gateway import Client
from shared.bundle import inventory
from shared.common import read


def queued(lab):
    intent = staged(lab)
    assert Site(lab[1]).submit(intent)["state"] == "QUEUED"
    return intent


@pytest.mark.parametrize("failure", ["revision", "provenance"])
def test_provenance_mismatch_fails_without_retry(lab, failure):
    cfg, site, rev, *_ = lab
    root = Path(site["root"]) / "builds" / rev / "tiny"
    if failure == "provenance":
        (root / "bridge.py").write_text("raise SystemExit(3)")
    else:
        script = root / "lib/simopus.py"
        script.write_text(script.read_text().replace(rev, "0" * 40))
    file = root / "bundle.json"
    file.write_text(json.dumps(dict(read(file), files=inventory(root))))
    intent = queued(lab)
    result = Site(site).work(intent["attempt"])
    assert result["state"] == "FAILED" and not result["retryable"]
    assert Site(site).observe(intent)["state"] == "FAILED"


def test_transfer_resumes_without_compute(lab, monkeypatch):
    cfg, s, *_ = lab
    site = Site(s)
    intent = queued(lab)
    aid = intent["attempt"]
    original = worker.publish

    def fault(path, data):
        if path.name == "perfdb.sqlite":
            raise OSError("link lost")
        original(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(worker, "publish", fault)
        with pytest.raises(OSError):
            site.work(aid)
    assert not (site.folder(aid) / "complete.json").exists()

    def no_compute(root, work, meta, args):
        assert args[0] != "-m"
        return command(root, work, meta, args)

    command = worker.command
    monkeypatch.setattr(worker, "command", no_compute)
    result = site.work(aid)
    assert result["state"] == "SEALED"
    shutil.rmtree(s["scratch"])
    assert site.work(aid) == result


def test_no_reexecution_after_scratch_loss(lab):
    cfg, s, *_ = lab
    intent = queued(lab)
    site = Site(s)
    aid = intent["attempt"]
    (site.folder(aid) / "started").mkdir()
    with pytest.raises(FileExistsError):
        site.work(aid)


def test_container_contract(tmp_path, monkeypatch):
    monkeypatch.setenv("GH_TOKEN", "private")
    meta = dict(image="test@sha256:" + "a" * 64)
    command, env = worker.command(
        tmp_path, tmp_path / "scratch", meta, ["-m", "simopus"]
    )
    assert "--pull=missing" in command and "--network=none" in command
    assert (
        meta["image"] in command
        and "PYTHONPATH=/collection-agent/bundle/lib" in command
    )
    assert f"{tmp_path}:/collection-agent/bundle:ro" in command
    assert f"{tmp_path}/scratch:/collection-agent/work:rw" in command
    assert not any("private" in arg for arg in command)


def test_validation_can_resume_on_blank_scratch(lab, monkeypatch):
    cfg, s, *_ = lab
    intent = queued(lab)
    site = Site(s)
    aid = intent["attempt"]
    original = worker.command

    def missing(root, work, meta, args):
        if args[0] != "-m":
            return [sys.executable, "-c", "raise ImportError()"], {}
        return original(root, work, meta, args)

    with monkeypatch.context() as patch:
        patch.setattr(worker, "command", missing)
        with pytest.raises(RuntimeError):
            site.work(aid)
    assert site.observe(intent)["state"] == "STAGED"
    shutil.rmtree(s["scratch"])
    assert site.recover(intent)["state"] == "SEALED"
    assert read(site.folder(aid) / "complete.json")["state"] == "SEALED"


@pytest.mark.parametrize(
    "gap", ["transfer", "perfdb.sqlite", "collected.json", "complete.json"]
)
def test_site_recovers_every_transfer_gap(lab, monkeypatch, gap):
    cfg, s, *_ = lab
    intent = queued(lab)
    aid = intent["attempt"]
    site = Site(s)
    folder = site.folder(aid)
    original = worker.publish

    def disconnect(path, data):
        if path == folder / gap:
            raise OSError("transport interrupted")
        return original(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(worker, "publish", disconnect)
        with pytest.raises(OSError):
            site.work(aid)
    if (folder / "perfdb.sqlite").exists():
        shutil.rmtree(s["scratch"])
    command = worker.command

    def verify_only(root, work, meta, args):
        assert args[0] != "-m", "a recovery must never launch another collector"
        return command(root, work, meta, args)

    monkeypatch.setattr(worker, "command", verify_only)
    assert Site(s).recover(intent)["state"] == "SEALED"
    assert read(folder / "complete.json")["attempt"] == aid
    assert list(folder.parent.iterdir()) == [folder]


def test_recovery_is_locked_and_never_starts_a_queued_job(lab, monkeypatch):
    cfg, s, *_ = lab
    intent = queued(lab)
    site = Site(s)
    folder = site.folder(intent["attempt"])
    assert Client(s).call("recover", intent)["state"] == "QUEUED"
    assert not (folder / "started").exists()
    original = worker.publish

    def stop(path, data):
        if path.name == "complete.json":
            raise OSError("worker paused")
        return original(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(worker, "publish", stop)
        with pytest.raises(OSError):
            site.work(intent["attempt"])
    with (folder / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for _ in range(2):
            assert site.recover(intent)["state"] == "STAGED"
        assert not (folder / "complete.json").exists()
    with pytest.raises(ValueError):
        Client(s).call("recover", dict(intent, node="node2"))
    assert Client(s).call("recover", intent)["state"] == "SEALED"
    assert Client(s).call("recover", intent)["state"] == "SEALED"


def test_recover_rematerializes_missing_durable_copy_before_sealing(lab, monkeypatch):
    cfg, s, *_ = lab
    intent = queued(lab)
    site = Site(s)
    aid = intent["attempt"]
    folder = site.folder(aid)
    original = worker.publish

    def stop(path, value):
        if path.name == "complete.json":
            raise OSError("signature unavailable")
        original(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(worker, "publish", stop)
        with pytest.raises(OSError):
            site.work(aid)
    (folder / "perfdb.sqlite").unlink()
    assert site.observe(intent)["state"] == "STAGED"
    assert site.recover(intent)["state"] == "SEALED"
    assert (folder / "perfdb.sqlite").exists()


def test_temporary_sqlite_read_failure_does_not_spend_compute(lab, monkeypatch):
    cfg, s, *_ = lab
    site = Site(s)
    intent = queued(lab)
    aid = intent["attempt"]
    folder = site.folder(aid)
    connect = sqlite3.connect

    def busy(path, *args, **kwargs):
        if str(path).startswith((folder / "perfdb.sqlite").as_uri() + "?"):
            raise sqlite3.OperationalError("database is locked")
        return connect(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", busy)
        assert site.work(aid)["state"] == "STAGED"
        for _ in range(2):
            assert site.recover(intent)["state"] == "STAGED"
    assert not (folder / "failed.json").exists()
    shutil.rmtree(s["scratch"])
    assert site.recover(intent)["state"] == "SEALED"
    assert Site(s).recover(intent)["state"] == "SEALED"
    assert read(folder / "complete.json")["attempt"] == aid


def test_missing_runtime_records_a_nonretryable_site_failure(lab, monkeypatch):
    cfg, s, *_ = lab
    intent = queued(lab)
    aid = intent["attempt"]

    def missing_runtime(*args):
        raise FileNotFoundError()

    monkeypatch.setattr(worker, "collect", missing_runtime)
    result = Site(s).work(aid)
    assert result["retryable"] is False and "runtime" in result["reason"]
    assert Site(s).observe(intent)["state"] == "FAILED"


def test_stale_submitter_cannot_revive_a_refused_intent(lab):
    cfg, site, *_ = lab
    intent = staged(lab)
    site["profiles"] = []
    failed = Client(site).call("submit", intent)
    assert failed == dict(
        state="FAILED",
        attempt=intent["attempt"],
        retryable=False,
        reason="site rejected submission: unapproved site profile",
    )
    # The policy changes again before the first controller saves the reply.
    site["profiles"] = ["tiny"]
    assert Client(site).call("submit", intent) == failed
    assert Client(site).call("observe", intent) == failed
    assert not (Site(site).folder(intent["attempt"]) / "claimed").exists()


def test_concurrent_dispatch_or_existing_claim_prevents_refusal(lab):
    cfg, settings, *_ = lab
    intent = staged(lab)
    site = Site(settings)
    folder = site.folder(intent["attempt"])
    folder.mkdir(parents=True)
    settings["profiles"] = []
    with (folder / "dispatch.lock").open("a") as busy:
        fcntl.flock(busy, fcntl.LOCK_EX)
        assert Client(settings).call("submit", intent)["state"] == "UNKNOWN"
    settings["profiles"] = ["tiny"]
    assert site.submit(intent)["state"] == "QUEUED"
    settings["profiles"] = []
    assert Client(settings).call("submit", intent)["state"] == "UNKNOWN"
    assert site.observe(intent)["state"] == "QUEUED"
    assert not (folder / "rejected.json").exists()
