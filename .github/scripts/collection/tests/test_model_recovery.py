"""Exercise only synthetic replicas and the fake collector from the local lab."""

import shutil
from pathlib import Path

import pytest
from collection_agent import worker
from collection_agent.site import Site
from collection_shared.common import digest, encode, read
from conftest import staged
from test_models import same_metadata, with_models


@pytest.fixture
def job(lab, tmp_path, monkeypatch):
    cfg, settings, revision, *_ = lab
    site = Site(settings)
    meta = with_models(lab, tmp_path)
    # The gateway cannot verify the replica by using the in-container paths.
    # Move both trees and emulate just the container entrypoint.
    settings["model_mounts"] = {
        path: str(Path(path).rename(tmp_path / f"replica-{i}"))
        for i, path in enumerate(meta["model_paths"].values())
    }
    meta["image"] = "fixture@sha256:" + "a" * 64
    (site.root / "builds" / revision / "tiny/bundle.json").write_bytes(encode(meta))
    command = worker.command

    def native(root, work, meta, args):
        return command(root, work, dict(meta, image=None, backend="manual"), args)

    monkeypatch.setattr(worker, "command", native)
    intent = staged(lab)
    site.submit(intent)
    folder = site.folder(intent["attempt"])
    work = Path(settings["scratch"]) / intent["attempt"]
    return site, intent, folder, work


def no_compute(*args):
    pytest.fail("recovery launched another collector")


@pytest.mark.parametrize("change", ["none", "bytes", "inode"])
def test_model_check_interrupted_after_durable_copy(job, lab, monkeypatch, change):
    site, intent, folder, work = job
    aid = intent["attempt"]
    verify = worker.verify_models

    def interrupt(meta, mounts, *, cache, proof):
        if (folder / "collector.json").exists():
            assert read(folder / "collector.json")["model_proof"] == proof
            assert read(folder / "models.json") == proof
            assert read(folder / "copy.json")["digest"] == digest(
                folder / "perfdb.sqlite"
            )
            assert not (folder / "transfer").exists()
            assert not (folder / "collected.json").exists()
            raise InterruptedError("model store offline")
        return verify(meta, mounts, cache=cache, proof=proof)

    with monkeypatch.context() as patch:
        patch.setattr(worker, "verify_models", interrupt)
        assert site.work(aid)["state"] == "STAGED"
    assert worker.needs_model_check(folder, work)
    shutil.rmtree(work)
    monkeypatch.setattr(worker, "collect", no_compute)
    # A terminal batch record after CLI success cannot authorize a retry.
    monkeypatch.setattr(
        Site,
        "scheduler",
        lambda *a: dict(state="FAILED", job=aid, attempt=aid, reason="timeout"),
    )
    assert site.observe(intent)["state"] == "STAGED"
    weights = Path(next(iter(site.config["model_mounts"].values()))) / "weights.bin"
    if change == "bytes":
        same_metadata(monkeypatch, weights)
        weights.write_bytes(b"changed")
    elif change == "inode":
        replacement = weights.with_suffix(".new")
        shutil.copyfile(weights, replacement)
        replacement.replace(weights)
    part = site.recover(intent)
    if change == "none":
        assert part["state"] == "SEALED"
        assert not worker.needs_model_check(folder, work)
        assert read(folder / "complete.json")["attempt"] == aid
    else:
        assert part["state"] == "FAILED"
        assert read(folder / "failed.json")["retryable"] is False
        assert not (folder / "complete.json").exists()


@pytest.mark.parametrize(
    "gap", ["collector.json", "perfdb.sqlite", "models-verified.json", "collected.json"]
)
def test_resume_across_model_receipt_gaps(job, monkeypatch, gap):
    site, intent, folder, work = job
    publish = worker.publish

    def interrupt(path, value):
        if path == folder / gap:
            raise OSError("write interrupted")
        return publish(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(worker, "publish", interrupt)
        with pytest.raises(OSError, match="write interrupted"):
            site.work(intent["attempt"])
    assert site.observe(intent)["state"] == "STAGED"
    assert worker.needs_model_check(folder, work) == (gap != "collected.json")
    if gap == "collector.json":
        assert (work / "collector.json").is_file()
    if (folder / "perfdb.sqlite").exists():
        shutil.rmtree(work)
    if gap == "collected.json":
        monkeypatch.setattr(
            worker, "verify_models", lambda *a, **k: pytest.fail("rehash")
        )
    monkeypatch.setattr(worker, "collect", no_compute)
    assert site.recover(intent)["state"] == "SEALED"
    assert not worker.needs_model_check(folder, work)
    assert read(folder / "models-verified.json")["collector"] == digest(
        folder / "collector.json"
    )


@pytest.mark.parametrize(
    "field", ["attempt", "model_proof", "result", "marker", "missing", "unreadable"]
)
def test_invalid_model_receipt_cannot_seal(job, monkeypatch, field):
    site, intent, folder, work = job
    publish = worker.publish

    def interrupt(path, value):
        if path == folder / "transfer":
            raise OSError("transfer interrupted")
        return publish(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(worker, "publish", interrupt)
        with pytest.raises(OSError, match="transfer interrupted"):
            site.work(intent["attempt"])
    shutil.rmtree(work)
    path = folder / "collector.json"
    assert site.observe(intent)["state"] == "STAGED"
    if field == "marker":
        (folder / "models-verified.json").write_bytes(encode({}))
    elif field == "missing":
        # Even a closed, intact SQLite file cannot replace a missing report.
        path.unlink()
        (folder / "models-verified.json").unlink()
    elif field == "unreadable":
        lstat = Path.lstat

        def unreadable(p):
            if p == path:
                raise OSError("receipt offline")
            return lstat(p)

        monkeypatch.setattr(Path, "lstat", unreadable)
        with pytest.raises(OSError, match="offline"):
            worker.needs_model_check(folder, work)
    else:
        path.write_bytes(encode(read(path) | {field: None}))
    monkeypatch.setattr(worker, "collect", no_compute)
    result = site.recover(intent)
    if field in ("attempt", "model_proof", "result"):
        assert result["state"] == "FAILED" and not result["retryable"]
    else:
        assert result["state"] == "STAGED"
    assert not (folder / "complete.json").exists()
