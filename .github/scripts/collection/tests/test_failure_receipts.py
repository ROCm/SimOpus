"""A missing diagnostic must not change a worker's failure or retry policy."""

import json
import os
from pathlib import Path

import pytest
from collection_agent import worker
from collection_agent.site import Site
from collection_shared.common import read
from conftest import executable, staged


@pytest.fixture
def allocation(lab, tmp_path, monkeypatch):
    cfg, settings, rev, *_ = lab
    image = "fixture@sha256:" + "a" * 64
    meta = Path(settings["root"]) / "builds" / rev / "tiny" / "bundle.json"
    meta.write_text(json.dumps(dict(read(meta), image=image)))
    settings.update(backend="slurm", worker="/worker", images=[image])
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("SIMOPUS_COLLECTION_DEVICES", "/dev/kfd,/dev/dri/renderD128")
    executable(tmp_path / "sbatch", "echo 41")
    executable(tmp_path / "squeue", "exit 0")
    executable(tmp_path / "sacct", "exit 0")
    intent = staged(lab)
    aid = intent["attempt"]
    Site(settings).submit(intent)
    executable(tmp_path / "sacct", f'echo "41|collection-agent-{aid}|FAILED"')
    return intent, Site(settings), aid


@pytest.mark.parametrize("code", [125, 126, 127, 7])
@pytest.mark.parametrize(
    "case", ["normal", "missing", "empty", "symlink", "conflict", "io-error", "vanish"]
)
def test_failure_survives_diagnostic_faults(
    allocation, tmp_path, monkeypatch, code, case
):
    intent, site, aid = allocation
    folder = site.folder(aid)
    log = folder / "stderr"
    if case == "conflict":
        log.write_bytes(b"earlier diagnostic")
    # The real collector wrapper opens stderr before running this substitute.
    script = {
        "missing": "rm stderr",
        "empty": ":",
        "symlink": "ln -sf perfdb.sqlite stderr",
    }.get(case, "echo diagnostic >&2")
    executable(tmp_path / "podman", f"{script}\nexit {code}")
    original = worker.publish
    attempted = []

    def publish(path, value):
        if path == log:
            attempted.append(path)
            if case == "io-error":
                raise OSError("diagnostic store unavailable")
            if case == "vanish":
                (Path(site.config["scratch"]) / aid / "stderr").unlink()
        return original(path, value)

    monkeypatch.setattr(worker, "publish", publish)
    receipt = site.work(aid)
    assert receipt == read(folder / "failed.json")
    assert receipt["state"] == "FAILED" and receipt["attempt"] == aid
    assert receipt["retryable"] is (code == 7)
    assert receipt["reason"]
    if case in ("io-error", "vanish"):
        assert attempted == [log]
    if case == "conflict":
        assert log.read_bytes() == b"earlier diagnostic"
    elif case == "normal" or (case == "vanish" and log.exists()):
        assert log.read_bytes() == b"diagnostic\n"
    else:
        assert not log.exists() and not log.is_symlink()

    monkeypatch.setattr(worker, "collect", lambda *a: pytest.fail("second launch"))
    assert site.work(aid) == receipt
    assert site.observe(intent)["reason"] == receipt["reason"]


@pytest.mark.parametrize("code", [125, 7])
def test_failure_receipt_write_error_propagates(
    allocation, tmp_path, monkeypatch, code
):
    _, site, aid = allocation
    marker = site.folder(aid) / "failed.json"
    executable(tmp_path / "podman", f"echo diagnostic >&2\nexit {code}")
    original = worker.publish

    def publish(path, value):
        if path == marker:
            raise OSError("failure receipt unavailable")
        return original(path, value)

    monkeypatch.setattr(worker, "publish", publish)
    with pytest.raises(OSError, match="failure receipt unavailable"):
        site.work(aid)
    assert not marker.exists()


@pytest.mark.parametrize(
    "output",
    [
        "stdout",
        "snapshot.sqlite",
        "perfdb.sqlite-wal",
        "perfdb.sqlite-shm",
        "perfdb.sqlite-journal",
    ],
)
def test_worker_rejects_linked_collector_outputs(
    allocation, tmp_path, monkeypatch, output
):
    _, site, aid = allocation
    outside = tmp_path / "unrelated"
    outside.write_text("unrelated data")

    def collect(cmd, env, work, dest, direct):
        (work / "stdout").write_text(
            json.dumps(
                {
                    "status": "collection_complete",
                    "invocation_id": 1,
                    "runs": [{"run_id": 1, "status": "completed"}],
                }
            )
        )
        (work / output).unlink(missing_ok=True)
        (work / output).symlink_to(outside)
        return 0

    monkeypatch.setattr(worker, "collect", collect)
    receipt = site.work(aid)
    assert receipt["state"] == "FAILED" and not receipt["retryable"]
    assert output in receipt["reason"]
    assert not (site.folder(aid) / "perfdb.sqlite").exists()
    assert outside.read_text() == "unrelated data"


@pytest.mark.parametrize("output", ["result.json", "snapshot.sqlite"])
def test_recovery_rejects_linked_scratch_files(
    allocation, tmp_path, monkeypatch, output
):
    intent, site, aid = allocation
    folder = site.folder(aid)
    work = Path(site.config["scratch"]) / aid
    work.mkdir(parents=True)
    outside = tmp_path / "unrelated"
    outside.write_text("{}")
    (work / output).symlink_to(outside)
    if output == "snapshot.sqlite":
        (folder / "transfer").write_text(json.dumps({"result": {"runs": []}}))
    else:
        (folder / "staged.json").write_text(json.dumps({"attempt": aid}))
    monkeypatch.setattr(worker, "collect", lambda *args: pytest.fail("second launch"))
    receipt = site.recover(intent)
    assert receipt["state"] == "FAILED" and not receipt["retryable"]
    assert output in receipt["reason"]
    assert not (folder / "perfdb.sqlite").exists()
    assert not (folder / "collected.json").exists()
    assert not (folder / "copy.json").exists()
    if output == "result.json":
        assert not (folder / "transfer").exists()


@pytest.mark.parametrize("override", [None, "podman"])
def test_recovery_defaults_to_measurement_runtime(allocation, monkeypatch, override):
    intent, site, aid = allocation
    site.config["runtime"] = "docker"
    if override:
        site.config["verification_runtime"] = override
    (site.folder(aid) / "transfer").write_text("{}")
    seen = []

    def verify(*args, site, resume_only):
        assert resume_only
        assert "minutes" not in site
        seen.append(site["runtime"])
        return {"state": "STAGED"}

    monkeypatch.setattr("collection_agent.site.execute", verify)
    site.recover(intent)
    assert seen == [override or "docker"]


def test_scratch_outputs_are_opened_once_and_sqlite_only_sees_private_copies(
    lab, monkeypatch
):
    settings = lab[1]
    gate = Site(settings)
    intent = staged(lab)
    gate.submit(intent)
    aid = intent["attempt"]
    work = Path(settings["scratch"]) / aid
    original = os.open
    database = worker.database
    checked = []

    def observe_open(path, flags, *args, **kwargs):
        if Path(path).parent == work and not flags & (os.O_WRONLY | os.O_RDWR):
            assert flags & os.O_NOFOLLOW and flags & os.O_NONBLOCK
            checked.append(Path(path).name)
        return original(path, flags, *args, **kwargs)

    def private(path, **options):
        assert not path.is_relative_to(work)
        return database(path, **options)

    monkeypatch.setattr(os, "open", observe_open)
    monkeypatch.setattr(worker, "database", private)
    assert gate.work(aid)["state"] == "SEALED"
    assert checked.count("stdout") == checked.count("perfdb.sqlite") == 1


def test_bad_receipt_is_definitive_across_the_gateway(allocation, tmp_path):
    intent, gate, aid = allocation
    (gate.folder(aid) / "transfer").symlink_to(tmp_path / "missing")
    answer = gate.request("observe", intent)
    assert answer["state"] == "FAILED" and not answer["retryable"]
    assert "transfer" in answer["reason"]


def test_attestation_does_not_follow_a_dangling_snapshot(allocation, tmp_path):
    from collection_shared.common import InvalidReceipt

    intent, gate, aid = allocation
    (gate.folder(aid) / "staged.json").write_text("{}")
    work = Path(gate.config["scratch"]) / aid
    work.mkdir(parents=True)
    (work / "snapshot.sqlite").symlink_to(tmp_path / "missing")
    with pytest.raises(InvalidReceipt, match="snapshot.sqlite"):
        gate.attest(aid, "lost", "check")


@pytest.mark.parametrize("filename", ["stdout", "result.json", "collector.json"])
def test_receipt_reader_does_not_probe_the_path_before_opening(
    lab, tmp_path, monkeypatch, filename
):
    gate = Site(lab[1])
    intent = staged(lab)
    gate.submit(intent)
    aid = intent["attempt"]
    work = Path(lab[1]["scratch"]) / aid
    target = work / filename
    original = Path.lstat

    def no_probe(path):
        assert path != target, "receipt was checked by path before open"
        return original(path)

    monkeypatch.setattr(Path, "lstat", no_probe)
    if filename == "stdout":
        assert gate.work(aid)["state"] == "SEALED"
        return
    work.mkdir(parents=True)
    target.write_text("{")
    from collection_shared.common import InvalidReceipt

    if filename == "collector.json":
        with pytest.raises(InvalidReceipt, match=filename):
            worker.collector_receipt(gate.folder(aid), work, intent)
    else:
        result = gate.work(aid)
        assert result["state"] == "FAILED" and filename in result["reason"]
