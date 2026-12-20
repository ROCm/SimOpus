"""The Daemon's normal path and its restart, on the simulated manual site."""

import json

import pytest
from collection_agent.site import Site
from collection_daemon.gateway import Client
from collection_daemon.store import Conflict
from collection_shared.common import digest

TINY = dict(input=dict(kind="profile", name="tiny"), simopus_revision="v1")


def only(status):
    [task] = status["tasks"]
    return task


def test_request_runs_from_admission_to_delivery(station, tmp_path):
    start, site, rev, _ = station
    daemon = start()
    first = daemon.handler.submit(TINY | {"request": "r1"})
    assert first["status"] == "SUBMITTED" and first["created"]
    # The same ID with the same parameters is the same request.
    assert not daemon.handler.submit(TINY | {"request": "r1"})["created"]
    with pytest.raises(ValueError, match="already bound"):
        daemon.handler.submit(TINY | {"request": "r1", "retries": 2})
    daemon.round()
    status = daemon.handler.status("r1")
    assert status["status"] == "ACTIVE" and status["revision"] == rev
    task = only(status)
    assert task["status"] == "QUEUED" and task["job"] == task["attempt"]
    assert Site(site).work(task["attempt"])["state"] == "SEALED"
    daemon.round()
    status = daemon.handler.status("r1")
    assert status["status"] == "READY" and only(status)["status"] == "ACCEPTED"
    files = {entry["name"]: entry for entry in daemon.handler.manifest("r1")["files"]}
    assert set(files) == {"manifest.json", "perfdb.sqlite"}
    path, entry = daemon.handler.result("r1", "perfdb.sqlite")
    sealed = Site(site).folder(task["attempt"]) / "perfdb.sqlite"
    assert digest(path) == entry["digest"] == digest(sealed)
    manifest = json.loads(daemon.handler.result("r1", "manifest.json")[0].read_bytes())
    [source] = manifest["tasks"]
    assert not {"node", "job"} & source.keys()
    assert (source["task"], source["attempt"], source["site"]) == (
        "gemm",
        task["attempt"],
        "test",
    )
    with pytest.raises(ValueError):
        daemon.handler.result("r1", "../scheduler.sqlite")
    saved = dict(artifact="perfdb-r1-7-1", run_id="7", run_attempt="1")
    assert daemon.handler.confirm("r1", saved)["status"] == "DELIVERED"
    # Confirming again is a no-op, and a rerun's fetch still works.
    assert daemon.handler.confirm("r1", saved)["status"] == "DELIVERED"
    assert len(daemon.handler.status("r1")["delivery"]) == 1
    assert daemon.handler.manifest("r1")["files"]
    assert len(list(Site(site).root.joinpath("attempts").iterdir())) == 1


def test_restart_continues_without_resubmitting(station, monkeypatch):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    original = Client.call

    def dropped(self, action, *args):
        value = original(self, action, *args)
        if action == "submit":
            # The site took the job. The answer never reached the Daemon.
            raise TimeoutError()
        return value

    with monkeypatch.context() as patch:
        patch.setattr(Client, "call", dropped)
        daemon.round()
    task = only(daemon.handler.status("r1"))
    assert task["status"] == "UNKNOWN" and task["attempts"] == 1
    attempt = task["attempt"]
    # A new process has only the database and the site's receipts.
    daemon.store.close()
    daemon = start()
    daemon.round()
    task = only(daemon.handler.status("r1"))
    assert (task["status"], task["attempt"], task["job"]) == (
        "QUEUED",
        attempt,
        attempt,
    )
    assert task["remaining"] == 1
    Site(site).work(attempt)
    daemon.store.close()
    daemon = start()
    daemon.round()
    assert daemon.handler.status("r1")["status"] == "READY"
    assert len(list(Site(site).root.joinpath("attempts").iterdir())) == 1


def test_conditional_write_refuses_a_stale_row(station):
    start, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    stale = daemon.store.get_request("r1")
    daemon.store.save_request(dict(stale, detail="first writer"))
    with pytest.raises(Conflict):
        daemon.store.save_request(dict(stale, detail="second writer"))
    assert daemon.store.get_request("r1")["detail"] == "first writer"
