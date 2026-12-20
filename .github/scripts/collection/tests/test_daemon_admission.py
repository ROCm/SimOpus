"""Admission, planning and dispatch of the Collection Daemon.

Admission pins a request once, the Planner publishes its tasks
in one step, and the Dispatcher records an intent for every task that
has no attempt in flight: most GPUs first, then the oldest request.
"""

import hashlib
import io
import json
import shutil
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path

import pytest
from agent.site import Site
from shared.common import read
from conftest import commit, fake_bundle, git
from test_daemon_faults import (
    TINY,
    Slurm,
    add_parts,
    as_operator,
    fail,
    folders,
    rows,
    second_site,
    site_calls,
    task,
    unreachable,
)

ORIGIN = dict(
    repository="example/collections",
    repository_id="42",
    run_id="7001",
    run_attempt="1",
    ref="refs/heads/main",
    sha="a" * 40,
    actor="someone",
    workflow="Collect",
)
IN_FLIGHT = ("INTENT", "WAITING_FOR_SLOT", "QUEUED", "RUNNING", "UNKNOWN", "STAGED")


def resolved(daemon, request="r1"):
    """What admission fixed for a request, read as another process would."""
    [(text,)] = rows(
        daemon, "SELECT resolved FROM requests WHERE request_id=?", request
    )
    return json.loads(text)


# -- settings --------------------------------------------------------------


def test_settings_that_cannot_work_stop_the_daemon_at_start(station):
    start, site, *_ = station
    accepted = []
    for change in (
        dict(colour="blue"),
        dict(source=""),
        dict(sites={}),
        dict(default_site="elsewhere"),
        dict(sites={"test": site, "bad name": site}),
        dict(sites={"test": dict(site, max_in_flight=0)}),
        dict(sites={"test": dict(site, max_in_flight="2")}),
        dict(sites={"test": dict(site, interval=0)}),
        dict(sites={"test": dict(site, features=["teleport"])}),
        dict(sites={"test": dict(site, nodes="node1")}),
        dict(sites={"test": dict(site, framework="")}),
        dict(sites={"test": dict(site, image=7)}),
        dict(profiles={"tiny": {"sites": ["elsewhere"]}}),
        dict(profiles={"tiny": {"routes": {"gemm": "elsewhere"}}}),
        dict(defaults={"retries": 9}),
        dict(defaults={"priority": "high"}),
        dict(interval=0),
        dict(backup={"keep": 0}),
        dict(backup={"interval": "hourly"}),
        dict(retention_days=0),
        dict(trusted_repositories=[42]),
        dict(trusted_repositories="42"),
        dict(data="relative/data"),
        dict(socket="daemon.sock"),
    ):
        try:
            start(**change).store.close()
        except ValueError:
            continue
        accepted.append(change)
    assert accepted == []


# -- admission -------------------------------------------------------------


def test_same_id_and_parameters_is_the_same_request(station):
    start, site, rev, _ = station
    daemon = start()
    given = TINY | {"request": "r1", "node": "node1", "retries": 2}
    first = daemon.handler.submit(given)
    assert (first["created"], first["status"], first["revision"]) == (
        True,
        "SUBMITTED",
        rev,
    )
    again = daemon.handler.submit(given)
    assert not again["created"] and again["created"] is not None
    assert {k: v for k, v in again.items() if k != "created"} == {
        k: v for k, v in first.items() if k != "created"
    }
    daemon.round()
    # A re-run finds the request wherever it has got to, and changes nothing.
    later = daemon.handler.submit(given)
    assert (later["created"], later["status"]) == (False, "ACTIVE")
    assert task(daemon)["attempts"] == 1
    assert rows(daemon, "SELECT count(*) FROM requests") == [(1,)]
    assert len(folders(site)) == 1


@pytest.mark.parametrize(
    "change",
    [
        {"retries": 0},
        {"node": "node2"},
        {"site": "host"},
        {"routes": {"gemm": "host"}},
        {"simopus_revision": "main"},
        {"input": {"kind": "profile", "name": "other"}},
    ],
    ids=["retries", "node", "site", "routes", "revision", "input"],
)
def test_same_id_with_other_parameters_is_refused(station, tmp_path, change):
    start, site, *_ = station
    daemon = start(sites={"test": site, "host": second_site(site, tmp_path)})
    given = TINY | {"request": "r1", "node": "node1", "retries": 2}
    daemon.handler.submit(given)
    before = rows(daemon, "SELECT * FROM requests")
    with pytest.raises(ValueError, match="already bound"):
        daemon.handler.submit(given | change)
    assert rows(daemon, "SELECT * FROM requests") == before


def test_branch_that_moves_after_admission_keeps_the_pinned_commit(station):
    start, site, rev, _ = station
    daemon = start()
    source = Path(daemon.cfg["source"])
    given = dict(TINY, simopus_revision="main", request="r1")
    assert daemon.handler.submit(given)["revision"] == rev
    git(source, "checkout", "-q", "main")
    moved = commit(source, "main moved on")
    assert moved != rev
    again = daemon.handler.submit(given)
    assert (again["created"], again["revision"]) == (False, rev)
    # A new request made now sees the new tip. The old one never does.
    assert daemon.handler.submit(given | {"request": "r2"})["revision"] == moved
    shutil.rmtree(source)
    assert daemon.handler.submit(given)["revision"] == rev
    daemon.round()
    queued = task(daemon)
    assert queued["status"] == "QUEUED"
    intent = read(Site(site).folder(queued["attempt"]) / "intent.json")
    assert intent["revision"] == rev == daemon.handler.status("r1")["revision"]


def test_commit_behind_a_branch_tip_needs_the_ref_that_reaches_it(station):
    start, site, rev, head = station
    daemon = start()
    source = Path(daemon.cfg["source"])
    tip, other = (git(source, "rev-parse", name) for name in ("dev", "other"))
    assert head != tip
    for refused in (
        {"simopus_revision": head},
        {"simopus_revision": head, "simopus_ref": "main"},
        {"simopus_revision": other, "simopus_ref": "dev"},
        {"simopus_revision": "dev", "simopus_ref": "dev"},
        {"simopus_revision": head[:12], "simopus_ref": "dev"},
        {"simopus_revision": head, "simopus_ref": "no-such-branch"},
    ):
        with pytest.raises(ValueError):
            daemon.handler.submit(TINY | {"request": "r1"} | refused)
    assert daemon.store.requests() == []
    admitted = daemon.handler.submit(
        TINY | {"request": "r1", "simopus_revision": head, "simopus_ref": "dev"}
    )
    assert (admitted["revision"], admitted["ref"]) == (head, "refs/heads/dev")
    assert resolved(daemon)["tip"] == tip
    daemon.round()
    queued = task(daemon)
    assert queued["status"] == "QUEUED"
    intent = read(Site(site).folder(queued["attempt"]) / "intent.json")
    assert intent["revision"] == head


INVALID = [
    {"request": ""},
    {"request": "a/b"},
    {"request": ".."},
    {"request": "r1.lock"},
    {"request": "r" * 81},
    {"request": 7},
    {"input": None},
    {"input": "tiny"},
    {"input": {"kind": "bundle", "name": "tiny"}},
    {"input": {"kind": "profile"}},
    {"input": {"kind": "profile", "name": "../tiny"}},
    {"input": {"kind": "profile", "name": "tiny", "text": "job"}},
    {"input": {"kind": "config", "name": "job.yaml"}},
    {"input": {"kind": "config", "name": "job.yaml", "text": ""}},
    {"input": {"kind": "config", "name": "job.yaml", "text": 7}},
    {"input": {"kind": "config", "name": "job.txt", "text": "job"}},
    {"input": {"kind": "config", "name": "../job.yaml", "text": "job"}},
    {"input": {"kind": "plan", "name": "plan.yaml", "text": "{}"}},
    {"simopus_revision": None},
    {"simopus_revision": ""},
    {"simopus_revision": "bad^"},
    {"simopus_revision": "--upload-pack=/bin/true"},
    {"simopus_revision": "v" * 201},
    {"simopus_revision": "no-such-ref"},
    {"simopus_revision": "v1", "simopus_ref": "main"},
    {"simopus_ref": ""},
    {"simopus_ref": "../dev"},
    {"simopus_ref": None},
    {"gpu": "mi355x; true"},
    {"gpu": "mi355x"},
    {"framework": "0.5 22"},
    {"image": "registry.invalid/runtime:latest"},
    {"site": "no/such"},
    {"site": "elsewhere"},
    {"site": None},
    {"node": "node9"},
    {"node": ""},
    {"node": "bad node"},
    {"routes": ["gemm"]},
    {"routes": "gemm=test"},
    {"routes": {"gemm": "elsewhere"}},
    {"routes": {"../gemm": "test"}},
    {"routes": {"gemm": 7}},
    {"resources": "large"},
    {"resources": ["minutes"]},
    {"resources": {"gpus": 8}},
    {"resources": {"cpus_per_task": 0}},
    {"resources": {"cpus_per_task": True}},
    {"resources": {"minutes": "60"}},
    {"resources": {"minutes": -5}},
    {"resources": {"mem": "lots"}},
    {"resources": {"mem": 0}},
    {"resources": {"partition": "a b"}},
    {"resources": {"reservation": ""}},
    {"retries": -1},
    {"retries": 6},
    {"retries": True},
    {"retries": "1"},
    {"retries": 1.5},
    {"priority": "high"},
    {"origin": "github"},
    {"origin": {"repository_id": 42}},
    {"origin": {"token": "secret"}},
]


def test_invalid_parameters_are_refused_and_nothing_is_admitted(station):
    start, site, *_ = station
    daemon = start(sites={"test": dict(site, features=["resources"])})
    valid = TINY | {"request": "r1"}
    admitted = []
    for change in INVALID:
        try:
            daemon.handler.submit(valid | change)
        except ValueError:
            continue
        admitted.append(change)
    assert admitted == []
    assert daemon.store.requests() == []
    assert [p for p in daemon.paths.bundles.iterdir()] == []
    # The same request, stated correctly, is still free to be admitted.
    assert daemon.handler.submit(valid)["created"]


def test_placement_must_be_approved_by_the_daemon(station, tmp_path):
    start, site, *_ = station
    host = second_site(site, tmp_path)
    unlisted = {key: value for key, value in host.items() if key != "nodes"}
    daemon = start(
        sites={"test": site, "host": host, "unlisted": unlisted},
        profiles={"tiny": {"sites": ["test", "unlisted"]}},
    )
    for refused, reason in (
        ({"site": "host"}, "unapproved site"),
        ({"routes": {"gemm": "host"}}, "unapproved site"),
        ({"input": {"kind": "profile", "name": "other"}}, "unapproved profile"),
        ({"node": "node9"}, "unapproved node"),
        ({"site": "unlisted", "node": "node1"}, "unapproved node"),
    ):
        with pytest.raises(ValueError, match=reason):
            daemon.handler.submit(TINY | {"request": "r1"} | refused)
    assert daemon.store.requests() == []
    daemon.handler.submit(TINY | {"request": "r1", "node": "node2"})
    fixed = resolved(daemon)
    assert (fixed["site"], fixed["node"]) == ("test", "node2")
    daemon.handler.submit(TINY | {"request": "r2", "site": "unlisted"})
    assert resolved(daemon, "r2")["site"] == "unlisted"


def test_defaults_are_fixed_at_admission(station, tmp_path):
    start, site, *_ = station
    host = second_site(site, tmp_path)
    sites = {"test": site, "host": host}
    daemon = start(sites=sites, defaults={"retries": 3})
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.store.close()
    # The administrator changes the defaults while the request waits.
    daemon = start(sites=sites, default_site="host", defaults={"retries": 0})
    daemon.handler.submit(TINY | {"request": "r2"})
    daemon.round()
    old, new = task(daemon, "r1"), task(daemon, "r2")
    assert (old["site"], old["remaining"]) == ("test", 3)
    assert (new["site"], new["remaining"]) == ("host", 0)
    assert daemon.handler.status("r1")["site"] == "test"
    # What the caller states wins over any default.
    daemon.handler.submit(TINY | {"request": "r3", "site": "test", "retries": 5})
    daemon.round()
    stated = task(daemon, "r3")
    assert (stated["site"], stated["remaining"]) == ("test", 5)


def test_resource_overrides_need_a_site_known_to_support_them(station, tmp_path):
    start, site, *_ = station
    host = second_site(site, tmp_path)
    wanted = {"minutes": 30, "mem": "64G"}
    daemon = start()
    with pytest.raises(ValueError, match="resource overrides"):
        daemon.handler.submit(TINY | {"request": "r1", "resources": wanted})
    assert daemon.store.requests() == []
    daemon.store.close()
    daemon = start(sites={"test": dict(site, features=["resources"]), "host": host})
    for elsewhere in ({"site": "host"}, {"routes": {"gemm": "host"}}):
        with pytest.raises(ValueError, match="resource overrides"):
            daemon.handler.submit(
                TINY | {"request": "r1", "resources": wanted} | elsewhere
            )
    assert daemon.store.requests() == []
    daemon.handler.submit(TINY | {"request": "r1", "resources": wanted})
    assert resolved(daemon)["resources"] == wanted
    daemon.handler.submit(TINY | {"request": "r2"})
    daemon.round()
    # A later move may only go where the override is understood.
    with pytest.raises(ValueError, match="resource overrides"):
        daemon.handler.reroute("r1", "host")
    with pytest.raises(ValueError, match="resource overrides"):
        daemon.handler.retry("r1", "gemm", task(daemon)["attempt"], site="host")
    # Without overrides a request may use either site.
    assert daemon.handler.reroute("r2", "host")["registered"] == ["gemm"]


def test_resource_override_travels_with_the_intent_and_the_site_decides(
    station, tmp_path, monkeypatch
):
    start, site, *_ = station
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    site = dict(queue.site(site), features=["resources"], overrides={"minutes": 60})
    daemon = start(sites={"test": site})
    daemon.handler.submit(
        TINY | {"request": "r1", "resources": {"minutes": 30}, "retries": 2}
    )
    daemon.handler.submit(
        TINY | {"request": "r2", "resources": {"minutes": 90}, "retries": 2}
    )
    for _ in range(2):
        daemon.round()
    within = task(daemon, "r1")
    assert within["status"] == "QUEUED"
    [submitted] = queue.calls("sbatch")
    assert "--time=00:30:00" in submitted.split()
    # The site's own policy is the last gate, and it refuses before any claim.
    beyond = task(daemon, "r2")
    assert (beyond["status"], beyond["attempts"], beyond["remaining"]) == (
        "NEEDS_ATTENTION",
        1,
        2,
    )
    assert "minutes" in beyond["reason"] and beyond["job"] is None
    assert not (Site(site).folder(beyond["attempt"]) / "claimed").exists()


def test_direct_input_needs_a_site_known_to_support_it(station, tmp_path):
    start, site, *_ = station
    host = second_site(site, tmp_path)
    defaults = {"gpu": "mi355x", "framework": "0.5.22"}
    job = dict(
        input=dict(kind="config", name="job.yaml", text="job"), simopus_revision="v1"
    )
    daemon = start(defaults=defaults)
    with pytest.raises(ValueError, match="direct inputs"):
        daemon.handler.submit(job | {"request": "r1"})
    assert daemon.store.requests() == []
    assert [p for p in daemon.paths.bundles.iterdir()] == []
    daemon.store.close()
    daemon = start(
        sites={"test": dict(site, features=["direct"]), "host": host},
        defaults=defaults,
    )
    for elsewhere in ({"site": "host"}, {"routes": {"job": "host"}}):
        with pytest.raises(ValueError, match="direct inputs"):
            daemon.handler.submit(job | {"request": "r1"} | elsewhere)
    admitted = daemon.handler.submit(job | {"request": "r1"})
    assert (admitted["created"], admitted["input"]) == (True, "job.yaml")
    fixed = resolved(daemon)
    assert fixed["input"] == dict(
        kind="config",
        name="job.yaml",
        digest=hashlib.sha256(b"job").hexdigest(),
        size=3,
    )


def test_only_trusted_repositories_submit_through_a_workflow(station):
    start, *_ = station
    daemon = start(trusted_repositories=["42"])
    for origin in (
        ORIGIN | {"repository_id": "43"},
        {k: v for k, v in ORIGIN.items() if k != "repository_id"},
        {},
    ):
        with pytest.raises(ValueError, match="may not submit"):
            daemon.handler.submit(TINY | {"request": "r1", "origin": origin})
    assert daemon.store.requests() == []
    admitted = daemon.handler.submit(TINY | {"request": "r1", "origin": ORIGIN})
    assert admitted["created"] and resolved(daemon)["origin"] == ORIGIN
    # An operator at the socket is not a workflow and states no origin.
    assert daemon.handler.submit(TINY | {"request": "r2"})["created"]
    assert "origin" not in resolved(daemon, "r2")


def test_rerun_from_another_origin_lands_on_the_same_request(station):
    start, site, *_ = station
    daemon = start(trusted_repositories=["42"])
    daemon.handler.submit(TINY | {"request": "r7001", "origin": ORIGIN})
    daemon.round()
    before = daemon.handler.status("r7001")
    for origin in (
        ORIGIN | {"run_attempt": "2"},
        # After the re-run window, a new run that names the request.
        ORIGIN | {"run_id": "7002", "sha": "b" * 40, "actor": "another"},
    ):
        again = daemon.handler.submit(TINY | {"request": "r7001", "origin": origin})
        assert not again["created"]
        assert {k: again[k] for k in before if k != "created"} == {
            k: v for k, v in before.items() if k != "created"
        }
    assert resolved(daemon, "r7001")["origin"] == ORIGIN
    with pytest.raises(ValueError, match="may not submit"):
        daemon.handler.submit(
            TINY | {"request": "r7001", "origin": ORIGIN | {"repository_id": "43"}}
        )
    daemon.round()
    assert task(daemon, "r7001")["attempts"] == 1 and len(folders(site)) == 1


def test_unreachable_source_admits_nothing(station, tmp_path):
    start, *_ = station
    daemon = start(source=str(tmp_path / "moved-away"))
    with pytest.raises(ValueError, match="source is unavailable"):
        daemon.handler.submit(TINY | {"request": "r1"})
    assert daemon.store.requests() == []
    assert [p for p in daemon.paths.bundles.iterdir()] == []
    daemon.store.close()
    # Once the source answers, the same ID is admitted like any new request.
    daemon = start()
    assert daemon.handler.submit(TINY | {"request": "r1"})["created"]


def test_concurrent_submissions_of_one_id_admit_one_request(station):
    start, *_ = station
    daemon = start()
    ready = threading.Barrier(4, timeout=30)
    outcomes = []

    def submit(retries):
        ready.wait()
        try:
            answer = daemon.handler.submit(TINY | {"request": "r1", "retries": retries})
            outcomes.append((retries, answer["created"]))
        except ValueError as error:
            outcomes.append((retries, str(error)))
        finally:
            daemon.store.close()

    threads = [threading.Thread(target=submit, args=(n % 2,)) for n in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert len(outcomes) == 4
    [(winner, _)] = [o for o in outcomes if o[1] is True]
    # The other caller with the same parameters got the same request. The two
    # who asked for something else were told so.
    assert sorted(o[1] for o in outcomes if o[0] == winner) == [False, True]
    assert [o[1] for o in outcomes if o[0] != winner] == [
        "request ID already bound"
    ] * 2
    [request] = daemon.store.requests()
    assert request["submission"]["retries"] == winner


# -- planning --------------------------------------------------------------


def test_site_unavailable_at_describe_keeps_the_request_planning(station, monkeypatch):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    with site_calls(monkeypatch, unreachable(site)) as seen:
        daemon.round()
        daemon.round()
        waiting = daemon.handler.submit(TINY | {"request": "r1"})
    assert seen and {action for action, _ in seen} == {"describe"}
    assert (waiting["created"], waiting["status"]) == (False, "PLANNING")
    assert "unavailable" in waiting["detail"] and waiting["tasks"] == []
    assert rows(daemon, "SELECT count(*) FROM tasks") == [(0,)]
    daemon.store.close()
    # The site answers again. The request goes on by itself.
    daemon = start()
    daemon.round()
    status = daemon.handler.status("r1")
    assert (status["status"], status["detail"]) == ("ACTIVE", None)
    assert task(daemon)["status"] == "QUEUED" and len(folders(site)) == 1


def test_bundle_staged_after_admission_is_picked_up(station):
    start, site, *_ = station
    daemon = start()
    source = Path(daemon.cfg["source"])
    tip = git(source, "rev-parse", "dev")
    given = dict(TINY, simopus_revision="dev", request="r1")
    assert daemon.handler.submit(given)["revision"] == tip
    for _ in range(4):
        daemon.planning.clear()
        daemon.plan()
    waiting = daemon.handler.status("r1")
    assert waiting["status"] == "PLANNING" and "staged" in waiting["detail"]
    # The branch is deleted. The request keeps the commit it was given.
    git(source, "checkout", "-q", "main")
    git(source, "branch", "-D", "dev")
    fake_bundle(Path(site["root"]) / "builds" / tip / "tiny", tip)
    daemon.store.close()
    daemon = start()
    daemon.round()
    queued = task(daemon)
    assert queued["status"] == "QUEUED"
    assert daemon.handler.status("r1")["revision"] == tip
    assert read(Site(site).folder(queued["attempt"]) / "intent.json")["revision"] == tip


def test_unknown_task_in_routes_needs_attention_and_holds_nobody_else(
    station, monkeypatch
):
    start, site, *_ = station
    daemon = start()
    typo = TINY | {"request": "r1", "routes": {"typo": "test"}}
    daemon.handler.submit(typo)
    daemon.handler.submit(TINY | {"request": "r2"})
    with site_calls(monkeypatch) as seen:
        for _ in range(3):
            daemon.round()
    invalid = daemon.handler.status("r1")
    assert (invalid["status"], invalid["tasks"]) == ("NEEDS_ATTENTION", [])
    # The message names what was wrong and what would have been right.
    assert "typo" in invalid["detail"] and "gemm" in invalid["detail"]
    assert daemon.handler.failures("r1")["failures"] == [
        dict(request="r1", task=None, reason=invalid["detail"])
    ]
    # Planning the same invalid input again cannot make it valid.
    assert [action for action, _ in seen].count("describe") == 2
    valid = task(daemon, "r2")
    assert valid["status"] == "QUEUED" and folders(site) == [valid["attempt"]]
    again = daemon.handler.submit(typo)
    assert (again["created"], again["status"]) == (False, "NEEDS_ATTENTION")
    with pytest.raises(ValueError, match="already bound"):
        daemon.handler.submit(TINY | {"request": "r1"})


def test_routes_place_tasks_on_a_second_site(station, tmp_path):
    start, site, rev, _ = station
    add_parts(site, rev, "prompts")
    host = second_site(site, tmp_path)
    daemon = start(
        sites={"test": site, "host": host},
        profiles={"tiny": {"sites": ["test", "host"], "routes": {"prompts": "host"}}},
    )
    daemon.handler.submit(TINY | {"request": "r1", "node": "node1"})
    daemon.handler.submit(
        TINY | {"request": "r2", "routes": {"prompts": "test", "gemm": "host"}}
    )
    daemon.round()
    placed = {
        (request, name): task(daemon, request, name)
        for request in ("r1", "r2")
        for name in ("gemm", "prompts")
    }
    assert all(t["status"] == "QUEUED" for t in placed.values())
    # The profile's own route applies unless the request states another.
    assert {key: t["site"] for key, t in placed.items()} == {
        ("r1", "gemm"): "test",
        ("r1", "prompts"): "host",
        ("r2", "gemm"): "host",
        ("r2", "prompts"): "test",
    }
    # A node belongs to the request's site. A routed task is placed freely.
    assert placed["r1", "gemm"]["node"] == "node1"
    assert placed["r1", "prompts"]["node"] == ""
    assert folders(site) == sorted(
        [placed["r1", "gemm"]["attempt"], placed["r2", "prompts"]["attempt"]]
    )
    assert folders(host) == sorted(
        [placed["r1", "prompts"]["attempt"], placed["r2", "gemm"]["attempt"]]
    )


def test_request_and_its_tasks_appear_together_or_not_at_all(station, monkeypatch):
    start, site, rev, _ = station
    add_parts(site, rev, "second")
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    real = daemon.store.update

    def torn(db, table, value):
        if table == "requests" and value["status"] == "ACTIVE":
            # The transaction fails after the task rows were written.
            raise sqlite3.OperationalError("disk I/O error")
        return real(db, table, value)

    with monkeypatch.context() as patch:
        patch.setattr(daemon.store, "update", torn)
        daemon.round()
    assert rows(daemon, "SELECT count(*) FROM tasks") == [(0,)]
    assert daemon.handler.status("r1")["status"] == "PLANNING"
    assert folders(site) == []
    daemon.store.close()
    daemon = start()
    daemon.round()
    status = daemon.handler.status("r1")
    assert status["status"] == "ACTIVE"
    assert [t["task"] for t in status["tasks"]] == ["gemm", "second"]
    assert rows(daemon, "SELECT count(*) FROM tasks") == [(2,)]


def test_request_cancelled_while_it_is_planned_gets_no_tasks(station, monkeypatch):
    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    answers = []

    def operator(client, action, payload):
        if action == "describe":
            # The Planner has read the request and now waits for the site.
            answers.append(as_operator(daemon, "cancel", "r1"))

    with site_calls(monkeypatch, operator):
        daemon.round()
    assert answers == [dict(request="r1", status="CANCELLED")]
    for _ in range(2):
        daemon.round()
    status = daemon.handler.status("r1")
    assert (status["status"], status["tasks"]) == ("CANCELLED", [])
    assert rows(daemon, "SELECT count(*) FROM tasks") == [(0,)]
    assert folders(site) == []


# -- dispatch --------------------------------------------------------------


def test_site_limit_holds_tasks_back_in_the_order_of_admission(station):
    start, site, *_ = station
    daemon = start(sites={"test": dict(site, max_in_flight=1)})
    names = ["zeta", "alpha", "mid"]
    for name in names:
        daemon.handler.submit(TINY | {"request": name})
    marks = ",".join("?" * len(IN_FLIGHT))
    order = []
    for _ in names:
        daemon.round()
        states = {name: task(daemon, name) for name in names}
        [active] = [name for name in names if states[name]["status"] == "QUEUED"]
        order.append(active)
        assert rows(
            daemon,
            f"SELECT count(*) FROM attempts WHERE status IN ({marks})",
            *IN_FLIGHT,
        ) == [(1,)]
        Site(site).work(states[active]["attempt"])
        # This round accepts the result. Only the next one may use the slot.
        daemon.round()
        assert daemon.handler.status(active)["status"] == "READY"
    assert order == names
    assert len(folders(site)) == 3


def test_tasks_go_out_in_the_order_of_the_gpus_they_need(station, monkeypatch):
    """Eight GPUs before four, two and one, and then the request that came first."""
    start, site, rev, _ = station
    path = Path(site["root"]) / "builds" / rev / "tiny" / "bundle.json"
    meta = read(path)
    gemm = meta["parts"].pop("gemm")
    # The bundle lists its parts in another order than the Daemon gives them out.
    meta["parts"] = {f"of{gpus}": dict(gemm, gpus=gpus) for gpus in (1, 8, 2, 4)}
    path.write_text(json.dumps(meta))
    daemon = start()
    for request in ("first", "second"):
        daemon.handler.submit(TINY | {"request": request})
    with site_calls(monkeypatch) as calls:
        daemon.round()
    named = {
        entry["attempt"]: (request, entry["task"])
        for request in ("first", "second")
        for entry in daemon.handler.status(request)["tasks"]
    }
    assert [named[attempt] for action, attempt in calls if action == "submit"] == [
        (request, f"of{gpus}")
        for gpus in (8, 4, 2, 1)
        for request in ("first", "second")
    ]


def test_requests_advance_side_by_side(station):
    start, site, *_ = station
    daemon = start()
    # This one waits for a bundle nobody has staged. It must hold up no one.
    daemon.handler.submit(dict(TINY, simopus_revision="dev", request="r0"))
    for name in ("r1", "r2", "r3"):
        daemon.handler.submit(TINY | {"request": name})
    daemon.round()
    queued = {name: task(daemon, name) for name in ("r1", "r2", "r3")}
    assert all(t["status"] == "QUEUED" for t in queued.values())
    assert len({t["attempt"] for t in queued.values()}) == 3
    fail(site, queued["r1"]["attempt"], retryable=False)
    for name in ("r2", "r3"):
        Site(site).work(queued[name]["attempt"])
    daemon.round()
    assert {
        r["request"]: r["status"] for r in daemon.handler.status()["requests"]
    } == dict(r0="PLANNING", r1="NEEDS_ATTENTION", r2="READY", r3="READY")
    for name in ("r2", "r3"):
        assert daemon.paths.request(name).joinpath("perfdb.sqlite").is_file()


def test_task_of_a_site_that_left_the_settings_does_not_stop_dispatch(
    station, tmp_path
):
    start, site, *_ = station
    host = second_site(site, tmp_path)
    daemon = start(sites={"test": site, "host": host})
    daemon.handler.submit(TINY | {"request": "r1", "site": "host"})
    daemon.round()
    failed = task(daemon)["attempt"]
    fail(host, failed)
    daemon.round()
    # Its retry is due when the administrator removes the site and restarts.
    assert task(daemon)["status"] == "PENDING"
    daemon.store.close()
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r2"})
    for _ in range(2):
        daemon.round()
    assert task(daemon, "r2")["status"] == "QUEUED"
    # Only the stranded task waits for a person, and the request says why.
    stranded = daemon.handler.status("r1")
    assert stranded["status"] == "NEEDS_ATTENTION" and "host" in stranded["detail"]
    assert (task(daemon)["status"], task(daemon)["attempts"]) == ("NEEDS_ATTENTION", 1)
    assert (
        dict(request="r1", task=None, reason=stranded["detail"])
        in (daemon.handler.failures("r1")["failures"])
    )
    daemon.handler.retry("r1", "gemm", failed, site="test")
    daemon.round()
    answered = daemon.handler.status("r1")
    assert (answered["status"], answered["detail"]) == ("ACTIVE", None)
    assert (task(daemon)["status"], task(daemon)["site"]) == ("QUEUED", "test")


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("gpu", "gpu/other"),
        ("gpu", "a" * 81),
        ("gpu", ""),
        ("framework_build", "-option"),
        ("framework_build", "v1\nnext"),
        ("framework_build", []),
    ],
)
def test_plan_platform_uses_the_same_rules_as_explicit_options(station, field, bad):
    start, site, *_ = station
    daemon = start(
        sites={"test": dict(site, features=["direct"])},
        defaults=dict(gpu="mi355x", framework="1.0"),
    )
    platform = dict(gpu="mi355x", framework_build="1.0+test")
    platform[field] = bad
    source = dict(
        kind="plan", name="plan.json", text=json.dumps(dict(platform=platform))
    )
    with pytest.raises(ValueError, match="invalid (gpu|framework)"):
        daemon.handler.submit(dict(request="bad", input=source, simopus_revision="v1"))
    assert daemon.handler.status()["requests"] == []


@pytest.mark.parametrize("timeout", [0, 60, True, 90.5, "600", None])
def test_invalid_sandbox_deadline_is_rejected_at_startup(station, timeout):
    with pytest.raises(ValueError, match="isolation.timeout"):
        station[0](isolation={"timeout": timeout})


# -- the site of a direct input ---------------------------------------------

JOB = dict(
    input=dict(kind="config", name="job.yaml", text="job"), simopus_revision="v1"
)
IMAGES = {
    alias: f"fixture@sha256:{mark * 64}"
    for alias, mark in (("test", "a"), ("host", "b"))
}
# What each of the two sites below measures with.
MEASURED = {
    "test": dict(gpu="mi325x", framework="0.5.21", image=IMAGES["test"]),
    "host": dict(gpu="mi355x", framework="0.5.22", image=IMAGES["host"]),
}


def two_platforms(station, tmp_path):
    """A default site with one GPU model and a second site with another."""
    start, site, *_ = station
    host = second_site(site, tmp_path)
    return start(
        sites={
            "test": dict(site, features=["direct"], **MEASURED["test"]),
            "host": dict(host, features=["direct"], **MEASURED["host"]),
        }
    )


def builder(monkeypatch, plans):
    """Stand in for the isolated builder: it plans for the GPU models of `plans`."""
    from daemon import planner

    asked = []

    @contextmanager
    def answer(isolation, entry, spec, files):
        options = spec["options"]
        asked.append(options["gpu"])
        if options["gpu"] not in plans:
            reason = f"JobError: no capability for {options['gpu']}"
            yield {"error": reason}, io.BytesIO()
            return
        part = dict(kind="config", input="job.yaml", digest="d" * 64, gpus=2)
        meta = dict(
            options,
            revision=spec["revision"],
            tree=spec["source_pack"]["tree"],
            recipe=spec["recipe"],
            bundle="c" * 64,
            parts={"job": part},
        )
        yield {"meta": meta, "package": {}}, io.BytesIO()

    monkeypatch.setattr(planner, "exchange", answer)
    monkeypatch.setattr(
        planner, "receive", lambda stream, package, archive: archive.write_bytes(b"-")
    )
    return asked


def test_repeated_build_failure_survives_restart_and_ends_workflow_wait(
    station, sock, tmp_path, monkeypatch, capsys
):
    from test_daemon_delivery import cli, serving, waited

    start, site, *_ = station
    settings = dict(
        socket=sock,
        sites={"test": dict(site, features=["direct"], **MEASURED["test"])},
        isolation={"builder": ["sh", "-c", "echo private-build-error >&2; exit 1"]},
    )
    daemon = start(**settings)
    daemon.handler.submit(JOB | {"request": "r1"})
    for _ in range(2):
        daemon.plan()
        assert daemon.handler.status("r1")["status"] == "PLANNING"
        assert daemon.handler.failures("r1")["failures"] == []
        daemon.store.close()
        daemon = start(**settings)

    daemon.plan()
    status = daemon.handler.status("r1")
    assert status["status"] == "NEEDS_ATTENTION" and not status["tasks"]
    assert not daemon.planning
    with serving(daemon):
        assert cli(sock, "failures", "r1") == 0
        assert "private-build-error" in capsys.readouterr().out
        monkeypatch.setenv("GITHUB_ACTIONS", "true")
        code, shown, output, summary = waited(
            sock, "r1", monkeypatch, tmp_path, timeout=1
        )
        assert (code, output) == (1, "status=NEEDS_ATTENTION\n")
        for text in (shown, summary):
            assert "collection-daemon failures r1" in text
            assert "private-build-error" not in text

    # The failed request is pinned. After a repair, use a new request ID.
    asked = builder(monkeypatch, {"mi325x"})
    assert daemon.handler.submit(JOB | {"request": "r1"})["status"] == "NEEDS_ATTENTION"
    daemon.handler.submit(JOB | {"request": "r2"})
    daemon.plan()
    assert daemon.handler.status("r2")["status"] == "ACTIVE"
    assert asked == ["mi325x"]


def test_builder_can_recover_before_the_alert_and_resets_failures(
    station, tmp_path, monkeypatch
):
    daemon = two_platforms(station, tmp_path)
    daemon.handler.submit(JOB | {"request": "r1"})
    pack = daemon.paths.pack(resolved(daemon)["source_pack"]["digest"])
    saved = pack.rename(tmp_path / "source.pack")
    for _ in range(4):
        daemon.planning.clear()
        daemon.plan()
    assert daemon.store.get_request("r1")["failures"] == 0
    saved.rename(pack)
    for count, command in enumerate((["true"], ["echo", "{}"]), start=1):
        # An empty response and then an incomplete one during a restart.
        daemon.cfg["isolation"] = {"builder": command}
        daemon.planning.clear()
        daemon.plan()
        assert daemon.store.get_request("r1")["failures"] == count
    builder(monkeypatch, {"mi325x"})
    daemon.planning.clear()
    daemon.plan()
    request = daemon.store.get_request("r1")
    assert (request["status"], request["failures"], request["detail"]) == (
        "ACTIVE",
        0,
        None,
    )


def test_input_that_names_no_site_goes_to_the_first_site_that_can_plan_it(
    station, tmp_path, monkeypatch
):
    daemon = two_platforms(station, tmp_path)
    asked = builder(monkeypatch, {"mi355x"})
    admitted = daemon.handler.submit(JOB | {"request": "r1"})
    # The default site comes first, with what it measures with.
    fixed = resolved(daemon)
    assert admitted["site"] == "test" and fixed["conditions"] == MEASURED["test"]
    assert [
        (other["site"], other["conditions"]) for other in fixed["alternatives"]
    ] == [("host", MEASURED["host"])]
    daemon.plan()
    status = daemon.handler.status("r1")
    assert (status["status"], status["site"], status["detail"]) == (
        "ACTIVE",
        "host",
        None,
    )
    fixed = resolved(daemon)
    assert fixed["conditions"] == MEASURED["host"] and not fixed["alternatives"]
    assert {key: fixed[key] for key in MEASURED["host"]} == MEASURED["host"]
    assert fixed["refused"] == ["test: JobError: no capability for mi325x"]
    assert asked == ["mi325x", "mi355x"]
    # The tasks follow the request to the site that took it.
    [attempt] = daemon.dispatcher.step()
    assert attempt["site"] == "host"
    # A site reads its own settings only, not what the Daemon keeps about it.
    kept = daemon.sites.client("host").config
    assert kept["gpu"] == "mi355x" and not {"framework", "image"} & kept.keys()


def test_input_stays_on_the_default_site_that_can_plan_it(
    station, tmp_path, monkeypatch
):
    daemon = two_platforms(station, tmp_path)
    asked = builder(monkeypatch, {"mi325x", "mi355x"})
    daemon.handler.submit(JOB | {"request": "r1"})
    daemon.plan()
    status = daemon.handler.status("r1")
    assert (status["status"], status["site"]) == ("ACTIVE", "test")
    assert asked == ["mi325x"] and "refused" not in resolved(daemon)


def test_input_no_site_can_plan_says_what_each_site_refused(
    station, tmp_path, monkeypatch
):
    daemon = two_platforms(station, tmp_path)
    builder(monkeypatch, set())
    daemon.handler.submit(JOB | {"request": "r1"})
    daemon.plan()
    status = daemon.handler.status("r1")
    assert status["status"] == "NEEDS_ATTENTION" and not status["tasks"]
    assert status["detail"] == (
        "test: JobError: no capability for mi325x; "
        "host: JobError: no capability for mi355x"
    )
    # With one site to try, the refusal reads as the builder gave it.
    daemon.handler.submit(JOB | {"request": "r2", "site": "host"})
    daemon.plan()
    assert daemon.handler.status("r2")["detail"] == "JobError: no capability for mi355x"


def test_input_that_names_its_place_or_its_gpu_is_not_moved(station, tmp_path):
    daemon = two_platforms(station, tmp_path)
    plan = dict(platform=dict(gpu="mi355x", framework_build="0.5.22+built"))
    stated = dict(kind="plan", name="plan.json", text=json.dumps(plan))
    for number, (given, site, conditions) in enumerate(
        (
            # A named site measures with what that site states.
            ({"site": "host"}, "host", MEASURED["host"]),
            ({"site": "test"}, "test", MEASURED["test"]),
            # A node belongs to the default site.
            ({"node": "node1"}, "test", MEASURED["test"]),
            # A named GPU model leaves the sites that measure it.
            ({"gpu": "mi355x"}, "host", MEASURED["host"]),
            # So does the platform of a complete plan, which also fixes the build.
            (
                {"input": stated},
                "host",
                MEASURED["host"] | {"framework": "0.5.22+built"},
            ),
            # What the caller states wins over what the site measures with.
            (
                {"site": "host", "framework": "0.5.23", "image": IMAGES["test"]},
                "host",
                dict(gpu="mi355x", framework="0.5.23", image=IMAGES["test"]),
            ),
        )
    ):
        ident = f"r{number}"
        daemon.handler.submit(JOB | given | {"request": ident})
        fixed = resolved(daemon, ident)
        assert (fixed["site"], fixed["conditions"]) == (site, conditions), given
        assert "alternatives" not in fixed, given
    with pytest.raises(ValueError, match="no site measures mi300x"):
        daemon.handler.submit(JOB | {"request": "none", "gpu": "mi300x"})


def test_sites_that_measure_with_the_same_are_one_choice(station, tmp_path):
    start, site, *_ = station
    host = second_site(site, tmp_path)
    daemon = start(
        sites={
            "test": dict(site, features=["direct"]),
            "host": dict(host, features=["direct"]),
        },
        defaults=dict(gpu="mi355x", framework="0.5.22"),
    )
    daemon.handler.submit(JOB | {"request": "r1"})
    fixed = resolved(daemon)
    # Neither entry states a framework or an image: both read the defaults.
    assert fixed["conditions"] == dict(gpu="mi355x", framework="0.5.22")
    assert fixed["site"] == "test" and "alternatives" not in fixed
