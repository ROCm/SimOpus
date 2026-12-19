"""Dynamic placement exercises the daemon and a simulated Slurm controller."""

import json
from pathlib import Path

import pytest
from conftest import executable
from perfctl import batch, models
from perfctl.common import read
from simopus_collection_daemon import client
from simopus_collection_daemon.store import Conflict
from test_daemon_faults import TINY, Slurm, as_operator, site_calls, task, unreachable

MODEL = "org/model"
REV = "a" * 40


def node(index, *, gpus=0, state=None, cpus=0, memory=0, partition="p"):
    state = state or ("MIXED" if gpus else "IDLE")
    used = f"cpu={cpus},gres/gpu={gpus}" if gpus else ""
    return (
        f"NodeName=node{index} State={state}+RESERVED CPUTot=256 CPUAlloc={cpus} "
        f"RealMemory=3000000 AllocMem={memory} Partitions={partition} "
        f"CfgTRES=cpu=256,mem=3000000M,gres/gpu=8 AllocTRES={used}"
    )


@pytest.fixture
def cluster(station, tmp_path, monkeypatch):
    start, site, revision, _ = station
    queue = Slurm(tmp_path / "slurm", monkeypatch)
    settings = dict(
        queue.site(site),
        features=["placement", "resources"],
        gpu_count=8,
        cpus_per_gpu=16,
        mem_per_gpu="350G",
        partition="p",
        model_nodes={MODEL: "node2"},
        model_mounts={"/hub": str(tmp_path / "cache")},
        model_downloads=dict(python="/trusted/python", snapshots={MODEL: REV}),
    )
    bundle = Path(site["root"]) / "builds" / revision / "tiny" / "bundle.json"
    meta = read(bundle)
    meta["parts"]["gemm"].update(gpus=2, checkpoints={MODEL: True})
    meta["model_paths"] = {
        "target/" + MODEL: str("/hub" / models.snapshot_path(MODEL, REV))
    }
    bundle.write_text(json.dumps(meta))

    def daemon():
        return start(sites={"test": settings})

    def capacity(*rows):
        executable(
            queue.root / "scontrol",
            'test "$*" = "-o show node node1,node2"\n'
            f'echo "$*" >> {queue.root}/scontrol.calls\n'
            + "\n".join(f"echo '{row}'" for row in rows),
        )

    capacity(node(1), node(2))
    return daemon, capacity, queue, settings, bundle


@pytest.mark.parametrize(
    "busy",
    [
        dict(gpus=7),
        dict(state="DOWN"),
        dict(state="IDLE+DRAIN"),
        dict(cpus=250),
        dict(memory=2700000),
        dict(partition="elsewhere"),
    ],
)
def test_busy_cached_node_never_blocks_a_cold_idle_node(cluster, busy):
    start, capacity, queue, *_ = cluster
    capacity(node(1), node(2, **busy))
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    assert task(daemon)["node"] == "node1"
    [submission] = queue.calls("sbatch")
    assert "--nodelist=node1" in submission and "--exclude" not in submission


def test_prefer_matching_snapshot_and_account_for_pending_and_running(cluster):
    start, capacity, queue, *_ = cluster
    daemon = start()
    capacity(node(1), node(2, gpus=4))
    for key in ("r1", "r2", "r3"):
        daemon.handler.submit(TINY | {"request": key})
    daemon.round()
    assert [task(daemon, key)["node"] for key in ("r1", "r2", "r3")] == [
        "node2",
        "node2",
        "node1",
    ]
    assert len(queue.calls("scontrol")) == 1
    daemon.handler.submit(TINY | {"request": "r4"})
    daemon.round()
    assert task(daemon, "r4")["node"] == "node1"
    # Running jobs are already accounted for in AllocTRES, even when the
    # daemon has not yet heard about the transition from QUEUED.
    aid = task(daemon)["attempt"]
    executable(queue.root / "squeue", f"echo 'perfctl-{aid}|RUNNING'")
    daemon.handler.submit(TINY | {"request": "r5"})
    daemon.round()
    assert task(daemon, "r5")["node"] == "node2"


def test_cannot_route_a_different_revision_using_the_model_name(cluster):
    start, _, _, _, bundle = cluster
    meta = read(bundle)
    meta["model_paths"]["target/" + MODEL] = (
        "/hub/models--org--model/snapshots/" + "b" * 40
    )
    bundle.write_text(json.dumps(meta))
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    assert task(daemon)["node"] == "node1"


def test_new_cache_information_supersedes_an_old_hint(cluster, monkeypatch):
    start, _, _, settings, _ = cluster

    def observed(cmd, **kwargs):
        assert cmd[:3] == ["/trusted/python", "-IB", "-c"]
        assert "ensure_weights" not in cmd[3] and "snapshot_download" not in cmd[3]
        assert kwargs["cwd"] == "/" and "HF_TOKEN" not in kwargs["env"]
        return json.dumps({MODEL: dict(weights=present, files=present)}).encode()

    monkeypatch.setenv("HF_TOKEN", "hidden")
    with monkeypatch.context() as patch:
        patch.setattr(models.subprocess, "check_output", observed)
        for index, present in [(1, True), (2, False)]:
            models.report_cache(settings, f"node{index}")
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    assert task(daemon)["node"] == "node1"
    assert not models.cache_hints(settings, "node2")[MODEL]["weights"]


def test_no_room_or_unavailable_inventory_does_not_claim_a_task(cluster, monkeypatch):
    start, capacity, queue, settings, _ = cluster
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    with site_calls(monkeypatch, unreachable(settings, actions=["capacity"])):
        daemon.round()
    capacity(node(1, gpus=8), node(2, gpus=8))
    daemon.round()
    capacity(node(1))
    daemon.round()
    assert task(daemon)["attempts"] == 0 and not queue.calls("sbatch")
    capacity(node(1), node(2, gpus=7))
    daemon.round()
    assert task(daemon)["node"] == "node1"


def test_exclusions_survive_restart_and_are_atomic_without_interrupting_jobs(cluster):
    start, _, queue, *_ = cluster
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    assert task(daemon)["node"] == "node2"
    with pytest.raises(ValueError, match="configured nodes"):
        daemon.handler.nodes("test", "exclude", ["node1", "unknown"])
    assert not daemon.store.excluded_nodes()
    with pytest.raises(ValueError, match="operator"):
        daemon.answer(dict(op="nodes", site="test"))
    args = dict(site="test", nodes=["node1", "node2"], operator=True)
    first, _ = daemon.answer(dict(op="exclude", **args))
    assert daemon.answer(dict(op="exclude", **args))[0] == first
    daemon.store.close()
    daemon = start()
    status = daemon.handler.nodes("test")
    assert all(row["excluded"] and row["since"] for row in status["nodes"])
    assert "excluded" in client.node_table(status)
    daemon.handler.submit(TINY | {"request": "r2"})
    daemon.round()
    assert task(daemon, "r2")["attempts"] == 0
    daemon.handler.nodes("test", "include", ["node1"])
    daemon.round()
    assert task(daemon, "r2")["node"] == "node1"
    assert task(daemon)["status"] == "QUEUED" and not queue.calls("scancel")


def test_exclusion_after_intent_releases_only_unsent_work(cluster):
    start, _, queue, *_ = cluster
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.plan()
    [attempt] = daemon.dispatcher.step()
    as_operator(daemon, "nodes", "test", "exclude", ["node2"])
    with pytest.raises(Conflict, match="excluded"):
        daemon.store.update_attempt(attempt, sending=True)
    daemon.round()
    assert task(daemon)["status"] == "PENDING" and not queue.calls("sbatch")
    daemon.round()
    assert task(daemon)["node"] == "node1" and task(daemon)["remaining"] == 1


def test_explicit_placement_waits_for_an_operator_to_reenable_the_node(cluster):
    start, _, queue, *_ = cluster
    daemon = start()
    daemon.handler.nodes("test", "exclude", ["node1"])
    daemon.handler.submit(TINY | {"request": "r1", "node": "node1"})
    daemon.round()
    assert not queue.calls("sbatch")
    daemon.handler.nodes("test", "include", ["node1"])
    daemon.round()
    assert task(daemon)["node"] == "node1"


def test_host_capacity_uses_real_scheduler_reservations():
    config = dict(
        backend="slurm", host_gpus=1, host_cpus="0-7", mem="128G", host_partition="cpu"
    )
    flags, demand = batch.allocation(config, {"spec": {"gpus": 0}})
    assert "--gpus=1" in flags and "--cpus-per-task=8" in flags
    assert demand == dict(
        gpus=1, cpus=8, memory=128 * 1024**2, partition="cpu", exclusive=False
    )
