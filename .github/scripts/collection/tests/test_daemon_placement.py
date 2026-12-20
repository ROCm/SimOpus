"""Dynamic placement exercises the daemon and a simulated Slurm controller."""

import json
from pathlib import Path

import pytest
from agent import batch, checkpoints
from agent.site import Site
from daemon import client
from daemon.store import Conflict
from shared import models
from shared.common import read
from conftest import executable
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
    executable(queue.root / "squeue", f"echo 'collection-agent-{aid}|RUNNING'")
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
        patch.setattr(checkpoints.subprocess, "check_output", observed)
        for index, present in [(1, True), (2, False)]:
            checkpoints.report_cache(settings, f"node{index}")
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    assert task(daemon)["node"] == "node1"
    assert not checkpoints.cache_hints(settings, "node2")[MODEL]["weights"]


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


def reservation(
    cluster, *, available=False, state="ACTIVE", flags="SPEC_NODES", other="node2"
):
    start, _, queue, settings, _ = cluster
    settings["reservation"] = "team"
    executable(
        queue.root / "scontrol",
        f"""case "$*" in
        "-o show node node1,node2")
            echo '{node(1, gpus=0 if available else 8)}'
            echo '{node(2, gpus=8)}' ;;
        "-o show reservation team")
            echo 'ReservationName=team State={state} Flags={flags} Nodes=node[1-2] NodeCnt=2' ;;
        "show hostnames node[1-2]")
            echo node1
            echo {other} ;;
        *) exit 1 ;;
        esac""",
    )
    return start, queue, settings


def test_busy_fixed_reservation_queues_once_without_cache_pin(cluster, monkeypatch):
    start, queue, settings = reservation(cluster)
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    daemon.round()
    [submission] = queue.calls("sbatch")
    assert "--reservation=team" in submission
    assert "--nodelist" not in submission and "--exclude" not in submission
    [attempt] = daemon.store.open_attempts()
    assert attempt["intent"]["queue_nodes"] == ["node1", "node2"]
    assert task(daemon)["status"] == "QUEUED"
    monkeypatch.setenv("SLURMD_NODENAME", "node3")
    with pytest.raises(ValueError, match="outside the approved"):
        Site(settings).work(attempt["id"])
    monkeypatch.setenv("SLURMD_NODENAME", "node1")
    monkeypatch.setattr("agent.site.execute", lambda *args, **kwargs: args[3])
    assert Site(settings).work(attempt["id"]) == attempt["intent"]


@pytest.mark.parametrize(
    "change", [dict(state="INACTIVE"), dict(flags="REPLACE"), dict(other="node3")]
)
def test_reservation_must_be_active_fixed_and_exact(cluster, change):
    start, queue, _ = reservation(cluster, **change)
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    assert not queue.calls("sbatch")
    reservation(cluster, available=True, **change)
    daemon.round()
    assert "--nodelist=node1" in queue.calls("sbatch")[0]


def test_queued_pool_honors_exclusions_before_send_and_after_restart(cluster):
    start, queue, _ = reservation(cluster)
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.plan()
    [attempt] = daemon.dispatcher.step()
    as_operator(daemon, "nodes", "test", "exclude", ["node2"])
    with pytest.raises(Conflict, match="excluded"):
        daemon.store.update_attempt(attempt, sending=True)
    daemon.round()
    assert not queue.calls("sbatch")
    daemon.store.close()
    daemon = start()
    daemon.round()
    [submission] = queue.calls("sbatch")
    assert "--exclude=node2" in submission and "--nodelist" not in submission
    daemon.handler.nodes("test", "exclude", ["node1"])
    daemon.handler.submit(TINY | {"request": "r2"})
    daemon.round()
    assert task(daemon, "r2")["attempts"] == 0
    assert not queue.calls("scancel")


def test_busy_reservation_does_not_override_a_named_route(cluster):
    start, queue, _ = reservation(cluster)
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1", "node": "node2"})
    daemon.round()
    assert not queue.calls("sbatch")


def test_queued_job_cannot_escape_the_verified_pool(cluster):
    _, _, settings = reservation(cluster)
    intent = dict(node="", attempt="a" * 32, spec={"gpus": 2}, queue_nodes=["node1"])
    for change in (
        dict(queue_nodes=[]),
        dict(queue_nodes=["node3"]),
        dict(node="node2"),
        dict(resources={"reservation": "other"}),
    ):
        with pytest.raises(ValueError, match="invalid reservation placement"):
            batch.batch_options(settings, intent | change)


def test_reservation_is_rechecked_before_a_native_claim(cluster):
    start, queue, settings = reservation(cluster)
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.plan()
    [attempt] = daemon.dispatcher.step()
    reservation(cluster, other="node3")
    with pytest.raises(ValueError, match="reservation no longer covers"):
        Site(settings).submit(attempt["intent"])
    assert not queue.calls("sbatch")


def test_placeholder_only_node_is_idle_without_cancelling_any_job(cluster):
    start, capacity, queue, settings, _ = cluster
    settings["placeholder_job"] = "GPUFILL"
    capacity(
        node(1, state="DOWN"),
        node(2, state="ALLOCATED", gpus=8, cpus=256, memory=3000000),
    )
    executable(
        queue.root / "squeue",
        """case " $* " in
        *" --name=GPUFILL "*" --Format="*)
            echo 'GPUFILL   | RUNNING | 1 | node2 | cpu=256,mem=3000000M,node=1,gres/gpu=8' ;;
        esac""",
    )
    daemon = start()
    report = daemon.handler.nodes("test")["nodes"][1]["capacity"]
    assert report["available"] and report["idle"] and report["gpus"] == 8
    assert report["state"] == "ALLOCATED+RESERVED"
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    [submission] = queue.calls("sbatch")
    assert "--nodelist=node2" in submission
    assert not queue.calls("scancel")


def test_placeholder_credit_preserves_other_jobs_and_operator_policy(monkeypatch):
    settings = dict(backend="slurm", nodes=["node1", "node2"])
    calls = []

    def native(args):
        calls.append(args)
        if args[0] == "scontrol":
            return "\n".join(
                node(i, state=state, gpus=8, cpus=200, memory=2000000)
                for i, state in [(1, "MIXED"), (2, "MIXED+DRAIN")]
            )
        assert "--name=GPUFILL" in args and "--states=RUNNING" in args
        return "\n".join(
            line + "|cpu=64,mem=350G,node=1,gres/gpu=2"
            for line in (
                "GPUFILL|RUNNING|1|node1",
                "GPUFILL|RUNNING|1|node2",
                "GPUFILL-other|RUNNING|1|node1",
                "GPUFILL|PENDING|1|node1",
                "GPUFILL|RUNNING|2|node1",
                "GPUFILL|RUNNING|1|other",
            )
        )

    monkeypatch.setattr(batch, "native", native)
    assert batch.node_capacity(settings)["node1"]["gpus"] == 0
    assert len(calls) == 1
    rows = batch.node_capacity(settings | {"placeholder_job": "GPUFILL"})
    assert rows["node1"]["gpus"] == 2 and rows["node1"]["cpus"] == 120
    assert rows["node1"]["memory"] == 1000000 * 1024 + 350 * 1024**2
    assert not rows["node1"]["idle"]
    assert not rows["node2"]["available"] and rows["node2"]["gpus"] == 0


@pytest.mark.parametrize("bad", [None, "GPUFILL*", "x,y", "--job"])
def test_placeholder_policy_requires_an_exact_slurm_name(bad):
    from shared.settings import check_site_options

    with pytest.raises(ValueError):
        check_site_options(dict(backend="slurm", placeholder_job=bad))
    with pytest.raises(ValueError):
        check_site_options(dict(backend="direct", placeholder_job="GPUFILL"))
