"""Verify prompt placement and launch receipts without a container or scheduler."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from collection_agent import batch, worker
from collection_agent.site import Site
from collection_shared.common import publish, read
from conftest import executable, staged

IMAGE = "fixture@sha256:" + "a" * 64
PLACEMENT = {"cpus": "2-3,5", "numa": 1}
META = dict(image=IMAGE, runtime="podman", backend="slurm", inherit_slurm_cgroup=True)


@pytest.fixture
def allocation(tmp_path, monkeypatch):
    status, local = tmp_path / "status", tmp_path / "cpulist"
    status.write_text("Cpus_allowed_list:\t2-3,5-6\nMems_allowed_list:\t0-1\n")
    local.write_text("0-5,8-9\n")
    other = tmp_path / "other-node"
    other.write_text("6-7\n")
    files = {
        "/proc/self/status": status,
        "/sys/devices/system/node/node0/cpulist": other,
        "/sys/devices/system/node/node1/cpulist": local,
    }
    original = Path.read_text

    def read_text(path, *args, **kwargs):
        return original(files.get(str(path), path), *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {2, 3, 5, 6})
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("SIMOPUS_COLLECTION_DEVICES", "/dev/kfd,/dev/dri/renderD130")
    group = os.stat("/sys/fs/cgroup")
    monkeypatch.setattr(
        worker, "slurm_cgroup", lambda: f"{group.st_dev}:{group.st_ino}"
    )
    executable(tmp_path / "numactl", 'shift 2\nexec "$@"')
    return status, local


def test_binding_only_wraps_inherited_host_measurement(allocation, tmp_path):
    meta = dict(META, placement=PLACEMENT)

    def command(settings, first="-m"):
        return worker.command(tmp_path, tmp_path / "work", settings, [first])

    cmd, env = command(meta)
    assert cmd[:6] == [
        str(tmp_path / "numactl"),
        "--physcpubind=2-3,5",
        "--membind=1",
        "podman",
        "--cgroup-manager=cgroupfs",
        "run",
    ]
    assert "--cgroups=disabled" in cmd and "--device" in cmd
    assert env["DBUS_SESSION_BUS_ADDRESS"] == "unix:path=/dev/null"
    assert cmd[cmd.index(IMAGE) + 1 :][:5] == [
        "-I",
        "-S",
        "-B",
        "-c",
        worker.CHECK_CGROUP,
    ]
    assert cmd[-6:] == ["--host-binding", "2,3,5", "1", worker.HOST_BOUND, "-B", "-m"]
    for plain, _ in (command(META), command(meta, "bridge.py")):
        assert plain[0] == "podman" and "--host-binding" not in plain
        assert worker.CHECK_CGROUP in plain
        assert not any(flag.startswith("--cpuset") for flag in plain)
    plain, env = command(dict(meta, inherit_slurm_cgroup=False))
    assert env is None and plain[:2] == ["podman", "run"]
    assert {"--cpuset-cpus=2-3,5", "--cpuset-mems=1"} <= set(plain)
    assert worker.CHECK_CGROUP not in plain and "--host-binding" not in plain


@pytest.mark.parametrize(
    "cpus,node,reason",
    [
        ("1-3", 1, "CPUs outside allocation"),
        ("5-6", 1, "CPUs outside selected NUMA node"),
        ("2", 2, "NUMA node outside allocation"),
        ("2", True, "invalid host NUMA"),
        ("2", "1", "invalid host NUMA"),
        ("2", -1, "invalid host NUMA"),
        ("5-3", 1, "invalid host CPU"),
        ("+2", 1, "invalid host CPU"),
        ("", 1, "invalid host CPU"),
    ],
)
def test_reject_wrong_placement(allocation, cpus, node, reason):
    with pytest.raises(ValueError, match=reason):
        worker.host_binding(dict(cpus=cpus, numa=node))


@pytest.mark.parametrize(
    "file,value",
    [
        (0, None),
        (0, ""),
        (0, "Mems_allowed_list: 0\nMems_allowed_list: 1\n"),
        (0, "Mems_allowed_list: 1-0\n"),
        (1, None),
        (1, "2-3,5-\n"),
    ],
)
def test_ambiguous_or_unreadable_topology_fails_closed(allocation, file, value):
    path = allocation[file]
    if value is None:
        path.unlink()
    else:
        path.write_text(value)
    with pytest.raises(ValueError):
        worker.host_binding(PLACEMENT)
    with pytest.raises(ValueError):
        worker.host_placement(dict(META, host_cpu_count=3), IMAGE)


@pytest.mark.parametrize(
    "change",
    [
        *({"host_cpu_count": v} for v in (True, "2", None, -1, 0, 1.0, 65537)),
        *({"host_cpus_per_task": v} for v in (True, "4", None, -1, 0, 1, 2.0, 65537)),
        {"host_cpus": "2-3"},
        {"host_numa": 1},
        {"inherit_slurm_cgroup": False},
        {"runtime": "docker", "inherit_slurm_cgroup": False},
        {"image": None},
    ],
)
def test_dynamic_policy_checked_at_admission_and_in_worker(tmp_path, change):
    site = dict(
        META,
        root=tmp_path,
        worker="/worker",
        gpu="fixture",
        images=[IMAGE],
        host_measurement=True,
        host_gpu_visible=True,
        host_partition="host",
        host_cpu_count=2,
    )
    site.update(change)
    image = site.pop("image")
    meta = dict(gpu="fixture", image=image, parts={"prompts": {"gpus": 0}})
    with pytest.raises(
        ValueError, match="host_cpu_count" if image else "image not staged"
    ):
        Site(site).check_placement(meta, "prompts")
    with pytest.raises(ValueError, match="host_cpu_count"):
        worker.host_placement(site, image)


def test_selection_respects_current_affinity_and_allowed_nodes(allocation, tmp_path):
    site = dict(META, host_cpu_count=1)
    assert worker.host_placement(site, IMAGE) == dict(cpus="6", numa=0)
    (tmp_path / "other-node").write_text("\n")
    assert worker.host_placement(site, IMAGE) == dict(cpus="2", numa=1)
    site["host_cpu_count"] = 3
    chosen = worker.host_placement(site, IMAGE)
    assert chosen == dict(cpus="2,3,5", numa=1)
    allocation[0].write_text("Mems_allowed_list:\t0\n")
    with pytest.raises(ValueError, match="NUMA node outside"):
        worker.host_binding(chosen)
    with pytest.raises(ValueError, match="too few"):
        worker.host_placement(site, IMAGE)


def test_split_socket_host_allocation(allocation, tmp_path):
    site = dict(META, host_cpu_count=2, host_cpus_per_task=4, cpus_per_task=8)
    allocation[1].write_text("2-3\n")
    (tmp_path / "other-node").write_text("5-6\n")
    intent = dict(attempt="a" * 32, node="", spec={"gpus": 0})
    assert "--cpus-per-task=4" in batch.batch_options(site, intent)
    assert worker.host_placement(site, IMAGE) == dict(cpus="5,6", numa=0)
    assert "--cpus-per-task=8" in batch.batch_options(
        site, dict(intent, spec={"gpus": 2})
    )
    del site["host_cpu_count"]
    site.update(host_cpus="5-6", host_numa=0)
    with pytest.raises(ValueError, match="requires host_cpu_count"):
        batch.batch_options(site, intent)


def fake_podman(path, cpus, maps):
    # Execute the real isolated preflight and its execv. Substitute only the
    # container's kernel observations and the collector payload.
    kernel = f"""
import builtins, io, os
os.sched_getaffinity = lambda pid: {cpus!r}
def open(path, mode):
    if path == "/proc/self/numa_maps":
        return io.BytesIO({maps!r})
    return builtins.open(path, mode)
"""
    path.write_text(
        f"""#!{sys.executable}
import os, sys
from pathlib import Path
if "rm" in sys.argv: sys.exit(0)
Path("podman-ran").touch()
args = sys.argv[sys.argv.index({IMAGE!r}) + 1:]
assert args[:4] == ["-I", "-S", "-B", "-c"]
args[4] = {kernel!r} + args[4]
payload = "from pathlib import Path; Path('collector-ran').touch(); raise SystemExit(7)"
os.execv(sys.executable, [sys.executable, *args[:args.index("-m")], "-c", payload])
"""
    )
    path.chmod(0o700)


def submit_host(lab, tmp_path, **placement):
    cfg, settings, revision, *_ = lab
    bundle = Path(settings["root"]) / "builds" / revision / "tiny" / "bundle.json"
    meta = dict(read(bundle), image=IMAGE, placement=PLACEMENT)
    meta["parts"]["gemm"]["gpus"] = 0
    bundle.write_text(json.dumps(meta))
    settings.update(
        backend="slurm",
        worker="/worker",
        images=[IMAGE],
        inherit_slurm_cgroup=True,
        host_measurement=True,
        host_gpu_visible=True,
        host_partition="host",
        host_gpus=1,
        **placement,
    )
    executable(tmp_path / "sbatch", 'printf "%s\\n" "$@" > "${0%/*}/flags"\necho 41')
    executable(tmp_path / "squeue", "exit 0")
    executable(tmp_path / "sacct", "exit 0")
    intent = staged(lab)
    aid = intent["attempt"]
    Site(settings).submit(intent)
    executable(tmp_path / "sacct", f'echo "41|collection-agent-{aid}|FAILED"')
    return intent, Site(settings), aid


@pytest.fixture
def host_attempt(allocation, lab, tmp_path):
    return submit_host(
        lab, tmp_path, host_cpus=PLACEMENT["cpus"], host_numa=PLACEMENT["numa"]
    )


@pytest.mark.parametrize("count", [2, 4])
def test_dynamic_slurm_binding_or_refusal(allocation, lab, tmp_path, count):
    intent, site, aid = submit_host(
        lab, tmp_path, host_cpu_count=count, verify_rocm_devices=True
    )
    flags = (tmp_path / "flags").read_text().splitlines()
    assert f"--cpus-per-task={count}" in flags and "--gpus=1" in flags
    # A GPU measurement at the same site keeps its own CPU request.
    gpu = {"attempt": aid, "node": "", "spec": {"gpus": 1}}
    flags = batch.batch_options(dict(site.config, cpus_per_task=8), gpu)
    assert [f for f in flags if f.startswith("--cpus-per-task=")] == [
        "--cpus-per-task=8"
    ]
    fake_podman(tmp_path / "podman", {2, 3}, b"abcd bind:1\n")
    receipt = site.work(aid)
    assert receipt == site.work(aid)
    work = Path(site.config["scratch"]) / aid
    assert (work / "collector-ran").exists() == (count == 2)
    assert receipt["retryable"] == (count == 2)
    if count == 4:
        # The allocation has four CPUs, split 1+3 across the nodes.
        assert "too few" in receipt["reason"]
        assert not (site.folder(aid) / "started").exists()
        assert site.observe(intent)["state"] == "FAILED"


@pytest.mark.parametrize(
    "change", [{}, {"host_gpus": None}, {"verify_rocm_devices": 1}]
)
def test_host_device_check_repeats_at_launch(
    allocation, lab, tmp_path, monkeypatch, change
):
    _, site, aid = submit_host(
        lab, tmp_path, host_cpu_count=2, verify_rocm_devices=True
    )
    site.config.update(change)
    monkeypatch.setenv(
        "SIMOPUS_COLLECTION_DEVICES", "/dev/kfd,/dev/dri/renderD130,/dev/dri/renderD131"
    )
    receipt = site.work(aid)
    assert receipt["state"] == "FAILED" and not receipt["retryable"]
    assert not (site.folder(aid) / "started").exists()
    expected = next(iter(change), "ROCm render devices")
    assert expected in receipt["reason"]


@pytest.mark.parametrize(
    "case",
    [
        "missing-numactl",
        "missing-cpus",
        "missing-node",
        "outside-allocation",
        "numactl-exit-1",
        "missing-marker",
        "symlink-marker",
        "unreadable-marker",
        "wrong-cgroup",
        "narrowed",
        "widened",
        "default",
        "wrong-node",
        "mixed",
        "multiple-nodes",
        "empty",
        "malformed",
        "collector-exit-7",
    ],
)
def test_only_verified_binding_starts_collector_and_marks_failure_retryable(
    host_attempt, tmp_path, monkeypatch, case
):
    intent, site, aid = host_attempt
    settings = site.config
    work = Path(settings["scratch"]) / aid
    folder = site.folder(aid)
    if case == "missing-numactl":
        monkeypatch.setattr(worker.shutil, "which", lambda _: None)
    elif case == "missing-cpus":
        settings.pop("host_cpus")
    elif case == "missing-node":
        settings.pop("host_numa")
    elif case == "outside-allocation":
        settings["host_cpus"] = "0-2"
    elif case == "numactl-exit-1":
        executable(tmp_path / "numactl", "echo bind-failed >&2\nexit 1")
    elif case == "wrong-cgroup":
        monkeypatch.setattr(worker, "slurm_cgroup", lambda: "0:0")
    cpus = {"narrowed": {2, 3}, "widened": {2, 3, 5, 6}}.get(case, {2, 3, 5})
    maps = {
        "default": b"abcd default N1=1\n",
        "wrong-node": b"abcd bind:0\n",
        "mixed": b"abcd bind:1\nefff default\n",
        "multiple-nodes": b"abcd bind:0-1\n",
        "empty": b"",
        "malformed": b"abcd\n",
    }.get(case, b"abcd bind:1 file=/python\nefff bind:1 heap anon=1\n")
    fake_podman(tmp_path / "podman", cpus, maps)
    if case == "missing-marker":
        executable(tmp_path / "podman", "touch podman-ran")
    elif case == "symlink-marker":
        executable(
            tmp_path / "podman",
            f"touch podman-ran\nln -s perfdb.sqlite {worker.HOST_BOUND}\nexit 1",
        )
    elif case == "unreadable-marker":
        executable(tmp_path / "podman", "touch podman-ran\nexit 1")
        original = Path.lstat

        def lstat(path):
            if path == work / worker.HOST_BOUND:
                raise PermissionError
            return original(path)

        monkeypatch.setattr(Path, "lstat", lstat)
    receipt = site.work(aid)
    assert receipt == read(folder / "failed.json") == site.work(aid)
    assert receipt["state"] == "FAILED"
    launched = case == "collector-exit-7"
    assert (work / "collector-ran").exists() == launched
    assert (work / worker.HOST_BOUND).exists() == (launched or case == "symlink-marker")
    assert receipt["retryable"] is launched
    if case in {
        "missing-numactl",
        "missing-cpus",
        "missing-node",
        "outside-allocation",
    }:
        assert not (folder / "started").exists()
    elif case == "numactl-exit-1":
        assert (folder / "stderr").read_text() == "bind-failed\n"
        assert not (work / "podman-ran").exists()
    else:
        assert (work / "podman-ran").exists()
    assert site.observe(intent)["reason"] == receipt["reason"]


@pytest.mark.parametrize("recover", [False, True])
@pytest.mark.parametrize(
    "placement",
    [
        dict(host_cpu_count=2),
        dict(host_cpus=PLACEMENT["cpus"], host_numa=PLACEMENT["numa"]),
    ],
)
def test_staged_host_part_needs_only_the_verifiers_cgroup(
    allocation, lab, tmp_path, monkeypatch, recover, placement
):
    _, site, aid = submit_host(lab, tmp_path, **placement, verify_rocm_devices=True)
    folder = site.folder(aid)
    intent = read(folder / "intent.json")
    root = site.bundle(intent)
    shutil.copyfile(root / "perfdb.sqlite", folder / "perfdb.sqlite")
    report = subprocess.check_output(
        [
            sys.executable,
            "-B",
            root / "lib/simopus.py",
            "collector",
            "--run",
            "--config",
            root / "job.yaml",
            "--perfdb-dir",
            folder,
            "--image",
            IMAGE,
        ]
    )
    publish(folder / "collected.json", json.loads(report))
    assert site.observe(intent)["state"] == "STAGED"
    monkeypatch.delenv("SIMOPUS_COLLECTION_DEVICES")
    monkeypatch.setenv("SLURM_JOB_ID", "73" if recover else "41")
    monkeypatch.setattr(
        worker, "slurm_cgroup", lambda: "9:" + os.environ["SLURM_JOB_ID"]
    )
    monkeypatch.setattr(
        worker, "host_binding", lambda *_: pytest.fail("bound verifier")
    )
    monkeypatch.setattr(
        worker, "host_placement", lambda *_: pytest.fail("selected verifier CPUs")
    )
    command = worker.command
    calls = []

    def verify(root, work, meta, args):
        assert "placement" not in meta and args[0] == str(root / "bridge.py")
        cmd, _ = command(root, work, meta, args)
        calls.append(cmd)
        return command(root, work, dict(meta, image=None, backend="manual"), args)

    monkeypatch.setattr(worker, "command", verify)
    result = site.recover(intent) if recover else site.work(aid)
    assert result["state"] == "SEALED" and site.observe(intent)["job"] == "41"
    (cmd,) = calls
    assert cmd[0] == "podman" and "--device" not in cmd
    assert "--host-binding" not in cmd and not any(
        arg.startswith("--cpuset") for arg in cmd
    )
    assert cmd[cmd.index(worker.CHECK_CGROUP) + 1] == ("9:73" if recover else "9:41")
