"""Exercise Slurm cgroup inheritance without starting a container or a job."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from collection_agent import worker
from collection_agent.site import Site
from collection_shared.common import read
from conftest import staged

IMAGE = "fixture@sha256:" + "a" * 64
GUARD = ["-I", "-S", "-B", "-c", worker.CHECK_CGROUP]
DEVICES = ["/dev/kfd", "/dev/dri/renderD132"]


@pytest.fixture
def batch(lab):
    cfg, settings, revision, *_ = lab
    bundle = Path(settings["root"]) / "builds" / revision / "tiny" / "bundle.json"
    bundle.write_text(json.dumps(dict(read(bundle), image=IMAGE)))
    settings.update(
        backend="slurm", worker="/worker", images=[IMAGE], inherit_slurm_cgroup=True
    )
    return settings, staged(lab)


@pytest.mark.parametrize(
    "policy",
    [
        *({"inherit_slurm_cgroup": value} for value in (1, 0, "true", None)),
        {"backend": "manual"},
        {"backend": "direct"},
        {"runtime": "docker"},
    ],
)
def test_invalid_policy_precedes_claim_and_launch(batch, tmp_path, policy):
    settings, intent = batch
    settings.update(policy)
    site = Site(settings)
    with pytest.raises(ValueError, match="inherit_slurm_cgroup"):
        site.submit(intent)
    assert not (site.folder(intent["attempt"]) / "claimed").exists()
    with pytest.raises(ValueError, match="inherit_slurm_cgroup"):
        worker.command(tmp_path, tmp_path / "work", dict(settings, image=IMAGE), ["-m"])


def test_inheritance_is_opt_in(tmp_path, monkeypatch):
    monkeypatch.setenv("SIMOPUS_COLLECTION_DEVICES", ",".join(DEVICES))
    meta = dict(backend="slurm", image=IMAGE)
    for options in ({}, {"inherit_slurm_cgroup": False}):
        cmd, env = worker.command(tmp_path, tmp_path / "work", meta | options, ["-m"])
        assert env is None and cmd[:2] == ["podman", "run"]
        assert "--cgroups=disabled" not in cmd and worker.CHECK_CGROUP not in cmd


@pytest.mark.parametrize("cpu_job", [False, True])
def test_allocation_guards_both_steps_and_new_cpu_job(batch, monkeypatch, cpu_job):
    settings, intent = batch
    site = Site(dict(settings, group_add=["keep-groups"]))
    monkeypatch.setattr("collection_agent.site.submit_batch", lambda *_: "41")
    monkeypatch.setattr(site, "scheduler", lambda *_: dict(state="QUEUED", job="41"))
    site.submit(intent)
    monkeypatch.setenv("SLURM_JOB_ID", "41")
    monkeypatch.setenv("SIMOPUS_COLLECTION_DEVICES", ",".join(DEVICES))
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/host/bus")
    masks = ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
    for key in masks:
        monkeypatch.setenv(key, "4")
    monkeypatch.setattr(
        worker, "slurm_cgroup", lambda: "9:" + os.environ["SLURM_JOB_ID"]
    )
    command, calls = worker.command, []

    def simulate(root, work, meta, args):
        calls.append(command(root, work, meta, args))
        if len(calls) == 2:
            return ["/bin/false"], {}  # Lose the first verification after transfer.
        return command(root, work, dict(meta, image=None, backend="manual"), args)

    monkeypatch.setattr(worker, "command", simulate)
    with pytest.raises(RuntimeError, match="verifier unavailable"):
        site.work(intent["attempt"])
    assert site.observe(intent)["state"] == "STAGED"
    monkeypatch.delenv("SLURM_JOB_ID")
    monkeypatch.delenv("SIMOPUS_COLLECTION_DEVICES")
    if cpu_job:
        # Verification from another allocation must use that allocation's
        # cgroup, without claiming its number as a replacement measurement.
        monkeypatch.setenv("SLURM_JOB_ID", "73")
        with monkeypatch.context() as invalid:

            def mismatch():
                raise ValueError("missing Slurm job cgroup")

            invalid.setattr(worker, "slurm_cgroup", mismatch)
            assert site.recover(intent)["state"] == "STAGED"
            assert len(calls) == 2
    assert site.recover(intent)["state"] == "SEALED"
    assert site.observe(intent)["job"] == "41"
    collect, verify, (recovery, env) = calls
    assert "--device" not in recovery and "--group-add=keep-groups" not in recovery
    if cpu_job:
        assert env["DBUS_SESSION_BUS_ADDRESS"] == "unix:path=/dev/null"
        assert "--cgroups=disabled" in recovery
        assert recovery[recovery.index(worker.CHECK_CGROUP) + 1] == "9:73"
    else:
        assert env is None and worker.CHECK_CGROUP not in recovery
        assert "--cgroups=disabled" not in recovery
    assert os.environ["DBUS_SESSION_BUS_ADDRESS"] == "unix:path=/host/bus"
    for (cmd, env), first in (
        (collect, "-m"),
        (verify, "/collection-agent/bundle/bridge.py"),
    ):
        assert cmd[:3] == ["podman", "--cgroup-manager=cgroupfs", "run"]
        assert "--cgroups=disabled" in cmd
        assert env["DBUS_SESSION_BUS_ADDRESS"] == "unix:path=/dev/null"
        assert not any(
            arg.startswith((*masks, "DBUS_SESSION_BUS_ADDRESS")) for arg in cmd
        )
        start = cmd.index(IMAGE) + 1
        assert cmd[start : start + 8] == [*GUARD, "9:41", "-B", first]
        devices = [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--device"]
        assert devices == (DEVICES if first == "-m" else [])
        assert ("--group-add=keep-groups" in cmd) == (first == "-m")


@pytest.fixture
def hierarchy(tmp_path, monkeypatch):
    proc, root = tmp_path / "membership", tmp_path / "groups"
    paths = {"/proc/self/cgroup": proc, "/sys/fs/cgroup": root}
    monkeypatch.setattr(worker, "Path", lambda path: paths.get(path, Path(path)))
    monkeypatch.setenv("SLURM_JOB_ID", "41")
    return proc, root


def test_identity_comes_from_the_actual_batch_step(hierarchy):
    proc, root = hierarchy
    step = "system.slice/slurmstepd.scope/job_41/step_batch/task_0"
    with pytest.raises(ValueError, match="cannot identify"):
        worker.slurm_cgroup()
    proc.write_text(f"0::/{step}\n")
    with pytest.raises(ValueError, match="cannot identify"):
        worker.slurm_cgroup()
    group = root / step
    group.mkdir(parents=True)
    stat = group.stat()
    assert worker.slurm_cgroup() == f"{stat.st_dev}:{stat.st_ino}"


@pytest.mark.parametrize(
    "job,entry",
    [
        ("", "0::/job_"),
        ("bad", "0::/job_bad"),
        ("41", "0::/job_410"),
        ("41", "1:devices:/job_41"),
        ("41", "0::job_41"),
        ("41", "0::/job_41/../job_42"),
        ("41", "0::/job_41\n1:devices:/job_41"),
    ],
)
def test_reject_ambiguous_or_wrong_job(hierarchy, monkeypatch, job, entry):
    monkeypatch.setenv("SLURM_JOB_ID", job)
    hierarchy[0].write_text(entry)
    with pytest.raises(ValueError, match="missing Slurm job cgroup"):
        worker.slurm_cgroup()


@pytest.mark.parametrize("device,inode,code", [(0, 0, 0), (1, 0, 125), (0, 1, 125)])
def test_guard_executes_payload_only_in_matching_cgroup(tmp_path, device, inode, code):
    group = os.stat("/sys/fs/cgroup")
    expected = f"{group.st_dev + device}:{group.st_ino + inode}"
    payload = "from pathlib import Path; Path('ran').touch()"
    result = subprocess.run(
        [sys.executable, *GUARD, expected, "-B", "-c", payload],
        cwd=tmp_path,
        capture_output=True,
    )
    assert result.returncode == code, result.stderr
    assert (tmp_path / "ran").exists() == (code == 0)
