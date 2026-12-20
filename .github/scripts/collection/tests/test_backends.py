"""Run real site workers under disposable local transports and batch commands."""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
from collection_agent import worker
from collection_agent.site import Site
from collection_agent.worker import command
from collection_shared.common import read
from conftest import container_site, executable, fake_runtime, staged


def native_site(lab, tmp_path, monkeypatch, backend):
    cfg, s, rev, *_ = lab
    settings = tmp_path / "site.json"
    worker = tmp_path / "worker"
    s.update(
        backend=backend,
        worker=str(worker),
        partition="compute",
        gpu_count=4,
        isolated=True,
        direct_node="node1",
        account="lab",
    )
    container_site(s)
    fake_runtime(tmp_path, monkeypatch)
    settings.write_text(json.dumps(s))
    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    release = Path(__file__).resolve().parents[1]
    shutil.copy2(release / "collection-worker.sh", worker)
    (tmp_path / "collection-agent").symlink_to(release / "collection-agent")
    monkeypatch.setenv("PATH", str(tmp_path) + ":" + os.environ["PATH"])
    return cfg, s, rev


def wait_for(path):
    until = time.monotonic() + 20
    while not path.exists() and time.monotonic() < until:
        time.sleep(0.05)
    assert path.is_file(), path.name


def test_direct_slot_stays_locked_until_the_detached_worker_exits(
    lab, tmp_path, monkeypatch
):
    cfg, s, rev = native_site(lab, tmp_path, monkeypatch, "direct")
    settings = tmp_path / "site.json"
    go = tmp_path / "release"
    executable(
        Path(s["worker"]),
        f"while [ ! -f {go} ]; do sleep .05; done\n"
        f'exec {sys.executable} -m collection_agent work {settings} "$1"',
    )
    gate = Site(s)
    one = staged(lab)
    two = staged(lab, attempt="c" * 32)
    aid, other = one["attempt"], two["attempt"]
    folder = Site(s).folder(aid)
    try:
        assert gate.submit(one)["state"] == "RUNNING"
        assert gate.submit(two)["state"] == "WAITING_FOR_SLOT"
        assert not (Site(s).folder(other) / "claimed").exists()
    finally:
        go.touch()
    wait_for(folder / "complete.json")
    assert Site(s).observe(one)["state"] == "SEALED"
    # A worker may still hold the slot while returning its sealed receipt.
    deadline = time.monotonic() + 20
    while Site(s).submit(two)["state"] == "WAITING_FOR_SLOT":
        assert time.monotonic() < deadline
        time.sleep(0.05)
    wait_for(Site(s).folder(other) / "complete.json")


def test_batch_worker_can_finish_without_controller(lab, tmp_path, monkeypatch):
    cfg, s, rev = native_site(lab, tmp_path, monkeypatch, "slurm")
    executable(tmp_path / "sacct", "exit 0")
    executable(tmp_path / "squeue", "exit 0")
    executable(
        tmp_path / "sbatch",
        f"""printf '%s\\n' "$@" > {tmp_path}/args
echo 441""",
    )
    executable(tmp_path / "allocated-devices", "echo /dev/kfd,/dev/dri/renderD128")
    a = staged(lab)
    Site(s).submit(a)
    folder = Site(s).folder(a["attempt"])
    assert read(folder / "job.json") == "441"
    receipt = tmp_path / "args"
    args = receipt.read_text()
    assert "collection-agent-" + a["attempt"] in args
    assert "--nodelist=node1" in args and "--partition=compute" in args
    assert "--account=lab" in args
    assert "--exclusive" not in args
    assert "--gpus=1" in args
    assert f"--chdir={tmp_path}" in args and "--export=NONE" in args
    # Slurm executes a spooled copy. Its directory cannot locate the site.
    spool = tmp_path / "spool"
    spool.mkdir()
    script = shutil.copy2(args.splitlines()[-2], spool)
    subprocess.run(
        [script, a["attempt"]],
        cwd=tmp_path,
        env={"PATH": os.environ["PATH"], "SLURM_JOB_ID": "441"},
        check=True,
    )
    assert read(folder / "complete.json")["state"] == "SEALED"


def test_policy_checks_resources_before_any_claim(lab, tmp_path, monkeypatch):
    cfg, s, rev = native_site(lab, tmp_path, monkeypatch, "slurm")
    s["whole_node"] = True
    site = Site(s)
    a = staged(lab)
    executable(tmp_path / "sbatch", f"touch {tmp_path}/allocated; exit 1")
    with pytest.raises(ValueError, match="whole node"):
        site.submit(a)
    assert not (tmp_path / "allocated").exists()
    assert not (site.folder(a["attempt"]) / "claimed").exists()
    host = {"image": s["images"][0], "gpu": "mi355x", "parts": {"prompts": {"gpus": 0}}}
    s.update(host_measurement=True, host_partition="cpu", whole_node=False)
    with pytest.raises(ValueError, match="host"):
        site.check_placement(host, "prompts")
    s.update(host_gpu_visible=True, host_cpus="2-5", host_numa=1)
    site.check_placement(host, "prompts")


def test_staged_bundle_does_not_bypass_site_profile_policy(lab, tmp_path, monkeypatch):
    cfg, s, _ = native_site(lab, tmp_path, monkeypatch, "slurm")
    site = Site(s)
    intent = staged(lab)
    s["profiles"] = ["other"]
    executable(tmp_path / "sbatch", f"touch {tmp_path}/allocated; exit 1")
    with pytest.raises(ValueError, match="profile"):
        site.submit(intent)
    assert not (tmp_path / "allocated").exists()
    assert not site.folder(intent["attempt"]).exists()


@pytest.mark.parametrize(
    "backend,job,devices,reason",
    [
        ("slurm", "441", "", "missing allocated devices"),
        ("slurm", "441", "/dev/kfd,", "invalid allocated device"),
    ],
)
def test_incomplete_allocation_stops_before_collection(
    lab, tmp_path, monkeypatch, backend, job, devices, reason
):
    cfg, s, rev, *_ = lab
    image = "fixture@sha256:" + "a" * 64
    s.update(backend=backend, worker="/worker", images=[image], runtime="docker")
    bundle = Path(s["root"]) / "builds" / rev / "tiny" / "bundle.json"
    bundle.write_text(json.dumps(dict(read(bundle), image=image)))
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    executable(tmp_path / "sbatch", "echo 441")
    executable(tmp_path / "sacct", "exit 0")
    executable(tmp_path / "squeue", "exit 0")
    intent = staged(lab)
    aid = intent["attempt"]
    Site(lab[1]).submit(intent)
    if job:
        monkeypatch.setenv("SLURM_JOB_ID", job)
    monkeypatch.setenv("SIMOPUS_COLLECTION_DEVICES", devices)
    monkeypatch.setattr(worker, "collect", lambda *args: pytest.fail("collector ran"))
    site = Site(s)
    result = site.work(aid)
    assert result["state"] == "FAILED" and not result["retryable"]
    assert reason in result["reason"] and not (site.folder(aid) / "started").exists()
    assert Site(lab[1]).observe(intent)["state"] == "FAILED"


def test_direct_devices_come_only_from_site_and_verification_needs_none(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("SIMOPUS_COLLECTION_DEVICES", "/dev/dri/renderD129")
    meta = dict(image="fixture@sha256:" + "a" * 64, backend="direct")
    with pytest.raises(ValueError, match="missing allocated devices"):
        command(tmp_path, tmp_path / "scratch", meta, ["-m", "simopus"])
    meta["devices"] = ["/dev/kfd", "/dev/dri/renderD128"]
    cmd, _ = command(tmp_path, tmp_path / "scratch", meta, ["-m", "simopus"])
    assert cmd.count("--device") == 2 and "/dev/dri/renderD128" in cmd
    assert "/dev/dri/renderD129" not in cmd
    verify = dict(image=meta["image"], runtime="docker", backend="slurm")
    cmd, _ = command(tmp_path, tmp_path / "scratch", verify, ["bridge.py"])
    assert "--device" not in cmd


def test_docker_host_placement(tmp_path, monkeypatch):
    monkeypatch.setenv("SIMOPUS_COLLECTION_DEVICES", "/dev/kfd,/dev/dri/renderD128")
    meta = dict(
        image="fixture@sha256:" + "a" * 64,
        runtime="docker",
        backend="slurm",
        placement={"cpus": "2-5", "numa": 1},
    )
    cmd, env = command(tmp_path, tmp_path / "scratch", meta, ["-m", "simopus"])
    assert env is None and cmd[0] == "docker"
    assert "--network=none" in cmd
    assert cmd.count("--device") == 2 and "/dev/dri/renderD128" in cmd
    assert "--cpuset-cpus=2-5" in cmd and "--cpuset-mems=1" in cmd
    assert not any(arg.startswith("--privileged") for arg in cmd)


def test_direct_cancellation_before_measurement(lab, tmp_path, monkeypatch):
    cfg, s, _ = native_site(lab, tmp_path, monkeypatch, "direct")
    config = tmp_path / "site.json"
    go = tmp_path / "release"
    executable(
        Path(s["worker"]),
        f"while [ ! -f {go} ]; do sleep .05; done\n"
        f'exec {sys.executable} -m collection_agent work {config} "$1"',
    )
    intent = staged(lab)
    aid = intent["attempt"]
    try:
        Site(s).submit(intent)
        Site(s).cancel(intent)
    finally:
        go.touch()
    folder = Site(s).folder(aid)
    wait_for(folder / "failed.json")
    assert not (folder / "started").exists()
    assert not Site(s).observe(intent)["retryable"]


def test_failed_device_helper_reaches_worker_without_partial_output(
    lab, tmp_path, monkeypatch
):
    cfg, s, revision = native_site(lab, tmp_path, monkeypatch, "slurm")
    bundle = Path(s["root"]) / "builds" / revision / "tiny" / "bundle.json"
    image = "fixture@sha256:" + "a" * 64
    bundle.write_text(json.dumps(dict(read(bundle), image=image)))
    s["images"] = [image]
    (tmp_path / "site.json").write_text(json.dumps(s))
    executable(tmp_path / "sbatch", "echo 716")
    executable(tmp_path / "sacct", "exit 0")
    executable(tmp_path / "squeue", "exit 0")
    executable(tmp_path / "allocated-devices", "echo /dev/partial; exit 12")
    executable(tmp_path / "podman", f"touch {tmp_path}/launched; exit 1")
    intent = staged(lab)
    aid = intent["attempt"]
    Site(lab[1]).submit(intent)
    result = subprocess.run(
        [s["worker"], aid],
        cwd=tmp_path,
        env=dict(
            os.environ, SLURM_JOB_ID="716", SIMOPUS_COLLECTION_DEVICES="/dev/stale"
        ),
        capture_output=True,
    )
    assert result.returncode and not (tmp_path / "launched").exists()
    folder = Site(s).folder(aid)
    assert not (folder / "started").exists()
    receipt = read(folder / "failed.json")
    assert not receipt["retryable"] and "device" in receipt["reason"].lower()
    assert Site(lab[1]).observe(intent)["state"] == "FAILED"


@pytest.mark.parametrize("set_optional", [True, False])
def test_direct_worker_preserves_only_runtime_environment(
    lab, tmp_path, monkeypatch, set_optional
):
    cfg, s, revision = native_site(lab, tmp_path, monkeypatch, "direct")
    image = "fixture@sha256:" + "a" * 64
    s.update(
        runtime="docker", devices=["/dev/kfd", "/dev/dri/renderD128"], images=[image]
    )
    (tmp_path / "site.json").write_text(json.dumps(s))
    bundle = Path(s["root"]) / "builds" / revision / "tiny" / "bundle.json"
    bundle.write_text(json.dumps(dict(read(bundle), image=image)))
    paths = {}
    for key in ("HOME", "XDG_RUNTIME_DIR", "TMPDIR"):
        folder = tmp_path / key
        folder.mkdir()
        paths[key] = str(folder)
    paths.update(
        USER="fixture",
        LOGNAME="fixture",
        DOCKER_HOST="unix:///run/fixture/docker.sock",
        CONTAINER_HOST="unix:///run/fixture/podman.sock",
    )
    for key, value in paths.items():
        if set_optional:
            monkeypatch.setenv(key, value)
        else:
            monkeypatch.delenv(key, raising=False)
    hidden = [
        "GH_TOKEN",
        "GITHUB_TOKEN",
        "SSH_AUTH_SOCK",
        "SSH_AGENT_PID",
        "GIT_ASKPASS",
        "UNLISTED_VARIABLE",
    ]
    for key in hidden:
        monkeypatch.setenv(key, "test-sentinel")
    # Observe only the permitted values and the presence of forbidden names.
    observed = tmp_path / "observed"
    script = tmp_path / "runtime.py"
    script.write_text(f"""
import json,os,sys
from pathlib import Path
keys={list(paths)!r}
values={{k:os.environ[k] for k in keys if k in os.environ}}
leaked=[k for k in {hidden!r} if k in os.environ]
values_sent=[k for k in (keys+{hidden!r}) if k != "HOME" and any(x.startswith(k+"=") for x in sys.argv)]
Path({str(observed)!r}).write_text(json.dumps([values,leaked,values_sent]))
sys.exit(125)
""")
    executable(tmp_path / "docker", f'exec {sys.executable} -I {script} "$@"')
    intent = staged(lab)
    aid = intent["attempt"]
    Site(lab[1]).submit(intent)
    wait_for(Site(s).folder(aid) / "failed.json")
    assert read(observed) == [paths if set_optional else {}, [], []]


def shared_site(lab, tmp_path, monkeypatch):
    _, site, rev = native_site(lab, tmp_path, monkeypatch, "direct")
    check = tmp_path / "check"
    image = "fixture@sha256:" + "a" * 64
    site.update(
        gpu_count=1,
        isolated=False,
        runtime="docker",
        verification_runtime="docker",
        devices=["/dev/kfd", "/dev/dri/renderD129"],
        images=[image],
        idle_check=str(check),
    )
    path = Path(site["root"]) / "builds" / rev / "tiny" / "bundle.json"
    path.write_text(json.dumps(read(path) | dict(image=image)))
    executable(check, "exit 1")
    return Site(site), check, staged(lab)


def test_worker_alone_checks_idle_under_the_inherited_slot_lock(
    lab, tmp_path, monkeypatch
):
    site, check, intent = shared_site(lab, tmp_path, monkeypatch)
    folder = site.folder(intent["attempt"])
    (tmp_path / "site.json").write_text(json.dumps(site.config))
    (tmp_path / "docker").symlink_to(tmp_path / "podman")
    executable(
        check,
        f"""
test "$*" = "/dev/kfd /dev/dri/renderD129" || exit 2
if flock -n {site.root}/slot.lock true; then exit 2; fi
echo idle >> {tmp_path}/scans
""",
    )
    site.submit(intent)
    wait_for(folder / "complete.json")
    assert (tmp_path / "scans").read_text().splitlines() == ["idle"]


SHARED = ["/dev/kfd", *(f"/dev/dri/renderD{n}" for n in (129, 137, 145, 153))]


def test_shared_site_gives_a_measurement_the_first_idle_gpus(tmp_path):
    check, scans = tmp_path / "check", tmp_path / "scans"
    # The second and the fourth GPU are in use.
    executable(
        check,
        f"""
echo "$*" >> {scans}
for device; do
  case "$device" in /dev/dri/renderD137 | /dev/dri/renderD153) exit 1 ;; esac
done
""",
    )
    one = worker.idle_devices(str(check), SHARED, 1)
    assert one == ["/dev/kfd", "/dev/dri/renderD129"]
    # One GPU is scanned once. Several are scanned once more together.
    assert scans.read_text().splitlines() == [" ".join(one)]
    scans.unlink()
    two = worker.idle_devices(str(check), SHARED, 2)
    assert two == ["/dev/kfd", "/dev/dri/renderD129", "/dev/dri/renderD145"]
    assert scans.read_text().splitlines() == [
        "/dev/kfd /dev/dri/renderD129",
        "/dev/kfd /dev/dri/renderD137",
        "/dev/kfd /dev/dri/renderD145",
        " ".join(two),
    ]
    assert worker.idle_devices(str(check), SHARED, 3) is None
    assert worker.idle_devices(str(check), SHARED[:3], 2) is None


@pytest.mark.parametrize("gpus", [1, 2, 4, 5])
def test_shared_site_places_what_its_gpus_can_hold(lab, tmp_path, monkeypatch, gpus):
    site, _, _ = shared_site(lab, tmp_path, monkeypatch)
    site.config.update(gpu_count=4, devices=SHARED)
    meta = dict(
        image=site.config["images"][0],
        gpu=site.config["gpu"],
        parts={"flash": {"gpus": gpus}},
    )
    if gpus > 4:
        with pytest.raises(ValueError, match="insufficient GPUs"):
            site.check_placement(meta, "flash")
    else:
        site.check_placement(meta, "flash")


def test_shared_site_runs_on_the_idle_gpus_alone(lab, tmp_path, monkeypatch):
    site, check, intent = shared_site(lab, tmp_path, monkeypatch)
    site.config.update(gpu_count=4, devices=SHARED)
    (tmp_path / "site.json").write_text(json.dumps(site.config))
    seen = tmp_path / "devices"
    executable(
        tmp_path / "docker",
        f"""
previous=
for argument; do
  if [ "$previous" = --device ]; then echo "$argument" >> {seen}; fi
  previous=$argument
done
exec {tmp_path}/podman "$@"
""",
    )
    busy = "/dev/dri/renderD129"
    executable(check, f'for device; do test "$device" != {busy} || exit 1; done')
    site.submit(intent)
    wait_for(site.folder(intent["attempt"]) / "complete.json")
    # The measurement of one GPU saw the first idle one. The verifier saw none.
    assert seen.read_text().split() == ["/dev/kfd", "/dev/dri/renderD137"]


def test_slurm_rejects_direct_idle_policy(lab):
    with pytest.raises(ValueError, match="idle_check"):
        Site(dict(lab[1], backend="slurm", idle_check="/check"))


@pytest.mark.parametrize(
    "bad",
    [
        {"idle_check": "relative"},
        {"runtime": "podman"},
        {"verification_runtime": "podman"},
        {"devices": ["/dev/kfd"]},
        {"devices": ["/dev/kfd", "/dev/dri/renderD128", "/dev/dri/renderD129"]},
        {"gpu_count": 2},
        {"isolated": None},
    ],
)
def test_shared_direct_requires_explicit_site_policy(lab, tmp_path, monkeypatch, bad):
    site, _, intent = shared_site(lab, tmp_path, monkeypatch)
    site.config.update(bad)
    with pytest.raises(ValueError):
        site.submit(intent)
    assert not (site.folder(intent["attempt"]) / "claimed").exists()


@pytest.mark.parametrize(
    ("gpus", "image"),
    [(0, "fixture@sha256:" + "a" * 64), (1, None), (1, "fixture:latest")],
)
def test_shared_direct_rejects_host_or_unpinned_work(
    lab, tmp_path, monkeypatch, gpus, image
):
    site, _, _ = shared_site(lab, tmp_path, monkeypatch)
    meta = dict(image=image, gpu=site.config["gpu"], parts={"gemm": {"gpus": gpus}})
    with pytest.raises(ValueError, match="shared direct|image not staged"):
        site.check_placement(meta, "gemm")


@pytest.mark.parametrize("backend", ["direct", "slurm"])
@pytest.mark.parametrize("image", [None, "", "unapproved@sha256:" + "e" * 64])
def test_native_placement_refuses_unapproved_staged_images(
    lab, tmp_path, backend, image
):
    _, settings, rev, *_ = lab
    worker_path = tmp_path / "worker"
    executable(worker_path, "exit 1")
    settings.update(
        backend=backend,
        worker=str(worker_path),
        isolated=True,
        gpu_count=1,
        direct_node="node1",
        images=["approved@sha256:" + "a" * 64],
    )
    bundle = Path(settings["root"]) / "builds" / rev / "tiny" / "bundle.json"
    bundle.write_text(json.dumps(dict(read(bundle), image=image)))
    gate = Site(settings)
    intent = staged(lab)
    with pytest.raises(ValueError, match="image not staged"):
        gate.describe(intent)
    assert not gate.folder(intent["attempt"]).exists()


@pytest.mark.parametrize("backend", ["direct", "slurm"])
def test_native_worker_refuses_uncontained_execution(tmp_path, backend):
    with pytest.raises(ValueError, match="image"):
        command(
            tmp_path, tmp_path, dict(backend=backend, image=None), ["-m", "simopus"]
        )


def test_idle_scan_timeout_defers_the_same_intent(lab, tmp_path, monkeypatch):
    site, check, _ = shared_site(lab, tmp_path, monkeypatch)

    def timeout(cmd, **options):
        assert cmd[0] == str(check)
        raise subprocess.TimeoutExpired(cmd, 10)

    monkeypatch.setattr(subprocess, "run", timeout)
    assert not worker.gpu_idle(str(check), site.config["devices"])


def test_occupied_after_claim_waits_without_spending_a_retry(
    station, lab, tmp_path, monkeypatch
):
    from test_daemon_faults import TINY, task

    site, check, _ = shared_site(lab, tmp_path, monkeypatch)
    (tmp_path / "site.json").write_text(json.dumps(site.config))
    (tmp_path / "docker").symlink_to(tmp_path / "podman")
    executable(
        check,
        f"""
touch {tmp_path}/busy
test -f {tmp_path}/available
""",
    )
    daemon = station[0](sites={"test": site.config})
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    aid = task(daemon)["attempt"]
    folder = site.folder(aid)
    try:
        wait_for(tmp_path / "busy")
        assert not (folder / "started").exists()
    finally:
        (tmp_path / "available").touch()
    deadline = time.monotonic() + 15
    while not (folder / "complete.json").exists():
        assert time.monotonic() < deadline and not (folder / "failed.json").exists()
        time.sleep(0.05)
    daemon.round()
    assert daemon.handler.status("r1")["status"] == "READY"
    current = task(daemon)
    assert (current["attempt"], current["attempts"], current["remaining"]) == (
        aid,
        1,
        1,
    )


def test_batch_mapper_uses_the_site_interpreter_before_the_worker(tmp_path):
    release = Path(__file__).resolve().parents[1]
    (tmp_path / "bin").mkdir()
    (tmp_path / "collection-agent").symlink_to(release / "collection-agent")
    executable(
        tmp_path / "bin/python3",
        f"""
case "$*" in
  *allocated-devices*) echo mapper >> {tmp_path}/calls; echo /dev/kfd ;;
  *) echo "worker ${{SIMOPUS_COLLECTION_DEVICES:-}}" >> {tmp_path}/calls ;;
esac
""",
    )
    mapper = tmp_path / "allocated-devices"
    # The real interpreter directive, with a body that cannot touch host devices.
    mapper.write_text(
        (release / "allocated-devices.py").read_text().splitlines()[0]
        + "\nraise SystemExit(1)\n"
    )
    mapper.chmod(0o700)
    subprocess.run(
        [release / "collection-worker.sh", "a" * 32],
        cwd=tmp_path,
        env={"PATH": "/usr/bin:/bin", "SLURM_JOB_ID": "23"},
        check=True,
    )
    assert (tmp_path / "calls").read_text().splitlines() == [
        "mapper",
        "worker /dev/kfd",
    ]
