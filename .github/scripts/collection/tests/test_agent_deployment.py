"""Start with SSH and a private site root, without any installed site code."""

import concurrent.futures
import os
import shutil
import stat
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from collection_daemon import bootstrap, deployment
from collection_daemon.config import Sites
from collection_daemon.gateway import Client
from collection_shared.common import digest, read
from conftest import FIXTURE_IMAGE, container_site, executable, fake_runtime, staged
from test_backends import wait_for
from test_daemon_faults import Slurm
from test_site_direct import forwarded


@pytest.fixture
def login(tmp_path, monkeypatch):
    executable(
        tmp_path / "ssh",
        """while test "$#" -gt 2; do shift; done
test "$1" = login
exec /bin/sh -c "$2" """,
    )
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    return dict(ssh="login", backend="slurm", root=str(tmp_path / "site"))


def observe(site):
    return Client(site).call("observe", {"attempt": "b" * 32})["state"]


def test_concurrent_cold_start_and_repair(tmp_path, login, monkeypatch):
    monkeypatch.chdir(tmp_path)
    site = dict(login, root=str(tmp_path / "site's $(touch unsafe)"))
    release = deployment.Release(site).path
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        assert list(pool.map(observe, [site] * 5)) == ["ABSENT"] * 5
    assert not (tmp_path / "unsafe").exists()
    assert list(release.parent.iterdir()) == [release]
    assert {
        p.name: stat.S_IMODE(p.stat().st_mode) for p in release.iterdir()
    } == bootstrap.FILES
    assert read(release / "site.json") == dict(root=site["root"], backend="slurm")
    with zipfile.ZipFile(release / "collection-agent") as archive:
        assert {name.split("/")[0] for name in archive.namelist()} == {
            "__main__.py",
            "collection_agent",
            "collection_shared",
        }
    agent = release / "collection-agent"
    before = agent.stat()
    assert observe(site) == "ABSENT"
    assert (
        agent.stat().st_ino == before.st_ino
        and agent.stat().st_mtime_ns == before.st_mtime_ns
    )

    # A damaged executable must not run, even once. A linked receipt is not code.
    outside = tmp_path / "foreign"
    outside.write_text("private")
    executable(agent, f"touch {tmp_path}/ran")
    (release / "site.json").unlink()
    (release / "site.json").symlink_to(outside)
    assert observe(site) == "ABSENT"
    assert not (tmp_path / "ran").exists()
    assert outside.read_text() == "private" and bootstrap.installed(release)
    shutil.rmtree(release)
    assert observe(site) == "ABSENT" and bootstrap.installed(release)


@pytest.mark.parametrize("part", ["site", "agents", "release"])
def test_never_publish_through_a_link(login, tmp_path, part):
    target = deployment.Release(login).path
    link = {"site": target.parent.parent, "agents": target.parent, "release": target}[
        part
    ]
    link.parent.mkdir(parents=True, exist_ok=True)
    other = tmp_path / "other"
    other.mkdir()
    link.symlink_to(other, target_is_directory=True)
    with pytest.raises(subprocess.CalledProcessError):
        observe(login)
    assert link.is_symlink() and not list(other.iterdir())


@pytest.mark.parametrize("fault", ["truncated", "changed", "extra"])
def test_failed_publication_leaves_the_previous_release_usable(
    login, monkeypatch, fault
):
    assert observe(login) == "ABSENT"
    before = deployment.Release(login).path
    updated = dict(login, partition="new")
    release = deployment.Release(updated).path
    original = subprocess.run

    def interrupt(command, **options):
        if options.get("stdout") == subprocess.DEVNULL:
            data = options["input"]
            options["input"] = {
                "truncated": data[:-1],
                "changed": data[:-1] + b"!",
                "extra": data + b"!",
            }[fault]
        return original(command, **options)

    with monkeypatch.context() as patch:
        patch.setattr(subprocess, "run", interrupt)
        with pytest.raises(OSError, match="deployment failed"):
            observe(updated)
    assert list(release.parent.iterdir()) == [before]
    assert bootstrap.installed(before) and observe(login) == "ABSENT"
    assert observe(updated) == "ABSENT" and bootstrap.installed(release)


@pytest.mark.parametrize(
    "status,stderr", [(255, bootstrap.MISSING), (os.EX_CONFIG, b"error"), (1, b"")]
)
def test_transport_or_agent_failure_never_replays_submit(
    login, status, stderr, monkeypatch
):
    calls = []

    def fail(cmd, **kwargs):
        calls.append(cmd)
        raise subprocess.CalledProcessError(status, cmd, stderr=stderr)

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        Client(login).call("submit", {"attempt": "a" * 32})
    assert len(calls) == 1


def test_slurm_spooled_worker_stays_on_the_submitted_release(
    lab, login, tmp_path, monkeypatch
):
    queue = Slurm(tmp_path / "queue", monkeypatch)
    site = queue.site(lab[1])
    del site["worker"]
    site.update(login)
    intent = staged(lab)
    assert Client(site).call("submit", intent)["state"] == "QUEUED"
    [args] = queue.calls("sbatch")
    original = deployment.Release(site).path
    assert f"--chdir={original}" in args and args.endswith(
        f"{original}/collection-worker.sh {intent['attempt']}"
    )
    spool = tmp_path / "spool"
    shutil.copy2(original / "collection-worker.sh", spool)

    agent, launcher, mapper = deployment.program()
    monkeypatch.setattr(
        deployment,
        "program",
        lambda: (agent, launcher + b"\n# next revision\n", mapper),
    )
    assert Client(site).call("observe", intent)["state"] == "QUEUED"
    updated = deployment.Release(site).path
    assert (
        updated != original
        and bootstrap.installed(updated)
        and bootstrap.installed(original)
    )
    assert len(queue.calls("sbatch")) == 1
    assert f"--output={site['root']}/attempts/{intent['attempt']}/worker.log" in args

    # The substitute compute node never inspects host devices.
    compute = tmp_path / "compute"
    compute.mkdir()
    executable(
        compute / "python3",
        f"""
case "$*" in
  *allocated-devices*) echo /dev/kfd,/dev/dri/renderD128 ;;
  *) echo "$*" > "{compute}/args"; exec "{sys.executable}" "$@" ;;
esac""",
    )
    subprocess.run(
        [spool, intent["attempt"]],
        cwd=original,
        env={"PATH": f"{compute}:{os.environ['PATH']}", "SLURM_JOB_ID": "300"},
        check=True,
        timeout=20,
    )
    assert (
        f"{original}/collection-agent work {original}/site.json"
        in (compute / "args").read_text()
    )
    assert Client(site).call("observe", intent)["state"] == "SEALED"


@pytest.mark.parametrize("remote", [True, False])
def test_empty_direct_site_receives_a_bundle_and_returns_the_database(
    login, tmp_path, monkeypatch, remote
):
    fake_runtime(tmp_path, monkeypatch)
    site = dict(
        login,
        backend="direct",
        scratch=str(tmp_path / "work"),
        gpu="mi355x",
        gpu_count=1,
        direct_node="local",
        isolated=True,
        direct_inputs=True,
        images=[FIXTURE_IMAGE],
        devices=["/dev/kfd", "/dev/dri/renderD128"],
    )
    if not remote:
        del site["ssh"]
    caller = Sites({"sites": {"test": site}})
    intent, archive, _ = forwarded(
        tmp_path, "a" * 40, image=FIXTURE_IMAGE, model_paths={}
    )
    reply = caller.client("test").call("submit-bundle", intent, archive)
    assert reply["state"] in {"RUNNING", "STAGED", "SEALED"}, reply
    folder = Path(site["root"]) / "attempts" / intent["attempt"]
    wait_for(folder / "complete.json")
    receipt = caller.client("test").call("observe", intent)
    assert receipt["state"] == "SEALED"
    # Reinstall during retrieval. The protocol must add nothing to the binary file.
    deployment.Release(site).path.joinpath("allocated-devices").unlink()
    result = tmp_path / "result.sqlite"
    caller.client("test").call("retrieve", intent, result)
    assert receipt["digest"] == digest(result) == digest(folder / "perfdb.sqlite")


def test_forced_command_cannot_route_a_job_around_the_bootstrap(tmp_path, login):
    # The old gateway expects a two-item JSON request on its first line.
    executable(
        tmp_path / "ssh",
        f"""exec {sys.executable} -IB -c '
import json, sys
from pathlib import Path
action, payload = json.loads(sys.stdin.buffer.readline())
Path("{tmp_path}/submitted").touch()
'""",
    )
    with pytest.raises(subprocess.CalledProcessError):
        Client(login).call("submit", {"attempt": "a" * 32})
    assert not (tmp_path / "submitted").exists()


def test_shared_direct_site_supplies_its_own_executable_idle_check(lab, login):
    site = container_site(dict(lab[1], **login))
    site.update(
        backend="direct",
        runtime="docker",
        isolated=False,
        gpu_count=1,
        direct_node="node1",
    )
    # A placement check requires an executable helper, without querying a device.
    intent = staged(lab)
    assert Client(site).call("describe", intent)["bundle"] == intent["bundle"]
    assert os.access(deployment.Release(site).path / "allocated-devices", os.X_OK)


def test_foreign_files_in_release_are_never_run_or_removed(login):
    assert observe(login) == "ABSENT"
    path = deployment.Release(login).path
    (path / "bin").mkdir()
    executable(path / "bin/python3", "exit 91")
    with pytest.raises(subprocess.CalledProcessError):
        observe(login)
    assert (path / "bin/python3").is_file()
