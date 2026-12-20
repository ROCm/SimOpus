"""Deploy a site agent and route its calls using only private controller policy."""

import concurrent.futures
import os
import shlex
import shutil
import stat
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from conftest import FIXTURE_IMAGE, container_site, executable, fake_runtime, staged
from daemon import bootstrap, gateway
from daemon.config import Sites
from daemon.gateway import Client
from shared.common import digest, encode, read
from test_backends import wait_for
from test_daemon_faults import Slurm
from test_site_direct import forwarded


@pytest.mark.parametrize(
    "action,timeout",
    [
        ("describe", 100),
        ("installed", 100),
        ("submit", 300),
        ("submit-bundle", 300),
        ("observe", 100),
        ("cancel", 100),
        ("recover", 100),
        ("retrieve", 300),
    ],
)
def test_gateway_and_timeout_for_each_site_operation(
    tmp_path, monkeypatch, action, timeout
):
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    config = tmp_path / "site.conf"
    config.touch()
    endpoint = {
        "ssh": "shared",
        "ssh_config": str(config),
        "root": str(tmp_path / "default"),
        "backend": "slurm",
    }
    controller = Sites(
        {
            "sites": {
                "default": endpoint,
                "other": dict(endpoint, root=str(tmp_path / "other")),
            },
        }
    )
    payload = {"root": "/untrusted", "worker": "/untrusted", "ssh": "other-host"}
    header = bootstrap.REQUEST + encode([action, payload])
    upload = action == "submit-bundle"
    path = tmp_path / "data" if upload or action == "retrieve" else None
    if upload:
        path.write_bytes(b"archive\0")
    calls = []

    def run(cmd, **kwargs):
        assert cmd[-4:-1] == ["-F", str(config), "shared"]
        calls.append(Path(shlex.split(cmd[-1])[-1]).parent.parent)
        assert kwargs["timeout"] == timeout and kwargs["check"]
        if upload:
            assert kwargs["stdin"].read() == header + b"archive\0"
        else:
            assert kwargs["input"] == header
        if action == "retrieve":
            kwargs["stdout"].write(b"database\0")
        return subprocess.CompletedProcess(cmd, 0, stdout=b'{"ok":true}')

    monkeypatch.setattr(subprocess, "run", run)
    for site in ("default", "other"):
        result = controller.client(site).call(action, payload, path)
        if action == "retrieve":
            assert path.read_bytes() == b"database\0"
        else:
            assert result == {"ok": True}
    assert calls == [tmp_path / "default", tmp_path / "other"]


@pytest.mark.parametrize(
    "action,models,timeout",
    [
        ("recover", {"target": "a" * 64}, 300),
        ("recover", {}, 100),
        ("observe", {"target": "a" * 64}, 100),
    ],
)
def test_model_recovery_timeout(monkeypatch, action, models, timeout):
    def reply(cmd, **kwargs):
        assert kwargs["timeout"] == timeout
        return b'{"state":"STAGED"}'

    monkeypatch.setattr(subprocess, "check_output", reply)
    assert (
        Client({"ssh": "login", "backend": "slurm", "root": "/test"}).call(
            action, {"models": models}
        )["state"]
        == "STAGED"
    )


def test_shared_login_keeps_attempts_in_separate_roots(lab, tmp_path, monkeypatch):
    cfg, site, *_ = lab

    queue = Slurm(tmp_path / "slurm", monkeypatch)
    primary = queue.site(site)
    del primary["worker"]
    primary["ssh"] = "shared"
    other = dict(primary, root=str(tmp_path / "other-root"))
    executable(
        tmp_path / "ssh",
        'while test "$#" -gt 2; do shift; done\n'
        'test "$1" = shared\n'
        'exec /bin/sh -c "$2"',
    )
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    cfg["sites"] = {"primary": primary, "other": other}
    controller = Sites(cfg)
    intent = staged(lab, site="primary")
    assert controller.client("primary").call("submit", intent)["state"] == "QUEUED"
    assert controller.client("other").call("observe", intent)["state"] == "ABSENT"
    assert controller.client("primary").call("observe", intent)["state"] == "QUEUED"


@pytest.mark.parametrize(
    "invalid",
    [
        {"root": root}
        for root in (
            None,
            False,
            1,
            [],
            {},
            "",
            "relative",
            "/",
            "/site/../other",
            "/site\0",
            "/site\n",
        )
    ]
    + [{"worker": "/old/path"}, {"gateway": "old-command"}, {"backend": None}],
)
def test_invalid_deployment_rejected_before_ssh_or_file_io(
    monkeypatch, tmp_path, invalid
):
    monkeypatch.setattr("daemon.gateway.ssh", lambda *args: pytest.fail("SSH called"))
    client = Client(
        dict({"ssh": "shared", "backend": "slurm", "root": str(tmp_path)}, **invalid)
    )
    dest = tmp_path / "data"
    with pytest.raises(ValueError):
        client.call("retrieve", {}, dest)
    assert not dest.exists()


@pytest.mark.parametrize("key", ["slurm_gateway", "spur_adapter", "no_requeue"])
def test_removed_site_options_are_rejected_at_both_boundaries(lab, station, key):
    from agent.site import Site

    start, site, *_ = station
    settings = dict(site, **{key: False})
    with pytest.raises(ValueError, match=key):
        Site(settings)
    with pytest.raises(ValueError, match=key):
        start(sites={"test": settings})
    with pytest.raises(ValueError, match=key):
        start(sites={"test": {"ssh": "gateway", key: False}})


def check_transport(cmd, config, root):
    assert cmd[:2] == ["ssh", "-T"]
    assert cmd[-2] == "gateway"
    arguments = shlex.split(cmd[-1])
    assert arguments[:3] == ["python3", "-IB", "-c"]
    assert arguments[-2] == "serve"
    assert Path(arguments[-1]).parent == root / "agents"
    for option in (
        "-oBatchMode=yes",
        "-oForwardAgent=no",
        "-oClearAllForwardings=yes",
        "-oStrictHostKeyChecking=yes",
    ):
        assert option in cmd
    if config:
        assert cmd[-4:-2] == ["-F", str(config)]
    else:
        assert "-F" not in cmd


@pytest.mark.parametrize("custom", [False, True])
def test_site_route_is_independent_of_payload(tmp_path, monkeypatch, custom):
    endpoint = {"ssh": "gateway", "backend": "slurm", "root": str(tmp_path)}
    config = None
    if custom:
        config = tmp_path / "site route.conf"
        config.touch()
        endpoint["ssh_config"] = str(config)

    def observe(cmd, **kwargs):
        check_transport(cmd, config, tmp_path)
        return b'{"state":"UNKNOWN"}'

    monkeypatch.setattr("daemon.gateway.subprocess.check_output", observe)
    result = Client(endpoint).call("observe", {"ssh": "other", "ssh_config": "/other"})
    assert result["state"] == "UNKNOWN"


@pytest.mark.parametrize("path", [None, False, "", "relative"])
def test_invalid_config_cannot_fall_back_to_user_settings(path):
    with pytest.raises(ValueError, match="SSH configuration"):
        gateway.ssh({"ssh": "gateway", "ssh_config": path}, "unused")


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
    release = gateway.Release(site).path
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
            "agent",
            "shared",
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
    target = gateway.Release(login).path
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
    before = gateway.Release(login).path
    updated = dict(login, partition="new")
    release = gateway.Release(updated).path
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
    original = gateway.Release(site).path
    assert f"--chdir={original}" in args and args.endswith(
        f"{original}/collection-worker.sh {intent['attempt']}"
    )
    spool = tmp_path / "spool"
    shutil.copy2(original / "collection-worker.sh", spool)

    agent, launcher, mapper = gateway.program()
    monkeypatch.setattr(
        gateway,
        "program",
        lambda: (agent, launcher + b"\n# next revision\n", mapper),
    )
    assert Client(site).call("observe", intent)["state"] == "QUEUED"
    updated = gateway.Release(site).path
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
    gateway.Release(site).path.joinpath("allocated-devices").unlink()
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
    assert os.access(gateway.Release(site).path / "allocated-devices", os.X_OK)


def test_foreign_files_in_release_are_never_run_or_removed(login):
    assert observe(login) == "ABSENT"
    path = gateway.Release(login).path
    (path / "bin").mkdir()
    executable(path / "bin/python3", "exit 91")
    with pytest.raises(subprocess.CalledProcessError):
        observe(login)
    assert (path / "bin/python3").is_file()
