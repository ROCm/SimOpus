"""Container lifetime must be independent of signal forwarding by the CLI."""

import os
import subprocess
from pathlib import Path

import pytest
from collection_agent import worker

IMAGE = "fixture@sha256:" + "e" * 64


@pytest.mark.parametrize("runtime", ["docker", "podman"])
def test_workers_use_distinct_container_names_for_every_launch(tmp_path, runtime):
    commands = [
        worker.command(
            tmp_path, tmp_path / "scratch", dict(image=IMAGE, runtime=runtime), args
        )[0]
        for args in (["-m", "simopus"], ["-m", "simopus"], ["bridge.py"])
    ]
    names = {next(x for x in cmd if x.startswith("--name=")) for cmd in commands}
    assert len(names) == 3 and all(n.startswith("--name=simopus-col-") for n in names)
    assert all("--label=io.simopus.collection=ci" in cmd for cmd in commands)


@pytest.mark.parametrize("seconds", [30, None])
def test_cancel_forces_removal_even_when_the_container_ignores_term(
    tmp_path, monkeypatch, seconds
):
    # Simulate a runtime whose service outlives the client and ignores TERM.
    runtime = tmp_path / "docker"
    runtime.write_text("""#!/bin/sh
set -eu
case "$1" in
  run)
    trap '' TERM
    echo "$2" > "$RUNTIME/name"
    touch "$RUNTIME/alive" "$RUNTIME/cancel.json"
    while test -e "$RUNTIME/alive"; do sleep .05; done
    exit 137 ;;
  rm)
    test "$2" = --force
    test "--name=$3" = "$(cat "$RUNTIME/name")"
    rm -f "$RUNTIME/alive"
    touch "$RUNTIME/removed" ;;
  *) exit 1 ;;
esac
""")
    runtime.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("RUNTIME", str(tmp_path))
    cmd, env = worker.command(
        tmp_path, tmp_path, dict(image=IMAGE, runtime="docker"), ["-m", "simopus"]
    )
    assert any(x.startswith("--name=") for x in cmd)
    # A collection without a time limit is cancelled all the same.
    assert worker.collect(cmd, env, tmp_path, tmp_path, seconds) != 0
    assert (tmp_path / "removed").exists() and not (tmp_path / "alive").exists()


@pytest.mark.parametrize("role", ["builder", "merger"])
def test_sandbox_disposes_of_its_root_and_expires_inside_the_container(
    tmp_path, monkeypatch, role
):
    from collection_daemon import isolated

    commands = []

    def run(cmd, **kwargs):
        commands.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setenv("SIMOPUS_COLLECTION_TIMEOUT", "300")
    isolated.sandbox({"image": IMAGE, "environment": str(tmp_path)}, role)
    (cmd, kwargs), (cleanup, _) = commands
    assert cmd[0:2] == ["docker", "run"] and "--network=none" in cmd
    assert "--read-only" in cmd and "--cap-drop=ALL" in cmd
    assert "--security-opt=no-new-privileges" in cmd
    assert all(cmd[i + 1].endswith(":ro") for i, x in enumerate(cmd) if x == "-v")
    assert any(x.startswith("--tmpfs=/tmp:") for x in cmd)
    assert 0 < int(cmd[cmd.index("KILL") + 1]) < kwargs["timeout"] < 300
    assert cleanup == ["docker", "rm", "--force", cmd[2].split("=", 1)[1]]
    assert cmd[-3:] == ["/code/collection-daemon", role, "/builder/builder.json"]
    assert "--tmpfs=/tmp:rw,exec,nosuid,nodev,mode=1777" in cmd
    assert not any(x.split("=")[0] in LIMITS for x in cmd)


@pytest.mark.parametrize("role", ["builder", "merger"])
def test_sandbox_shows_the_models_of_its_settings_to_a_build_only(
    tmp_path, monkeypatch, role
):
    from collection_daemon import isolated

    commands = []
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **_: commands.append(cmd) or subprocess.CompletedProcess(cmd, 0),
    )
    monkeypatch.setenv("SIMOPUS_COLLECTION_TIMEOUT", "300")
    settings = {
        "image": IMAGE,
        "environment": str(tmp_path),
        "limits": {"memory": "6g", "tmpfs": "2g"},
        "model_mounts": {"/models/hub": "/data/cache", "/models/own": "/srv/own"},
    }
    isolated.sandbox(settings, role)
    cmd = commands[0]
    shown = [cmd[i + 1] for i, x in enumerate(cmd) if x == "-v"][2:]
    built = ["/data/cache:/models/hub:ro", "/srv/own:/models/own:ro"]
    assert shown == (built if role == "builder" else [])
    assert cmd.index(IMAGE) > max(i for i, x in enumerate(cmd) if x == "-v")
    assert "--memory=6g" in cmd and "--cpus=8" not in cmd
    assert "--tmpfs=/tmp:rw,exec,nosuid,nodev,size=2g,mode=1777" in cmd
    for bad in ({"hub": "/data/cache"}, {"/models/hub": "cache"}, {"/a:b": "/c"}, []):
        with pytest.raises(ValueError, match="invalid model_mounts"):
            isolated.sandbox(dict(settings, model_mounts=bad), "builder")
    nested = {"/models": "/data/cache", "/models/own": "/srv/own"}
    with pytest.raises(ValueError, match="inside another"):
        isolated.sandbox(dict(settings, model_mounts=nested), "builder")


LIMITS = ("--cpus", "--memory", "--memory-swap", "--pids-limit")


@pytest.mark.parametrize("args", [["-m", "simopus"], ["bridge.py"]])
def test_nothing_is_limited_unless_the_site_says_so(tmp_path, args):
    meta = dict(
        image=IMAGE,
        backend="direct",
        runtime="docker",
        devices=["/dev/kfd", "/dev/dri/renderD128"],
    )
    cmd, _ = worker.command(tmp_path, tmp_path / "work", meta, args)
    assert "--read-only" in cmd
    assert "--tmpfs=/tmp:rw,exec,nosuid,nodev,mode=1777" in cmd
    assert not any(x.split("=")[0] in LIMITS for x in cmd)
    assert worker.wall_time(meta) is None
    assert worker.wall_time(dict(meta, minutes=3)) == 180
    assert worker.wall_time(dict(meta, backend="slurm", minutes=3)) is None
    # Each limit stands alone.
    cmd, _ = worker.command(
        tmp_path, tmp_path / "work", dict(meta, limits={"memory": "6g"}), args
    )
    assert {"--memory=6g", "--memory-swap=6g"} <= set(cmd)
    assert not any(x.split("=")[0] in ("--cpus", "--pids-limit") for x in cmd)


def test_measurement_mounts_the_directory_a_site_names_above_its_models(tmp_path):
    meta = dict(
        image=IMAGE,
        backend="direct",
        runtime="docker",
        devices=["/dev/kfd", "/dev/dri/renderD128"],
        model_paths={
            "target/tiny": "/models/hub/models--lab--tiny/snapshots/01",
            "draft": "/models/hub/models--lab--draft/snapshots/02",
            "extra": "/weights/extra",
            "same": "/weights/same",
        },
        mounts={
            "/models/hub": "/data/cache",
            "/weights/extra": "/srv/extra",
            "/weights/same": "/weights/same",
        },
    )

    def volumes(args):
        job = str(tmp_path / "job.yaml")
        cmd, _ = worker.command(tmp_path, tmp_path / "work", meta, [*args, job])
        # The job is still named as the container sees the bundle.
        assert cmd[-1] == "/collection-agent/bundle/job.yaml"
        return [cmd[i + 1] for i, x in enumerate(cmd) if x == "-v"]

    # The whole cache once, so that the links of both snapshots lead somewhere.
    assert [v for v in volumes(["-m", "simopus"]) if "/collection-agent" not in v] == [
        "/data/cache:/models/hub:ro",
        "/srv/extra:/weights/extra:ro",
        "/weights/same:/weights/same:ro",
    ]
    # The verifier reads no model.
    assert all("/collection-agent" in v for v in volumes(["bridge.py"]))
    # A path that no mount of the site holds is never mounted from the host.
    for bad in ("/models/hub/../../etc", "/elsewhere/model"):
        meta["model_paths"]["bad"] = bad
        with pytest.raises(ValueError, match="unapproved site model mount"):
            volumes(["-m", "simopus"])


@pytest.mark.parametrize("args", [["-m", "simopus"], ["bridge.py"]])
def test_direct_limits_are_applied_to_both_steps(tmp_path, args):
    limits = dict(cpus=3, pids=128, memory="6g", tmpfs="2g")
    meta = dict(
        image=IMAGE,
        backend="direct",
        runtime="docker",
        limits=limits,
        devices=["/dev/kfd", "/dev/dri/renderD128"],
    )
    cmd, _ = worker.command(tmp_path, tmp_path / "work", meta, args)
    assert {
        "--read-only",
        "--pids-limit=128",
        "--cpus=3",
        "--memory=6g",
        "--tmpfs=/tmp:rw,exec,nosuid,nodev,size=2g,mode=1777",
    } <= set(cmd)


@pytest.mark.parametrize(
    "bad",
    [
        {"minutes": 0},
        {"minutes": True},
        {"limits": {"cpus": False}},
        {"limits": {"memory": "0"}},
        {"limits": {"tmpfs": "1g,dev"}},
        {"limits": {"pids": -1}},
        {"limits": {"unused": 1}},
    ],
)
def test_direct_limit_policy_fails_closed(bad):
    with pytest.raises(ValueError):
        worker.container_options(dict(backend="direct", **bad), measuring=True)


def test_direct_wall_time_removes_an_unresponsive_container(tmp_path, monkeypatch):
    runtime = tmp_path / "docker"
    runtime.write_text("""#!/bin/sh
set -eu
if [ "$1" = rm ]; then
    test "$2" = --force
    echo "$3" > "$RUNTIME/removed"
    exit 0
fi
trap '' TERM
sleep 5
""")
    runtime.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("RUNTIME", str(tmp_path))
    cmd, env = worker.command(
        tmp_path, tmp_path, dict(image=IMAGE, runtime="docker"), ["-m", "simopus"]
    )
    with pytest.raises(subprocess.TimeoutExpired):
        worker.collect(cmd, env, tmp_path, tmp_path, seconds=0.1)
    assert (tmp_path / "removed").read_text().strip() == cmd[2].split("=", 1)[1]


@pytest.mark.parametrize("role", ["work", "sandbox"])
def test_sigterm_unwinds_the_installed_command(lab, tmp_path, monkeypatch, role):
    import json
    import time

    from collection_agent.site import Site
    from conftest import container_site, staged

    command = Path(__file__).resolve().parents[1] / (
        "collection-agent" if role == "work" else "collection-daemon"
    )
    settings = tmp_path / "settings.json"
    if role == "work":
        site = container_site(lab[1])
        intent = staged(lab)
        Site(site).submit(intent)
        site.update(backend="slurm", runtime="docker")
        monkeypatch.setenv("SIMOPUS_COLLECTION_DEVICES", ",".join(site["devices"]))
        settings.write_text(json.dumps(site))
        arg = intent["attempt"]
    else:
        settings.write_text(json.dumps(dict(image=IMAGE, environment=str(tmp_path))))
        monkeypatch.setenv("SIMOPUS_COLLECTION_TIMEOUT", "120")
        arg = "builder"

    runtime = tmp_path / "docker"
    runtime.write_text(f"""#!/bin/sh
case "$1" in
    run) echo "$2" > {tmp_path}/started
         exec sleep 6 ;;
    rm)  echo "--name=$3" > {tmp_path}/removed ;;
esac
""")
    runtime.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    with subprocess.Popen([command, role, settings, arg]) as proc:
        try:
            deadline = time.monotonic() + 4
            while not (tmp_path / "started").exists():
                assert proc.poll() is None and time.monotonic() < deadline
                time.sleep(0.02)
            proc.terminate()
            assert proc.wait(timeout=4) != 0
        finally:
            if proc.poll() is None:
                proc.kill()
    assert (tmp_path / "removed").read_text() == (tmp_path / "started").read_text()


def test_bounded_command_receives_term_before_forced_cleanup(tmp_path):
    import sys

    from collection_shared.containers import bounded_run

    marker = tmp_path / "cleaned"
    script = f"""
import signal, sys, time
def stop(*_):
    open({str(marker)!r}, 'w').close()
    sys.exit(1)
signal.signal(signal.SIGTERM, stop)
time.sleep(10)
"""
    with pytest.raises(subprocess.TimeoutExpired):
        bounded_run([sys.executable, "-c", script], timeout=0.5, tail_size=10)
    assert marker.exists()


@pytest.mark.parametrize("ignore", [False, True])
def test_collect_handles_exit_racing_the_group_signal(tmp_path, monkeypatch, ignore):
    import signal

    killpg = os.killpg
    sent = []

    def raced(pid, sig):
        sent.append(sig)
        killpg(pid, sig)
        if sig == (signal.SIGKILL if ignore else signal.SIGTERM):
            raise ProcessLookupError

    monkeypatch.setattr(os, "killpg", raced)
    cmd = ["sh", "-c", ("trap '' TERM; " if ignore else "") + "exec sleep 3"]
    with pytest.raises(subprocess.TimeoutExpired):
        worker.collect(cmd, None, tmp_path, tmp_path, 0.2)
    assert sent == ([signal.SIGTERM, signal.SIGKILL] if ignore else [signal.SIGTERM])


def test_container_exit_124_before_deadline_is_a_collector_failure(lab, monkeypatch):
    from collection_agent.site import Site
    from conftest import container_site, staged

    config = container_site(lab[1])
    gate = Site(config)
    intent = staged(lab)
    gate.submit(intent)
    config.update(backend="direct", runtime="docker")
    monkeypatch.setattr(worker, "collect", lambda *args: 124)
    result = gate.work(intent["attempt"])
    assert result["retryable"] and "collector exit 124" in result["reason"]


def test_docker_sandbox_refuses_a_podman_runtime(tmp_path, monkeypatch):
    from collection_daemon import isolated

    monkeypatch.setenv("SIMOPUS_COLLECTION_TIMEOUT", "300")
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **kw: pytest.fail("runtime launched")
    )
    settings = dict(image=IMAGE, environment=str(tmp_path), runtime="podman")
    with pytest.raises(ValueError, match="Docker"):
        isolated.sandbox(settings, "builder")


def test_sandbox_and_worker_share_one_container_policy(tmp_path, monkeypatch):
    from collection_daemon import isolated

    commands = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: commands.append(cmd))
    monkeypatch.setenv("SIMOPUS_COLLECTION_TIMEOUT", "300")
    isolated.sandbox(dict(image=IMAGE, environment=str(tmp_path)), "merger")
    collect, _ = worker.command(
        tmp_path, tmp_path, dict(image=IMAGE, runtime="docker"), ["-m"]
    )
    for cmd in (commands[0], collect):
        assert cmd[3:10] == [
            "--label=io.simopus.collection=ci",
            "--rm",
            "--pull=missing",
            "--network=none",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--user",
        ]
        assert cmd[10] == f"{os.getuid()}:{os.getgid()}"


def test_cleanup_captures_runtime_diagnostics_even_after_auto_removal(
    tmp_path, monkeypatch, capfd
):
    from collection_shared.containers import managed, run_options

    runtime = tmp_path / "docker"
    runtime.write_text('#!/bin/sh\necho "No such container" >&2\nexit "$RESULT"\n')
    runtime.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    cmd = ["docker", "run", *run_options("verify")]
    monkeypatch.setenv("RESULT", "0")
    with managed(cmd):
        pass
    assert capfd.readouterr().err == ""
    monkeypatch.setenv("RESULT", "1")
    with pytest.raises(subprocess.CalledProcessError) as error, managed(cmd):
        pass
    assert error.value.stderr == b"No such container\n"
