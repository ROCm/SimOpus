"""Exercise an installed daemon, fake GitHub and Docker, and real Unix pipes."""

import io
import json
import os
import signal
import socket
import subprocess
import sys
import tarfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from conftest import executable
from host import install, runner, worker

REPOSITORY = "https://github.com/example/code"
INSTANCE = "collection-wait-1"


def registration(instance=INSTANCE, url=REPOSITORY):
    result = io.BytesIO()
    with tarfile.open(fileobj=result, mode="w") as tar:
        for filename in runner.FILES:
            entry = tarfile.TarInfo(filename)
            body = json.dumps(
                dict(agentName=instance, gitHubUrl=url)
                if filename == ".runner"
                else {"private": "listener-secret"}
            ).encode()
            entry.size = len(body)
            tar.addfile(entry, io.BytesIO(body))
    return result.getvalue()


@pytest.fixture
def host(sock, monkeypatch):
    home = Path(sock).parent
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", str(home) + os.pathsep + os.environ["PATH"])
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    root = home / install.BASE
    path = home / "input.json"
    path.write_text(
        json.dumps(
            dict(
                source="https://github.com/example/code.git",
                source_id="example/code",
                default_site="cluster",
                sites={
                    "cluster": dict(
                        backend="slurm",
                        ssh="gateway",
                        root="/private/site",
                        model_mounts={"/models/hub": "/cache"},
                    )
                },
            )
        )
    )
    path.chmod(0o600)
    calls = []
    service = None

    def stop():
        if service:
            service.terminate()
            service.wait(timeout=10)

    def systemctl(*args):
        nonlocal service
        calls.append(args)
        if args[0] in ("restart", "start") and args[-1] == install.DAEMON:
            if service and args[0] == "start":
                return
            stop()
            release = root / "current"
            service = subprocess.Popen(
                [
                    sys.executable,
                    "-IB",
                    release / "code/collection-daemon",
                    "serve",
                    "--config",
                    release / "daemon.json",
                ],
                cwd=home,
            )

    def unpack(stage):
        calls.append(("download",))
        (stage / "dist").mkdir()

    def register(release, name, url, token):
        assert token == b"registration-only"
        calls.append(("register", name))
        return registration(name, url)

    executable(home / "gh", 'echo "$@" >> "$HOME/gh.log"\necho registration-only')
    executable(home / "loginctl", 'test "$1" = show-user && echo yes')
    executable(
        home / "systemctl",
        'test "$*" = "--user is-active --quiet collection-runner@collection-wait-2.service"',
    )
    executable(home / "docker", 'echo "$*" >> "$HOME/docker.log"')
    monkeypatch.setattr(install, "systemctl", systemctl)
    monkeypatch.setattr(install, "unpack_runner", unpack)
    monkeypatch.setattr(runner, "register", register)
    old = os.umask(0o077)
    try:
        yield path, root, calls
    finally:
        stop()
        os.umask(old)


def test_defaults_and_configurable_pools():
    base = ["--config", "unused"]
    names = install.instances(install.arguments(base))
    assert names == [f"collection-wait-{i}" for i in range(1, 11)] + [
        "collection-short-1"
    ]
    assert install.instances(
        install.arguments([*base, "--wait-runners", "0", "--short-runners", "2"])
    ) == ["collection-short-1", "collection-short-2"]
    for bad in ("-1", "1.2", "01"):
        with pytest.raises(SystemExit):
            install.arguments([*base, "--wait-runners", bad])


def test_linger_is_enabled_only_for_this_account_or_fails_before_registration(host):
    path, _, calls = host
    program = path.parent / "loginctl"
    executable(program, 'if test "$1" = show-user; then echo no; else exit 1; fi')
    with pytest.raises(ValueError, match="loginctl enable-linger"):
        install.install(install.arguments(["--config", str(path)]))
    assert ("download",) not in calls and not (path.parent / "gh.log").exists()
    executable(
        program,
        f"""
if test "$1" = show-user; then
    if test -e "$HOME/linger"; then echo yes; else echo no; fi
else
    test "$*" = "--no-ask-password enable-linger {os.getuid()}"
    touch "$HOME/linger"
fi""",
    )
    install.ensure_linger()
    assert (path.parent / "linger").exists()


def test_install_starts_real_daemon_and_reuses_registrations_on_resize(host):
    path, root, calls = host
    args = install.arguments(["--config", str(path), "--wait-runners", "2"])
    install.install(args)
    release = (root / "current").resolve()
    daemon = json.loads((release / "daemon.json").read_bytes())
    assert daemon["data"] == str(root / "data")
    assert daemon["socket"] == str(root / "run/daemon.sock")
    assert set(daemon["isolation"]) == {"builder", "merger"}
    assert (root / "data/scheduler.sqlite").is_file()
    assert (release / "code/daemon/helpers/LICENSE.Apache-2.0").is_file()
    assert os.access(release / "code/collection-agent", os.X_OK)
    assert os.access(release / "host/worker.py", os.X_OK)
    builder = json.loads((release / "runtime/environment/builder.json").read_bytes())
    assert builder["inputs"] == {"models": ["/models/hub"]}
    assert (path.parent / "docker.log").read_text().count("--pull=missing") == 2
    names = install.instances(args)
    assert ("enable", "--now", *map(install.unit, names)) in calls
    assert ("restart", install.DAEMON) in calls
    assert all((root / "enabled" / name).exists() for name in names)
    assert all(not p.stat().st_mode & 0o077 for p in (root / "registrations").iterdir())
    services = path.parent / ".config/systemd/user"
    assert "Type=notify" in (services / install.TEMPLATE).read_text()
    assert "serve --config" in (services / install.DAEMON).read_text()
    install.install(args)
    assert (root / "current").resolve() == release
    args.wait_runners = 1
    install.install(args)
    removed = install.unit("collection-wait-2")
    assert ("disable", removed) in calls
    assert ("kill", "--kill-who=main", "--signal=SIGUSR1", removed) in calls
    assert not (root / "enabled/collection-wait-2").exists()
    args.wait_runners = 2
    install.install(args)
    assert calls.count(("download",)) == calls.count(("restart", install.DAEMON)) == 1
    assert [name for op, *name in calls if op == "register"] == [[n] for n in names]
    assert (path.parent / "gh.log").read_text().count("registration-token") == 1


def test_failed_upgrade_restores_the_previous_service(host, monkeypatch):
    path, root, calls = host
    args = install.arguments(["--config", str(path), "--wait-runners", "0"])
    install.install(args)
    old = (root / "current").resolve()
    path.write_text(json.dumps(json.loads(path.read_bytes()) | {"interval": 99}))

    def fail_new(release):
        if release != old:
            raise RuntimeError("bad release")

    monkeypatch.setattr(runner, "probe", fail_new)
    with pytest.raises(RuntimeError, match="bad release"):
        install.install(args)
    assert (root / "current").resolve() == old
    assert calls.count(("restart", install.DAEMON)) == 3
    install.client.call(root / "run/daemon.sock", {"op": "sites"})
    monkeypatch.setattr(runner, "probe", lambda release: None)
    install.install(args)
    assert (root / "current").resolve() != old
    assert not any(args[0] == "kill" for args in calls)


@pytest.mark.parametrize(
    "collision", ["service", "current", "socket", "permissions", "site"]
)
def test_preflight_precedes_registration_and_does_not_replace_foreign_files(
    host, collision
):
    path, root, calls = host
    problem = {
        "service": path.parent / ".config/systemd/user" / install.DAEMON,
        "current": root / "current",
        "socket": root / "run/daemon.sock",
    }
    if collision in problem:
        file = problem[collision]
        file.parent.mkdir(parents=True)
        file.write_text("untouched")
    elif collision == "permissions":
        path.chmod(0o640)
    else:
        cfg = json.loads(path.read_bytes())
        cfg["sites"]["cluster"] = {}
        path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError):
        install.install(install.arguments(["--config", str(path)]))
    assert not calls
    if collision in problem:
        assert file.read_text() == "untouched"


def test_checksum_checked_before_extracting(tmp_path, monkeypatch):
    monkeypatch.setattr(
        install.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(b"bad")
    )
    with pytest.raises(ValueError, match="checksum mismatch"):
        install.unpack_runner(tmp_path)
    assert not (tmp_path / "dist").exists()


def test_token_is_private_and_never_in_registration_command(tmp_path, monkeypatch):
    token = tmp_path / "registration"
    token.write_text("secret\n")
    token.chmod(0o644)
    with pytest.raises(ValueError, match="private"):
        install.registration_token(token, "example/code")
    token.chmod(0o600)
    raw = install.registration_token(token, "example/code")
    data = registration()

    def configure(cmd, *, input, timeout):
        assert input == b"secret\n" and b"secret" not in repr(cmd).encode()
        assert cmd[-3:] == [REPOSITORY, INSTANCE, "collection-wait"]
        assert "--no-default-labels" in runner.REGISTER
        assert "--replace" not in runner.REGISTER
        return data

    monkeypatch.setattr(subprocess, "check_output", configure)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: None)
    assert runner.register(tmp_path, INSTANCE, REPOSITORY, raw) == data
    with pytest.raises(ValueError, match="another runner"):
        runner.metadata(data, "collection-wait-2", REPOSITORY)
    with pytest.raises(ValueError, match="another runner"):
        runner.metadata(data, INSTANCE, REPOSITORY + "-fork")


@pytest.mark.parametrize(
    "diagnostic,expected",
    [
        ("A runner exists with the same name", "Check its owner"),
        ("Forbidden", "Check the token"),
    ],
)
def test_registration_errors_keep_private_logs_out_of_the_terminal(
    tmp_path, diagnostic, expected
):
    executable(
        tmp_path / "config.sh",
        f'echo "{diagnostic} $ACTIONS_RUNNER_INPUT_TOKEN" >&2\nexit 1',
    )
    result = subprocess.run(
        ["bash", "-c", runner.REGISTER, "register", REPOSITORY, INSTANCE, "label"],
        input=b"private-token\n",
        cwd=tmp_path,
        env=dict(os.environ, HOME=str(tmp_path)),
        capture_output=True,
    )
    assert result.returncode == 1 and expected.encode() in result.stderr
    assert b"private-token" in (tmp_path / "registration.log").read_bytes()
    assert not result.stdout and b"private-token" not in result.stderr


def test_listener_signals_ready_and_keeps_credentials_out_of_the_job(host, monkeypatch):
    path, root, _ = host
    install.install(install.arguments(["--config", str(path), "--wait-runners", "1"]))
    home = path.parent
    executable(
        home / "docker",
        """case "$*" in
        *"Runner.Listener run --once"*)
            cat > "$HOME/listener"
            echo 'Listening for Jobs'
            echo 'Running job: Collect'
            for i in $(seq 1 100); do
                if test -e "$HOME/seen"; then exit 0; fi
                sleep 0.02
            done
            exit 1 ;;
        *"python3 -IB /worker.py job"*)
            echo "$*" > "$HOME/worker.flags"
            cat > "$HOME/public"
            touch "$HOME/seen" ;;
        *) exit 99 ;;
        esac""",
    )
    monkeypatch.setenv("NOTIFY_SOCKET", str(home / "notify"))
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as channel:
        channel.bind(str(home / "notify"))
        channel.settimeout(1)
        handlers = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGUSR1)}
        try:
            runner.listen((root / "current").resolve(), INSTANCE)
            assert channel.recv(64) == b"READY=1"
            signal.getsignal(signal.SIGUSR1)(signal.SIGUSR1, None)
        finally:
            for signum, handler in handlers.items():
                signal.signal(signum, handler)
    assert b"listener-secret" in (home / "listener").read_bytes()
    assert json.loads((home / "public").read_bytes()) == dict(
        agentName=INSTANCE, gitHubUrl=REPOSITORY
    )
    flags = (home / "worker.flags").read_text()
    assert "--network=container:simopus-collection-wait-1-" in flags
    assert "dst=/ipc,readonly" in flags and "dst=/client,readonly" in flags
    for protected in (
        "registrations",
        "daemon.json",
        ".credentials",
        "docker.sock",
        "/dev/kfd",
    ):
        assert protected not in flags


def test_worker_transfers_real_pipes_and_returns_the_child_status(monkeypatch):
    monkeypatch.setattr(
        worker, "ADDRESS", b"\0simopus-test-" + uuid.uuid4().hex.encode()
    )
    popen = subprocess.Popen

    def child(cmd, *, pass_fds, cwd, stdin):
        assert cmd == ["/runner/bin/Runner.Worker", "spawnclient", *map(str, pass_fds)]
        assert cwd == "/runner/bin"
        return popen(
            [
                sys.executable,
                "-c",
                "import os, sys; a,b=map(int,sys.argv[1:]); os.write(b,os.read(a,4)); sys.exit(7)",
                *cmd[2:],
            ],
            pass_fds=pass_fds,
            stdin=stdin,
        )

    monkeypatch.setattr(subprocess, "Popen", child)
    incoming, writer = os.pipe()
    reader, outgoing = os.pipe()
    with (
        os.fdopen(writer, "wb", buffering=0) as source,
        os.fdopen(reader, "rb") as sink,
    ):
        source.write(b"test")
        with ThreadPoolExecutor() as pool:
            reply = pool.submit(worker.forward, [incoming, outgoing])
            assert worker.execute() == reply.result(timeout=5) == 7
        assert sink.read() == b"test"
