"""`simopus collector --run` hands its collection to a Collection Daemon, or collects."""

import json
import os
import signal
import stat
import subprocess
import sys
import time

import pytest

import simopus
from simopus.cli import main
from simopus.cli.collector import daemon
from simopus.cli.collector.jobs import workflow

SOCKET = "SIMOPUS_COLLECTION_SOCKET"


@pytest.fixture
def client(tmp_path, monkeypatch):
    """A stand-in for the Daemon's client, which records how it was called."""
    calls = tmp_path / "calls"
    script = tmp_path / "bin" / "simopus-collection-daemon"
    script.parent.mkdir()
    script.write_text(
        '#!/bin/sh\nprintf \'%s\\n\' "$@" > "$CALLS"\nexit "${STATUS:-0}"\n',
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{script.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("CALLS", str(calls))
    monkeypatch.setenv(SOCKET, str(tmp_path / "daemon.sock"))
    return calls


@pytest.fixture
def local(monkeypatch):
    """Record a collection on this machine in place of running it."""
    collected = []

    def run(argv):
        collected.append(argv)
        return 0

    monkeypatch.setattr(workflow, "run", run)
    return collected


def test_collection_goes_to_the_daemon_with_its_options_and_commit(
    client, local, monkeypatch
):
    monkeypatch.setattr(daemon, "__revision__", "a" * 40)
    monkeypatch.setenv("STATUS", "0")
    options = ["--config", "job.yaml", "--perfdb-dir", "out"]
    assert main(["collector", "--run", *options]) == 0
    assert client.read_text().splitlines() == [
        "collector-run",
        "--revision",
        "a" * 40,
        "--",
        *options,
    ]
    assert local == []


def test_running_code_names_its_own_commit(client, local):
    assert daemon.hand_over(["--config", "job.yaml"]) == 0
    called = client.read_text().splitlines()
    if simopus.__revision__ is None:
        assert called == ["collector-run", "--", "--config", "job.yaml"]
    else:
        assert called[:3] == ["collector-run", "--revision", simopus.__revision__]


@pytest.mark.parametrize("status", [1, 2, 69, 75])
def test_command_ends_as_the_daemon_s_collection_did(
    client, local, monkeypatch, status
):
    monkeypatch.setenv("STATUS", str(status))
    assert main(["collector", "--run", "--config", "job.yaml"]) == status
    assert local == []


def test_command_collects_here_when_no_daemon_answers(client, local, monkeypatch):
    monkeypatch.setenv("STATUS", "3")
    options = ["--config", "job.yaml", "--parallel-workers", "2"]
    assert main(["collector", "--run", *options]) == 0
    assert client.exists() and local == [options]


@pytest.mark.parametrize("value", [None, "", "  "])
def test_command_collects_here_without_a_socket(client, local, monkeypatch, value):
    if value is None:
        monkeypatch.delenv(SOCKET)
    else:
        monkeypatch.setenv(SOCKET, value)
    assert main(["collector", "--run", "--config", "job.yaml"]) == 0
    assert not client.exists() and local == [["--config", "job.yaml"]]


@pytest.mark.parametrize(
    "extra", [["--dry-run"], ["--dry-run=true"], ["--help"], ["-h"]]
)
def test_dry_run_and_help_are_answered_here(client, local, extra):
    options = ["--config", "job.yaml", *extra]
    assert main(["collector", "--run", *options]) == 0
    assert not client.exists() and local == [options]


def test_command_collects_here_without_the_client(client, local, monkeypatch, capsys):
    monkeypatch.setenv("PATH", os.defpath)
    assert main(["collector", "--run", "--config", "job.yaml"]) == 0
    assert not client.exists() and local == [["--config", "job.yaml"]]
    assert "simopus-collection-daemon is not on the search path" in (
        capsys.readouterr().err
    )


def test_other_actions_never_ask_the_daemon(client, local, capsys):
    assert main(["collector", "--list", "--format", "json"]) == 0
    assert json.loads(capsys.readouterr().out)["support_matrix"]
    assert not client.exists()


WAITING = """#!/bin/sh
trap 'echo interrupted >> "$CALLS"; exit 130' INT
trap 'echo terminated >> "$CALLS"; exit 143' TERM
echo started >> "$CALLS"
while :; do sleep 0.05; done
"""


@pytest.mark.parametrize(
    "number, told, status",
    [
        (signal.SIGINT, "interrupted", 130),
        (signal.SIGTERM, "terminated", 143),
    ],
)
def test_command_that_is_told_to_end_tells_the_client(client, number, told, status):
    script = client.parent / "bin" / "simopus-collection-daemon"
    script.write_text(WAITING, encoding="utf-8")
    command = [sys.executable, "-m", "simopus", "collector", "--run", "--config", "j"]
    with subprocess.Popen(command) as process:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if client.exists() and client.read_text() == "started\n":
                break
            time.sleep(0.02)
        assert client.read_text() == "started\n"
        # A runner tells the command of the step, not the client it started.
        process.send_signal(number)
        assert process.wait(timeout=60) == status
    # The client ended by its own handler, which says how the collection goes on.
    assert client.read_text() == f"started\n{told}\n"


def test_client_that_a_signal_ended_has_the_status_a_shell_reports(
    client, local, monkeypatch
):
    script = client.parent / "bin" / "simopus-collection-daemon"
    script.write_text("#!/bin/sh\nkill -KILL $$\n", encoding="utf-8")
    assert main(["collector", "--run", "--config", "job.yaml"]) == 128 + signal.SIGKILL
    assert local == []
    # The handlers of the calling process are as they were found.
    assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL
