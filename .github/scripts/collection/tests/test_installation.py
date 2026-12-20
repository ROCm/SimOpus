"""Run the installed commands without the repository or an import path."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest


def install(tmp_path, command):
    source = Path(__file__).resolve().parents[1]
    release = tmp_path / command
    release.mkdir()
    for package in ("shared", command.removeprefix("collection-")):
        shutil.copytree(
            source / package,
            release / package,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        (tmp_path / f"{package}.py").write_text("raise AssertionError('unsafe import')")
    if command == "collection-daemon":
        shutil.copytree(
            source / "agent",
            release / "agent",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        for filename in (
            "collection-agent",
            "collection-worker.sh",
            "allocated-devices.py",
        ):
            shutil.copy2(source / filename, release / filename)
    shutil.copy2(source / command, release / command)
    return release


@pytest.mark.parametrize(
    "command,subcommand",
    [
        ("collection-daemon", ""),
        ("collection-daemon", "dashboard"),
        ("collection-daemon", "pause"),
        ("collection-daemon", "resume"),
        ("collection-daemon", "abort"),
        ("collection-daemon", "builder"),
        ("collection-daemon", "merger"),
        ("collection-daemon", "recipe"),
        ("collection-daemon", "sandbox"),
        ("collection-agent", ""),
        ("collection-agent", "serve"),
        ("collection-agent", "work"),
        ("collection-agent", "prime-models"),
        ("collection-agent", "attest"),
    ],
)
def test_standalone_entry_point(tmp_path, command, subcommand):
    release = install(tmp_path, command)
    arguments = [command, subcommand] if subcommand else [command]
    result = subprocess.run(
        [*arguments, "--help"],
        check=True,
        cwd=tmp_path,
        env={
            "PATH": str(release) + os.pathsep + os.environ["PATH"],
            "PYTHONPATH": str(tmp_path),
        },
        capture_output=True,
        text=True,
    )
    assert result.stdout.startswith("usage: " + " ".join(arguments) + " ")
    if not subcommand:
        assert ("submit" if command == "collection-daemon" else "work") in result.stdout
    assert not list(release.rglob("*.pyc"))


def test_runner_installs_agent_on_an_empty_site_before_querying_capacity(
    tmp_path, sock
):
    from conftest import executable
    from test_daemon_delivery import answers, until
    from test_daemon_placement import node

    runner = install(tmp_path, "collection-daemon")
    site = tmp_path / "site"
    site.mkdir()
    root = site / "private jobs"
    config = tmp_path / "daemon.json"
    config.write_text(
        json.dumps(
            dict(
                data=str(tmp_path / "scheduler"),
                socket=sock,
                source="unused",
                source_id="test",
                default_site="cluster",
                sites={
                    "cluster": dict(
                        ssh="login",
                        root=str(root),
                        backend="slurm",
                        nodes=["node1"],
                        features=["placement"],
                    )
                },
            )
        )
    )
    # Only the site's PATH supplies Slurm, and only the runner can invoke SSH.
    executable(
        runner / "ssh",
        f'''while test "$#" -gt 2; do shift; done
test "$1" = login || exit 97
cd "{site}"
unset SIMOPUS_COLLECTION_SOCKET
export PATH="{site}:$SYSTEM_PATH"
exec /bin/sh -c "$2"''',
    )
    executable(site / "squeue", "exit 0")
    executable(site / "scontrol", f"echo '{node(1, gpus=3)}'")
    env = {
        "PATH": str(runner) + os.pathsep + os.environ["PATH"],
        "SYSTEM_PATH": os.environ["PATH"],
        "SIMOPUS_COLLECTION_SOCKET": sock,
    }
    with subprocess.Popen(
        ["collection-daemon", "serve", "--config", config], cwd=tmp_path, env=env
    ) as service:
        try:
            until(lambda: answers(sock) or service.poll() is not None)
            assert service.poll() is None
            assert not root.exists()
            result = subprocess.check_output(
                ["collection-daemon", "nodes", "cluster", "--json"],
                cwd=tmp_path,
                env=env,
                timeout=15,
            )
            [row] = json.loads(result)["nodes"]
            assert row["node"] == "node1" and row["capacity"]["gpus"] == 5
            [release] = (root / "agents").iterdir()
            assert json.loads((release / "site.json").read_text()) == dict(
                root=str(root), backend="slurm", nodes=["node1"]
            )
            assert not (site / "collection-daemon").exists()
            for subcommand in ("serve", "work", "prime-models", "attest"):
                help_text = subprocess.check_output(
                    [release / "collection-agent", subcommand, "--help"],
                    cwd=site,
                    env={"PATH": env["SYSTEM_PATH"]},
                    text=True,
                )
                assert help_text.startswith(f"usage: collection-agent {subcommand} ")
        finally:
            service.terminate()
            service.wait(timeout=10)


def test_installed_site_refuses_the_offline_scheduler(tmp_path):
    command = Path(__file__).resolve().parents[1] / "collection-agent"
    settings = tmp_path / "site.json"
    settings.write_text(json.dumps(dict(root=str(tmp_path), backend="manual")))
    result = subprocess.run(
        [command, "prime-models", settings], text=True, capture_output=True
    )
    assert result.returncode != 0 and "unknown scheduler" in result.stderr


def test_production_worker_cannot_construct_an_offline_command(tmp_path):
    from offline import container_command

    with pytest.raises(ValueError, match="container image required"):
        container_command(tmp_path, tmp_path, {"backend": "manual", "image": None}, [])


def test_reference_tables_cover_the_installed_commands_and_settings():
    import argparse
    import re

    from agent import __main__ as gateway
    from agent import batch, site, worker
    from daemon import __main__ as cli
    from daemon import client, config, handler

    release = Path(__file__).resolve().parents[1]
    notes = (release / "README.md").read_text()
    names = {
        name
        for row in notes.splitlines()
        if row.startswith("| `")
        for name in re.findall(r"`([^`]+)`", row.split("|")[1])
    }

    def commands(parser):
        return next(
            action.choices.keys()
            for action in parser._actions
            if isinstance(action, argparse._SubParsersAction)
        )

    assert commands(cli.parser()) <= names
    assert {"collection-agent " + cmd for cmd in commands(gateway.parser())} <= names
    codes = (*client.FINAL.values(), client.WAITING, client.NO_DAEMON, 69)
    assert {str(code) for code in codes} <= names
    assert config.KEYS | config.FEATURES | set(batch.OVERRIDES) <= names

    # Include settings read outside config.load and dynamically named origin fields.
    sources = "\n".join(
        path.read_text()
        for path in release.rglob("*.py")
        if "tests" not in path.relative_to(release).parts
    )
    settings = re.findall(
        r'\b(?:config|site|settings|endpoint)(?:\.get\(|\[)"(\w+)"', sources
    )
    assert set(settings) <= names
    variables = set(
        re.findall(r'"((?:SIMOPUS|GITHUB|SLURM|ROCR|HIP)_[A-Z_]+)"', sources)
    )
    variables.update("GITHUB_" + key.upper() for key in handler.ORIGIN)
    # The product reference owns collection variables, including those used
    # only in a workflow step or the offline CPU fixture.
    root = release.parents[2]
    reference = (root / "docs/developer/reference/environment-variables.md").read_text()
    section = reference.split("## Collection Daemon\n")[1].split("\n## ")[0]
    documented = set(re.findall(r"^\| `(SIMOPUS_COLLECTION_\w+)` \|", section, re.M))
    files = [
        *release.rglob("*.py"),
        *release.glob("*.sh"),
        *(root / ".github/workflows").glob("collect*.yml"),
    ]
    used = {
        name
        for path in files
        for name in re.findall(r"\bSIMOPUS_COLLECTION_[A-Z_]*[A-Z]\b", path.read_text())
    }
    assert used == documented
    assert (
        variables | set(site.DIRECT_ENV) | worker.ENGINE_ENV_VALUES.keys()
        <= names | documented
    )


def test_site_documents_the_runtime_image_pull_policy():
    from shared.containers import run_options

    notes = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    site = notes.split("## Site settings\n")[1].split("\n## ")[0]
    for role in ("collect", "verify"):
        (policy,) = (arg for arg in run_options(role) if arg.startswith("--pull="))
        assert f"`{policy}`" in site
