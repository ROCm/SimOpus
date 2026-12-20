"""Run the installed commands without the repository or an import path."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        ["dashboard"],
        ["pause"],
        ["resume"],
        ["abort"],
        ["site"],
        ["site", "work"],
        ["site", "builder"],
        ["site", "merger"],
    ],
)
def test_standalone_entry_point(tmp_path, arguments):
    source = Path(__file__).resolve().parents[1]
    release = tmp_path / "installed"
    release.mkdir()
    for package in ("perfctl", "simopus_collection_daemon"):
        shutil.copytree(
            source / package,
            release / package,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
    command = "simopus-collection-daemon"
    shutil.copy2(source / command, release / command)
    (tmp_path / "perfctl.py").write_text("raise AssertionError('unsafe import')")
    (tmp_path / "simopus_collection_daemon.py").write_text(
        "raise AssertionError('unsafe import')"
    )
    result = subprocess.run(
        [command, *arguments, "--help"],
        check=True,
        cwd=tmp_path,
        env={
            "PATH": str(release) + os.pathsep + os.environ["PATH"],
            "PYTHONPATH": str(tmp_path),
        },
        capture_output=True,
        text=True,
    )
    assert (
        "work" if arguments == ["site"] else arguments[-1] if arguments else "submit"
    ) in result.stdout
    assert not list(release.rglob("*.pyc"))


def test_installed_site_refuses_the_offline_scheduler(tmp_path):
    import json

    command = Path(__file__).resolve().parents[1] / "simopus-collection-daemon"
    settings = tmp_path / "site.json"
    settings.write_text(json.dumps(dict(root=str(tmp_path), backend="manual")))
    result = subprocess.run(
        [command, "site", "prime-models", settings], text=True, capture_output=True
    )
    assert result.returncode != 0 and "unknown scheduler" in result.stderr


def test_production_worker_cannot_construct_an_offline_command(tmp_path):
    from offline import container_command

    with pytest.raises(ValueError, match="container image required"):
        container_command(tmp_path, tmp_path, {"backend": "manual", "image": None}, [])


def test_reference_tables_cover_the_installed_commands_and_settings(monkeypatch):
    import argparse
    import re

    from perfctl import __main__ as gateway
    from perfctl import batch, site, worker
    from simopus_collection_daemon import __main__ as cli
    from simopus_collection_daemon import client, config, handler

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

    def inspect_site(parser):
        assert {"site " + cmd for cmd in commands(parser)} <= names
        raise SystemExit(0)

    assert commands(cli.parser()) <= names
    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", inspect_site)
    with pytest.raises(SystemExit, match="0"):
        gateway.main()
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
    assert variables | set(site.DIRECT_ENV) | worker.ENGINE_ENV_VALUES.keys() <= names


def test_site_documents_the_runtime_image_pull_policy():
    from perfctl.containers import run_options

    notes = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    site = notes.split("## Site settings\n")[1].split("\n## ")[0]
    for role in ("collect", "verify"):
        (policy,) = (arg for arg in run_options(role) if arg.startswith("--pull="))
        assert f"`{policy}`" in site
