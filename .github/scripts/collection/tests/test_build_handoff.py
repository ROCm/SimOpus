"""Source resolution and atomic bundle transfer to a site."""

import json
import os
import subprocess
from pathlib import Path

import pytest
from collection_daemon.revision import resolve
from collection_shared.common import digest
from conftest import OFFLINE, git


def test_source_resolves_only_an_unambiguous_reachable_revision(lab):
    cfg, site, rev, head, other = lab
    src = Path(cfg["source"])
    assert resolve(src, "v1")["revision"] == rev
    assert resolve(src, rev)["ref"] == "refs/heads/main"
    assert resolve(src, head, "dev")["tip"] != head
    assert resolve(src, "dev")["revision"] == git(src, "rev-parse", "dev")
    git(src, "tag", "dev")
    for revision, ref in [
        (other, "refs/heads/dev"),
        ("dev", ""),
        ("bad^", ""),
        (head, "../dev"),
        ("v1", "main"),
    ]:
        with pytest.raises((ValueError, subprocess.CalledProcessError)):
            resolve(src, revision, ref)


def test_bundle_install_is_atomic_over_ssh(lab, tmp_path, monkeypatch):
    import sys

    from collection_daemon.delivery import pack_bundle
    from collection_daemon.gateway import Client
    from collection_shared.bundle import describe_bundle
    from conftest import executable, staged

    cfg, site, rev, *_ = lab
    folder = Path(site["root"]) / "builds" / rev / "tiny"
    archive = tmp_path / "bundle.tar"
    pack_bundle(folder, archive)
    descriptor = describe_bundle(folder)
    intent = staged(
        lab,
        recipe=None,
        package={"digest": digest(archive), "size": archive.stat().st_size},
    )
    mirror = dict(site, root=str(tmp_path / "second"))
    settings = tmp_path / "site.json"
    settings.write_text(json.dumps(mirror))
    executable(
        tmp_path / "ssh",
        f"exec {sys.executable} {OFFLINE} collection_agent serve {settings}",
    )
    monkeypatch.setenv("PATH", str(tmp_path) + ":" + os.environ["PATH"])
    c = Client(dict(mirror, ssh="second"))
    broken = tmp_path / "truncated"
    broken.write_bytes(archive.read_bytes()[:-1])
    assert c.call("submit-bundle", intent, broken)["state"] == "UNKNOWN"
    assert c.call("installed", intent)["bundle"] is None
    for _ in range(2):
        assert c.call("submit-bundle", intent, archive) == dict(
            state="QUEUED", job=intent["attempt"]
        )
    assert c.call("describe", intent) == descriptor
    changed = dict(intent, bundle="0" * 64, attempt="d" * 32)
    assert c.call("submit-bundle", changed, archive)["state"] == "UNKNOWN"
    assert c.call("installed", intent)["bundle"] == descriptor["bundle"]


def test_builder_requires_a_captured_source(tmp_path):
    from collection_daemon.build import prepare

    with pytest.raises(TypeError, match="captured"):
        prepare(tmp_path / "checkout", tmp_path / "out", config=tmp_path / "job")


def test_revision_capture_does_not_inherit_service_credentials(
    lab, tmp_path, monkeypatch
):
    src = Path(lab[0]["source"])
    capture = tmp_path / "source.pack"
    run = subprocess.run
    operations = []

    def checked(command, **options):
        environment = options["env"]
        assert environment["GIT_CONFIG_NOSYSTEM"] == "1"
        assert environment["GIT_CONFIG_GLOBAL"] == os.devnull
        assert environment["GIT_ALLOW_PROTOCOL"] == "file"
        assert environment["GIT_TERMINAL_PROMPT"] == "0"
        assert (
            not {"GIT_CONFIG_COUNT", "GIT_ASKPASS", "SSH_AUTH_SOCK", "GH_TOKEN"}
            & environment.keys()
        )
        operations.append(command[3])
        return run(command, **options)

    for key in ("GIT_CONFIG_COUNT", "GIT_ASKPASS", "SSH_AUTH_SOCK", "GH_TOKEN"):
        monkeypatch.setenv(key, "not-for-git")
    monkeypatch.setattr(subprocess, "run", checked)
    assert resolve(src, "v1", capture=capture)["revision"] == lab[2]
    assert {"ls-remote", "fetch", "pack-objects"} <= set(operations)
