"""Site SSH commands come only from private controller policy."""

import os
import shlex
import subprocess
from pathlib import Path

import pytest
from collection_daemon.bootstrap import REQUEST
from collection_daemon.config import Sites
from collection_daemon.gateway import Client
from collection_shared.common import encode
from conftest import executable, staged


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
    header = REQUEST + encode([action, payload])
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
    from test_daemon_faults import Slurm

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
    monkeypatch.setattr(
        "collection_daemon.gateway.ssh", lambda *args: pytest.fail("SSH called")
    )
    client = Client(
        dict({"ssh": "shared", "backend": "slurm", "root": str(tmp_path)}, **invalid)
    )
    dest = tmp_path / "data"
    with pytest.raises(ValueError):
        client.call("retrieve", {}, dest)
    assert not dest.exists()


@pytest.mark.parametrize("key", ["slurm_gateway", "spur_adapter", "no_requeue"])
def test_removed_site_options_are_rejected_at_both_boundaries(lab, station, key):
    from collection_agent.site import Site

    start, site, *_ = station
    settings = dict(site, **{key: False})
    with pytest.raises(ValueError, match=key):
        Site(settings)
    with pytest.raises(ValueError, match=key):
        start(sites={"test": settings})
    with pytest.raises(ValueError, match=key):
        start(sites={"test": {"ssh": "gateway", key: False}})
