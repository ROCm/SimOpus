"""Site SSH commands come only from private controller policy."""

import json
import os
import subprocess
import sys

import pytest
from collection_daemon.config import Sites
from collection_daemon.gateway import Client
from collection_shared.common import encode
from conftest import OFFLINE, executable, staged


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
    endpoint = {"ssh": "shared", "ssh_config": str(config)}
    controller = Sites(
        {
            "sites": {
                "default": endpoint,
                "other": dict(endpoint, gateway="collection-agent-site-flash-2"),
            },
        }
    )
    payload = {"gateway": "collection-agent-site-untrusted", "ssh": "other-host"}
    header = encode([action, payload])
    upload = action == "submit-bundle"
    path = tmp_path / "data" if upload or action == "retrieve" else None
    if upload:
        path.write_bytes(b"archive\0")
    calls = []

    def run(cmd, **kwargs):
        assert cmd[-4:-1] == ["-F", str(config), "shared"]
        calls.append(cmd[-1])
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
    assert calls == ["collection-agent-site", "collection-agent-site-flash-2"]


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
        Client({"ssh": "login"}).call(action, {"models": models})["state"] == "STAGED"
    )


def test_shared_login_keeps_attempts_in_separate_roots(lab, tmp_path, monkeypatch):
    cfg, site, *_ = lab
    other = dict(site, root=str(tmp_path / "other-root"))
    for key, settings in [("primary", site), ("other", other)]:
        (tmp_path / key).write_text(json.dumps(settings))
    executable(
        tmp_path / "ssh",
        'while test "$#" -gt 2; do shift; done\n'
        'test "$1" = shared\n'
        'case "$2" in\n'
        "  collection-agent-site) file=other ;;\n"
        "  collection-agent-site-primary) file=primary ;;\n"
        "  *) exit 97 ;;\n"
        "esac\n"
        f'exec "{sys.executable}" {OFFLINE} collection_agent serve "{tmp_path}/$file"',
    )
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    cfg["sites"] = {
        "primary": {"ssh": "shared", "gateway": "collection-agent-site-primary"},
        "other": {"ssh": "shared"},
    }
    controller = Sites(cfg)
    intent = staged(lab, site="primary")
    assert "gateway" not in intent
    assert controller.client("primary").call("submit", intent)["state"] == "QUEUED"
    assert controller.client("other").call("observe", intent)["state"] == "ABSENT"
    assert controller.client("primary").call("observe", intent)["state"] == "QUEUED"


@pytest.mark.parametrize(
    "gateway",
    [
        "collection-agent-site",
        "collection-agent-site-0",
        "collection-agent-site-" + "a" * 58,
    ],
)
def test_explicit_gateway(monkeypatch, gateway):
    def check(cmd, **kwargs):
        assert cmd[-2:] == ["shared", gateway]
        return b"{}"

    monkeypatch.setattr(subprocess, "check_output", check)
    assert Client({"ssh": "shared", "gateway": gateway}).call("observe", {}) == {}


@pytest.mark.parametrize(
    "gateway",
    [
        None,
        False,
        1,
        [],
        {},
        "",
        "collection-agent-builder",
        "/usr/bin/collection-agent-site",
        "collection-agent-site --help",
        "collection-agent-site;other",
        "collection-agent-site\n",
        "collection-agent-site-",
        "collection-agent-site--flash",
        "collection-agent-site-flash-",
        "collection-agent-site-Flash",
        "collection-agent-site-a_b",
        "collection-agent-site-a.b",
        "collection-agent-site-９",
        "collection-agent-site-" + "a" * 59,
    ],
)
def test_invalid_gateway_rejected_before_ssh_or_file_io(monkeypatch, tmp_path, gateway):
    monkeypatch.setattr(
        "collection_daemon.gateway.ssh", lambda *args: pytest.fail("SSH called")
    )
    client = Client({"ssh": "shared", "gateway": gateway})
    dest = tmp_path / "data"
    with pytest.raises(ValueError, match="invalid site gateway"):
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
