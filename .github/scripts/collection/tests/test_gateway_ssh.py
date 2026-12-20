"""Controller policy owns the SSH client settings on every runner."""

import shlex
from pathlib import Path

import pytest
from collection_daemon import gateway
from collection_daemon.gateway import Client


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

    monkeypatch.setattr("collection_daemon.gateway.subprocess.check_output", observe)
    result = Client(endpoint).call("observe", {"ssh": "other", "ssh_config": "/other"})
    assert result["state"] == "UNKNOWN"


@pytest.mark.parametrize("path", [None, False, "", "relative"])
def test_invalid_config_cannot_fall_back_to_user_settings(path):
    with pytest.raises(ValueError, match="SSH configuration"):
        gateway.ssh({"ssh": "gateway", "ssh_config": path}, "unused")
