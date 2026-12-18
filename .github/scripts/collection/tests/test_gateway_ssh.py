"""Controller policy owns the SSH client settings on every runner."""

import pytest
from perfctl import delivery
from perfctl.site import Client


def check_transport(cmd, config, command):
    assert cmd[:2] == ["ssh", "-T"]
    assert cmd[-2:] == ["gateway", command]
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
    endpoint = {"ssh": "gateway"}
    config = None
    if custom:
        config = tmp_path / "site route.conf"
        config.touch()
        endpoint["ssh_config"] = str(config)

    def observe(cmd, **kwargs):
        check_transport(cmd, config, "perfctl-site")
        return b'{"state":"UNKNOWN"}'

    monkeypatch.setattr("perfctl.site.subprocess.check_output", observe)
    result = Client(endpoint).call("observe", {"ssh": "other", "ssh_config": "/other"})
    assert result["state"] == "UNKNOWN"


@pytest.mark.parametrize("path", [None, False, "", "relative"])
def test_invalid_config_cannot_fall_back_to_user_settings(path):
    with pytest.raises(ValueError, match="SSH configuration"):
        delivery.ssh({"ssh": "gateway", "ssh_config": path}, "perfctl-site")
