"""Call a site through its restricted SSH gateway or a co-located agent."""

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from collection_shared.common import encode, name, require


def ssh(endpoint, command):
    """Take routes and optional OpenSSH configuration only from controller policy."""
    options = [
        "ssh",
        "-T",
        "-oBatchMode=yes",
        "-oForwardAgent=no",
        "-oClearAllForwardings=yes",
        "-oStrictHostKeyChecking=yes",
        "-oConnectTimeout=10",
    ]
    if "ssh_config" in endpoint:
        path = endpoint["ssh_config"]
        require(
            isinstance(path, str) and Path(path).is_absolute(),
            "expected an absolute SSH configuration file",
        )
        if not Path(path).is_file():
            # A replacement runner may still be provisioning its gateway.
            raise OSError("SSH configuration unavailable")
        options += ["-F", path]
    return [*options, name(endpoint["ssh"]), command]


def send(cmd, message, file, *, timeout=300):
    with tempfile.TemporaryFile() as stdin:
        stdin.write(encode(message))
        with file.open("rb") as src:
            shutil.copyfileobj(src, stdin)
        stdin.seek(0)
        # Neither gateway output nor its stderr is a workflow command.
        return subprocess.run(
            cmd,
            stdin=stdin,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            check=True,
        ).stdout


class Client:
    def __init__(self, config):
        self.config = config

    def call(self, action, payload, path=None):
        upload = action == "submit-bundle"
        require(path is None or upload or action == "retrieve", "invalid transfer")
        if "ssh" not in self.config:
            # A runner can also host a site. Only that deployment needs both packages.
            from collection_agent.site import Site

            site = Site(self.config)
            if upload:
                with path.open("rb") as f:
                    return site.request(action, payload, f)
            if path:
                with path.open("wb") as f:
                    return site.retrieve(payload, f)
            return site.request(action, payload)
        gateway = self.config.get("gateway", "collection-agent-site")
        require(
            isinstance(gateway, str)
            and len(gateway) <= 80
            and re.fullmatch(r"collection-agent-site(?:-[a-z0-9]+)*", gateway),
            "invalid site gateway",
        )
        cmd = ssh(self.config, gateway)
        # A large PerfDB over a slow link can need more than the default.
        transfer = self.config.get("transfer_timeout", 300)
        require(type(transfer) is int and transfer > 0, "invalid transfer_timeout")
        if upload:
            return json.loads(send(cmd, [action, payload], path, timeout=transfer))
        data = encode([action, payload])
        if path:
            with path.open("wb") as f:
                subprocess.run(cmd, input=data, stdout=f, check=True, timeout=transfer)
        else:
            # A recovery may need to finish the post-collection model check.
            checks_models = action == "recover" and payload.get("models")
            timeout = 300 if action == "submit" or checks_models else 100
            return json.loads(subprocess.check_output(cmd, input=data, timeout=timeout))
