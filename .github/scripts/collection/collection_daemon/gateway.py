"""Call the site agent over SSH or on the daemon host."""

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from collection_shared.common import encode, name, require

from . import bootstrap, deployment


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


def send(cmd, data, file, *, timeout=300):
    with tempfile.TemporaryFile() as stdin:
        stdin.write(data)
        with file.open("rb") as src:
            shutil.copyfileobj(src, stdin)
        stdin.seek(0)
        # Neither gateway output nor its stderr is a workflow command.
        return subprocess.run(
            cmd,
            stdin=stdin,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=True,
        ).stdout


class Client:
    def __init__(self, config):
        self.config = config

    def call(self, action, payload, path=None):
        upload = action == "submit-bundle"
        require(path is None or upload or action == "retrieve", "invalid transfer")
        if not deployment.managed(self.config):
            # A runner can also host a site with a local worker.
            from collection_agent.site import Site

            site = Site(self.config)
            if upload:
                with path.open("rb") as f:
                    return site.request(action, payload, f)
            if path:
                with path.open("wb") as f:
                    return site.retrieve(payload, f)
            return site.request(action, payload)

        try:
            return self.agent_call(action, payload, path)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            # Keep the inline bootstrap and private paths out of exception text.
            error.cmd = ["collection-agent", action]
            raise

    def agent_call(self, action, payload, path):
        release = deployment.Release(self.config)
        remote = "ssh" in self.config

        def command(operation):
            args = release.command(operation, remote)
            return ssh(self.config, args) if remote else args

        try:
            return self.exchange(command("serve"), action, payload, path)
        except subprocess.CalledProcessError as error:
            # Only the bootstrap can request installation before the RPC.
            # A lost reply must never replay an operation such as submit.
            if error.returncode != os.EX_CONFIG or not (error.stderr or b"").endswith(
                bootstrap.MISSING
            ):
                raise
        release.publish(command("install"))
        return self.exchange(command("serve"), action, payload, path)

    def exchange(self, cmd, action, payload, path):
        # A large PerfDB over a slow link can need more than the default.
        transfer = self.config.get("transfer_timeout", 300)
        require(type(transfer) is int and transfer > 0, "invalid transfer_timeout")
        data = bootstrap.REQUEST + encode([action, payload])
        if action == "submit-bundle":
            return json.loads(send(cmd, data, path, timeout=transfer))
        if path:
            with path.open("wb") as f:
                subprocess.run(
                    cmd,
                    input=data,
                    stdout=f,
                    stderr=subprocess.PIPE,
                    check=True,
                    timeout=transfer,
                )
        else:
            # A recovery may need to finish the post-collection model check.
            checks_models = action == "recover" and payload.get("models")
            timeout = 300 if action == "submit" or checks_models else 100
            return json.loads(
                subprocess.check_output(
                    cmd, input=data, stderr=subprocess.PIPE, timeout=timeout
                )
            )
