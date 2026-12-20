"""Deploy the daemon's trusted agent and call it locally or over SSH."""

import io
import json
import logging
import os
import shlex
import subprocess
import sys
import zipfile
from functools import cache
from pathlib import Path

from shared import settings
from shared.common import encode, name, open_regular, request_stream, require

from . import bootstrap

SOURCE = Path(__file__).resolve().parents[1]
log = logging.getLogger("daemon")


@cache
def program():
    """Pack a deterministic, directly executable Python application."""
    archive = io.BytesIO()
    archive.write(b"#!/usr/bin/env -S python3 -IB\n")
    with zipfile.ZipFile(archive, "w") as app:
        files = {"__main__.py": SOURCE / "collection-agent"}
        for package in ("agent", "shared"):
            folder = SOURCE / package
            require(
                not folder.is_symlink() and (folder / "__init__.py").is_file(),
                "missing or linked agent package",
            )
            for path in sorted(folder.glob("*.py")):
                files[path.relative_to(SOURCE).as_posix()] = path
        for name, path in files.items():
            with open_regular(path) as source:
                app.writestr(zipfile.ZipInfo(name), source.read(), zipfile.ZIP_DEFLATED)
    with open_regular(SOURCE / "collection-worker.sh") as worker:
        with open_regular(SOURCE / "allocated-devices.py") as mapper:
            return archive.getvalue(), worker.read(), mapper.read()


def managed(site):
    return "ssh" in site or (
        site.get("backend") in ("slurm", "direct") and "worker" not in site
    )


def check_policy(site):
    root = site.get("root")
    require(
        isinstance(root, str)
        and Path(root).is_absolute()
        and ".." not in Path(root).parts
        and Path(root).parent != Path(root)
        and not any(c in root for c in "\0\n\r"),
        "expected an absolute private site root",
    )
    require(site.get("backend") in settings.BACKENDS, "missing site backend")
    require(
        "gateway" not in site and "worker" not in site,
        "managed agent sets its own gateway and worker",
    )


class Release:
    def __init__(self, site):
        check_policy(site)
        policy = {
            key: value
            for key, value in site.items()
            if key not in ("ssh", "ssh_config", "transfer_timeout")
        }
        self.contents = (*program(), encode(policy))
        self.path = Path(site["root"]) / "agents" / bootstrap.identity(self.contents)

    def command(self, action, remote):
        source = Path(bootstrap.__file__).read_text()
        args = ["-IB", "-c", source, action, str(self.path)]
        if remote:
            return shlex.join(["python3", *args])
        return [sys.executable, *args]

    def publish(self, command):
        payload = b"".join(len(data).to_bytes(4) + data for data in self.contents)
        log.info("Deploying collection-agent to %s", self.path)
        try:
            subprocess.run(
                command,
                input=payload,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
                timeout=60,
            )
        except subprocess.SubprocessError:
            log.error("Could not deploy collection-agent to %s", self.path)
            raise OSError("collection-agent deployment failed") from None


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


class Client:
    def __init__(self, config):
        self.config = config

    def call(self, action, payload, path=None):
        upload = action == "submit-bundle"
        require(path is None or upload or action == "retrieve", "invalid transfer")
        if not managed(self.config):
            # A runner can also host a site with a local worker.
            from agent.site import Site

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
        release = Release(self.config)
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
            with request_stream(data, [path]) as stream:
                reply = subprocess.run(
                    cmd,
                    stdin=stream,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=transfer,
                    check=True,
                )
            return json.loads(reply.stdout)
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
