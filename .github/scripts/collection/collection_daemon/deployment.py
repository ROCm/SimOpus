"""Deploy only the trusted agent adjacent to this daemon, never a job's checkout."""

import io
import logging
import shlex
import subprocess
import sys
import zipfile
from functools import cache
from pathlib import Path

from collection_shared import settings
from collection_shared.common import encode, open_regular, require

from . import bootstrap

SOURCE = Path(__file__).resolve().parents[1]
log = logging.getLogger("collection_daemon")


@cache
def program():
    """Pack a deterministic, directly executable Python application."""
    archive = io.BytesIO()
    archive.write(b"#!/usr/bin/env -S python3 -IB\n")
    with zipfile.ZipFile(archive, "w") as app:
        files = {"__main__.py": SOURCE / "collection-agent"}
        for package in ("collection_agent", "collection_shared"):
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
