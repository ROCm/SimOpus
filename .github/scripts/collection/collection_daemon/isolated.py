"""Hand tested code to an isolated environment and read only its answer.

Building, planning and merging execute the SimOpus revision under test. None
of that runs in the Daemon process. The administrator supplies a local command
that runs without credentials or network access. The Daemon sends one header
and files on standard input and receives one header and at most one file on
standard output.
"""

import os
import re
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

from collection_shared.bundle import IMAGE
from collection_shared.common import encode, require
from collection_shared.containers import (
    bounded_run,
    managed,
    resource_limits,
    run_options,
)
from collection_shared.models import check_mounts
from collection_shared.transfer import MAX_ARCHIVE, MAX_DATABASE, MAX_HEADER, header

TIMEOUT = 1800
CLEANUP_SECONDS = 60


def sandbox(settings, role):
    """Example offline Docker command for isolation.builder and isolation.merger."""
    require(settings.get("runtime", "docker") == "docker", "sandbox requires Docker")
    image = settings["image"]
    require(re.fullmatch(IMAGE, image), "pin image by digest")
    environment = Path(settings["environment"]).resolve(strict=True)
    release = Path(__file__).resolve().parents[1]
    timeout = int(os.environ["SIMOPUS_COLLECTION_TIMEOUT"])
    require(timeout > CLEANUP_SECONDS, "allow time for container cleanup")
    require(os.getuid() != 0, "run the sandbox as a non-root user")
    # Only a build reads models: it plans against them and records their identity.
    models = settings.get("model_mounts", {}) if role == "builder" else {}
    check_mounts(models)
    cmd = [
        "docker",
        "run",
        *run_options(role),
        "-i",
        *resource_limits(settings),
        "-v",
        f"{environment}:/builder:ro",
        "-v",
        f"{release}:/code:ro",
        *(
            argument
            for root, local in sorted(models.items())
            for argument in ("-v", f"{local}:{root}:ro")
        ),
        "-e",
        "PATH=/builder/bin:/usr/bin:/bin",
        "-e",
        "HOME=/tmp",
        "-e",
        "UV_OFFLINE=1",
        "-e",
        "HF_HUB_OFFLINE=1",
        "-w",
        "/tmp",
        # PID 1 enforces the inner deadline even after the outer client dies.
        "--entrypoint",
        "/usr/bin/timeout",
        image,
        "--signal",
        "KILL",
        str(timeout - CLEANUP_SECONDS),
        "/builder/bin/python",
        "-IB",
        "/code/collection-daemon",
        role,
        "/builder/builder.json",
    ]
    with managed(cmd):
        subprocess.run(cmd, check=True, timeout=timeout - 35)


class Unavailable(OSError):
    """The environment did not answer. The same request can be sent again."""


def command(isolation, entry):
    require(isinstance(isolation, dict), "no isolated environment is configured")
    argv = isolation.get(entry)
    require(argv, f"no isolated {entry} is configured")
    # No token, agent socket or user configuration crosses into a local command.
    return list(argv), dict(
        PATH=os.environ["PATH"],
        SIMOPUS_COLLECTION_TIMEOUT=str(isolation.get("timeout", TIMEOUT)),
        HOME="/nonexistent",
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_CONFIG_NOSYSTEM="1",
        GIT_ALLOW_PROTOCOL="file",
        UV_OFFLINE="1",
        HF_HUB_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
    )


@contextmanager
def exchange(isolation, entry, message, files):
    """Yield the reply header and the stream positioned at the bytes after it."""
    cmd, env = command(isolation, entry)
    with (
        tempfile.TemporaryFile() as stdin,
        tempfile.TemporaryFile() as reply,
    ):
        stdin.write(encode(message))
        for path in files:
            with path.open("rb") as source:
                while block := source.read(1 << 20):
                    stdin.write(block)
        stdin.seek(0)
        tail = ""
        try:
            code, diagnostic = bounded_run(
                cmd,
                stdin=stdin,
                reply=reply,
                limit=MAX_HEADER
                + (MAX_ARCHIVE if entry == "builder" else MAX_DATABASE),
                tail_size=800,
                env=env,
                timeout=isolation.get("timeout", TIMEOUT),
            )
            if code:
                tail = diagnostic.decode(errors="replace").strip()
                raise subprocess.CalledProcessError(code, cmd)
        except ValueError as error:
            raise Unavailable(str(error)) from error
        except (OSError, subprocess.SubprocessError) as error:
            raise Unavailable(
                f"isolated {entry} unavailable ({type(error).__name__})"
                + (": " + tail.splitlines()[-1] if tail else "")
            ) from error
        reply.seek(0)
        try:
            answer = header(reply)
        except ValueError as error:
            raise Unavailable(f"isolated {entry} sent no answer") from error
        yield answer, reply
