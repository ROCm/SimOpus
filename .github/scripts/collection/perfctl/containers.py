"""Name each disposable container and clean it up independently of its CLI."""

import os
import re
import selectors
import signal
import subprocess
import time
import uuid
from contextlib import contextmanager, suppress
from pathlib import Path

from .build import IMAGE
from .common import require


def run_options(role):
    return [
        f"--name=simopus-col-{role}-{uuid.uuid4().hex}",
        "--label=io.simopus.collection=ci",
        "--rm",
        "--pull=never",
        "--network=none",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
    ]


@contextmanager
def managed(cmd, env=None):
    """Force removal before releasing a worker lock or inspecting its output."""
    cleanup = None
    # A command can have a NUMA prefix or a Podman cgroup manager option.
    for i, arg in enumerate(cmd):
        if arg not in ("docker", "podman"):
            continue
        start = i + 1
        if cmd[start] == "--cgroup-manager=cgroupfs":
            start += 1
        if cmd[start] != "run":
            continue
        container = cmd[start + 1].removeprefix("--name=")
        require(
            re.fullmatch("simopus-col-[a-z]+-[0-9a-f]{32}", container),
            "invalid container name",
        )
        cleanup = [*cmd[i:start], "rm", "--force"]
        if arg == "podman":
            cleanup.append("--ignore")
        cleanup.append(container)
        break

    try:
        yield
    finally:
        if cleanup:
            subprocess.run(
                cleanup,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=30,
                check=True,
            )


def resource_limits(settings, *, batch=False):
    """Slurm enforces CPUs and memory in the inherited allocation cgroup."""
    limits = settings.get("limits", {})
    require(
        isinstance(limits, dict)
        and limits.keys() <= {"tmpfs", "pids", "cpus", "memory"},
        "invalid container limits",
    )
    options = ["--read-only"]
    if settings.get("runtime") == "podman":
        options.append("--read-only-tmpfs=false")

    def size(key):
        value = limits[key]
        require(
            isinstance(value, str) and re.fullmatch("[1-9][0-9]*[kmgKMG]", value),
            f"invalid {key} limit",
        )
        return value

    # Nothing is limited unless the settings say so. The runtime then sizes the
    # temporary filesystem itself, by default to half of the host memory.
    bound = f",size={size('tmpfs')}" if "tmpfs" in limits else ""
    options.append(f"--tmpfs=/tmp:rw,exec,nosuid,nodev{bound},mode=1777")
    if batch:
        require(limits.keys() <= {"tmpfs"}, "use scheduler limits for batch jobs")
        return options
    for key, flag in (("cpus", "--cpus"), ("pids", "--pids-limit")):
        if key in limits:
            require(
                type(limits[key]) is int and limits[key] > 0,
                "invalid CPU or process limit",
            )
            options.append(f"{flag}={limits[key]}")
    if "memory" in limits:
        memory = size("memory")
        options += [f"--memory={memory}", f"--memory-swap={memory}"]
    return options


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
    require(
        isinstance(models, dict)
        and all(
            isinstance(path, str) and Path(path).is_absolute() and ":" not in path
            for pair in models.items()
            for path in pair
        ),
        "invalid model_mounts",
    )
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
        "/code/simopus-collection-daemon",
        "site",
        role,
        "/builder/builder.json",
    ]
    with managed(cmd):
        subprocess.run(cmd, check=True, timeout=timeout - 35)


def stop_process(proc, *, group=False):
    """Give the sandbox time to remove its container before forcing the group down."""
    if proc.poll() is not None:
        return
    with suppress(ProcessLookupError):
        if group:
            os.killpg(proc.pid, signal.SIGTERM)
        else:
            proc.terminate()
    try:
        proc.wait(timeout=1 if group else 35)
    except subprocess.TimeoutExpired:
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def bounded_run(cmd, *, timeout, tail_size, reply=None, limit=0, **options):
    """Stream a bounded binary reply to disk and keep a fixed diagnostic tail."""
    deadline = time.monotonic() + timeout
    tail = bytearray()
    stderr = subprocess.PIPE if reply is not None else subprocess.STDOUT
    with (
        subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=stderr,
            start_new_session=True,
            **options,
        ) as proc,
        selectors.DefaultSelector() as streams,
    ):
        try:
            streams.register(proc.stdout, selectors.EVENT_READ, reply)
            if proc.stderr:
                streams.register(proc.stderr, selectors.EVENT_READ)
            while streams.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not (events := streams.select(remaining)):
                    raise subprocess.TimeoutExpired(cmd, timeout)
                for key, _ in events:
                    block = os.read(key.fd, 65536)
                    if not block:
                        streams.unregister(key.fileobj)
                    elif key.data is None:
                        tail.extend(block)
                        del tail[:-tail_size]
                    else:
                        limit -= len(block)
                        # Drain excess bytes until the sandbox has removed its container.
                        if limit >= 0:
                            key.data.write(block)
            code = proc.wait(timeout=max(0, deadline - time.monotonic()))
            if limit < 0:
                raise ValueError("isolated reply exceeds size limit")
            return code, bytes(tail)
        finally:
            stop_process(proc)
