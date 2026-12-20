"""One GitHub registration, an isolated listener and a clean container per job."""

import io
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tarfile
import uuid
from contextlib import ExitStack, contextmanager
from pathlib import Path

# The full Bookworm image includes Git, ICU and the .NET native dependencies.
IMAGE = "docker.io/library/python:3.12-bookworm@sha256:b22e52bebdec5808415a214c52d9d46018095cdd48f998fb547ff481e5c8bbba"
INSTANCE = re.compile(r"(collection-(?:wait|short))-[1-9][0-9]*")
FILES = (".runner", ".credentials", ".credentials_rsaparams")
START = 'set -euo pipefail; umask 077; mkdir -p "$HOME"; '
REGISTER = (
    START
    + """
IFS= read -r ACTIONS_RUNNER_INPUT_TOKEN
export ACTIONS_RUNNER_INPUT_TOKEN
./config.sh --unattended --url "$1" --name "$2" --labels "$3" --no-default-labels \
    --disableupdate --work _work >"$HOME/registration.log" 2>&1 || {
    if grep -Fq 'A runner exists with the same name' "$HOME/registration.log"; then
        echo 'Runner name already exists. Check its owner in GitHub Actions settings.' >&2
    else
        echo 'Registration failed. Check the token, repository access and connectivity.' >&2
    fi
    exit 1
}
unset ACTIONS_RUNNER_INPUT_TOKEN
tar -cf - .runner .credentials .credentials_rsaparams
"""
)
LISTEN = (
    START
    + """
tar -xf -
exec </dev/null
exec ./bin/Runner.Listener run --once
"""
)
JOB = (
    START
    + """
cat > .runner
exec </dev/null
test -S "$SIMOPUS_COLLECTION_SOCKET"
exec python3 -IB /worker.py job
"""
)


def metadata(data, instance, repository):
    """Only non-secret runner metadata may enter the job container."""
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as archive:
        if sorted(archive.getnames()) != sorted(FILES):
            raise ValueError("invalid registration files")
        for entry in archive:
            if not entry.isfile() or not 0 < entry.size <= 65536:
                raise ValueError("invalid registration entry")
            document = archive.extractfile(entry).read()
            record = json.loads(document)
            if not isinstance(record, dict) or not record:
                raise ValueError("empty registration")
            if entry.name == ".runner":
                if (
                    record["agentName"] != instance
                    or record["gitHubUrl"].rstrip("/").lower() != repository.lower()
                ):
                    raise ValueError(
                        "registration belongs to another runner or repository"
                    )
                public = document
    return public


def container(release, name, *, listener=None, worker=False):
    uid, gid = os.getuid(), os.getgid()
    runtime = (release / "runtime").resolve()
    cmd = [
        "docker",
        "run",
        "--rm",
        "--init",
        "--pull=missing",
        "-i",
        "--name",
        name,
        "--log-driver=none",
        "--read-only",
        "--network=" + ("container:" + listener if listener else "bridge"),
        f"--user={uid}:{gid}",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pids-limit=512",
        "--cpus=3",
        "--memory=6g",
        f"--tmpfs=/runner:rw,exec,nosuid,nodev,size=4g,uid={uid},gid={gid},mode=0700",
        "--tmpfs=/tmp:rw,exec,nosuid,nodev,size=1g,mode=1777",
        "-w",
        "/runner",
        "--entrypoint",
        "/bin/bash",
        "-e",
        "HOME=/tmp/home",
        "-e",
        "DOTNET_EnableDiagnostics=0",
        "-e",
        "LC_ALL=C.UTF-8",
    ]

    def mount(source, target):
        cmd.extend(["--mount", f"type=bind,src={source},dst={target},readonly"])

    for part in ("bin", "externals", "config.sh", "env.sh"):
        mount(runtime / "dist" / part, "/runner/" + part)
    bridge = release / "host/worker.py"
    if worker:
        # A dedicated socket directory survives replacement of the socket inode.
        cfg = json.loads((release / "daemon.json").read_bytes())
        path = Path(cfg["socket"])
        if not path.is_socket() or set(path.parent.iterdir()) != {path}:
            raise ValueError("use a dedicated directory for the daemon socket")
        mount(path.parent, "/ipc")
        mount(release / "code", "/client")
        mount(runtime / "environment", "/builder")
        mount(bridge, "/worker.py")
        cmd += [
            "-e",
            f"SIMOPUS_COLLECTION_SOCKET=/ipc/{path.name}",
            "-e",
            "PATH=/client:/builder/bin:/usr/local/bin:/usr/bin:/bin",
        ]
    else:
        # Only the listener sees this entry point. The worker runs the original.
        mount(bridge, "/runner/bin/Runner.Worker")
    return [*cmd, IMAGE, "-c"]


@contextmanager
def disposable(release, instance, **options):
    name = f"simopus-{instance}-{uuid.uuid4().hex}"
    cmd = container(release, name, **options)
    try:
        yield name, cmd
    finally:
        # Remove only the container created by this invocation, even on SIGTERM.
        subprocess.run(
            ["docker", "rm", "--force", name],
            timeout=30,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            check=True,
        )


def register(release, instance, repository, token):
    label = INSTANCE.fullmatch(instance)[1]
    with disposable(release, instance) as (_, cmd):
        data = subprocess.check_output(
            [*cmd, REGISTER, "register", repository, instance, label],
            input=token + b"\n",
            timeout=120,
        )
    metadata(data, instance, repository)
    return data


def probe(release):
    with disposable(release, "probe", worker=True) as (_, cmd):
        subprocess.run(
            [
                *cmd,
                START
                + """
test ! -e /dev/kfd
test ! -e /var/run/docker.sock
./bin/Runner.Listener --version
./externals/node24/bin/node --version
git --version
python3 -c 'import packaging, pydantic_settings, sqlalchemy, yaml'
collection-daemon sites --json >/dev/null
""",
            ],
            check=True,
            timeout=60,
        )


@contextmanager
def process(cmd, data, *, output=subprocess.DEVNULL):
    with subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=output, stderr=subprocess.STDOUT
    ) as proc:
        try:
            proc.stdin.write(data)
            proc.stdin.close()
            yield proc
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()


def ready():
    address = os.environ["NOTIFY_SOCKET"]
    if address.startswith("@"):
        address = "\0" + address[1:]
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as channel:
        channel.sendto(b"READY=1", address)


def listen(release, instance):
    if not INSTANCE.fullmatch(instance):
        raise ValueError("invalid runner instance")
    root = release.parents[1]
    data = (root / "registrations" / (instance + ".tar")).read_bytes()
    repository = json.loads((release / "daemon.json").read_bytes())["source_id"]
    public = metadata(data, instance, "https://github.com/" + repository)
    busy = False

    def stop(signum, _frame):
        # A pool reduction drains the current job. --once exits after it finishes.
        if signum != signal.SIGUSR1 or not busy:
            raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGUSR1, stop)
    with ExitStack() as stack:
        name, command = stack.enter_context(disposable(release, instance))
        listener = stack.enter_context(
            process([*command, LISTEN], data, output=subprocess.PIPE)
        )
        for line in listener.stdout:
            if b"Listening for Jobs" in line:
                ready()
            if b"Running job:" in line and not busy:
                busy = True
                # A listener can span a daemon upgrade. New jobs need the active
                # client and socket, while its predecessor's job stays untouched.
                active = (root / "current").resolve(strict=True)
                _, command = stack.enter_context(
                    disposable(active, instance, listener=name, worker=True)
                )
                stack.enter_context(process([*command, JOB], public))
                print("Started isolated job", flush=True)
        if listener.wait() or not busy:
            raise SystemExit(
                "GitHub listener disconnected. Check registration and connectivity."
            )


if __name__ == "__main__":
    listen(Path(__file__).resolve().parents[1], sys.argv[1])
