#!/usr/bin/env -S python3.12 -IB
"""Install the reviewed daemon and provision its GitHub runners as user services."""

import argparse
import fcntl
import hashlib
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import tomllib
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent
sys.path.insert(0, str(SOURCE))
from daemon import client, config, deployment  # noqa: E402
from shared.common import digest, encode, read, require  # noqa: E402
from host import runner  # noqa: E402

VERSION = "2.339.1"
ARCHIVE = f"https://github.com/actions/runner/releases/download/v{VERSION}/actions-runner-linux-x64-{VERSION}.tar.gz"
CHECKSUM = "54f810059f43463d2caf9d57fec2fc04fab8f57fd207c6d77be57ff7f07ba11f"
BASE = ".local/share/collection-daemon"
DAEMON = "collection-daemon.service"
TEMPLATE = "collection-runner@.service"
MARKER = "# Managed by the SimOpus collection installer\n"


def count(value):
    if not re.fullmatch(r"0|[1-9][0-9]*", value):
        raise argparse.ArgumentTypeError("expected a non-negative integer")
    return int(value)


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", required=True, type=Path, help="private daemon.json"
    )
    parser.add_argument(
        "--wait-runners",
        type=count,
        default=10,
        help="collection-wait listeners (default 10)",
    )
    parser.add_argument(
        "--short-runners",
        type=count,
        default=1,
        help="collection-short listeners (default 1)",
    )
    parser.add_argument(
        "--token-file",
        type=Path,
        help="private runner registration token file, otherwise use gh when needed",
    )
    return parser.parse_args(argv)


def instances(args):
    return [
        f"collection-{pool}-{number}"
        for pool, total in [("wait", args.wait_runners), ("short", args.short_runners)]
        for number in range(1, total + 1)
    ]


def private(path):
    info = path.lstat()
    require(
        info.st_uid == os.getuid()
        and not info.st_mode & 0o077
        and not path.is_symlink()
        and (path.is_file() or path.is_dir()),
        f"expected a private, owned path: {path}",
    )


def write(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(data)
    Path(stream.name).replace(path)


def switch(link, target):
    with tempfile.TemporaryDirectory(dir=link.parent) as tmp:
        candidate = Path(tmp) / "new"
        candidate.symlink_to(target)
        candidate.replace(link)


def identifier(value):
    return hashlib.sha256(encode(value)).hexdigest()


def unpack_runner(dest):
    archive = dest / "runner.tgz"
    with (
        urllib.request.urlopen(ARCHIVE, timeout=120) as response,
        archive.open("xb") as out,
    ):
        shutil.copyfileobj(response, out)
    require(digest(archive) == CHECKSUM, "GitHub runner archive checksum mismatch")
    with tarfile.open(archive) as package:
        package.extractall(dest / "dist", filter="data")
    archive.unlink()


def prepare_runtime(root, cfg):
    project = tomllib.loads((SOURCE.parents[2] / "pyproject.toml").read_text())
    dependencies = [
        *project["project"]["dependencies"],
        *project["build-system"]["requires"],
        "uv==0.13.6",
    ]
    paths = sorted(
        {
            path
            for site in cfg["sites"].values()
            for path in site.get("model_mounts", {})
        }
    )
    builder = {"root": "/tmp/work", "inputs": {"models": paths}}
    key = identifier([runner.IMAGE, CHECKSUM, dependencies, builder])
    runtime = root / "runtimes" / key
    if runtime.is_dir():
        return runtime
    runtime.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=runtime.parent) as tmp:
        stage = Path(tmp) / "runtime"
        stage.mkdir()
        unpack_runner(stage)
        environment = stage / "environment"
        environment.mkdir()
        # Only installation has network access. Planning and merging stay offline.
        subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--pull=missing",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                f"--user={os.getuid()}:{os.getgid()}",
                "-e",
                "HOME=/tmp",
                "--mount",
                f"type=bind,src={environment},dst=/builder",
                runner.IMAGE,
                "bash",
                "-ec",
                'python3 -m venv /builder && /builder/bin/python -m pip install --no-cache-dir "$@"',
                "setup",
                *dependencies,
            ],
            check=True,
        )
        (environment / "builder.json").write_bytes(encode(builder))
        stage.rename(runtime)
    return runtime


def prepare_release(root, cfg, runtime):
    releases = root / "releases"
    releases.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=releases) as tmp:
        stage = Path(tmp) / "release"
        code = stage / "code"
        code.mkdir(parents=True)
        for folder in ("daemon", "shared", "agent"):
            for path in (SOURCE / folder).rglob("*"):
                if path.suffix == ".py" or path.name == "LICENSE.Apache-2.0":
                    dest = code / path.relative_to(SOURCE)
                    dest.parent.mkdir(exist_ok=True, parents=True)
                    shutil.copyfile(path, dest)
        for filename in (
            "collection-daemon",
            "collection-agent",
            "collection-worker.sh",
            "allocated-devices.py",
        ):
            shutil.copy2(SOURCE / filename, code / filename)
        (stage / "host").mkdir()
        for filename in ("worker.py", "runner.py"):
            shutil.copy2(HERE / filename, stage / "host" / filename)
        (stage / "runtime").symlink_to(runtime)
        if "isolation" not in cfg:
            sandbox = root / "current/sandbox.json"
            cfg["isolation"] = {
                role: [
                    str(root / "current/code/collection-daemon"),
                    "sandbox",
                    str(sandbox),
                    role,
                ]
                for role in ("builder", "merger")
            }
            (stage / "sandbox.json").write_bytes(
                encode(
                    {"image": runner.IMAGE, "environment": str(runtime / "environment")}
                )
            )
        (stage / "daemon.json").write_bytes(encode(cfg))
        config.load(stage / "daemon.json")
        files = {
            str(p.relative_to(stage)): [digest(p), p.stat().st_mode & 0o111]
            for p in stage.rglob("*")
            if p.is_file()
        }
        release = releases / identifier([files, str(runtime)])
        if not release.exists():
            stage.rename(release)
    return release


def units():
    prefix = f"%h/{BASE}/current"
    return {
        DAEMON: MARKER
        + f"""[Unit]
Description=SimOpus collection daemon
After=network.target

[Service]
ExecStart=/usr/bin/env python3.12 -IB {prefix}/code/collection-daemon serve --config {prefix}/daemon.json
Restart=on-failure
RestartSec=5
UMask=0077

[Install]
WantedBy=default.target
""",
        TEMPLATE: MARKER
        + f"""[Unit]
Description=SimOpus Actions runner %i
After={DAEMON}
Wants={DAEMON}
ConditionPathExists=%h/{BASE}/enabled/%i

[Service]
Type=notify
ExecStart=/usr/bin/env python3.12 -IB {prefix}/host/runner.py %i
TimeoutStartSec=180
Restart=always
RestartSec=5
KillMode=mixed
UMask=0077

[Install]
WantedBy=default.target
""",
    }


def systemctl(*args):
    subprocess.run(["systemctl", "--user", *args], check=True)


def ensure_linger():
    """Keep this account's services alive after logout and start them at boot."""
    user = str(os.getuid())
    show = ["loginctl", "show-user", user, "--property=Linger", "--value"]
    if subprocess.check_output(show, timeout=15).strip() == b"yes":
        return
    result = subprocess.run(
        ["loginctl", "--no-ask-password", "enable-linger", user], timeout=15
    )
    require(
        result.returncode == 0
        and subprocess.check_output(show, timeout=15).strip() == b"yes",
        f"ask the host administrator to run loginctl enable-linger {user}",
    )


def registration_token(path, repository):
    if path:
        private(path)
        value = path.read_bytes().strip()
    else:
        value = subprocess.check_output(
            [
                "gh",
                "api",
                "--hostname",
                "github.com",
                "--method",
                "POST",
                f"repos/{repository}/actions/runners/registration-token",
                "--jq",
                ".token",
            ],
            timeout=45,
        ).strip()
    require(
        value and len(value) <= 4096 and len(value.splitlines()) == 1,
        "invalid registration token",
    )
    return value


def enroll(root, release, names, repository, token_file):
    url = "https://github.com/" + repository
    token = None
    for name in names:
        path = root / "registrations" / (name + ".tar")
        if path.exists():
            private(path)
            runner.metadata(path.read_bytes(), name, url)
            continue
        if token is None:
            token = registration_token(token_file, repository)
        print(f"Registering {name}", flush=True)
        write(path, runner.register(release, name, url, token))


def unit(name):
    return TEMPLATE.replace("@", "@" + name)


def preflight(root, cfg):
    """Reject collisions before downloading a runtime or registering any runners."""
    folder = Path.home() / ".config/systemd/user"
    for name in units():
        path = folder / name
        require(
            not path.is_symlink()
            and (not path.exists() or path.read_text().startswith(MARKER)),
            f"refusing to replace an unmanaged service: {name}",
        )
    current = root / "current"
    previous = {}
    if current.is_symlink() or current.exists():
        require(
            current.is_symlink() and current.resolve().parent == root / "releases",
            "refusing to replace an unmanaged release",
        )
        previous = read(current / "daemon.json")
        require(previous["source_id"] == cfg["source_id"], "repository changed")
    path = Path(cfg["socket"])
    require(
        not path.is_symlink()
        and set(path.parent.iterdir()) <= {path}
        and (
            not path.exists()
            or (path.is_socket() and previous.get("socket") == str(path))
        ),
        "use a dedicated, unoccupied daemon socket directory",
    )
    for entry in (root / "enabled").iterdir():
        require(runner.INSTANCE.fullmatch(entry.name), "invalid runner marker")


def start_daemon(release, changed):
    systemctl("restart" if changed else "start", DAEMON)
    path = read(release / "daemon.json")["socket"]
    deadline = time.monotonic() + 30
    while True:
        try:
            client.call(path, {"op": "sites"}, timeout=2)
            break
        except client.Unreachable:
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    "daemon did not answer. Inspect journalctl --user -u collection-daemon"
                )
            time.sleep(0.25)
    systemctl("is-active", "--quiet", DAEMON)
    runner.probe(release)


def start(root, release, names):
    folder = Path.home() / ".config/systemd/user"
    folder.mkdir(parents=True, exist_ok=True)
    current = root / "current"
    previous = current.resolve() if current.is_symlink() else None
    changed = previous != release
    for name, content in units().items():
        path = folder / name
        if not path.exists() or path.read_text() != content:
            write(path, content.encode())
            changed = True
    systemctl("daemon-reload")
    systemctl("enable", DAEMON)
    if changed:
        switch(current, release)
    try:
        start_daemon(release, changed)
    except (
        OSError,
        ValueError,
        RuntimeError,
        subprocess.SubprocessError,
        client.Refused,
    ):
        if previous and previous != release:
            switch(current, previous)
            start_daemon(previous, True)
        raise

    # Keep active listeners. Each --once process exits after its current job.
    enabled = root / "enabled"
    for old in sorted(enabled.iterdir()):
        if old.name in names:
            continue
        old.unlink()
        systemctl("disable", unit(old.name))
        # An idle listener exits now. A busy listener drains its single job.
        if (
            subprocess.run(
                ["systemctl", "--user", "is-active", "--quiet", unit(old.name)]
            ).returncode
            == 0
        ):
            systemctl("kill", "--kill-who=main", "--signal=SIGUSR1", unit(old.name))
    if names:
        for name in names:
            (enabled / name).touch()
        systemctl("enable", "--now", *(unit(name) for name in names))
        for name in names:
            systemctl("is-active", "--quiet", unit(name))


def install(args):
    require(
        os.getuid() != 0 and sys.platform == "linux" and platform.machine() == "x86_64",
        "run as a non-root Linux x86-64 service account",
    )
    private(args.config)
    root = Path.home() / BASE
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    private(root)
    with (root / "install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg = read(args.config)
        require(isinstance(cfg, dict), "expected a JSON object")
        cfg.setdefault("data", str(root / "data"))
        cfg.setdefault("socket", str(root / "run/daemon.sock"))
        with tempfile.NamedTemporaryFile(dir=root) as stream:
            stream.write(encode(cfg))
            stream.flush()
            config.load(stream.name)
        for site in cfg["sites"].values():
            deployment.check_policy(site)
            require(site["backend"] in ("slurm", "direct"), "unsupported site backend")
        repository = cfg["source_id"]
        require(
            re.fullmatch(r"[\w.-]+/[\w.-]+", repository) and ".." not in repository,
            "use owner/repository as source_id",
        )
        for folder in (
            root / "registrations",
            root / "enabled",
            Path(cfg["socket"]).parent,
        ):
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            private(folder)
        require(len(os.fsencode(cfg["socket"])) < 108, "Unix socket path too long")
        preflight(root, cfg)
        for executable in (
            "systemctl",
            "loginctl",
            "docker",
            "python3.12",
            "ssh",
            "git",
        ):
            require(shutil.which(executable), f"missing {executable}")
        systemctl("show", "--property=Version")
        ensure_linger()
        runtime = prepare_runtime(root, cfg)
        release = prepare_release(root, cfg, runtime)
        names = instances(args)
        enroll(root, release, names, repository, args.token_file)
        start(root, release, names)
        print(
            f"Ready: {args.wait_runners} collection-wait, {args.short_runners} collection-short"
        )
        print("Client:", root / "current/code/collection-daemon")
        print("Socket:", cfg["socket"])


if __name__ == "__main__":
    os.umask(0o077)
    try:
        install(arguments(sys.argv[1:]))
    except (
        ValueError,
        KeyError,
        OSError,
        RuntimeError,
        client.Refused,
        subprocess.SubprocessError,
        tarfile.TarError,
    ) as error:
        sys.exit(f"Collection installation failed: {error}")
