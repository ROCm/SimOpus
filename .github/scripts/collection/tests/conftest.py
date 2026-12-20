import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import urllib.request
import uuid
from pathlib import Path

import offline
import pytest
from agent import worker
from agent.worker import execute
from shared.bundle import describe_bundle, inspect_bundle, inventory
from shared.common import digest, publish, read, require

offline.enable()
OFFLINE = Path(__file__).with_name("offline.py")


@pytest.fixture(autouse=True)
def offline_commands(tmp_path, monkeypatch):
    """Fail on an incomplete test double, even on a configured submit host."""
    blocked = tmp_path / "offline-bin"
    blocked.mkdir()
    calls = blocked / "unexpected"
    for name in (
        "ssh",
        "scp",
        "squeue",
        "sacct",
        "scontrol",
        "scancel",
        "sbatch",
        "srun",
        "salloc",
        "podman",
        "docker",
        "systemctl",
        "loginctl",
        "gh",
    ):
        command = blocked / name
        command.write_text(
            '#!/bin/sh\necho "${0##*/}" >> "${0%/*}/unexpected"\nexit 97\n'
        )
        command.chmod(0o700)
    monkeypatch.setenv("PATH", str(blocked) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_TERMINAL_PROMPT", "0")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("UV_OFFLINE", "1")
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)

    def offline(*args, **kwargs):
        pytest.fail("unexpected HTTP request")

    monkeypatch.setattr(urllib.request, "urlopen", offline)
    yield
    if calls.exists():
        pytest.fail("unexpected external command " + calls.read_text())


@pytest.fixture
def sock():
    """A path short enough for a Unix socket, whatever the test is called."""
    with tempfile.TemporaryDirectory(prefix="scd-") as folder:
        yield str(Path(folder) / "daemon.sock")


def git(root, *args):
    return subprocess.check_output(
        [
            "git",
            "-C",
            root,
            "-c",
            "user.name=test",
            "-c",
            "user.email=",
            *args,
        ],
        text=True,
    ).strip()


def commit(root, value):
    (root / "file").write_text(value)
    git(root, "add", "file")
    git(root, "commit", "-qm", value)
    return git(root, "rev-parse", "HEAD")


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    source = tmp_path / "source"
    source.mkdir()
    git(source, "init", "-q", "-b", "main")
    rev = commit(source, "base")
    git(source, "tag", "-a", "v1", "-m", "tag")
    git(source, "checkout", "-qb", "dev")
    head = commit(source, "dev1")
    git(source, "branch", "other")
    commit(source, "dev2")
    git(source, "checkout", "-q", "other")
    other = commit(source, "other")
    site = dict(
        root=str(tmp_path / "site"),
        scratch=str(tmp_path / "scratch"),
        backend="manual",
        gpu="mi355x",
        nodes=["node1", "node2"],
    )
    cfg = dict(
        source=str(source),
        source_id="authorized",
        sites={"test": site},
    )
    for sha in (rev, head):
        fake_bundle(Path(site["root"]) / "builds" / sha / "tiny", sha)
    return cfg, site, rev, head, other


def fake_bundle(root, revision):
    root.mkdir(parents=True)
    with sqlite3.connect(root / "perfdb.sqlite") as db:
        db.executescript("""
        create table invocation(invocation_id integer,source_revision text,image text,"plan" text);
        create table stack(stack_id integer, framework_build text);
        create table run(run_id integer,status text,gpu text,stack_id integer,invocation_id integer,ended_at text);
        create table gemm(run_id integer,latency real);
        """)
    (root / "job.yaml").write_text("job")
    (root / "lib").mkdir()
    (root / "lib/simopus.py").write_text(
        """
import os,sys,json,sqlite3
from pathlib import Path
assert sys.argv[1:4]==["collector","--run","--config"]
root=Path(sys.argv[sys.argv.index("--perfdb-dir")+1])
image=sys.argv[sys.argv.index("--image")+1] if "--image" in sys.argv else None
assert Path(sys.argv[4]).read_text()=="job"
plan=dict(source={"job":"job"},runs=[{}])
with sqlite3.connect(root/"perfdb.sqlite") as db:
 db.execute("insert into invocation values(1,?,?,?)",("""
        + repr(revision)
        + """,image,json.dumps(plan)))
 db.execute("insert into stack values(1,'0.5.22')")
 db.execute("insert into run values(1,'completed','mi355x',1,1,'2026')")
 db.execute("insert into gemm values(1,1.)")
print(json.dumps(dict(status="collection_complete",invocation_id=1,runs=[dict(run_id=1,status="completed")])))
"""
    )
    (root / "bridge.py").write_text(
        "import sqlite3,sys\nassert sqlite3.connect(sys.argv[2]+'/perfdb.sqlite').execute('select count(*) from gemm').fetchone()==(1,)"
    )
    spec = dict(
        kind="config", input="job.yaml", gpus=1, digest=digest(root / "job.yaml")
    )
    publish(
        root / "bundle.json",
        dict(
            revision=revision,
            parts={"gemm": spec},
            gpu="mi355x",
            framework="0.5.22",
            image=None,
            files=inventory(root),
        ),
    )


@pytest.fixture
def station(lab, tmp_path):
    """A Daemon over the lab's manual site. Tests step its rounds by hand."""
    from daemon import config
    from daemon.daemon import Daemon

    cfg, site, rev, head, _ = lab
    settings = dict(
        data=str(tmp_path / "daemon"),
        socket=str(tmp_path / "daemon.sock"),
        source=cfg["source"],
        source_id="authorized",
        default_site="test",
        sites={"test": dict(site)},
        interval=1,
    )
    path = tmp_path / "daemon.json"

    def start(**changes):
        path.write_text(json.dumps(settings | changes))
        return Daemon(config.load(path))

    return start, site, rev, head


def executable(path, body):
    if path.name in ("docker", "podman"):
        body = 'case " $* " in *" rm --force "*) exit 0;; esac\n' + body
    path.write_text("#!/bin/sh\nset -eu\n" + body + "\n")
    path.chmod(0o700)


def gateway(cfg, site, tmp_path, monkeypatch, ssh):
    settings = tmp_path / "site.json"
    settings.write_text(json.dumps(site))
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    if ssh:
        executable(
            tmp_path / "ssh",
            f"exec {sys.executable} {OFFLINE} agent serve {settings}",
        )
        cfg["sites"]["test"] = dict(
            ssh="gateway",
            backend=site["backend"],
            root=site["root"],
            nodes=site["nodes"],
        )


def local(bundle, part, scratch, output):
    meta = inspect_bundle(bundle)
    require(not output.exists(), "choose a new destination")
    intent = dict(
        part=part,
        attempt=uuid.uuid4().hex,
        bundle=digest(bundle / "bundle.json"),
        revision=meta["revision"],
        models=meta.get("models", {}),
        spec=meta["parts"][part],
    )
    output.mkdir(parents=True)

    publish(output / "intent.json", intent)
    # Whoever runs a bundle by hand names its models where they are.
    here = {path: path for path in meta.get("model_paths", {}).values()}
    return execute(
        bundle, scratch, output, intent, site={"backend": "manual"}, mounts=here
    )


def staged(lab, part="gemm", **fields):
    """An attempt for the staged profile, as a controller records and sends it."""
    _, site, revision, *_ = lab
    meta = describe_bundle(Path(site["root"]) / "builds" / revision / "tiny")
    request = dict(
        id="r",
        revision=revision,
        profile="tiny",
        bundle=meta["bundle"],
        site="test",
        models=meta["models"],
        part=part,
        spec=meta["parts"][part],
        execution="e" * 32,
        attempt="b" * 32,
        node="node1",
        submitted="2026-01-01T00:00:00",
    )
    return request | fields


FIXTURE_IMAGE = "fixture@sha256:" + "a" * 64


def container_site(site):
    """Give the lab's native scheduler a pinned image for each synthetic bundle."""
    site["images"] = [FIXTURE_IMAGE]
    site["devices"] = ["/dev/kfd", "/dev/dri/renderD128"]
    for bundle in Path(site["root"]).glob("builds/*/tiny/bundle.json"):
        meta = json.loads(bundle.read_text())
        meta["image"] = FIXTURE_IMAGE
        bundle.write_text(json.dumps(meta))
    return site


def fake_runtime(folder, monkeypatch):
    """Run only the lab fixture from the two mounts that the worker supplied."""
    monkeypatch.setenv("SIMOPUS_COLLECTION_DEVICES", "/dev/kfd,/dev/dri/renderD128")
    monkeypatch.setenv("PATH", str(folder) + os.pathsep + os.environ["PATH"])
    executable(
        folder / "podman",
        f"""exec {sys.executable} -I - "$@" <<'RUNTIME'
import os,sys
args=sys.argv[1:]
mounts=[args[i+1].split(':') for i,x in enumerate(args) if x=='-v']
index=args.index('--entrypoint')
assert args[index+2]=={FIXTURE_IMAGE!r}
payload=args[index+3:]
for src,dest,mode in mounts:
    if dest=='/collection-agent/bundle':
        os.environ['PYTHONPATH']=src+'/lib'
    payload=[arg.replace(dest,src) for arg in payload]
os.execv(sys.executable,[sys.executable,*payload])
RUNTIME""",
    )


def cpu_samples(monkeypatch, *timings):
    """Stub samples in the pinned CLI subprocess without changing the bundle.

    Explicit timings exercise individual launches. Split jobs use one millisecond
    per sample and expose the number of devices requested by each part.
    """
    original = worker.collect
    values = iter(timings)

    def fixture(cmd, env, work, dest, direct):
        # The command is validated before scratch exists. Install the fixture
        # only when the worker is ready to launch the actual Collector CLI.
        bundle = Path(env["PYTHONPATH"]).parent
        shutil.copyfile(
            Path(__file__).with_name("cpu_fixture.py"), work / "sitecustomize.py"
        )
        env["PYTHONPATH"] += os.pathsep + str(work)
        if not timings:
            gpus = read(dest / "intent.json")["spec"]["gpus"]
            env["SIMOPUS_COLLECTION_TEST_DEVICES"] = str(max(1, gpus))
        env["SIMOPUS_COLLECTION_TEST_SAMPLE_MS"] = str(next(values)) if timings else "1"
        env["SIMOPUS_COLLECTION_TEST_FRAMEWORK"] = read(bundle / "bundle.json")[
            "framework"
        ]
        return original(cmd, env, work, dest, direct)

    monkeypatch.setattr(worker, "collect", fixture)


def prepare(source, output, **options):
    """Run wheel integration tests through the same source capture as admission."""
    from daemon import build

    with tempfile.TemporaryDirectory() as tmp:
        mirror = Path(tmp) / "git"
        git(tmp, "init", "-q", "--bare", mirror)
        git(mirror, "fetch", "-q", source, "HEAD:refs/heads/main")
        pack = Path(tmp) / "source.pack"
        record = build.resolve_source(mirror, "main", capture=pack)
        return build.prepare(
            pack, output, captured=dict(record, recipe="a" * 64), **options
        )
