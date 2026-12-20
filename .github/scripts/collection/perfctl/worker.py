"""One isolated allocation. The scheduler never needs the controller to finish."""

import errno
import io
import json
import os
import re
import shutil
import sqlite3
import stat
import subprocess
import tempfile
import time
from contextlib import closing, contextmanager
from pathlib import Path

from .batch import cpu_set, host_cpu_count, rocm_device_count
from .build import IMAGE, environment, inspect_bundle
from .common import (
    InvalidReceipt,
    has_receipt,
    digest,
    name,
    open_regular,
    publish,
    read,
    require,
    stop_process,
    sync,
)
from .containers import bounded_run, managed, resource_limits, run_options
from .delivery import MAX_DATABASE, MAX_INPUT
from .models import (
    approved,
    fingerprint,
    inputs,
    mount,
    prepare_weights,
    report_cache,
    verify_models,
)

LOG_LIMIT = 1 << 20
VERIFY_TIMEOUT = 120
RUNTIMES = ("podman", "docker")
CONTAINER_ROOT = Path("/perfctl/bundle")
CONTAINER_WORK = Path("/perfctl/work")
HOST_BOUND = ".perfctl-host-bound"
ENGINE_ENV_VALUES = {
    "AITER_JIT_DIR": {"/tmp/pc/c/aiter"},
    "SGLANG_SET_CPU_AFFINITY": {"0"},
    "GLOO_SOCKET_IFNAME": {"lo"},
    "NCCL_SOCKET_IFNAME": {"lo"},
    "MAX_JOBS": {str(n) for n in range(1, 33)},
}

# Run before sitecustomize or any code from the mounted wheel. A private
# cgroup namespace exposes the process's cgroup at the root of its v2 mount.
CHECK_CGROUP = """\
import os, sys
try:
    group = os.stat("/sys/fs/cgroup")
    if f"{group.st_dev}:{group.st_ino}" != sys.argv[1]:
        raise ValueError("container left the Slurm allocation")
    if sys.argv[2] == "--host-binding":
        cpus, node, marker = sys.argv[3:6]
        if os.sched_getaffinity(0) != set(map(int, cpus.split(","))):
            raise ValueError("container changed host CPU affinity")
        # Mems_allowed_list alone does not establish a binding policy.
        with open("/proc/self/numa_maps", "rb") as maps:
            policies = {line.split()[1] for line in maps}
        if policies != {b"bind:" + node.encode()}:
            raise ValueError("container lost host NUMA binding")
        with open(marker, "x"):
            pass
        del sys.argv[2:6]
except (AttributeError, IndexError, OSError, ValueError) as error:
    print(error, file=sys.stderr)
    sys.exit(125)
os.execv(sys.executable, [sys.executable, *sys.argv[2:]])
"""


def slurm_cgroup():
    """Identify the worker's actual Slurm cgroup, independent of namespace paths."""
    job = os.environ.get("SLURM_JOB_ID", "")
    try:
        entry = Path("/proc/self/cgroup").read_text().strip()
        path = Path(entry.removeprefix("0::"))
        require(
            job.isdecimal()
            and entry.startswith("0::/")
            and "\n" not in entry
            and ".." not in path.parts
            and f"job_{job}" in path.parts,
            "missing Slurm job cgroup",
        )
        group = (Path("/sys/fs/cgroup") / path.relative_to("/")).stat()
    except OSError as error:
        raise ValueError("cannot identify Slurm job cgroup") from error
    return f"{group.st_dev}:{group.st_ino}"


def host_limits():
    try:
        allowed = re.findall(
            r"^Mems_allowed_list:[ \t]*(.*)$",
            Path("/proc/self/status").read_text(),
            re.MULTILINE,
        )
        require(len(allowed) == 1, "missing or ambiguous host memory nodes")
        return os.sched_getaffinity(0), cpu_set(allowed[0])
    except (AttributeError, OSError) as error:
        raise ValueError("cannot verify host CPU/NUMA placement") from error


def node_cpus(node):
    try:
        local = Path(f"/sys/devices/system/node/node{node}/cpulist").read_text().strip()
    except OSError as error:
        raise ValueError("cannot verify host NUMA topology") from error
    # A memory-only node can have an empty CPU list.
    return cpu_set(local) if local else set()


def host_placement(site, image):
    if "host_cpu_count" not in site:
        return dict(cpus=site.get("host_cpus"), numa=site.get("host_numa"))
    require(image, "host_cpu_count requires an image")
    count = host_cpu_count(site)
    affinity, nodes = host_limits()
    for node in sorted(nodes):
        cpus = sorted(affinity & node_cpus(node))
        if len(cpus) >= count:
            return dict(cpus=",".join(map(str, cpus[:count])), numa=node)
    raise ValueError("too few allocated host CPUs on any allowed NUMA node")


def host_binding(placement):
    """Recheck this batch task's affinity and memory nodes before starting Podman."""
    cpus = cpu_set(placement.get("cpus"))
    node = placement.get("numa")
    require(type(node) is int and node >= 0, "invalid host NUMA node")
    numactl = shutil.which("numactl")
    require(numactl, "host measurement requires numactl")
    affinity, nodes = host_limits()
    require(cpus <= affinity, "host CPUs outside allocation")
    require(node in nodes, "host NUMA node outside allocation")
    require(cpus <= node_cpus(node), "host CPUs outside selected NUMA node")
    prefix = [
        os.path.abspath(numactl),
        "--physcpubind=" + placement["cpus"],
        f"--membind={node}",
    ]
    guard = ["--host-binding", ",".join(map(str, sorted(cpus))), str(node), HOST_BOUND]
    return prefix, guard


def binding_verified(work):
    try:
        return stat.S_ISREG((work / HOST_BOUND).lstat().st_mode)
    except OSError:
        return False


SQL_SECONDS = 300


class DatabaseTimeout(TimeoutError):
    """Keep the original bytes for a later verification pass."""


def sql_deadline(size):
    # Allow a slow scan on shared storage, with extra time per full 8 MiB.
    return time.monotonic() + SQL_SECONDS + size // (8 << 20)


@contextmanager
def database(path, *, sealed=True):
    """Only the host's disposable copy may need to replay a WAL."""
    require(has_receipt(path), "missing SQLite database")
    uri = path.resolve().as_uri() + "?mode=ro" + ("&immutable=1" if sealed else "")
    with closing(sqlite3.connect(uri, uri=True)) as con:
        deadline = sql_deadline(path.stat().st_size)
        con.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 64 << 20)
        con.set_progress_handler(lambda: time.monotonic() >= deadline, 10000)
        try:
            con.execute("PRAGMA trusted_schema=OFF")
            con.execute("PRAGMA query_only=ON")
            tables = {
                name
                for _, name, kind, *_ in con.execute("PRAGMA main.table_list")
                if kind == "table"
            }
            if not {"run", "invocation", "stack"} <= tables:
                raise InvalidReceipt(
                    "expected ordinary tables for run, invocation and stack"
                )
            for table in ("run", "invocation", "stack"):
                if any(
                    row[-1] for row in con.execute(f"PRAGMA main.table_xinfo({table})")
                ):
                    raise InvalidReceipt(f"hidden or generated column in {table}")
            yield con
        except sqlite3.Error as exc:
            if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_INTERRUPT:
                raise DatabaseTimeout("SQLite query limit exceeded") from exc
            raise


def validate(path, meta, job, spec, result):
    with database(path) as db:
        require(
            db.execute("pragma quick_check").fetchall() == [("ok",)]
            and not db.execute("pragma foreign_key_check").fetchone(),
            "damaged PerfDB",
        )
        (invocation,) = db.execute(
            'select invocation_id,source_revision,image,"plan" from invocation'
        )
        ident, revision, image, text = invocation
        require(
            revision == meta["revision"]
            and (not meta["image"] or image == meta["image"]),
            "invocation provenance mismatch",
        )
        plan = json.loads(text)
        require(isinstance(plan, dict), "invocation.plan must be a JSON object")
        used = inputs(plan.get("launch", {}))
        expected = meta.get("model_paths", {})
        if "draft" not in used and spec["gpus"] == 0:
            expected = {k: v for k, v in expected.items() if k != "draft"}
        require(used == expected, "recorded model inputs differ from the bundle")
        if spec["kind"] == "plan":
            require(plan == read(job), "executed a different plan")
        else:
            require(
                plan["source"]["job"] == job.read_text(), "executed a different job"
            )
        runs = db.execute(
            "select run_id,status,gpu,framework_build,invocation_id,ended_at from run left join stack using(stack_id) order by run_id"
        ).fetchall()
        require(
            result["status"] == "collection_complete"
            and result["invocation_id"] == ident
            and len(runs) == len(plan["runs"]) == len(result["runs"]) > 0,
            "incomplete invocation",
        )
        for (rid, status, gpu, framework, i, ended), report in zip(
            runs, result["runs"], strict=True
        ):
            require(
                i == ident
                and rid == report["run_id"]
                and status == report["status"] == "completed"
                and ended
                and gpu == meta["gpu"]
                and framework == meta["framework"],
                "incompatible or incomplete run",
            )
        stacks = db.execute("select * from stack order by stack_id").fetchall()
    return plan, fingerprint([list(row[1:]) for row in stacks])


def idle_devices(check, devices, count):
    """Choose the first idle GPUs of a shared site, or None while too few are idle."""
    chosen = ["/dev/kfd"]
    for device in devices:
        if device != "/dev/kfd" and gpu_idle(check, ["/dev/kfd", device]):
            chosen.append(device)
            if len(chosen) > count:
                # Several scans took their time: look at all of them together.
                return chosen if count == 1 or gpu_idle(check, chosen) else None
    return None


def gpu_idle(check, devices):
    # Exit 1 means occupied. A failed check cannot authorize a launch.
    try:
        result = subprocess.run(
            [check, *devices],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
    except subprocess.TimeoutExpired:
        return False
    except OSError as exc:
        raise ValueError("GPU idle check failed") from exc
    require(result.returncode in (0, 1), "GPU idle check failed")
    return result.returncode == 0


def wall_time(site):
    """Return the seconds a direct site gives one collection, or None without a limit."""
    minutes = site.get("minutes")
    if site.get("backend") != "direct" or minutes is None:
        return None
    require(type(minutes) is int and 0 < minutes <= 10080, "invalid direct minutes")
    return 60 * minutes


def container_options(settings, *, measuring):
    """Validate the site's runtime policy on both sides of queue admission."""
    runtime = settings.get("runtime", "podman")
    require(runtime in RUNTIMES, "invalid container runtime")
    inherit = settings.get("inherit_slurm_cgroup", False)
    require(
        type(inherit) is bool
        and (
            not inherit or (runtime == "podman" and settings.get("backend") == "slurm")
        ),
        "inherit_slurm_cgroup requires Slurm and Podman",
    )
    wall_time(settings)
    options = resource_limits(
        dict(settings, runtime=runtime), batch=settings.get("backend") == "slurm"
    )
    size = settings.get("shm_size", "8g")
    if size is not None:
        require(
            isinstance(size, str) and re.fullmatch(r"[1-9][0-9]*[kmgKMG]?", size),
            "invalid shm_size",
        )
    if runtime == "podman":
        # Podman leaves the shared memory of a read-only container read-only
        # where its own temporary mounts are off, as they are for a bounded
        # /tmp. An Engine and its ranks create their semaphores there.
        bound = f",size={size}" if size is not None else ""
        options.append(f"--tmpfs=/dev/shm:rw,nosuid,nodev{bound},mode=1777")
    elif size is not None:
        options.append("--shm-size=" + size)
    overlay = settings.get("python_overlay")
    if overlay is not None:
        require(
            isinstance(overlay, str) and ":" not in overlay, "invalid python_overlay"
        )
        path = Path(overlay)
        # Compare with the original string. Path alone normalizes repeated
        # separators and dot components, and a parent may be a symlink.
        require(
            path.is_absolute()
            and overlay != "/"
            and path.is_dir()
            and str(path.resolve(strict=True)) == overlay,
            "python_overlay must be a canonical absolute directory without symlinks",
        )
    if not measuring:
        return options
    engine = settings.get("engine_env", {})
    require(
        isinstance(engine, dict)
        and all(
            isinstance(value, str) and value in ENGINE_ENV_VALUES.get(key, ())
            for key, value in engine.items()
        ),
        "invalid engine_env",
    )
    groups = settings.get("group_add", [])
    require(isinstance(groups, list), "group_add must be a list")
    for group in groups:
        require(
            isinstance(group, str)
            and (
                re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]{0,31}", group)
                or (re.fullmatch(r"[0-9]{1,10}", group) and int(group) < 2**32 - 1)
            ),
            "invalid group_add entry",
        )
        options.append("--group-add=" + group)
    require(len(set(groups)) == len(groups), "duplicate group_add entry")
    if "keep-groups" in groups:
        require(
            runtime == "podman" and len(groups) == 1,
            "keep-groups requires Podman and no other groups",
        )
    return options


def check_rocm_devices(devices, count):
    # The approved mapper checks the scheduler masks and device identities.
    # Compare its complete output to the allocation requested for this part.
    renders = [dev for dev in devices if dev != "/dev/kfd"]
    require(
        devices.count("/dev/kfd") == 1
        and len(set(renders)) == len(renders) == count
        and all(
            (match := re.fullmatch(r"/dev/dri/renderD([1-9][0-9]*)", dev))
            and int(match[1]) >= 128
            for dev in renders
        ),
        f"expected /dev/kfd and exactly {count} distinct ROCm render devices",
    )


def approved_image(site, image):
    require(
        isinstance(image, str)
        and re.fullmatch(IMAGE, image)
        and image in site.get("images", []),
        "image not staged",
    )


def command(root, work, meta, args):
    # The collector persists its argv and worker paths in the database.
    # Keep host home directories out of those records.
    require(meta["image"], "container image required")
    source, output = CONTAINER_ROOT, CONTAINER_WORK
    env = environment(source, output)
    env["SIMOPUS_PERFDB_DIR"] = str(output)
    # Only the read-only bundle, checkpoint and this attempt's scratch enter the container.
    runtime = meta.get("runtime", "podman")
    backend = meta.get("backend")
    measuring = args[0] == "-m"
    # Keep ephemeral collector scratch and compiler caches on a short,
    # node-local executable path inside the container (<=40 bytes; NFS scratch
    # causes kernel-launch segfaults and long paths break AF_UNIX sockets),
    # while keeping SIMOPUS_PERFDB_DIR on the attempt's transfer work tree.
    env["SIMOPUS_SCRATCH_DIR"] = "/tmp/pc/s"
    env["SIMOPUS_CACHE_DIR"] = "/tmp/pc/c"
    # Satisfy getpass.getuser() under non-root numeric UIDs without leaking host identity.
    env.setdefault("USERNAME", "perfctl")
    env.setdefault("XDG_CACHE_HOME", "/tmp/pc/c")
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/pc/c/ind")
    env.setdefault("TRITON_CACHE_DIR", "/tmp/pc/c/triton")
    env.setdefault("FLYDSL_RUNTIME_CACHE_DIR", "/tmp/pc/c/flydsl")
    options = container_options(meta, measuring=measuring)
    host_env = None
    cmd = [runtime]
    python = ["-B"]
    if meta.get("inherit_slurm_cgroup"):
        # Older rootless Podman can move the process into a user systemd
        # scope even with --cgroups=disabled. Keep the batch cgroup and
        # verify its identity inside the same container before exec.
        cmd.append("--cgroup-manager=cgroupfs")
        options.append("--cgroups=disabled")
        host_env = dict(os.environ, DBUS_SESSION_BUS_ADDRESS="unix:path=/dev/null")
        if measuring and (placement := meta.get("placement")):
            # With cgroups disabled the runtime can silently ignore cpusets.
            prefix, guard = host_binding(placement)
            cmd = [*prefix, *cmd]
            python = [*guard, *python]
        python = ["-I", "-S", "-B", "-c", CHECK_CGROUP, slurm_cgroup(), *python]
    cmd += [
        "run",
        *run_options("collect" if measuring else "verify"),
        *options,
        "-v",
        f"{root}:{source}:ro",
        "-v",
        f"{work}:{output}:rw",
        "-w",
        str(output),
    ]
    if overlay := meta.get("python_overlay"):
        cmd.extend(["-v", f"{overlay}:/perfctl/python:ro"])
        env["PYTHONPATH"] += ":/perfctl/python"
    if runtime == "podman":
        cmd.extend(["--http-proxy=false", "--userns=keep-id"])
    if measuring:
        env.update(meta.get("engine_env", {}))
        if "AITER_JIT_DIR" in env:
            # On the read-only SGLang image AITER otherwise builds under HOME
            # but imports from aiter.jit alone. Its explicit JIT directory
            # makes it import by module name, looking there first. Keep the
            # image's prebuilt extensions on that same search path.
            env["PYTHONPATH"] += ":/sgl-workspace/aiter/aiter/jit"
        if placement := meta.get("placement"):
            cmd.extend(
                [
                    "--cpuset-cpus=" + placement["cpus"],
                    "--cpuset-mems=" + str(placement["numa"]),
                ]
            )
        shown = {}
        for path in meta.get("model_paths", {}).values():
            # A site may mount a directory above the model, where its links lead.
            found = mount(path, meta.get("mounts"))
            require(found, "unapproved site model mount")
            inside, local = found
            require(not Path(inside).is_relative_to("/perfctl"), "reserved model path")
            shown[inside] = local
            if Path(inside).name.startswith("models--"):
                blobs = str(Path(inside).with_name("blobs"))
                if blobs in meta["mounts"]:
                    shown[blobs] = meta["mounts"][blobs]
        for inside, local in sorted(shown.items()):
            cmd += ["-v", f"{local}:{inside}:ro"]
    for key, value in env.items():
        if key != "PATH":
            cmd += ["-e", f"{key}={value}"]
    # The site supplies only devices visible to this allocation.
    if measuring:
        if backend == "direct":
            devices = meta.get("devices")
        else:
            allocated = os.getenv("SIMOPUS_COLLECTION_DEVICES")
            devices = allocated.split(",") if allocated else []
        require(isinstance(devices, list) and devices, "missing allocated devices")
        if (count := meta.get("rocm_device_count")) is not None:
            check_rocm_devices(devices, count)
        for dev in devices:
            require(
                isinstance(dev, str)
                and dev.startswith("/dev/")
                and len(Path(dev).parts) > 2
                and ":" not in dev
                and ".." not in dev,
                "invalid allocated device",
            )
            cmd += ["--device", dev]

    def mounted(arg):
        path = Path(arg)
        for host, container in ((work, output), (root, source)):
            if path.is_relative_to(host):
                return str(container / path.relative_to(host))
        return arg

    cmd += ["--entrypoint", "python", meta["image"], *python, *map(mounted, args)]
    return cmd, host_env


class CollectionTimeout(subprocess.TimeoutExpired):
    """Only the worker's measurement deadline expired."""


def collect(cmd, env, work, dest, seconds):
    """Run the collector to its end, to a direct site's cancellation or to its limit."""
    deadline = time.monotonic() + seconds if seconds is not None else None
    with (
        (work / "stdout").open("wb") as out,
        (work / "stderr").open("wb") as err,
        managed(cmd, env),
        subprocess.Popen(
            cmd, cwd=work, env=env, stdout=out, stderr=err, start_new_session=True
        ) as proc,
    ):
        try:
            while True:
                remaining = 1 if deadline is None else deadline - time.monotonic()
                if remaining <= 0:
                    raise CollectionTimeout(cmd, seconds)
                if (dest / "cancel.json").exists():
                    return 1
                try:
                    return proc.wait(timeout=min(remaining, 1))
                except subprocess.TimeoutExpired:
                    continue
        finally:
            # Stop the client before forced removal, including on SIGTERM.
            stop_process(proc, group=True)


def log_tail(path, limit):
    with open_regular(path) as source:
        offset = max(0, os.fstat(source.fileno()).st_size - limit)
        source.seek(offset)
        return source.read(limit), offset


def report_line(path):
    # Include the delimiters on both sides so a truncated suffix cannot pass.
    tail, offset = log_tail(path, MAX_INPUT + 2)
    _, separator, line = tail.rstrip(b"\n").rpartition(b"\n")
    if (offset and not separator) or len(line) > MAX_INPUT:
        raise InvalidReceipt("stdout report exceeds size limit")
    return line


def save_stderr(work, dest):
    """Copy diagnostics only after recording failure."""
    try:
        target = dest / "stderr"
        if os.path.lexists(target):
            return
        tail, _ = log_tail(work / "stderr", LOG_LIMIT)
        if tail:
            publish(target, io.BytesIO(tail))
    except (OSError, ValueError):
        # Missing or conflicting diagnostics must never change the retry policy.
        pass


def receipt_bytes(path):
    with open_regular(path) as stream:
        data = stream.read(MAX_INPUT + 1)
        if len(data) > MAX_INPUT:
            raise InvalidReceipt(f"receipt exceeds size limit: {path.name}")
        return data


def receipt_json(path):
    try:
        return json.loads(receipt_bytes(path))
    except (ValueError, RecursionError) as exc:
        raise InvalidReceipt(f"invalid JSON in {path.name}") from exc


def copy_database(source, target, remaining):
    with target.open("xb") as out:
        while block := source.read(min(1 << 20, remaining + 1)):
            remaining -= len(block)
            if remaining < 0:
                raise InvalidReceipt("database exceeds size limit")
            out.write(block)
    return remaining


@contextmanager
def snapshot_directory(dest):
    temporary = tempfile.TemporaryDirectory(dir=dest)
    try:
        yield Path(temporary.name)
    finally:
        try:
            temporary.cleanup()
        except OSError as exc:
            # Network storage can still report directory entries after unlink.
            # Retry only the empty directory removal, never the copy or measurement.
            if exc.errno != errno.ENOTEMPTY or exc.filename != temporary.name:
                raise
            for delay in (0.1, 0.5, 1):
                time.sleep(delay)
                try:
                    os.rmdir(temporary.name)
                    break
                except OSError as error:
                    if error.errno != errno.ENOTEMPTY:
                        raise
            else:
                raise


def private_snapshot(work, folder):
    """Keep SQLite, its sidecars and backup writes outside collector scratch."""
    snapshot = folder / "snapshot.sqlite"
    for filename in ("snapshot.sqlite", "perfdb.sqlite"):
        source = work / filename
        try:
            stream = open_regular(source)
        except FileNotFoundError:
            continue
        with stream:
            remaining = copy_database(stream, folder / filename, MAX_DATABASE)
        if filename == "snapshot.sqlite":
            return snapshot
        # Include committed WAL pages from a collector that exited without a checkpoint.
        for suffix in ("-wal", "-shm", "-journal"):
            try:
                sidecar = open_regular(work / (filename + suffix))
            except FileNotFoundError:
                continue
            with sidecar:
                remaining = copy_database(
                    sidecar, folder / (filename + suffix), remaining
                )
        with (
            database(folder / filename, sealed=False) as db,
            closing(sqlite3.connect(snapshot)) as copy,
        ):
            deadline = sql_deadline(MAX_DATABASE - remaining)

            def progress(*_):
                if time.monotonic() >= deadline:
                    raise DatabaseTimeout("SQLite backup limit exceeded")

            db.backup(copy, pages=256, progress=progress)
        return snapshot
    return None


def needs_model_check(dest, work):
    """Select the recovery allocation without reading or hashing the replica."""
    return (
        has_receipt(dest / "collector.json") or has_receipt(work / "collector.json")
    ) and not has_receipt(dest / "models-verified.json")


def successful_report(result):
    return (
        isinstance(result, dict)
        and result.get("status") == "collection_complete"
        and type(result.get("invocation_id")) is int
        and isinstance(result.get("runs"), list)
        and len(result["runs"]) > 0
        and all(
            isinstance(run, dict)
            and type(run.get("run_id")) is int
            and run.get("status") == "completed"
            for run in result["runs"]
        )
    )


def collector_receipt(dest, work, intent):
    """Recover only an explicit success report with its pre-collection proof."""
    for path in (dest / "collector.json", work / "collector.json"):
        try:
            record = receipt_json(path)
            break
        except FileNotFoundError:
            continue
    else:
        require(
            not has_receipt(dest / "models-verified.json"),
            "missing verified collector receipt",
        )
        return None
    require(
        isinstance(record, dict)
        and record.keys() == {"attempt", "bundle", "result", "model_proof"}
        and record.get("attempt") == intent["attempt"]
        and record.get("bundle") == intent["bundle"]
        and successful_report(record.get("result"))
        and isinstance(record.get("model_proof"), dict)
        and record["model_proof"]
        and record["model_proof"].keys() == intent.get("models", {}).keys()
        and all(
            isinstance(v, str) and re.fullmatch("[a-f0-9]{64}", v)
            for v in record["model_proof"].values()
        ),
        "invalid collector receipt",
    )
    try:
        proof = receipt_json(dest / "models.json")
    except FileNotFoundError:
        pass
    else:
        require(
            record["model_proof"] == proof,
            "collector proof differs from admission",
        )
    if path.parent == work:
        publish(dest / "collector.json", record)
    return record


# Extended result codes keep the primary SQLite cause in the low byte.
STORAGE_ERRORS = {
    sqlite3.SQLITE_BUSY,
    sqlite3.SQLITE_LOCKED,
    sqlite3.SQLITE_IOERR,
    sqlite3.SQLITE_CANTOPEN,
    sqlite3.SQLITE_NOMEM,
    sqlite3.SQLITE_FULL,
    sqlite3.SQLITE_READONLY,
    sqlite3.SQLITE_PROTOCOL,
}


def execute(root, scratch, dest, intent, **options):
    try:
        return _execute(root, scratch, dest, intent, **options)
    except InvalidReceipt as exc:
        reason = str(exc)
    except DatabaseTimeout as exc:
        return {"state": "STAGED", "reason": str(exc)}
    except (sqlite3.Error, MemoryError) as exc:
        code = getattr(exc, "sqlite_errorcode", None)
        if code is None or code & 255 in STORAGE_ERRORS:
            return {"state": "STAGED", "reason": "SQLite verification unavailable"}
        reason = f"invalid PerfDB database: {exc}"
    failure = dict(
        state="FAILED", attempt=intent["attempt"], retryable=False, reason=reason
    )
    publish(Path(dest) / "failed.json", failure)
    return failure


def _execute(
    root,
    scratch,
    dest,
    intent,
    *,
    resume_only=False,
    mounts=None,
    proof=None,
    site=None,
):
    """Re-entry can finish a copy or validation, never rerun an interrupted collector."""
    root, scratch, dest = map(Path.resolve, (root, scratch, dest))
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "complete.json").exists():
        return read(dest / "complete.json")
    if (dest / "failed.json").exists():
        return read(dest / "failed.json")
    meta = inspect_bundle(root)
    meta["mounts"] = mounts or {}
    require(
        digest(root / "bundle.json") == intent["bundle"]
        and meta.get("models", {}) == intent.get("models", {})
        and meta["revision"] == intent["revision"],
        "wrong prepared build",
    )
    spec = meta["parts"][name(intent["part"])]
    site = site or {}
    approved_image(site, meta["image"])
    meta["backend"] = site.get("backend")
    direct = meta["backend"] == "direct"
    meta["runtime"] = site.get("runtime", "podman")
    meta["limits"] = site.get("limits", {})
    meta["minutes"] = site.get("minutes")
    meta["inherit_slurm_cgroup"] = site.get("inherit_slurm_cgroup", False)
    # Use only reviewed site settings for engine overrides and supplementary groups.
    meta["engine_env"] = site.get("engine_env", {})
    meta["group_add"] = site.get("group_add", [])
    meta["shm_size"] = site.get("shm_size", "8g")
    meta["python_overlay"] = site.get("python_overlay")
    if direct:
        meta["devices"] = site.get("devices")
    # Only the site may choose CPUs, and only for the measurement.
    meta.pop("placement", None)
    job = root / spec["input"]
    require(spec == intent["spec"] and digest(job) == spec["digest"], "plan changed")

    def fail(reason, *, retryable=True):
        record = {
            "state": "FAILED",
            "attempt": intent["attempt"],
            "reason": reason,
            "retryable": retryable,
        }
        publish(dest / "failed.json", record)
        return record

    work = scratch / name(intent["attempt"])
    transfer = dest / "transfer"
    path = dest / "perfdb.sqlite"
    collected = dest / "collected.json"
    cache = Path(site["root"]) / "verified-models" if "root" in site else None
    if resume_only and not meta.get("models") and has_receipt(work / "collector.json"):
        raise InvalidReceipt("unexpected collector.json without model inputs")
    try:
        receipt = collector_receipt(dest, work, intent) if meta.get("models") else None
    except ValueError as exc:
        raise InvalidReceipt(f"invalid collector.json: {exc}") from exc
    result = receipt["result"] if receipt else None
    if not collected.exists() or not path.exists():
        record = read(transfer) if transfer.exists() else {}
        # Older sites used a boolean transfer marker. Never infer a CLI report
        # from a database alone, including a partially transferred database.
        if not receipt and isinstance(record, dict):
            result = record.get("result")
        if not receipt and collected.exists():
            result = read(collected)
        if not result:
            try:
                result = receipt_json(work / "result.json")
            except FileNotFoundError:
                pass
            else:
                if not successful_report(result):
                    raise InvalidReceipt("invalid collector report in result.json")
        if not result:
            if (
                resume_only
                or transfer.exists()
                or path.exists()
                or (dest / "staged.json").exists()
            ):
                return {"state": "STAGED", "reason": "missing collector report"}
            if direct and (dest / "cancel.json").exists():
                return fail("cancelled before measurement", retryable=False)
            args = [
                "-m",
                "simopus",
                "collector",
                "--run",
                "--" + spec["kind"],
                str(job),
                "--perfdb-dir",
                str(work),
            ]
            args += ["--image", meta["image"]]
            bound_host = not spec["gpus"] and meta["inherit_slurm_cgroup"]
            try:
                # The settings of this host decide, whatever admitted the attempt.
                require(
                    approved(meta.get("model_paths", {}).values(), mounts or {}),
                    "unapproved site model mount",
                )
                count = rocm_device_count(site, spec["gpus"], meta["image"])
                measurement = dict(meta, rocm_device_count=count)
                if not spec["gpus"] and (
                    bound_host or "host_cpus" in site or "host_cpu_count" in site
                ):
                    measurement["placement"] = host_placement(site, meta["image"])
                cmd, env = command(root, work, measurement, args)
                try:
                    prepared = prepare_weights(
                        meta,
                        spec,
                        site.get("model_downloads"),
                        dest / "cancel.json" if direct else None,
                    )
                    if prepared:
                        measurement["mounts"] = prepared
                        cmd, env = command(root, work, measurement, args)
                finally:
                    if site.get("backend") == "slurm":
                        report_cache(site, os.getenv("SLURMD_NODENAME"))
            except ValueError as error:
                return fail(str(error), retryable=False)
            try:
                verified = verify_models(
                    meta, measurement["mounts"], cache=cache, proof=proof
                )
            except (OSError, ValueError):
                fail(
                    "model replica unavailable or changed before execution",
                    retryable=False,
                )
                raise
            try:
                if direct and site.get("isolated") is False:
                    # Keep the claim and the slot while too few shared GPUs are
                    # idle. No started fence or scratch exists until the scan
                    # succeeds. The measurement gets the GPUs it needs, no more.
                    while not (
                        chosen := idle_devices(
                            site["idle_check"], site["devices"], spec["gpus"]
                        )
                    ):
                        if direct and (dest / "cancel.json").exists():
                            return fail("cancelled before measurement", retryable=False)
                        time.sleep(2)
                    cmd, env = command(
                        root, work, dict(measurement, devices=chosen), args
                    )
            except ValueError as error:
                return fail(str(error), retryable=False)
            if direct and (dest / "cancel.json").exists():
                return fail("cancelled before measurement", retryable=False)
            # This fence lives outside scratch and survives allocation loss.
            (dest / "started").mkdir()
            sync(dest)
            work.mkdir(parents=True, exist_ok=False)
            (work / "cache").mkdir()
            (work / "scratch").mkdir()
            if "AITER_JIT_DIR" not in meta["engine_env"]:
                # Without an explicit path, prevent AITER from copying
                # root-only cache files from the image into the user's home.
                (work / ".aiter/jit/build").mkdir(parents=True)
            with database(root / "perfdb.sqlite") as seed:
                require(
                    not seed.execute("select 1 from run").fetchone()
                    and not seed.execute("select 1 from invocation").fetchone(),
                    "seed contains runs",
                )
            shutil.copyfile(root / "perfdb.sqlite", work / "perfdb.sqlite")
            try:
                code = collect(cmd, env, work, dest, wall_time(site))
            except CollectionTimeout:
                failure = fail("direct collection time limit exceeded", retryable=False)
                save_stderr(work, dest)
                return failure
            except OSError:
                return fail("collector runtime unavailable", retryable=False)
            # numactl can fail with status 1 before Podman starts. Only the
            # verified in-container guard can distinguish this from a
            # collector failure in this attempt's fresh work directory.
            if bound_host and not binding_verified(work):
                failure = fail("host CPU/NUMA binding failed", retryable=False)
                save_stderr(work, dest)
                return failure
            if code:
                if code in (125, 126, 127):
                    failure = fail(
                        "container launch failed, inspect site runtime", retryable=False
                    )
                else:
                    failure = fail(f"collector exit {code}, see site stderr")
                save_stderr(work, dest)
                return failure
            # The container has exited, but it could replace its output files
            # while it had the scratch mount. Only read regular files here.
            try:
                result = json.loads(report_line(work / "stdout"))
                require(successful_report(result), "invalid CLI result")
            except FileNotFoundError:
                return fail("missing CLI result")
            except ValueError:
                return fail("invalid CLI result", retryable=False)
            # The CLI succeeded. Fence scheduler failures before SQLite backup
            # or the potentially long second pass over the model tree.
            if verified:
                receipt = dict(
                    attempt=intent["attempt"],
                    bundle=intent["bundle"],
                    result=result,
                    model_proof=verified,
                )
            try:
                if receipt:
                    publish(dest / "collector.json", receipt)
                else:
                    publish(transfer, {"result": result})
            except OSError:
                # Preserve the report on surviving scratch if the durable
                # store is temporarily unavailable. Never synthesize it later.
                if receipt:
                    fallback = work / "collector.json"
                else:
                    fallback = work / "result.json"
                publish(fallback, receipt or result)
                raise
        if not receipt and not transfer.exists():
            publish(transfer, {"result": result})
        if not path.exists():
            with snapshot_directory(dest) as tmp:
                snapshot = private_snapshot(work, tmp)
                if snapshot is None:
                    return {"state": "STAGED", "reason": "missing measurement copy"}
                publish(dest / "copy.json", {"digest": digest(snapshot)})
                publish(path, snapshot)

    if not path.is_file():
        return {"state": "STAGED", "reason": "missing measurement copy"}
    if (dest / "copy.json").exists() and digest(path) != read(dest / "copy.json")[
        "digest"
    ]:
        return {"state": "STAGED", "reason": "transfer digest mismatch"}
    if receipt:
        checked = dict(
            attempt=intent["attempt"],
            bundle=intent["bundle"],
            collector=fingerprint(receipt),
        )
        marker = dest / "models-verified.json"
        if needs_model_check(dest, work):
            try:
                verify_models(
                    meta,
                    mounts if mounts is not None else site.get("model_mounts"),
                    cache=cache,
                    proof=receipt["model_proof"],
                )
            except OSError:
                return {"state": "STAGED", "reason": "model verification unavailable"}
            except ValueError:
                return fail("model replica changed during execution", retryable=False)
            publish(marker, checked)
        else:
            require(read(marker) == checked, "invalid model verification receipt")
        # Legacy workers treat transfer and collected.json as already verified.
        publish(transfer, {"result": result})
    if result is not None:
        publish(collected, result)
    result = read(collected)
    try:
        plan, stack = validate(path, meta, job, spec, result)
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError) as exc:
        return fail(f"invalid PerfDB invocation or run: {exc}", retryable=False)
    # Verify a disposable copy. Keep captured bytes immutable even if a verifier writes.

    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        folder = Path(tmp)
        shutil.copyfile(path, folder / "perfdb.sqlite")
        publish(folder / "plan.json", plan)
        args = [
            str(root / "bridge.py"),
            meta["revision"],
            str(folder),
            str(folder / "plan.json"),
        ]
        if spec["kind"] == "config":
            args.append(str(job))
        cmd, env = command(root, folder, meta, args)
        with managed(cmd, env):
            try:
                code, log = bounded_run(
                    cmd,
                    cwd=folder,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    tail_size=LOG_LIMIT,
                    timeout=min(wall_time(site) or VERIFY_TIMEOUT, VERIFY_TIMEOUT),
                )
            except subprocess.TimeoutExpired:
                return {"state": "STAGED", "reason": "provenance verifier timed out"}
        if code:
            (dest / "verification.log").write_bytes(log)
            if code == 3:
                return fail(
                    "collection provenance mismatch, see site verification.log",
                    retryable=False,
                )
            raise RuntimeError("verifier unavailable, resume staged validation")
    marker = dict(
        state="SEALED",
        attempt=intent["attempt"],
        revision=meta["revision"],
        bundle=intent["bundle"],
        part=intent["part"],
        digest=digest(path),
        size=path.stat().st_size,
        runs=[r["run_id"] for r in result["runs"]],
        facts=dict(
            models=meta.get("models", {}),
            gpu=meta["gpu"],
            framework=meta["framework"],
            image=meta["image"],
            plan=fingerprint(plan),
            stack=stack,
            invocation=result["invocation_id"],
        ),
    )
    sync(dest)
    publish(dest / "complete.json", marker)
    return marker
