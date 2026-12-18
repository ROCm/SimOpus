#!/usr/bin/env -S python3 -IB
"""Map physical scheduler and cgroup-visible runtime ordinals to KFD devices."""

import argparse
import errno
import os
import re
import stat
import sys
import time
from pathlib import Path


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def ordinal(value):
    check(re.fullmatch(r"0|[1-9][0-9]*", value), "invalid numeric index")
    return int(value)


def allocation(gpus):
    visible = tuple(i for i, pair in enumerate(gpus) if None not in pair)
    check(visible, "missing readable GPU")
    scheduler = {}
    for key in ("SLURM_JOB_GPUS", "SLURM_STEP_GPUS"):
        if key in os.environ:
            indices = tuple(ordinal(v) for v in os.environ[key].split(","))
            check(
                len(set(indices)) == len(indices) and max(indices) < len(gpus),
                "duplicate or out-of-range device index",
            )
            scheduler[key] = indices
    if "SLURM_STEP_GPUS" in scheduler and "SLURM_JOB_GPUS" in scheduler:
        check(
            set(scheduler["SLURM_STEP_GPUS"]) <= set(scheduler.pop("SLURM_JOB_GPUS")),
            "step outside job allocation",
        )
    check(len(set(scheduler.values())) <= 1, "conflicting device masks")
    expected = next(iter(scheduler.values()), None)

    runtime_raw = {}
    for key in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
        if key in os.environ:
            indices = tuple(ordinal(v) for v in os.environ[key].split(","))
            check(
                len(set(indices)) == len(indices) and max(indices) < len(gpus),
                "duplicate or out-of-range device index",
            )
            runtime_raw[key] = indices
    check(expected is not None or runtime_raw, "missing allocation")

    selected = expected
    if runtime_raw:
        rocr = runtime_raw.get("ROCR_VISIBLE_DEVICES")
        hip = runtime_raw.get("HIP_VISIBLE_DEVICES")
        raw = rocr or hip
        candidates = []
        if max(raw) < len(visible):
            candidates.append(tuple(visible[i] for i in raw))
        if len(visible) != len(gpus) and all(i in visible for i in raw):
            if raw not in candidates:
                candidates.append(raw)
        check(candidates, "duplicate or out-of-range device index")
        if rocr and hip and rocr != hip:
            # HIP may number the devices left by ROCR. Require the complete
            # sequence in scheduler order and the exact cgroup match below.
            check(
                expected is not None
                and len(visible) < len(gpus)
                and candidates == [expected]
                and hip == tuple(range(len(expected))),
                "conflicting device masks",
            )
        elif expected is not None:
            check(expected in candidates, "conflicting device masks")
        else:
            matching = [
                c
                for c in candidates
                if len(visible) == len(gpus)
                or (len(c) == len(visible) and set(c) == set(visible))
            ]
            check(len(matching) == 1, "allocation differs from cgroup visibility")
            selected = matching[0]
    if len(visible) != len(gpus):
        check(
            len(visible) == len(selected) and set(visible) == set(selected),
            "allocation differs from cgroup visibility",
        )
    return selected


def plain(path):
    check(path.resolve(strict=True) == path, "unexpected device or topology link")
    return path.lstat()


def content(path):
    check(stat.S_ISREG(plain(path).st_mode), "invalid topology file")
    try:
        return path.read_text(encoding="ascii")
    except PermissionError as exc:
        if exc.errno not in (errno.EPERM, errno.EACCES):
            raise
        return None


def topology(sysfs):
    plain(sysfs)
    # The real class entry normally links into /sys/devices.
    nodes = (sysfs / "class/kfd/kfd/topology/nodes").resolve(strict=True)
    check(nodes.is_relative_to(sysfs), "topology outside sysfs")
    gpus = []
    for expected, node in enumerate(
        sorted(nodes.iterdir(), key=lambda n: ordinal(n.name))
    ):
        check(
            ordinal(node.name) == expected and stat.S_ISDIR(plain(node).st_mode),
            "incomplete topology",
        )
        # Check both paths even when the cgroup hides one of the attributes.
        # Keep the physical slot and any readable identity for both passes.
        raw = content(node / "gpu_id")
        gpu = ordinal(raw.strip()) if raw is not None else None
        properties = content(node / "properties")
        fields = [line.split() for line in (properties or "").splitlines()]
        minors = [row[1:] for row in fields if row and row[0] == "drm_render_minor"]
        if gpu == 0 or (gpu is None and minors in ([["-1"]], [["0"]])):
            check(minors in ([], [["-1"]], [["0"]]), "ambiguous CPU node")
            continue
        minor = None
        if properties is not None:
            check(
                len(minors) == 1 and len(minors[0]) == 1,
                "missing or ambiguous render minor",
            )
            minor = ordinal(minors[0][0])
            check(minor >= 128, "invalid render minor")
        gpus.append((gpu, minor))
    for column in zip(*gpus):
        known = [value for value in column if value is not None]
        check(len(set(known)) == len(known), "duplicate GPU identity")
    return gpus


def devices():
    gpus = topology(Path("/sys"))
    indices = allocation(gpus)
    selected = {"kfd": None}
    for index in indices:
        minor = gpus[index][1]
        selected[f"dri/renderD{minor}"] = minor
    for path, minor in selected.items():
        info = plain(Path("/dev") / path)
        check(stat.S_ISCHR(info.st_mode), "expected character device")
        if minor is not None:
            check(
                os.major(info.st_rdev) == 226 and os.minor(info.st_rdev) == minor,
                "wrong render device",
            )
    check(topology(Path("/sys")) == gpus, "topology changed during discovery")
    return ",".join("/dev/" + item for item in selected)


def idle(sysfs, minors):
    """Require quiescent engines and no KFD queues or allocations on these GPUs."""
    gpus = {minor: gpu for gpu, minor in topology(sysfs) if minor is not None}
    selected = {gpus.get(minor) for minor in minors}
    check(None not in selected and len(selected) == len(minors), "unknown GPU")
    for minor in minors:
        device = sysfs / f"class/drm/renderD{minor}/device"
        busy = int((device / "gpu_busy_percent").read_text())
        used = int((device / "mem_info_vram_used").read_text())
        # Allow a small driver reservation. Large unexplained usage fails closed.
        if busy != 0 or not 0 <= used < 1 << 30:
            return False
    for process in (sysfs / "class/kfd/kfd/proc").iterdir():
        try:
            for entry in process.iterdir():
                if entry.name in {f"vram_{gpu}" for gpu in selected} and int(
                    entry.read_text()
                ):
                    return False
                if entry.name == "queues":
                    for queue in entry.iterdir():
                        if int((queue / "gpuid").read_text()) in selected:
                            return False
        except FileNotFoundError:
            # A process or one of its queues disappeared. Sample again before launch.
            return False
    return True


def check_idle(paths):
    check(
        paths.count("/dev/kfd") == 1
        and len(paths) > 1
        and stat.S_ISCHR(plain(Path("/dev/kfd")).st_mode),
        "missing compute device",
    )
    minors = []
    for path in paths:
        if path == "/dev/kfd":
            continue
        match = re.fullmatch(r"/dev/dri/renderD([1-9][0-9]*)", path)
        check(match, "invalid render device")
        info = plain(Path(path))
        minor = int(match[1])
        check(
            stat.S_ISCHR(info.st_mode)
            and os.major(info.st_rdev) == 226
            and os.minor(info.st_rdev) == minor,
            "wrong render device",
        )
        minors.append(minor)
    for sample in range(3):
        if sample:
            time.sleep(0.35)
        if not idle(Path("/sys"), minors):
            return 1
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        nargs="*",
        help="check these device paths for idle GPUs instead of mapping an allocation",
    )
    args = parser.parse_args()
    if args.paths:
        try:
            sys.exit(check_idle(args.paths))
        except (OSError, ValueError, RuntimeError):
            sys.exit(2)
    try:
        result = devices()
    except (OSError, ValueError, RuntimeError) as exc:
        detail = (
            str(exc)
            if type(exc) is ValueError
            else "cannot verify topology and device files"
        )
        sys.exit("allocated-devices failed. " + detail)
    print(result)


if __name__ == "__main__":
    main()
