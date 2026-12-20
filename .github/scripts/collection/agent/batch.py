"""Slurm allocation, resource policy and scheduler receipts."""

import re
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

from shared.common import name, require


def native(args):
    return subprocess.check_output(args, text=True, timeout=40).strip()


ACTIVE = {
    "PENDING": "QUEUED",
    "CONFIGURING": "QUEUED",
    "REQUEUED": "QUEUED",
    "REQUEUE_FED": "QUEUED",
    "REQUEUE_HOLD": "QUEUED",
    "SPECIAL_EXIT": "QUEUED",
    "SUSPENDED": "RUNNING",
    "RUNNING": "RUNNING",
    "COMPLETING": "RUNNING",
    "SIGNALING": "RUNNING",
    "STAGE_OUT": "RUNNING",
}
TERMINAL = {
    "PREEMPTED",
    "NODE_FAIL",
    "BOOT_FAIL",
    "FAILED",
    "CANCELLED",
    "TIMEOUT",
    "OUT_OF_MEMORY",
    "DEADLINE",
}
# The only site defaults a controller may ask to replace for one attempt.
OVERRIDES = ("partition", "reservation", "minutes", "mem", "cpus_per_task")


def matches(text, aid, job):
    rows = []
    for line in text.splitlines():
        fields = [v.strip() for v in line.split("|")]
        if len(fields) != 3 or fields[1] != "pc-" + aid:
            continue
        found, _, status = fields
        if job and job != found:
            continue
        require(found.isdecimal() and status, "invalid native receipt")
        rows.append((found, status.split()[0]))
    return rows


def accounting(intent, job):
    aid = intent["attempt"]
    if job:
        query = ["-j", job]
    else:
        # The intent records UTC without a suffix. sacct reads site-local time.
        # The attempt name is unique, so start early to allow for clock skew.
        submitted = datetime.fromisoformat(intent["submitted"]).replace(
            tzinfo=timezone.utc
        )
        start = datetime.fromtimestamp((submitted - timedelta(minutes=5)).timestamp())
        # Slurm cannot distinguish two occurrences of a repeated local hour.
        overlap = start.replace(fold=1).timestamp() - start.replace(fold=0).timestamp()
        start -= timedelta(seconds=overlap)
        query = ["--name", "pc-" + aid, "--starttime", start.isoformat()]
    return matches(
        native(["sacct", "-X", "-n", "-P", "-o", "JobIDRaw,JobName,State", *query]),
        aid,
        job,
    )


def controller_state(aid, job):
    """Ask the Slurm controller itself about a job that accounting does not list.

    The controller keeps a finished job for MinJobAge. Where the accounting
    database returns no record, this is the only place that still names how a
    job ended, for example after a time limit or a cancellation.
    """
    record = native(["scontrol", "-o", "show", "job", job])
    require(len(record.splitlines()) == 1, "ambiguous controller record")
    fields = {}
    for token in record.split():
        key, _, value = token.partition("=")
        if key in ("JobId", "JobName", "JobState", "Comment"):
            require(key not in fields, "ambiguous controller record")
            fields[key] = value
    require(
        fields.get("JobId") == job
        and fields.get("JobName") == "pc-" + aid
        and fields.get("Comment") == "collection-agent-" + aid
        and fields.get("JobState"),
        "foreign controller record",
    )
    return fields["JobState"]


def observe_batch(intent, job, *, controller=False):
    aid = intent["attempt"]
    unknown = dict(state="UNKNOWN", job=job, reason="no unambiguous scheduler receipt")
    try:
        records = accounting(intent, job)
    except (OSError, subprocess.SubprocessError, ValueError):
        return unknown
    if len(records) > 1:
        return unknown
    found, status = records[0] if records else (job, "")
    if not records or status in TERMINAL or status == "COMPLETED":
        # Accounting can still describe the prior allocation while a requeue
        # with the same job ID is already active. A failed query proves nothing.
        try:
            queue = native(
                ["squeue", "--noheader", "--name=pc-" + aid, "--format=%i|%j|%T"]
            )
            # Do not filter out a second native ID for the same attempt.
            active = matches(queue, aid, None)
        except (OSError, subprocess.SubprocessError, ValueError):
            return unknown
        if active:
            if (
                len(active) != 1
                or len(queue.splitlines()) != 1
                or (found and active[0][0] != found)
                or active[0][1] not in ACTIVE
            ):
                return unknown
            found, status = active[0]
        elif queue or not records:
            # Neither accounting nor the queue knows the job. A site can let
            # the controller answer for the short time it remembers the job.
            if queue or not (controller and job):
                return unknown
            try:
                status = controller_state(aid, job)
            except (OSError, subprocess.SubprocessError, ValueError):
                return unknown
            found = job
    if status in ACTIVE:
        return dict(state=ACTIVE[status], job=found)
    if status in TERMINAL:
        return dict(
            state="FAILED",
            job=found,
            attempt=aid,
            reason="scheduler terminal " + status,
            terminal=True,
        )
    if status == "COMPLETED":
        return dict(
            state="UNKNOWN",
            job=found,
            terminal=True,
            reason="COMPLETED without a durable result",
        )
    return unknown | {"job": found}


def validate_capacity(config, gpus, *, host_gpus=0):
    """Keep host visibility separate from the measurement's GPU load."""
    require(type(gpus) is int and gpus >= 0, "invalid GPU request")
    requested = gpus or host_gpus
    capacity = config.get("gpu_count")
    if capacity is not None:
        require(
            type(capacity) is int and 0 < capacity and requested <= capacity,
            "insufficient GPUs",
        )
    if config.get("whole_node"):
        require(gpus and gpus == capacity, "no prepared full load for whole node")
    return requested


def host_cpu_count(config):
    if "host_cpu_count" not in config:
        require(
            "host_cpus_per_task" not in config,
            "host_cpus_per_task requires host_cpu_count",
        )
        return len(cpu_set(config.get("host_cpus")))
    count = config["host_cpu_count"]
    require(type(count) is int and 0 < count <= 65536, "invalid host_cpu_count")
    require(
        "host_cpus" not in config and "host_numa" not in config,
        "host_cpu_count conflicts with fixed host placement",
    )
    require(
        config.get("backend") == "slurm"
        and config.get("runtime", "podman") == "podman"
        and config.get("inherit_slurm_cgroup") is True,
        "host_cpu_count requires Slurm, Podman and inherit_slurm_cgroup",
    )
    allocated = config.get("host_cpus_per_task", count)
    require(
        type(allocated) is int and count <= allocated <= 65536,
        "host_cpus_per_task must cover host_cpu_count",
    )
    return count


def requested_gpus(config, gpus):
    host_gpus = 0
    if not gpus and "host_gpus" in config:
        host_gpus = config["host_gpus"]
        require(type(host_gpus) is int and host_gpus == 1, "invalid host_gpus")
    return validate_capacity(config, gpus, host_gpus=host_gpus)


def rocm_device_count(config, gpus, image):
    """Return the exact render-device count when the site requires a check."""
    enabled = config.get("verify_rocm_devices", False)
    require(type(enabled) is bool, "invalid verify_rocm_devices")
    if not enabled:
        return None
    require(
        config.get("backend") == "slurm" and isinstance(image, str) and image,
        "verify_rocm_devices requires Slurm and a container image",
    )
    count = requested_gpus(config, gpus)
    require(count, "verify_rocm_devices requires host_gpus for host measurements")
    return count


def memory(value):
    """Validate a Slurm memory size. Return kibibytes, a bare number is megabytes."""
    require(
        type(value) in (str, int) and re.fullmatch(r"0|[1-9][0-9]*[KMGT]?", str(value)),
        "invalid batch memory",
    )
    text = str(value)
    unit = "KMGT".find(text[-1])
    return int(text.rstrip("KMGT")) * 1024 ** (1 if unit < 0 else unit)


def overrides(config, intent):
    """Return the settings an intent replaces. Site policy names and bounds each."""
    requested = intent.get("resources") or {}
    require(isinstance(requested, dict), "invalid resource overrides")
    policy = config.get("overrides")
    settings = {}
    for key, value in requested.items():
        require(key in OVERRIDES, "unknown resource override")
        require(
            isinstance(policy, dict) and key in policy,
            "site does not allow overriding " + key,
        )
        limit = policy[key]
        if key in ("partition", "reservation"):
            allowed = isinstance(limit, list) and name(value) in limit
        elif key == "mem":
            # Slurm reads zero as all memory of the node, the largest request.
            # Only a site whose own bound is zero grants it.
            most, size = memory(limit), memory(value)
            allowed = most == 0 or 0 < size <= most
        else:
            allowed = type(limit) is int and type(value) is int and 0 < value <= limit
        require(allowed, key + " override outside site policy")
        settings[key] = value
    if not intent["spec"]["gpus"]:
        # A host measurement runs on the host partition with CPUs the site fixes.
        require("cpus_per_task" not in settings, "site fixes host CPU placement")
        if "partition" in settings:
            settings["host_partition"] = settings.pop("partition")
    return settings


def allocation(config, intent):
    """Compute the same resource requirements for placement and for sbatch."""
    gpus = intent["spec"]["gpus"]
    requested = requested_gpus(config, gpus)
    # Validation before the claim and the native submission both pass through
    # here, so neither can see a different set of flags.
    replaced = overrides(config, intent)
    # A site can size a job by its GPUs, so that a measurement of several GPUs
    # gets its multiple. A request for the whole job stands in place of that.
    share = {
        key: config[key]
        for key, whole in (("mem_per_gpu", "mem"), ("cpus_per_gpu", "cpus_per_task"))
        if gpus and key in config and whole not in replaced
    }
    config = config | replaced
    flags = []
    demand = dict(gpus=requested, cpus=1, memory=0, partition=None, exclusive=False)
    for key in ("account", "partition", "qos", "reservation"):
        value = (
            config.get("host_partition")
            if not gpus and key == "partition"
            else config.get(key)
        )
        if value:
            flags.append("--" + key + "=" + name(value))
            if key == "partition":
                demand["partition"] = value
    if "minutes" in config:
        require(
            type(config["minutes"]) is int and config["minutes"] > 0,
            "invalid wall time",
        )
        hours, minutes = divmod(config["minutes"], 60)
        flags.append(f"--time={hours:02d}:{minutes:02d}:00")
    if "mem_per_gpu" in share:
        demand["memory"] = memory(share["mem_per_gpu"]) * gpus
        require(demand["memory"] > 0, "invalid mem_per_gpu")
        flags.append("--mem-per-gpu=" + str(share["mem_per_gpu"]))
    elif "mem" in config:
        # Slurm interprets --mem=0 as all memory on the node.
        demand["memory"] = memory(config["mem"]) or None
        flags.append("--mem=" + str(config["mem"]))
    if not gpus:
        count = host_cpu_count(config)
        demand["cpus"] = config.get("host_cpus_per_task", count)
        flags.append(f"--cpus-per-task={demand['cpus']}")
    elif "cpus_per_gpu" in share:
        cpus = share["cpus_per_gpu"]
        require(type(cpus) is int and cpus > 0, "invalid cpus_per_gpu")
        demand["cpus"] = cpus * gpus
        flags.append(f"--cpus-per-gpu={cpus}")
    elif "cpus_per_task" in config:
        cpus = config["cpus_per_task"]
        require(type(cpus) is int and cpus > 0, "invalid cpus_per_task")
        demand["cpus"] = cpus
        flags.append(f"--cpus-per-task={cpus}")
    gpu_type = name(config["gpu_gres_type"]) + ":" if "gpu_gres_type" in config else ""
    if requested:
        flags.append("--gpus=" + gpu_type + str(requested))
    if config.get("whole_node"):
        demand["exclusive"] = True
        flags.append("--exclusive")
    return flags, demand


def batch_options(config, intent):
    aid = intent["attempt"]
    flags = [
        "--job-name=pc-" + aid,
        "--comment=collection-agent-" + aid,
        "--nodes=1",
        "--ntasks=1",
    ]
    if "queue_nodes" in intent:
        allowed = intent["queue_nodes"]
        require(
            not intent["node"]
            and config.get("reservation")
            and not (intent.get("resources") or {}).get("reservation")
            and isinstance(allowed, list)
            and allowed
            and all(name(node) in config["nodes"] for node in allowed),
            "invalid reservation placement",
        )
        excluded = sorted(set(map(name, config["nodes"])) - set(allowed))
        if excluded:
            flags.append("--exclude=" + ",".join(excluded))
    elif node := intent["node"]:
        flags.append("--nodelist=" + name(node))
    return flags + allocation(config, intent)[0]


def reserved_pool(config):
    """Only a fixed active reservation can bound an unpinned Slurm submission."""
    if not config.get("reservation"):
        return False
    reservation = name(config["reservation"])
    record = native(["scontrol", "-o", "show", "reservation", reservation])
    if len(record.splitlines()) != 1:
        return False
    fields = dict(token.split("=", 1) for token in record.split() if "=" in token)
    if (
        fields.get("ReservationName") != reservation
        or fields.get("State") != "ACTIVE"
        or "SPEC_NODES" not in fields.get("Flags", "").split(",")
        or not fields.get("Nodes")
    ):
        return False
    nodes = native(["scontrol", "show", "hostnames", fields["Nodes"]]).splitlines()
    return set(nodes) == set(config["nodes"]) and len(nodes) == int(fields["NodeCnt"])


def credit_placeholders(rows, job):
    """Count only allocations the site promises Slurm will preempt on demand."""
    try:
        output = native(
            [
                "squeue",
                "--noheader",
                "--states=RUNNING",
                "--name=" + name(job),
                "--nodelist=" + ",".join(rows),
                "--noconvert",
                "--Format=Name:80|,State:20|,NumNodes:10|,NodeList:80|,tres-alloc:1024",
            ]
        )
    except (OSError, subprocess.SubprocessError):
        # If the controller cannot prove a reclaimable allocation, use its
        # unmodified node counters for this round.
        return
    for line in output.splitlines():
        parts = [field.strip() for field in line.split("|")]
        if len(parts) != 5 or parts[:3] != [job, "RUNNING", "1"]:
            continue
        row = rows.get(parts[3])
        if not row:
            continue
        state, *flags = row["state"].split("+")
        if state not in ("MIXED", "ALLOCATED") or set(flags) - {"RESERVED"}:
            continue
        try:
            resources = dict(pair.split("=", 1) for pair in parts[4].split(","))
            gpus = int(resources["gres/gpu"])
            cpus = int(resources["cpu"])
            mem = memory(resources["mem"])
        except (KeyError, ValueError):
            continue
        credit = dict(gpus=gpus, cpus=cpus, memory=mem)
        if (
            gpus <= 0
            or cpus < 0
            or any(
                row[key] + amount > row["total_" + key]
                for key, amount in credit.items()
            )
        ):
            continue
        for key, amount in credit.items():
            row[key] += amount
        row["available"] = True
        row["idle"] = all(row[key] == row["total_" + key] for key in credit)


def node_capacity(config):
    """Read the controller's allocation counters. Never infer idle from an error."""
    nodes = list(map(name, config["nodes"]))
    require(nodes, "missing Slurm inventory")
    output = native(["scontrol", "-o", "show", "node", ",".join(nodes)])
    rows = {}
    for line in output.splitlines():
        fields = dict(token.split("=", 1) for token in line.split() if "=" in token)
        node = fields["NodeName"]
        require(node in nodes and node not in rows, "unexpected Slurm node")
        state, *flags = fields["State"].split("+")
        available = state in ("IDLE", "MIXED") and set(flags) <= {"RESERVED"}

        def gpu_count(key):
            pairs = dict(item.split("=", 1) for item in fields[key].split(",") if item)
            return int(pairs.get("gres/gpu", 0))

        total = gpu_count("CfgTRES")
        used = gpu_count("AllocTRES")
        mem = int(fields["RealMemory"])
        cpus = int(fields.get("CPUEfctv", fields["CPUTot"]))
        rows[node] = dict(
            state=fields["State"],
            available=available,
            idle=state == "IDLE",
            partitions=fields["Partitions"].split(","),
            total_gpus=total,
            total_cpus=cpus,
            gpus=max(0, total - used),
            cpus=max(0, cpus - int(fields["CPUAlloc"])),
            memory=max(0, mem - int(fields["AllocMem"])) * 1024,
            total_memory=mem * 1024,
        )
    require(rows.keys() == set(nodes), "incomplete Slurm inventory")
    if "placeholder_job" in config:
        credit_placeholders(rows, config["placeholder_job"])
    return rows


def cpu_set(value):
    require(
        isinstance(value, str)
        and re.fullmatch(
            r"[0-9]{1,5}(-[0-9]{1,5})?(,[0-9]{1,5}(-[0-9]{1,5})?)*", value
        ),
        "invalid host CPU placement",
    )
    cpus = set()
    for interval in value.split(","):
        both = interval.split("-")
        low, high = int(both[0]), int(both[-1])
        require(low <= high < 65536, "invalid host CPU range")
        cpus.update(range(low, high + 1))
    return cpus


def submit_batch(config, intent, log):
    flags = batch_options(config, intent)
    args = [config["worker"], intent["attempt"]]
    job = native(
        [
            "sbatch",
            "--parsable",
            "--no-requeue",
            "--export=NONE",
            f"--chdir={Path(config['worker']).parent}",
            f"--output={log}",
            *flags,
            *args,
        ]
    ).split(";")[0]
    require(job.isdecimal(), "invalid Slurm receipt")
    return job
