"""Compose static requirements with observed resources; never collect or write rows."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
import shutil

from simopus.sdk.collector.assessment.contracts import (
    CollectAssessment,
    AssessmentFinding,
    NodeResources,
)
from simopus.sdk.collector.assessment.node import observe_collection_node
from simopus.sdk.collector.assessment.memory import MemoryAssessment
from simopus.sdk.collector.contracts import CollectConfig
from simopus.sdk.collector.execution.parallel import unit_shards
from simopus.sdk.collector.execution.host import normalize_gpu_product_name
from simopus.sdk.perfdb.initialization import require_perfdb
from simopus.sdk.collector.checkpoints import indexed_shards


def _checkpoint_of(root, model, add):
    """Return whether ``root`` holds a checkpoint of ``model``'s architecture and
    precision; otherwise add a blocking finding."""
    from simopus.sdk.collector.tasks.server import configuration_differences

    try:
        differences = configuration_differences(root, model)
    except ValueError as error:
        add("checkpoint", "blocked", str(error))
        return False
    if differences:
        add(
            "checkpoint",
            "blocked",
            f"{root} is not a checkpoint of {model}: its config.json differs from "
            f"the configuration SimOpus bundles in {', '.join(differences)}, so the "
            "rows would describe another model.",
        )
    return not differences


def _checkpoint(path, option, add, *, weights, model=None):
    """Check that the model directory a task loads is complete, without reading weights.

    A target that loads no weights (``weights`` false) needs the configuration only.
    With ``model``, the configuration must be of that model's architecture and
    precision (:func:`~simopus.sdk.collector.tasks.server.configuration_differences`).
    """
    if not path:
        add(
            "checkpoint",
            "blocked",
            f"Set the collection option {option!r} to the complete mounted checkpoint.",
        )
        return
    root = Path(str(path)).expanduser()
    if not (root / "config.json").is_file():
        add("checkpoint", "blocked", f"{option} has no readable config.json: {root}")
        return
    if model is not None and not _checkpoint_of(root, model, add):
        return
    if not weights:
        add(
            "checkpoint",
            "ok",
            f"Found config.json at {root} for {option}; no weight file is read.",
        )
        return
    index = root / "model.safetensors.index.json"
    if not index.is_file():
        status = "unknown" if any(root.glob("*.safetensors")) else "blocked"
        add(
            "checkpoint",
            status,
            f"No shard index at {index}; checkpoint completeness was not established.",
        )
        return
    try:
        count, missing = indexed_shards(root)
        if missing:
            add(
                "checkpoint",
                "blocked",
                f"{len(missing)} indexed shards missing/empty at {root}; first: {missing[0]}",
            )
        else:
            add(
                "checkpoint",
                "ok",
                f"All {count} indexed shards are accessible at {root}; weight contents were not loaded or validated.",
            )
    except (OSError, ValueError, KeyError, TypeError) as error:
        add("checkpoint", "blocked", f"Cannot read checkpoint index {index}: {error}")


def _describes_gpu(database, gpu):
    """Return whether the PerfDB file describes ``gpu``; a run is registered only then."""
    from simopus.sdk.perfdb import engine, store

    with engine.use_database(database):
        return store.gpu_description(gpu) is not None


def assess_collection_environment(*, gpu, backend, perfdb_dir, node):
    """Assess common node and output conditions for standard or prepared jobs."""
    findings = []

    def add(area, status, message):
        findings.append(AssessmentFinding(area, status, message))

    if node.runtime_missing:
        add(
            "node",
            "blocked",
            f"The collection runtime cannot be imported: {node.error}; install its required PyTorch/runtime dependencies in the collector environment.",
        )
    elif node.error:
        add("node", "unknown", f"Cannot fully observe devices: {node.error}")
    elif node.hip_version is None or not node.devices:
        add(
            "node",
            "blocked",
            "No usable ROCm devices visible; start the collector container with the required GPU devices and HIP_VISIBLE_DEVICES.",
        )
    if node.framework_version is None:
        add(
            "framework",
            "unknown",
            f"No installed {backend} distribution was observed in this collection environment.",
        )
    else:
        add(
            "framework",
            "ok",
            f"Installed {backend}: {node.framework_version}; native API and kernel execution are not established by a version string.",
        )
    if node.available_memory_bytes is None:
        add(
            "host memory",
            "unknown",
            "Effective host/container memory could not be read.",
        )
    else:
        add(
            "host memory",
            "ok",
            f"Available within observed host/container limits: {node.available_memory_bytes} bytes; allocation requirements are reported separately.",
        )
    try:
        database = require_perfdb(perfdb_dir)
        free = shutil.disk_usage(database.parent).free
        readonly = hasattr(os, "statvfs") and bool(
            os.statvfs(database.parent).f_flag & os.ST_RDONLY
        )
        if (
            readonly
            or not os.access(database, os.W_OK)
            or not os.access(database.parent, os.W_OK)
        ):
            add(
                "output",
                "blocked",
                f"Database and its directory must be writable: {database}",
            )
        elif free == 0:
            add(
                "output",
                "blocked",
                f"No free storage for collection output: {database.parent}",
            )
        elif not _describes_gpu(database, gpu.strip().lower()):
            add(
                "output",
                "blocked",
                f"The PerfDB does not describe the GPU {gpu.strip().lower()!r}, so no "
                f"run can be registered for it: {database}. Add its hardware "
                "description with store.put_gpu.",
            )
        else:
            add(
                "output",
                "ok",
                f"Existing database is accessible; free output storage: {free} bytes. Collection output size is not estimated.",
            )
    except (OSError, RuntimeError, ValueError) as error:
        add("output", "blocked", str(error))
    return CollectAssessment(tuple(findings), node)


def assess_collection(
    config: CollectConfig,
    *,
    node: NodeResources | None = None,
    environment=None,
) -> CollectAssessment:
    """Assess the work of ``config`` in the current container without starting a run.

    The work is routed to Collections as collection would route it. Each task says how
    many devices a run point occupies and, when it has one, a description of the
    allocations a run point makes; a Collection without a description stays unknown. This
    does not estimate serving memory for an isolated kernel, change runtime flags, or
    claim that a graph will capture successfully. ``node`` allows an already observed
    snapshot to be assessed without HIP access.
    """
    from simopus.sdk.collector.session import plan_work
    from simopus.sdk.collector.tasks.base import resolve_reference

    env = {**os.environ, **(environment or {}), **dict(config.environment)}
    node = (
        node if node is not None else observe_collection_node(environment=environment)
    )
    findings = list(
        assess_collection_environment(
            gpu=config.gpu,
            backend=config.backend,
            perfdb_dir=config.perfdb_dir,
            node=node,
        ).findings
    )

    def add(area, status, message):
        findings.append(AssessmentFinding(area, status, message))

    units = []
    try:
        units = plan_work(config)
        effective_version = config.framework_build or node.framework_version
        if not effective_version and not node.error:
            add(
                "framework",
                "blocked",
                "The collector cannot resolve its runtime version; install the framework distribution or supply its actual source build with framework_build (--framework-build on the command line).",
            )
        add(
            "implementation",
            "ok",
            "Collections that supply the requested work: "
            + ", ".join(unit.label for unit in units)
            + "; native execution still requires a real trial.",
        )
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        add("implementation", "blocked", str(error))

    memory = MemoryAssessment(node)
    used_devices = set()
    collections = []
    for unit in units:
        label, task = unit.label, unit.collection.task
        # A server stores its rows under the model of its Collection; its one directory
        # is the target's.
        model = unit.collection_adapter.model if task.kind == "server" else None
        for option, (path, weights) in task.checkpoints(config.options).items():
            _checkpoint(path, option, add, weights=weights, model=model)
        reference = getattr(task, "requirements", None)
        describe = None if reference is None else resolve_reference(reference)
        if describe is None:
            add(
                label,
                "unknown",
                "Native storage, backend padding and extra collection allocations are not described by this Collection; no zero-memory assumption was made.",
            )
        # The shards the session executes of the unit, each with its device and its run
        # points. The session executes every start of the target as a unit of its own
        # and splits it into shards: the shards of one group execute at the same time,
        # and the groups, the kernel sources of a task that isolates them, one after the
        # other on the same devices.
        starts = task.starts(unit.points)
        placed, run_points = [], len(unit.points)
        try:
            for start in starts:
                for group in unit_shards(replace(unit, points=start), config):
                    for worker, shard in enumerate(group):
                        placed += [
                            (worker, shard.device, point, len(group))
                            for point in shard.share()
                        ]
            run_points = len(placed)
        except ValueError as error:
            # The session refuses the unit for it before it starts a worker.
            add(label, "blocked", str(error))
            placed = []
        # The order of the report, in which of two allocations of one size at one
        # stage the first is kept. A task that spreads its run points over parallel
        # workers is reported worker by worker: the run points of the first worker of
        # every group, then those of the second. Any other task is reported in the
        # order of the plan, also when its kernel sources or its starts execute one
        # after the other.
        if getattr(task, "spread", False) and config.parallel_workers > 1:
            placed.sort(key=lambda entry: entry[0])
        else:
            order = {id(point): place for place, point in enumerate(unit.points)}
            placed.sort(key=lambda entry: order.get(id(entry[2]), 0))
        collections.append(
            {
                "collection_adapter": unit.collection_adapter.name,
                "collection": unit.collection.name,
                "run_points": run_points,
            }
        )
        for worker, device, point, together in placed:
            ranks = task.devices(point, config.options)
            # A worker without a device executes where its task places its ranks.
            selected = tuple(range(ranks)) if device is None else (device,)
            if len(selected) < ranks or any(
                i < 0 or i >= len(node.devices) for i in selected
            ):
                add(
                    label,
                    "blocked" if not node.error else "unknown",
                    f"Needs {ranks} device(s) for a run point and {together} independent workers; only {len(node.devices)} devices are visible for the selected placement.",
                )
            used_devices.update(i for i in selected if 0 <= i < len(node.devices))
            if describe is None:
                continue
            source = point.inputs.get("kernel_source")
            try:
                requirements = describe(
                    dict(point.inputs),
                    environment=env,
                    kernel_sources=(source,) if source is not None else (),
                )
            except ValueError as error:
                add(label, "blocked", str(error))
                continue
            if not requirements:
                add(
                    label,
                    "unknown",
                    "No allocation description for this quantization/layout.",
                )
            memory.add(label, requirements, selected, worker=worker)

    for index in sorted(used_devices):
        actual = normalize_gpu_product_name(node.devices[index].name)
        if actual is None:
            add(
                "device identity",
                "unknown",
                f"Cannot identify the declared GPU SKU from device {index}: {node.devices[index].name}",
            )
        elif actual != config.gpu.strip().lower():
            add(
                "device identity",
                "blocked",
                f"Device {index} is {node.devices[index].name}, not the declared {config.gpu}; use the matching target and CollectPlan.",
            )
    stages, host_memory, memory_findings = memory.finish()
    findings.extend(memory_findings)
    # Repeated shapes should not turn the report into a log of every run point.
    unique = tuple(dict.fromkeys(findings))
    return CollectAssessment(unique, node, stages, host_memory, tuple(collections))
