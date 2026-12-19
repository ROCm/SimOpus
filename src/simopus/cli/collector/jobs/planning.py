"""Turn a collect job into the complete plan of a collection, and back.

A job names models and operations. The **complete plan** is what the job means on one
platform: for every run, the operations, shapes and kernel sources it collects (a
CollectPlan), with the launch parameters. It holds everything a collection needs, so a
plan written with ``--write-plan`` and collected with ``--plan`` repeats the collection
of the job::

    schema_version: 4
    platform: {gpu: mi355x, framework: sglang, framework_build: 0.5.22.dev7+g01}
    runs:
      - model: deepseek-ai/DeepSeek-R1
        plan: {...}                       # a CollectPlan
      - model: null                       # operations that belong to no model
        plan: {...}
    launch: {checkpoint: {}, parallel_workers: 1, timeout: null, server_arguments: "",
             engine_arguments: {}, acceptance_law: null}
    source: {description: "...", job: "<text of the job file>", command: [...]}

The platform is observed where the command runs: the GPU from the visible devices and
the build of the installed framework. The models that are supported and the kernels a
model needs follow from them.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from simopus.cli.collector.jobs.config import Entry, Job, JobError
from simopus.sdk import (
    CollectPlan,
    collection_adapter_for_model,
    framework_release_version,
    generate_collect_plan,
    get_collection_adapter,
    merge_collect_plans,
    normalize_gpu_product_name,
    operation_collect_plan,
)

PLAN_SCHEMA_VERSION = 4
BACKEND = "sglang"

# Model grid axis -> the planner's variable of the phase it belongs to.
_SHARED = {
    "batch_size": "B",
    "tp_size": "tp",
    "attention_dp_size": "attention_dp_size",
    "moe_ep_size": "ep",
}
_PREFILL = {"prefill_extend_len": "E", "prefill_prefix_len": "P"}
_DECODE = {
    "decode_prefix_len": "G",
    "target_attention_variant": "target_attention_variant",
}


@dataclass(frozen=True)
class Work:
    """One part of a collection: a plan of a model or of operations.

    ``model`` is the model the run belongs to, or ``None`` for operations collected
    without one.
    """

    model: str | None
    plan: CollectPlan


@dataclass(frozen=True)
class Platform:
    """Where a collection runs: the GPU model and the build of the installed framework."""

    gpu: str
    framework_build: str
    framework: str = BACKEND

    @property
    def release(self) -> str:
        """The framework release of the build, which selects the supported models."""
        return framework_release_version(self.framework_build)


@dataclass(frozen=True)
class CompletePlan:
    """What one collect command collects on one platform, and how it is launched."""

    platform: Platform
    works: tuple[Work, ...]
    launch: Mapping[str, Any]
    source: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": PLAN_SCHEMA_VERSION,
            "platform": {
                "gpu": self.platform.gpu,
                "framework": self.platform.framework,
                "framework_build": self.platform.framework_build,
            },
            "runs": [
                {"model": work.model, "plan": work.plan.to_dict()}
                for work in self.works
            ],
            "launch": dict(self.launch),
            "source": dict(self.source),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CompletePlan:
        """Read a complete plan as ``to_dict`` writes it, checking every value.

        The launch parameters are checked as those of a job, the parts against their
        plans: a part names the model of its CollectPlan (``null`` for operations
        without a model).

        Raises:
            JobError: the document is not a complete plan of this version.
        """
        expected = {"schema_version", "platform", "runs", "launch", "source"}
        if set(data) != expected or data["schema_version"] != PLAN_SCHEMA_VERSION:
            raise JobError(
                f"not a complete plan of schema_version {PLAN_SCHEMA_VERSION}: it has "
                f"the fields {sorted(data)}"
            )
        try:
            platform = Platform(**data["platform"])
            if not all(
                isinstance(value, str) and value
                for value in (
                    platform.gpu,
                    platform.framework,
                    platform.framework_build,
                )
            ):
                raise ValueError(
                    "platform: gpu, framework and framework_build are text"
                )
            if not isinstance(data["runs"], list) or not data["runs"]:
                raise ValueError("runs: a nonempty list of parts")
            works = [_work(index, run) for index, run in enumerate(data["runs"])]
            launch = dict(data["launch"])
            if set(launch) != set(_launch(Job())):
                raise ValueError(f"launch has the fields {sorted(launch)}")
            checkpoints = launch["checkpoint"]
            if not isinstance(checkpoints, dict) or not all(
                isinstance(model, str)
                and isinstance(path, str)
                and Path(path).is_absolute()
                for model, path in checkpoints.items()
            ):
                raise ValueError("launch.checkpoint: model -> absolute directory")
            job = Job.model_validate(
                {key: value for key, value in launch.items() if key != "checkpoint"}
            )
            if not isinstance(data["source"], dict):
                raise ValueError("source: a mapping")
        except ValidationError as error:
            problems = "; ".join(
                f"launch.{'.'.join(map(str, problem['loc']))}: "
                f"{problem['msg'].removeprefix('Value error, ')}"
                for problem in error.errors()
            )
            raise JobError(f"the complete plan cannot be read: {problems}") from error
        except (KeyError, TypeError, ValueError) as error:
            raise JobError(f"the complete plan cannot be read: {error}") from error
        return cls(
            platform, tuple(works), _launch(job, checkpoints), dict(data["source"])
        )


def _work(index: int, run: Any) -> Work:
    """Return one part of a complete plan.

    Raises:
        ValueError: the part is malformed or names another model than its content.
    """
    label = f"runs[{index}]"
    if not isinstance(run, dict) or "model" not in run:
        raise ValueError(f"{label}: a mapping with model")
    model = run["model"]
    if model is not None and not isinstance(model, str):
        raise ValueError(f"{label}.model: a model or null")
    if set(run) != {"model", "plan"}:
        raise ValueError(f"{label} has the fields {sorted(run)}")
    plan = CollectPlan.from_dict(run["plan"])
    if tuple(plan.models) != ((model,) if model is not None else ()):
        raise ValueError(
            f"{label}.model is {model!r}, but its plan is for {list(plan.models)}"
        )
    return Work(model, plan)


def observed_platform(node: Any, framework_build: str | None = None) -> Platform | None:
    """Return the platform of an observed node, or ``None`` when it shows no GPU.

    ``framework_build`` is the build the operator declared for a framework that is not
    installed as a distribution; it takes the place of the observed one.

    Example:
        A node with ``AMD Instinct MI355X`` devices and SGLang ``0.5.22.dev7+g01`` ->
        ``Platform("mi355x", "0.5.22.dev7+g01")``.

    Raises:
        JobError: the visible devices are of several GPU models, or a GPU is visible
            and the framework is not.
    """
    gpus = {normalize_gpu_product_name(device.name) for device in node.devices}
    if len(gpus) > 1:
        raise JobError(
            f"the visible devices are of several GPU models: {sorted(map(str, gpus))}"
        )
    gpu = next(iter(gpus), None)
    build = framework_build or node.framework_version
    if gpu is None:
        return None
    if build is None:
        reason = getattr(node, "error", None)
        raise JobError(
            f"a {gpu} GPU is visible but {BACKEND} is not"
            + (f": {reason}" if reason else "")
            + "; install it, or declare its build with --framework-build"
        )
    return Platform(gpu, build)


def _launch(job: Job, checkpoints: Mapping[str, str] | None = None) -> dict[str, Any]:
    return {
        "checkpoint": dict(checkpoints or {}),
        "parallel_workers": job.parallel_workers,
        "timeout": job.timeout,
        "server_arguments": job.server_arguments,
        "engine_arguments": dict(job.engine_arguments),
        "acceptance_law": job.acceptance_law,
    }


def _values(grid: Any, names: Mapping[str, str]) -> dict[str, list[Any]]:
    return {
        variable: list(getattr(grid, axis))
        for axis, variable in names.items()
        if getattr(grid, axis) is not None
    }


def collections_of(model: str, names: Sequence[str]) -> list[Any]:
    """Return the Collections a model entry lists, of its adapter or of ``generic``."""
    adapters = (collection_adapter_for_model(model), get_collection_adapter("generic"))
    available = {
        c.name: c for adapter in reversed(adapters) for c in adapter.collections
    }
    unknown = sorted(set(names) - set(available))
    if unknown:
        raise JobError(
            f"{model} has no Collection {unknown}; it has {sorted(available)}"
        )
    return [available[name] for name in names]


def _model_plan(name: str, entry: Entry, platform: Platform) -> CollectPlan:
    """Return the plan of one model entry: its phases planned over its grid."""
    grid = entry.model_grid()
    capability = f"{platform.gpu}_{platform.framework}_framework"
    shared = _values(grid, _SHARED)
    if grid.kv_cache_dtype is not None:
        shared["kv_cache_dtype"] = list(grid.kv_cache_dtype)
    plans = []
    for phase, lengths, axes, modes in (
        ("prefill", grid.prefill_extend_len, _PREFILL, grid.prefill_exec_mode),
        ("decode", grid.decode_prefix_len, _DECODE, grid.decode_exec_mode),
    ):
        if lengths is None:
            continue
        scan = {**shared, **_values(grid, axes)}
        if modes is not None:
            scan["exec_mode"] = list(modes)
        try:
            plans.append(
                generate_collect_plan(
                    capability,
                    version=platform.release,
                    models=[entry.model],
                    scan_grid=scan,
                    phases=(phase,),
                )
            )
        except (KeyError, ValueError, NotImplementedError) as error:
            raise JobError(f"collect.{name}: {str(error).strip(chr(34))}") from error
    plan = merge_collect_plans(plans)
    if entry.collections:
        kept = {
            op
            for c in collections_of(str(entry.model), entry.collections)
            for op in c.ops
        }
        tasks = tuple(task for task in plan.tasks if task.op in kept)
        companions = tuple(op for op in plan.companion_ops if op in kept)
        if not tasks and not companions:
            raise JobError(
                f"collect.{name}: the Collections {entry.collections} receive no work "
                "from this grid"
            )
        plan = replace(plan, tasks=tasks, companion_ops=companions)
    return plan


def checkpoints(job: Job, base: Path) -> dict[str, str]:
    """Return ``{model: absolute weights directory}`` of the entries that name one.

    ``base`` starts a relative directory.

    Raises:
        JobError: two entries name different directories for one model.
    """
    paths: dict[str, str] = {}
    for name, entry in job.collect.items():
        if entry.checkpoint is None:
            continue
        path = str((base / entry.checkpoint).absolute())
        if paths.setdefault(str(entry.model), path) != path:
            raise JobError(
                f"collect.{name}: {entry.model} already has the checkpoint "
                f"{paths[str(entry.model)]}"
            )
    return paths


def operation_plan(job: Job) -> CollectPlan | None:
    """Return the plan of the ``op`` entries of ``job``, or ``None`` when it has none.

    It needs the PerfDB (its registry and dispatch rows) and no platform.

    Raises:
        JobError: an operation belongs to a model, or a shape cannot be planned.
    """
    operations: dict[str, list[dict[str, Any]]] = {}
    for entry in job.collect.values():
        if entry.op is None:
            continue
        axes = list(entry.grid)
        operations.setdefault(entry.op, []).extend(
            dict(zip(axes, values))
            for values in itertools.product(*(entry.grid[axis] for axis in axes))
        )
    if not operations:
        return None
    try:
        return operation_collect_plan(operations)
    except (KeyError, ValueError) as error:
        raise JobError(f"collect: {str(error).strip(chr(34))}") from error


def complete_plan(
    job: Job,
    platform: Platform,
    *,
    base: Path,
    source: Mapping[str, Any] | None = None,
) -> CompletePlan:
    """Return the complete plan of ``job`` on ``platform``.

    The entries of one model become one plan, and the ``op`` entries one plan without a
    model. ``base`` is the directory relative weights directories start at.

    Raises:
        JobError: naming the entry that cannot be planned.
    """
    by_model: dict[str, list[CollectPlan]] = {}
    for name, entry in job.collect.items():
        if entry.model is not None:
            by_model.setdefault(entry.model, []).append(
                _model_plan(name, entry, platform)
            )
    works = [
        Work(model, merge_collect_plans(plans)) for model, plans in by_model.items()
    ]
    operations = operation_plan(job)
    if operations is not None:
        works.append(Work(None, operations))
    return CompletePlan(
        platform,
        tuple(works),
        _launch(job, checkpoints(job, base)),
        dict(source or {}),
    )


__all__ = [
    "PLAN_SCHEMA_VERSION",
    "CompletePlan",
    "Work",
    "complete_plan",
    "checkpoints",
    "collections_of",
    "operation_plan",
    "Platform",
    "observed_platform",
]
