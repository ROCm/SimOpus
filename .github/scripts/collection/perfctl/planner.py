# SPDX-License-Identifier: Apache-2.0
# Adapted from SimOpus tests/release/dashboard/collect/test_deepseek_v41_flash.py.
# The bundle runs this CPU planner directly, without pytest or a source checkout.
"""Plan collection inputs with the installed SimOpus wheel and its operation registry."""

import json
import re
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

from simopus.cli.collector.jobs.config import Job, parse_command
from simopus.cli.collector.jobs.planning import (
    CompletePlan,
    Platform,
    Work,
    collections_of,
    complete_plan,
)
from simopus.cli.collector.jobs.workflow import plan_units
from simopus.sdk import generate_collect_plan, resolve_perfdb_dir, use_database

V41 = "deepseek-ai/DeepSeek-V4.1-Flash"
V41_ENGINE = {
    "chunked_prefill_size": 16384,
    "kv_cache_dtype": "fp8_e4m3",
    "max_running_requests": 64,
    "mem_fraction_static": 0.8,
    "swa_prefix_tails": 2048,
}
# The dashboard's fixed TP4 study uses a smaller request and cache budget.
V41_TP4_OVERRIDES = {
    "max_running_requests": 32,
    "mem_fraction_static": 0.7,
    "swa_prefix_tails": 1024,
}
V41_PASS_SECONDS = 43200
# Keep the release launch settings together. The image, device selection and
# checkpoint location are supplied separately by the worker.
INFERENCEX_RELEASE = "0.5.21"
INFERENCEX_ENGINE = {
    "chunked_prefill_size": 16384,
    "cuda_graph_backend_prefill": "disabled",
    "cuda_graph_max_bs_decode": 64,
    "enable_metrics": True,
    "log_level": "info",
    "max_running_requests": 64,
    "mem_fraction_static": 0.8,
    "prefill_decode_interval": 32,
    "reasoning_parser": "auto",
    "swa_prefix_tails": 2048,
    "tool_call_parser": "auto",
    "trust_remote_code": True,
    "watchdog_timeout": 3600,
}
INFERENCEX_ENVIRONMENT = {
    "AITER_BF16_FP8_MOE_BOUND": "0",
    "GPU_MAX_HW_QUEUES": "2",
    "HSA_NO_SCRATCH_RECLAIM": "0",
    "PYTHONNOUSERSITE": "1",
    "ROCM_QUICK_REDUCE_QUANTIZATION": "INT8",
    "SGLANG_CUDA_COREDUMP_BEFORE_CRASH": "0",
    "SGLANG_DEFAULT_THINKING": "1",
    "SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT": "per_rank",
    "SGLANG_DSV41_REASONING_EFFORT": "high",
    "SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE": "1",
    "SGLANG_OPT_HIP_FLYDSL_MXFP8": "1",
    "SGLANG_OPT_HIP_OPUS_SPARSE_PREFILL": "true",
    "SGLANG_PYSPY_DUMP_BEFORE_CRASH": "0",
    "SGLANG_SIMULATE_ACC_LEN": "3.51",
    "SGLANG_SIMULATE_ACC_METHOD": "match-expected",
    "SGLANG_SIMULATE_ACC_TOKEN_MODE": "real-draft-token",
    "SGLANG_TIMEOUT_KEEP_ALIVE": "900",
    "SGLANG_USE_AITER": "1",
    "SGLANG_USE_ROCM700A": "0",
    "TORCH_BLAS_PREFER_HIPBLASLT": "1",
    "TRITON_HIP_USE_ASYNC_COPY": "0",
}
# Collection, TP size, half-open cached prefix interval, expected run points.
V41_PARTS = {
    "tp2-1015808": ("dspark_segments", 2, (1015808, None), 42),
    "tp2-786432": ("dspark_segments", 2, (786432, 1015808), 43),
    "tp2-524288": ("dspark_segments", 2, (524288, 786432), 48),
    "tp2-393216": ("dspark_segments", 2, (393216, 524288), 48),
    "tp2-100000": ("dspark_segments", 2, (100000, 393216), 155),
    "tp2-14196": ("dspark_segments", 2, (14196, 100000), 168),
    "tp2-0": ("dspark_segments", 2, (0, 14196), 183),
    "tp4-786432": ("dspark_segments", 4, (786432, None), 84),
    "tp4-393216": ("dspark_segments", 4, (393216, 786432), 84),
    "tp4-65536": ("dspark_segments", 4, (65536, 393216), 204),
    "tp4-0": ("dspark_segments", 4, (0, 65536), 242),
    "prompts": ("server_prompt", None, None, 128),
}


def in_part(shape, tp, bounds):
    if tp is None:
        return True
    low, high = bounds
    return (
        shape["tp_size"] == tp
        and low <= shape["prefix_len"]
        and (high is None or shape["prefix_len"] < high)
    )


def measurement_devices(plan, parts):
    # The host-only timer still needs a GPU-visible environment for CLI checks.
    if all(
        unit.collection.name == "server_prompt" for _, units in parts for unit in units
    ):
        return 0
    devices = max(
        unit.collection.task.devices(point, config.options)
        for config, units in parts
        for unit in units
        for point in unit.points
    )
    return max(devices, plan.launch["parallel_workers"])


def family_parts(platform, checkpoint, directory, draft=None):
    """Partition the SDK's family plan and check the serialized work on CPU."""
    family = generate_collect_plan(
        f"{platform.gpu}_{platform.framework}_framework",
        version=platform.release,
        models=[V41],
    )
    inferencex = platform.release == INFERENCEX_RELEASE
    engine = INFERENCEX_ENGINE if inferencex else V41_ENGINE
    if draft:
        engine = {**engine, "speculative_draft_model_path": draft}
    output = directory / "plans"
    output.mkdir()
    parts = {}
    assigned = set()
    # The SDK also supplies TP8 and companion calibration. This release selects
    # only TP2, TP4 and server prompts, regardless of other family capabilities.
    selected = set()
    for key, (collection, tp, bounds, expected) in V41_PARTS.items():
        ops = {op for found in collections_of(V41, [collection]) for op in found.ops}
        tasks = []
        for i, task in enumerate(family.tasks):
            if task.op not in ops:
                continue
            shapes = []
            for j, shape in enumerate(task.shapes):
                if tp is None or shape["tp_size"] == tp:
                    selected.add((i, j))
                if in_part(shape, tp, bounds):
                    if (i, j) in assigned:
                        raise ValueError(f"overlapping family partitions at {key}")
                    assigned.add((i, j))
                    shapes.append(shape)
            if shapes:
                tasks.append(replace(task, shapes=shapes))
        work = replace(
            family,
            tasks=tuple(tasks),
            companion_ops=tuple(op for op in family.companion_ops if op in ops),
        )
        if tp:
            arguments = {"tp_size": tp, **engine}
            if tp == 4 and not inferencex:
                arguments.update(V41_TP4_OVERRIDES)
            job = Job(timeout=V41_PASS_SECONDS, engine_arguments=arguments)
        else:
            job = Job()
        launch = complete_plan(job, platform, base=directory).launch
        plan = CompletePlan(
            platform,
            works=(Work(V41, work),),
            launch={**launch, "checkpoint": {V41: checkpoint}},
            source={"description": f"{V41} release part {key}"},
        )
        path = output / f"{key}.json"
        path.write_text(json.dumps(plan.to_dict()), encoding="utf-8")
        parsed = CompletePlan.from_dict(json.loads(path.read_bytes()))
        routed = plan_units(parsed, directory)
        [(_, [unit])] = routed
        # Decode work is routed by the cached prefix preceding the prompt tail.
        # Crossing a cut would split work that needs the same prefix cache.
        if (
            unit.collection.name != collection
            or len(unit.points) != expected
            or measurement_devices(parsed, routed) != (tp or 0)
            or not all(in_part(p.inputs, tp, bounds) for p in unit.points)
        ):
            raise ValueError(
                f"unexpected {key} routing to {unit.label} with {len(unit.points)} points"
            )
        parts[key] = {"gpus": tp or 0, "points": len(unit.points)}
    if assigned != selected:
        raise ValueError("family work outside the release partitions")
    return {
        "parts": parts,
        "runtime_env": INFERENCEX_ENVIRONMENT if inferencex else {},
        "launch": {"checkpoint": {V41: checkpoint}, "engine_arguments": engine},
    }


class InvalidInput(Exception):
    """The job or plan cannot be planned as given. Planning it again cannot help."""


def require(ok, why):
    if not ok:
        raise ValueError(why)


def reason(error):
    return " ".join(f"{type(error).__name__}: {error}".split())


def refusal():
    """The base of upstream's own errors, where the pinned revision has one."""
    try:
        from simopus.schema import SimOpusError
    except ImportError:
        return ()
    return SimOpusError


def read_input(kind, platform, path, directory):
    if kind == "config":
        command, _ = parse_command(["--config", str(path)])
        plan = complete_plan(command.job(), platform, base=path.parent)
    else:
        # Read it as the collect command will. That reader refuses a repeated
        # key, where a plain JSON parser would silently keep the last value.
        from simopus.cli.collector.jobs.config import read_document

        document = read_document(path)[0]
        plan = CompletePlan.from_dict(document)
        if plan.platform != platform or plan.to_dict() != document:
            raise ValueError(
                "complete plan differs from its declared platform or format"
            )
    return plan, plan_units(plan, directory)


def identity(point):
    return point.op, json.dumps(dict(point.inputs), sort_keys=True, allow_nan=False)


def launches(routed):
    """List what can be measured apart, in plan order: work, unit, run points.

    The collect command executes each group of Task.starts() as a unit of its own.
    A start of an Engine is divided once more, by its size and by cached prefix.
    """
    return [
        (index, unit, group)
        for index, (_, units) in enumerate(routed)
        for unit in units
        for points in unit.collection.task.starts(unit.points)
        for group in engine_groups(unit, points)
    ]


# What tells the Engines of one Collection apart, as the run points name it.
ENGINE_AXES = ("tp_size", "prefix_len")


def engine_axes(point):
    """Return the tensor-parallel size and the cached prefix of a run point."""
    return tuple(point.inputs.get(axis) for axis in ENGINE_AXES)


def engine_groups(unit, points):
    """Divide the run points of one Engine start by its size and their cached prefix.

    One Engine has one tensor-parallel size: the collect command refuses run
    points of two sizes, so a job of both is measured as parts or not at all, and
    each part names the size of its Engine. An Engine serves its run points one
    after the other, shortest prefix first, and a request keeps its cache from
    point to point. Points behind the same prefix belong together. Points behind
    another prefix start from a cache of their own just as well, on an Engine of
    their own: the groups can run side by side.
    """
    if unit.collection.task.kind != "engine" or not all(
        value is None or type(value) is int
        for point in points
        for value in engine_axes(point)
    ):
        return [points]
    groups = {}
    for point in points:
        groups.setdefault(engine_axes(point), []).append(point)
    order = sorted(groups, key=lambda axes: [-1 if v is None else v for v in axes])
    return [groups[axes] for axes in order]


def started(routed):
    return [
        (unit.label, [identity(point) for point in points])
        for _, unit, points in launches(routed)
    ]


def run_setting(config, units):
    """Return what the workers of one run share: its model and declared environment."""
    from simopus.sdk.collector.adapters.catalog import all_collection_adapters
    from simopus.sdk.collector.session import run_model

    model = run_model(config, units)
    labels = [unit.label for unit in units]
    return model, [
        dict(adapter.run_environment(labels))
        for adapter in all_collection_adapters()
        if model is not None and adapter.model == model
    ]


def covered(plan, routed):
    """Count the work items a plan lists and the run points its routing executes."""
    from simopus.sdk.collector.adapters.catalog import plan_items

    found = Counter()
    for work, (_, units) in zip(plan.works, routed, strict=True):
        for item in plan_items(work.plan):
            shape = json.dumps(dict(item.shape), sort_keys=True, allow_nan=False)
            found[("item", work.model, item.op, item.kernel_source, shape)] += 1
        for unit in units:
            for point in unit.points:
                found[("point", work.model, unit.label, *identity(point))] += 1
    return found


def assign(plan, routed, found):
    """Give every plan work item to the start that executes it.

    Upstream routes an item to the Collection that lists its operation. In a unit
    with several starts, the run points its adapter makes of the item name one.
    """
    from simopus.sdk.collector.adapters.catalog import plan_items

    starts, owner = {}, {}
    for position, (index, unit, points) in enumerate(found):
        starts.setdefault((index, unit.label), []).append(position)
        for point in points:
            owner[(index, unit.label, identity(point))] = position
    chosen = [{} for _ in found]
    for index, (work, (_, units)) in enumerate(zip(plan.works, routed, strict=True)):
        # plan_items() lists a plan by task group, kernel source and shape.
        listed = [
            (g, k, s)
            for g, group in enumerate(work.plan.tasks)
            for k in range(len(group.kernel_sources))
            for s in range(len(group.shapes))
        ]
        for (g, k, s), item in zip(listed, plan_items(work.plan), strict=True):
            suppliers = [unit for unit in units if item.op in unit.collection.ops]
            require(len(suppliers) == 1, f"{item.op} is not work of one Collection")
            [unit] = suppliers
            places = set(starts[(index, unit.label)])
            if len(places) > 1:
                made = unit.collection_adapter().run_points(unit.collection, [item])
                places = {
                    owner.get((index, unit.label, identity(point))) for point in made
                }
            require(
                len(places) == 1 and None not in places,
                f"a {item.op} work item is not in one start of {unit.label}",
            )
            sources, shapes = chosen[places.pop()].setdefault(g, (set(), set()))
            sources.add(k)
            shapes.add(s)
    return chosen


def part_launch(launch, defaults, task):
    """Keep the launch parameters this task reads. Upstream refuses the others."""
    from simopus.cli.collector.jobs.workflow import _LAUNCH_OPTIONS

    read = task.reads()
    kept = dict(launch)
    for parameter, option in _LAUNCH_OPTIONS.items():
        if not launch[parameter]:
            continue
        if option not in read:
            kept[parameter] = defaults[parameter]
        elif read[option] is not None:
            kept[parameter] = {
                k: v for k, v in launch[parameter].items() if k in read[option]
            }
    return kept


def part_plan(plan, work, chosen, launch, key):
    """Keep the chosen kernel sources and shapes of every task group, in plan order."""
    tasks = []
    for g, group in enumerate(work.plan.tasks):
        if g in chosen:
            sources, shapes = chosen[g]
            kept = [x for k, x in enumerate(group.kernel_sources) if k in sources]
            tasks.append(
                replace(
                    group,
                    kernel_sources=tuple(kept),
                    shapes=[x for s, x in enumerate(group.shapes) if s in shapes],
                )
            )
    # Companion work takes its run points from the plan, not from work items.
    part = replace(work.plan, tasks=tuple(tasks), companion_ops=())
    return CompletePlan(
        plan.platform,
        works=(Work(work.model, part),),
        launch=launch,
        source={**plan.source, "part": key},
    )


def launch_parts(plan, routed, directory):
    """Return the text and resources of one verified plan per start, by part key.

    An input with a single start has none. Any exception means that some start
    cannot be isolated. Nothing is written here, so the input stays whole.
    """
    from simopus.cli.collector.jobs.workflow import _check_launch

    found = launches(routed)
    if len(found) < 2:
        return {}
    # A split must not accept a launch parameter that upstream refuses as a whole.
    _check_launch(plan, routed)
    chosen = assign(plan, routed, found)
    expected = started(routed)
    settings = [run_setting(config, units) for config, units in routed]
    defaults = complete_plan(Job(), plan.platform, base=directory).launch
    width = max(2, len(str(len(found) - 1)))
    parts, total = {}, Counter()
    for position, (index, unit, points) in enumerate(found):
        require(
            chosen[position],
            f"no plan work item gives the run points of {unit.label}",
        )
        # Valid as a controller part name: no "/", and no dot to end on or repeat.
        label = re.sub("[^a-zA-Z0-9_-]+", "-", unit.label)
        launch = part_launch(plan.launch, defaults, unit.collection.task)
        groups = engine_groups(unit, unit.points)
        if len(groups) > 1:
            # A part is named after what tells its Engine from the others of the unit.
            size, prefix = engine_axes(points[0])
            sizes, prefixes = zip(*(engine_axes(group[0]) for group in groups))
            if prefix is not None and len(set(prefixes)) > 1:
                label = f"prefix-{prefix}-{label}"
            if size is not None and len(set(sizes)) > 1:
                label = f"tp{size}-{label}"
                # One Engine cannot have two sizes. This one has that of its points.
                engine = {**launch["engine_arguments"], "tp_size": size}
                launch = {**launch, "engine_arguments": engine}
        key = f"{position:0{width}d}-{label}"[:80]
        text = json.dumps(
            part_plan(plan, plan.works[index], chosen[position], launch, key).to_dict()
        )
        # Check what the collect command will read, record and route at the site.
        document = json.loads(text)
        parsed = CompletePlan.from_dict(document)
        again = plan_units(parsed, directory)
        require(parsed.to_dict() == document, f"{key} is not recorded as written")
        require(
            [len(units) for _, units in again] == [1]
            and started(again) == [expected[position]],
            f"{key} does not route to exactly its start of {unit.label}",
        )
        _check_launch(parsed, again)
        # The workers of a run share settings that follow from all its Collections.
        require(
            run_setting(*again[0]) == settings[index],
            f"{unit.label} alone runs for another model or environment",
        )
        total += covered(parsed, again)
        spec = {"gpus": measurement_devices(parsed, again), "points": len(points)}
        parts[key] = (text, spec)
    require(
        total == covered(plan, routed), "the parts omit or repeat work of the input"
    )
    return parts


def inspect_input(kind, platform, argument, draft=None):
    """Plan one input: family, config or plan, or split-config or split-plan.

    A split kind asks for one part for all that can be measured apart: each start
    of a measured target, and each size and cached prefix of an Engine start. Its
    answer adds "parts" with their devices and run points, or says under "split"
    why an input that could be divided stays whole. Under "whole" it says why an
    input can only be measured as its parts.
    """
    directory = resolve_perfdb_dir()
    with use_database(directory):
        if kind == "family":
            return family_parts(platform, argument, directory, draft)
        split = kind.startswith("split-")
        whole = None
        try:
            plan, routed = read_input(
                kind.removeprefix("split-"), platform, Path(argument), directory
            )
            try:
                gpus = measurement_devices(plan, routed)
            except ValueError as error:
                # Engines of two sizes are no single part. Their parts may be.
                if not split:
                    raise
                gpus, whole = None, reason(error)
            result = {"gpus": gpus, "launch": plan.launch}
        except Exception as error:
            # A value of the wrong type and upstream's own refusals, such as an
            # unsupported quantization, are verdicts on the input as well.
            if not isinstance(error, (ValueError, KeyError, TypeError, refusal())):
                raise
            raise InvalidInput(reason(error)) from error
        if not split:
            return result
        try:
            parts = launch_parts(plan, routed, directory)
        except Exception as error:
            # Splitting is optional and runs code of whichever revision is pinned.
            # Whatever fails here, an input that is valid whole is a single part.
            if whole is not None:
                raise InvalidInput(whole) from error
            return {**result, "split": reason(error)}
        if whole is not None:
            if not parts:
                raise InvalidInput(whole)
            # Only the parts can be measured: the builder must keep them.
            result["whole"] = whole
            result["gpus"] = max(spec["gpus"] for _, spec in parts.values())
        if parts:
            output = directory / "plans"
            output.mkdir()
            for key, (text, _) in parts.items():
                (output / f"{key}.json").write_text(text, encoding="utf-8")
            result["parts"] = {key: spec for key, (_, spec) in parts.items()}
        return result


if __name__ == "__main__":
    kind, gpu, framework, argument, *extra = sys.argv[1:]
    try:
        planned = inspect_input(kind, Platform(gpu, framework), argument, *extra)
    except InvalidInput as error:
        # Distinguish an input that cannot be planned from a planner that failed to run.
        print(error, file=sys.stderr)
        sys.exit(3)
    print(json.dumps(planned))
