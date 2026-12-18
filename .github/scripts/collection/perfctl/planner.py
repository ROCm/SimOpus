# SPDX-License-Identifier: Apache-2.0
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
    complete_plan,
)
from simopus.cli.collector.jobs.workflow import plan_units
from simopus.sdk import resolve_perfdb_dir, use_database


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
    """List what is started apart, in plan order: work, unit, run points.

    A part is one start of a measured target: one process, one Engine, one load of
    a model. The collect command executes each group of Task.starts() as a unit
    of its own, and Engines of two sizes are two starts.
    """
    return [
        (index, unit, group)
        for index, (_, units) in enumerate(routed)
        for unit in units
        for points in unit.collection.task.starts(unit.points)
        for group in engine_starts(unit, points)
    ]


def engine_starts(unit, points):
    """Divide the run points of an Engine Collection by the size of their Engine.

    One Engine has one tensor-parallel size. The collect command refuses run
    points of two sizes, so a job of both is measured as one part for each size or
    not at all, and each part names the size of its Engine. Nothing else divides
    the points: how many requests a forward holds, how long their prompts are and
    how much of them the cache already holds is asked of the Engine that runs,
    and starting another Engine for it would only load the model again.
    """
    if unit.collection.task.kind != "engine" or not all(
        type(point.inputs.get("tp_size")) is int for point in points
    ):
        return [points]
    groups = {}
    for point in points:
        groups.setdefault(point.inputs["tp_size"], []).append(point)
    return [groups[size] for size in sorted(groups)]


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
        if len(engine_starts(unit, unit.points)) > 1:
            # One Engine cannot have two sizes. This one has that of its run points.
            size = points[0].inputs["tp_size"]
            label = f"tp{size}-{label}"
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


def inspect_input(kind, platform, argument):
    """Plan one input: config or plan, or split-config or split-plan.

    A split kind asks for one part for each start of a measured target, the
    Engines of two sizes being two starts. Its answer adds "parts" with their
    devices and run points, or says under "split" why an input that could be
    divided stays whole. Under "whole" it says why an input can only be measured
    as its parts.
    """
    directory = resolve_perfdb_dir()
    with use_database(directory):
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
    kind, gpu, framework, argument = sys.argv[1:]
    try:
        planned = inspect_input(kind, Platform(gpu, framework), argument)
    except InvalidInput as error:
        # Distinguish an input that cannot be planned from a planner that failed to run.
        print(error, file=sys.stderr)
        sys.exit(3)
    print(json.dumps(planned))
