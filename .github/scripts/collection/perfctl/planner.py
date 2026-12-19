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


def checkpoint_needs(plan, parts):
    """Record only readers in this task, even if the launch names other targets."""
    readers = {}
    for work, (config, units) in zip(plan.works, parts, strict=True):
        for unit in units:
            files = unit.collection.task.checkpoints(config.options)
            if work.model and "checkpoint" in files:
                readers[work.model] = (
                    readers.get(work.model, False) or files["checkpoint"][1]
                )
    return {"checkpoints": readers} if readers else {}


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

    One start is one process, one Engine or one server. The collect command
    executes each group of Task.starts() as a unit of its own, and Engines of two
    sizes are two starts.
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
    points of two sizes, so a job of both is measured as tasks or not at all, and
    a task names the size of its Engine.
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


# The work of a job is divided by the GPUs it needs. The work of four GPUs and
# that of two is divided once more, into this many tasks of nearly equal work:
# the first number that gives such tasks. Two tasks of four GPUs and four of two
# fill a node of eight. The work of any other number of GPUs is one task.
SHARES = {4: (2, 3), 2: (4, 5, 6, 7)}
# Work expected to end within these seconds is not divided once more.
SMALL = 600
# A job becomes this many tasks at most.
MOST = 10
# Tasks are of nearly equal work while the longest is expected to take at most
# this many times the shortest.
NEARLY = 1.25
# What work is expected to take, in seconds: a start before its first run point
# and a run point after it, by kind of task. An Engine and a server load a model
# first. These are what collections of DeepSeek V4.1 Flash took on MI355X at
# TP2. They order work and tell minutes from hours: nothing is limited by them.
START = {"engine": 330, "server": 330}
POINT = {"engine": 12, "server": 12}
OTHER = (30, 1)
# Tokens a second at which an Engine prefills the prompts its forwards start from.
PREFILL = 40000


class Expected:
    """Seconds a task is expected to take: its starts, run points and prefilled prompts."""

    def __init__(self, seconds=0.0, start=None, cached=()):
        self.seconds, self.start, self.cached = seconds, start, list(cached)

    def with_point(self, start, kind, point):
        """Return what the task is expected to take with one more run point."""
        if start == self.start:
            grown = Expected(self.seconds, start, self.cached)
        else:
            # Another start within the task: a process, an Engine or a server.
            grown = Expected(self.seconds + START.get(kind, OTHER[0]), start)
        grown.seconds += POINT.get(kind, OTHER[1])
        size, prefix = point.inputs.get("batch_size"), point.inputs.get("prefix_len")
        if kind == "engine" and type(size) is int and type(prefix) is int:
            # A request keeps its prompt from run point to run point, and the
            # prefixes of a run grow: an Engine prefills what a run point asks
            # beyond the longest prefix its requests had.
            grown.cached += [0] * (size - len(grown.cached))
            for request in range(size):
                if prefix > grown.cached[request]:
                    grown.seconds += (prefix - grown.cached[request]) / PREFILL
                    grown.cached[request] = prefix
        return grown


def shares(atoms, count):
    """Cut run points into ``count`` tasks of nearly equal work, in their order.

    ``atoms`` are (start, kind, run point) in plan order, the order a start
    measures in. Each task takes the run points that follow those of the task
    before, so an Engine prefills the longest prefix of its own points only.
    Return where each task begins and the seconds each is expected to take.

    Example:
        Five run points of a second each behind a start of thirty seconds, in
        two tasks: ``([0, 3], [33.0, 32.0])``. Each task starts for itself.
    """

    def cut(target):
        begins, seconds, task = [0], [], Expected()
        for position, atom in enumerate(atoms):
            wanted = count - len(begins)
            grown = task.with_point(*atom)
            # A task ends where one more run point would take it further from the
            # target than it is, and every task gets a run point.
            if (
                position > begins[-1]
                and wanted
                and (
                    len(atoms) - position == wanted
                    or grown.seconds - target > target - task.seconds
                )
            ):
                seconds.append(task.seconds)
                begins.append(position)
                task = Expected().with_point(*atom)
            else:
                task = grown
        return begins, [*seconds, task.seconds]

    whole = Expected()
    for atom in atoms:
        whole = whole.with_point(*atom)
    best, target, seen = None, whole.seconds / count, set()
    # Every task starts and prefills for itself, which the target learns from the
    # tasks it gave. A few rounds settle it.
    while target not in seen and len(seen) < 16:
        seen.add(target)
        division = cut(target)
        if best is None or spread(division) < spread(best):
            best = division
        target = sum(division[1]) / count
    return best


def spread(division):
    """Return how many times the shortest task the longest is expected to take."""
    return max(division[1]) / min(division[1])


def needed(plan, config, unit, points):
    """Return the GPUs one start of a Collection needs."""
    if len(engine_starts(unit, unit.points)) > 1:
        # An Engine of the size of its run points: the task names that size.
        return max(points[0].inputs["tp_size"], plan.launch["parallel_workers"])
    return measurement_devices(plan, [(config, [replace(unit, points=points)])])


def divide(plan, routed, found):
    """Return the tasks of a job: GPUs, share, seconds expected and what each holds.

    The starts are first put together by the GPUs they need, most GPUs first. A
    task holds starts or, where the work of a GPU count is divided once more,
    the run points of a start that follow one another.
    """
    groups = {}
    for position, (index, unit, points) in enumerate(found):
        gpus = needed(plan, routed[index][0], unit, points)
        groups.setdefault(gpus, []).extend(
            (position, unit.collection.task.kind, point) for point in points
        )
    spare = MOST - len(groups)
    tasks = []
    for gpus in sorted(groups, reverse=True):
        atoms = groups[gpus]
        division = shares(atoms, 1)
        ways = [
            count
            for count in SHARES.get(gpus, ())
            if count - 1 <= spare and count <= len(atoms)
        ]
        if division[1][0] > SMALL and ways:
            tried = [shares(atoms, count) for count in ways]
            # The first number of tasks that are nearly equal, else the nearest.
            division = next(
                (given for given in tried if spread(given) <= NEARLY),
                min(tried, key=spread),
            )
            spare -= len(division[0]) - 1
        begins, seconds = division
        for share, begin in enumerate(begins):
            held = {}
            for position, _, point in atoms[begin : (begins + [len(atoms)])[share + 1]]:
                held.setdefault(position, []).append(point)
            pieces = [
                (*found[position][:2], points) for position, points in held.items()
            ]
            tasks.append((gpus, (share + 1, len(begins)), seconds[share], pieces))
    return tasks


def part_launch(launch, defaults, tasks):
    """Keep the launch parameters these tasks read. Upstream refuses the others."""
    from simopus.cli.collector.jobs.workflow import _LAUNCH_OPTIONS

    read = {}
    for task in tasks:
        for option, keys in task.reads().items():
            known = read.get(option, frozenset())
            read[option] = None if keys is None or known is None else known | keys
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


def part_plan(plan, chosen, launch, key):
    """Keep the chosen kernel sources and shapes of every task group, in plan order.

    ``chosen`` maps a work of the plan to its task groups, and each of them to
    the kernel sources and shapes that stay.
    """
    works = []
    for index in sorted(chosen):
        work, tasks = plan.works[index], []
        for g, group in enumerate(work.plan.tasks):
            if g in chosen[index]:
                sources, shapes = chosen[index][g]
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
        works.append(Work(work.model, part))
    return CompletePlan(
        plan.platform,
        works=tuple(works),
        launch=launch,
        source={**plan.source, "part": key},
    )


def part_key(position, gpus, share, pieces):
    """Name a task: its place in the job, its GPUs, its share and what it measures."""
    labels = list(dict.fromkeys(unit.label for _, unit, _ in pieces))
    # Valid as a controller part name: no "/", and no dot to end on or repeat.
    label = re.sub("[^a-zA-Z0-9_-]+", "-", labels[0])
    if len(labels) > 1:
        label += f"-and-{len(labels) - 1}-more"
    number, of = share
    part = f"-{number}of{of}" if of > 1 else ""
    return f"{position:02d}-{gpus}gpu{part}-{label}"[:80]


def launch_parts(plan, routed, directory):
    """Return the text and resources of one verified plan per task, by part key.

    An input that is one task has none. Any exception means that some task
    cannot be isolated. Nothing is written here, so the input stays whole.
    """
    from simopus.cli.collector.jobs.workflow import _check_launch

    tasks = divide(plan, routed, launches(routed))
    if len(tasks) < 2:
        return {}
    # A split must not accept a launch parameter that upstream refuses as a whole.
    _check_launch(plan, routed)
    pieces = [piece for *_, held in tasks for piece in held]
    items = iter(assign(plan, routed, pieces))
    settings = [run_setting(config, units) for config, units in routed]
    defaults = complete_plan(Job(), plan.platform, base=directory).launch
    parts, total = {}, Counter()
    for position, (gpus, share, seconds, held) in enumerate(tasks):
        chosen, sizes = {}, set()
        for index, unit, points in held:
            mine = next(items)
            require(mine, f"no plan work item gives the run points of {unit.label}")
            for g, (sources, shapes) in mine.items():
                kept = chosen.setdefault(index, {}).setdefault(g, (set(), set()))
                kept[0].update(sources)
                kept[1].update(shapes)
            if len(engine_starts(unit, unit.points)) > 1:
                sizes.add(points[0].inputs["tp_size"])
        key = part_key(position, gpus, share, held)
        launch = part_launch(
            plan.launch, defaults, [unit.collection.task for _, unit, _ in held]
        )
        if sizes:
            # One Engine cannot have two sizes. This one has that of its run points.
            (size,) = sizes
            engine = {**launch["engine_arguments"], "tp_size": size}
            launch = {**launch, "engine_arguments": engine}
        text = json.dumps(part_plan(plan, chosen, launch, key).to_dict())
        # Check what the collect command will read, record and route at the site.
        document = json.loads(text)
        parsed = CompletePlan.from_dict(document)
        again = plan_units(parsed, directory)
        require(parsed.to_dict() == document, f"{key} is not recorded as written")
        require(
            started(again)
            == [
                (unit.label, [identity(point) for point in points])
                for _, unit, points in held
            ],
            f"{key} does not route to exactly its starts",
        )
        _check_launch(parsed, again)
        # The workers of a run share settings that follow from all its Collections.
        require(
            [run_setting(*run) for run in again]
            == [settings[index] for index in sorted(chosen)],
            f"{key} alone runs for another model or environment",
        )
        require(
            measurement_devices(parsed, again) == gpus,
            f"{key} alone needs other devices",
        )
        total += covered(parsed, again)
        spec = {
            "gpus": gpus,
            "points": sum(len(points) for *_, points in held),
            "seconds": round(seconds),
            **checkpoint_needs(parsed, again),
        }
        parts[key] = (text, spec)
    require(
        total == covered(plan, routed), "the parts omit or repeat work of the input"
    )
    return parts


def inspect_input(kind, platform, argument):
    """Plan one input: config or plan, or split-config or split-plan.

    A split kind asks for the tasks of the input. Its answer adds "parts" with
    their devices, their run points and the seconds they are expected to take,
    or says under "split" why an input that could be divided stays whole. Under
    "whole" it says why an input can only be measured as its parts.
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
            result = {
                "gpus": gpus,
                "launch": plan.launch,
                **checkpoint_needs(plan, routed),
            }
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
