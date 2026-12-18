#!/usr/bin/env python3
"""Write the complete plans of the DeepSeek V4.1 Flash family grid.

    SIMOPUS_PERFDB_DIR=DIR deepseek_v41_flash.py GPU FRAMEWORK_BUILD CHECKPOINT OUT

A collect job names a grid of its own, and the work SimOpus plans for the
family of a model is no grid: it follows from the default scan points of the
family. This writes that work as complete plans, which
`simopus collector --run --plan` collects: the speculative worker segments
at TP2 and at TP4, one plan for each size because one Engine has one size.
The Engine arguments and the pass limit are those of the release collection
in `perfctl/planner.py`.

A complete plan belongs to its platform. Write the plans again for another
GPU or framework build, and for another place of the checkpoint. DIR holds
an initialized PerfDB, whose operation registry planning reads.
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from perfctl.planner import (  # noqa: E402
    V41,
    V41_ENGINE,
    V41_PASS_SECONDS,
    V41_TP4_OVERRIDES,
)
from simopus.cli.collector.jobs.config import Job  # noqa: E402
from simopus.cli.collector.jobs.planning import (  # noqa: E402
    CompletePlan,
    Platform,
    Work,
    collections_of,
    complete_plan,
)
from simopus.sdk import (  # noqa: E402
    generate_collect_plan,
    resolve_perfdb_dir,
    use_database,
)

SIZES = (2, 4)


def plans(platform, checkpoint, directory):
    """Return the text of the plan of each tensor-parallel size, by file name."""
    family = generate_collect_plan(
        f"{platform.gpu}_{platform.framework}_framework",
        version=platform.release,
        models=[V41],
    )
    ops = {op for found in collections_of(V41, ["dspark_segments"]) for op in found.ops}
    written = {}
    for tp in SIZES:
        tasks = [
            replace(task, shapes=shapes)
            for task in family.tasks
            if task.op in ops
            and (shapes := [s for s in task.shapes if s["tp_size"] == tp])
        ]
        work = replace(
            family,
            tasks=tuple(tasks),
            companion_ops=tuple(op for op in family.companion_ops if op in ops),
        )
        arguments = {"tp_size": tp, **V41_ENGINE}
        if tp == 4:
            arguments.update(V41_TP4_OVERRIDES)
        job = Job(timeout=V41_PASS_SECONDS, engine_arguments=arguments)
        launch = complete_plan(job, platform, base=directory).launch
        plan = CompletePlan(
            platform,
            works=(Work(V41, work),),
            launch={**launch, "checkpoint": {V41: checkpoint}},
            source={"description": f"{V41} worker segments of the family at TP{tp}"},
        )
        text = json.dumps(plan.to_dict(), separators=(",", ":")) + "\n"
        written[f"deepseek-v41-flash-tp{tp}.json"] = text
    return written


if __name__ == "__main__":
    gpu, build, checkpoint, out = sys.argv[1:]
    directory = resolve_perfdb_dir()
    with use_database(directory):
        for name, text in plans(Platform(gpu, build), checkpoint, directory).items():
            Path(out, name).write_text(text, encoding="utf-8")
            print(name)
