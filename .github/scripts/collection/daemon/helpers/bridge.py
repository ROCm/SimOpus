# SPDX-License-Identifier: Apache-2.0
"""Verify the provenance of the runs using the pinned wheel and a disposable copy."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import simopus
from simopus.cli.collector.jobs.config import parse_command
from simopus.cli.collector.jobs.planning import CompletePlan, complete_plan
from simopus.sdk import list_runs, use_database
from simopus.sdk.perfdb import store
from simopus.sdk.perfdb.dspark_segment import OP as SEGMENT_OP
from simopus.sdk.perfdb.op_rows import op_spec
from simopus.sdk.perfdb.schema import (
    ROW_CLASSES,
    DsparkSegmentDecode,
    DsparkSegmentPrefill,
)


def check_sources(run_id, work):
    """Check the source and model of stored rows independently of shape coverage."""
    sources = defaultdict(set)
    for task in work.plan.tasks:
        spec = op_spec(task.op)
        if spec.name == SEGMENT_OP:
            for row_class in (DsparkSegmentPrefill, DsparkSegmentDecode):
                sources[row_class.__row__].update(task.kernel_sources)
        elif spec.row_name is not None:
            sources[spec.row_name].update(task.kernel_sources)
    for name in store.count_run_rows(run_id):
        if name not in sources:
            raise ValueError(
                f"run {run_id} {name} rows have no planned collection operation"
            )
        for row in store.run_rows(ROW_CLASSES[name], run_id):
            if getattr(row, "model_path", work.model) != work.model:
                raise ValueError(f"run {run_id} {name} row has a different model")
            # The row classes without this column derive their source from the operation.
            if hasattr(row, "kernel_source") and row.kernel_source not in sources[name]:
                raise ValueError(
                    f"run {run_id} {name} used unplanned kernel source {row.kernel_source}"
                )


def verify(directory, plan_file, config_file=None):
    with use_database(directory):
        document = json.loads(plan_file.read_bytes())
        plan = CompletePlan.from_dict(document)
        if config_file:
            # Bind the invocation plan to the input job as well as its recorded text.
            command, _ = parse_command(["--config", str(config_file)])
            expected = complete_plan(
                command.job(),
                plan.platform,
                base=config_file.parent,
                source=plan.source,
            )
            if expected.to_dict() != document:
                raise ValueError("invocation plan differs from the input job")
        runs = sorted(list_runs(directory), key=lambda r: r["run_id"])
        for run, work in zip(runs, plan.works, strict=True):
            if (
                run["status"] != "completed"
                or run["gpu"] != plan.platform.gpu
                or run["framework"] != plan.platform.framework
                or run["framework_build"] != plan.platform.framework_build
                or (work.model is not None and work.model not in run["models"])
            ):
                raise ValueError("run does not match the planned model or platform")
            check_sources(run["run_id"], work)


if __name__ == "__main__":
    revision, *paths = sys.argv[1:]
    if simopus.__revision__ != revision:
        raise RuntimeError("wrong installed revision")
    try:
        verify(*map(Path, paths))
    except (ValueError, KeyError) as error:
        print(error, file=sys.stderr)
        # Distinguish a provenance mismatch from a verifier that could not run.
        sys.exit(3)
