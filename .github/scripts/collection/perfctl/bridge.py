# SPDX-License-Identifier: Apache-2.0
# Adapted from SimOpus tests/support/{run_rows,gpu_collection}.py.
# Missing work is always a failure, including work a worker reports as skipped.
"""Verify the rows of each run using only the pinned wheel and a disposable copy."""

import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import simopus
from simopus.cli.collector.jobs.config import parse_command
from simopus.cli.collector.jobs.planning import CompletePlan, complete_plan
from simopus.cli.collector.jobs.workflow import plan_units
from simopus.sdk import list_runs, open_runs, use_database
from simopus.sdk.collector.adapters.catalog import plan_items
from simopus.sdk.collector.adapters.deepseek_v41_dspark import (
    segment_point,
    work_columns,
)
from simopus.sdk.perfdb import dspark, dspark_segment, store
from simopus.sdk.perfdb.calibration import calibrated_models
from simopus.sdk.perfdb.op_rows import op_spec
from simopus.sdk.perfdb.row_schema import row_identity, row_kernel_source
from simopus.sdk.perfdb.schema import ROW_CLASSES

LEAKED_MEMORY = re.compile(
    r"resource_tracker: There appear to be [1-9]\d* leaked shared_memory objects"
)
QUEUE_NOT_RELEASED = (
    "the message queue of SGLang's tensor-parallel group was not released"
)


def named(identity, kernel_source=None):
    fields = dict(identity)
    if kernel_source is not None:
        fields["kernel_source"] = kernel_source
    return json.dumps(fields, sort_keys=True, allow_nan=False)


def stored(database, op, spec, fill):
    if spec.name == dspark_segment.OP:
        # Rebuild each measured segment through the SDK, including its full
        # request vector. Equal aggregate token counts can mask a different batch.
        variants = defaultdict(set)
        for row in dspark.stored_segment_rows(database) or ():
            query = dspark_segment.NativeSegmentQuery(
                row["segment_kind"], row["module_variant"]
            )
            shape = query.to_shape()
            _, columns = work_columns(json.loads(query.module_variant))
            requests = columns["requests"]
            budget = segment_point(shape)["sampling_params"]["max_new_tokens"]
            if len(set(map(tuple, requests))) != 1 or requests[0][2] != budget:
                raise ValueError("DSpark request vector differs from the planned batch")
            variants[shape["phase"], query.module_variant].add(query.segment_kind)
            yield named(spec.plan_identity(shape))
        for (phase, _), kinds in variants.items():
            if kinds != set(dspark_segment.KINDS[phase]):
                raise ValueError(f"DSpark {phase} realization is missing segments")
        return
    for row in database.read_rows(op) or ():
        yield named(row_identity(spec, row, fill=fill), row_kernel_source(spec, row))


def check_run(directory, run_id, config, units):
    database = open_runs([run_id], perfdb_dir=directory)
    planned = defaultdict(list)
    for item in plan_items(config.collect_plan):
        planned[item.op].append(item)
    read = 0
    for op, items in planned.items():
        spec = op_spec(op)
        identities = [spec.plan_identity(item.shape) for item in items]
        # Some model constants are implicit in the row schema. Supply a value
        # only when all planned shapes of the operation agree on it.
        fill = {
            field: value
            for field, value in identities[0].items()
            if all(other.get(field) == value for other in identities)
        }
        expected = {
            named(
                identity, None if spec.name == dspark_segment.OP else item.kernel_source
            )
            for identity, item in zip(identities, items, strict=True)
        }
        rows = list(stored(database, op, spec, fill))
        read += len(rows)
        # Distinct observed DSpark realizations can answer the same work item.
        found = set(rows)
        if expected != found:
            missing, extra = expected - found, found - expected
            raise ValueError(
                f"run {run_id} {op} missing {len(missing)} {sorted(missing)[:5]}, "
                f"unexpected {len(extra)} {sorted(extra)[:5]}"
            )
    counts = store.count_run_rows(run_id)
    if read != sum(counts.values()):
        raise ValueError(f"run {run_id} contains rows outside its plan")
    for row_name in counts:
        for row in store.run_rows(ROW_CLASSES[row_name], run_id):
            if not (math.isfinite(row.latency_ms) and row.latency_ms > 0):
                raise ValueError(f"run {run_id} has an invalid {row_name} latency")
    if any(unit.label == "generic/calibration" for unit in units):
        if not calibrated_models([run_id]):
            raise ValueError(f"run {run_id} has no layer-overhead calibration")
    stderr = (store.run_output(run_id) or {}).get("stderr") or ""
    if LEAKED_MEMORY.search(stderr) or QUEUE_NOT_RELEASED in stderr:
        raise ValueError(f"run {run_id} leaked shared memory")


def verify(directory, plan_file, config_file=None):
    with use_database(directory):
        document = json.loads(plan_file.read_bytes())
        plan = CompletePlan.from_dict(document)
        if config_file:
            # Re-plan from the bound job. Its text alone cannot prove that the
            # recorded plan covered the whole grid.
            command, _ = parse_command(["--config", str(config_file)])
            expected = complete_plan(
                command.job(),
                plan.platform,
                base=config_file.parent,
                source=plan.source,
            )
            if expected.to_dict() != document:
                raise ValueError("invocation plan differs from the input job")
        parts = plan_units(plan, directory)
        runs = sorted(list_runs(directory), key=lambda r: r["run_id"])
        for run, work, (config, units) in zip(runs, plan.works, parts, strict=True):
            if (
                run["status"] != "completed"
                or run["gpu"] != plan.platform.gpu
                or run["framework"] != plan.platform.framework
                or run["framework_build"] != plan.platform.framework_build
                or (work.model is not None and work.model not in run["models"])
            ):
                raise ValueError("run does not match the planned model or platform")
            check_run(directory, run["run_id"], config, units)


if __name__ == "__main__":
    revision, *paths = sys.argv[1:]
    if simopus.__revision__ != revision:
        raise RuntimeError("wrong installed revision")
    try:
        verify(*map(Path, paths))
    except (ValueError, KeyError) as error:
        print(error, file=sys.stderr)
        # Distinguish invalid data from a verifier or container that failed to run.
        sys.exit(3)
