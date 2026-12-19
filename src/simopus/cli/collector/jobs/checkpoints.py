"""Resolve the model directories used by the routed tasks of a collection."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from simopus.cli.collector.jobs.config import JobError
from simopus.cli.collector.jobs.planning import CompletePlan
from simopus.sdk import CollectConfig, WorkUnit
from simopus.sdk.collector.checkpoints import ensure_weights


def checkpoint_readers(config: CollectConfig, units: list[WorkUnit]) -> dict[str, bool]:
    """Return the target readers and whether each loads its trained weights.

    A separate draft has a path of its own. Only the task knows which load
    formats apply to the target and to a draft bundled with it.
    """
    readers = {}
    for unit in units:
        files = unit.collection.task.checkpoints(config.options)
        if "checkpoint" in files:
            readers[unit.label] = files["checkpoint"][1]
    return readers


def resolve_checkpoints(
    plan: CompletePlan,
    parts: list[tuple[CollectConfig, list[WorkUnit]]],
    *,
    dry_run: bool,
) -> CompletePlan:
    """Prepare trained targets only for execution. Keep the resolved paths in the plan."""
    paths = dict(plan.launch["checkpoint"])
    for work, (config, units) in zip(plan.works, parts, strict=True):
        readers = checkpoint_readers(config, units)
        if not readers or work.model is None:
            continue
        model = work.model
        given = paths.get(model)
        directory = Path(given) if given is not None else None
        if not dry_run and any(readers.values()):
            directory = ensure_weights(model, directory)
            paths[model] = str(directory)
        if directory is None:
            raise JobError(
                f"{model}: {', '.join(sorted(readers))} read the checkpoint of the model; "
                "give its directory as the checkpoint of the model's entry, for example "
                '--collect \'{"<entry>": {"checkpoint": "/models/<dir>"}}\''
            )
        if not directory.is_dir():
            raise JobError(f"{model}: the checkpoint {directory} is not a directory")
    if paths == plan.launch["checkpoint"]:
        return plan
    return replace(plan, launch={**plan.launch, "checkpoint": paths})
