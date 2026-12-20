"""Run ``simopus collector --run``: from a job or a complete plan to runs of the PerfDB.

The command observes its platform, turns the job into the complete plan
(:mod:`simopus.cli.collector.jobs.planning`), assesses every part of it and collects it.
A dry run ends after the assessment: it registers no run, and SimOpus writes nothing but
the plan ``--write-plan`` names.

Where no GPU is visible, on a CPU machine, a dry run checks what it can: the format of the
job, its models and Collections, and with a PerfDB the operations it names. It says what
it did not check.
"""

from __future__ import annotations

from simopus.utils.environment import getenv

import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from simopus.cli.collector.assessment import (
    EXIT_STATUS,
    print_assessment,
    report_before_collection,
)
from simopus.cli.collector.jobs.config import (
    Command,
    Job,
    JobError,
    UsageError,
    parse_command,
    read_document,
)
from simopus.cli.collector.jobs.planning import (
    CompletePlan,
    Platform,
    Work,
    collections_of,
    complete_plan,
    observed_platform,
    operation_plan,
)
from simopus.cli.collector.jobs.run import collect_runs, collector_image
from simopus.sdk import (
    DEFAULT_REGISTRY,
    PERFDB_DIR_ENVIRONMENT,
    CollectConfig,
    WorkUnit,
    assess_collection,
    observe_collection_node,
    plan_work,
    require_perfdb,
    resolve_perfdb_dir,
    start_invocation,
    use_database,
)
from simopus.sdk.collector.checkpoints import ensure_weights
from simopus.utils.streams import write_text

# The task option each launch parameter of a job sets, when the job gives it.
_LAUNCH_OPTIONS = {
    "timeout": "timeout",
    "server_arguments": "server_arguments",
    "engine_arguments": "engine",
    "acceptance_law": "acceptance_law",
}


def _options(launch: dict[str, Any], model: str | None) -> dict[str, Any]:
    """Return the task options of one part of the plan."""
    options: dict[str, Any] = {}
    if model is not None and model in launch["checkpoint"]:
        options["checkpoint"] = launch["checkpoint"][model]
    for parameter, option in _LAUNCH_OPTIONS.items():
        if launch[parameter]:
            options[option] = launch[parameter]
    return options


def work_config(
    plan: CompletePlan, work: Work, perfdb_dir: Path, command: Command | None = None
) -> CollectConfig:
    """Return the collection of one part of a complete plan."""
    options = _options(dict(plan.launch), work.model)
    execution = {}
    if command is not None:
        execution = command.model_dump(
            include={"parallel_gpus", "worker_stagger_sec"},
            exclude_none=True,
        )
        execution["framework_build"] = command.framework_build
        execution["operator_libs"] = command.operator_library
        if command.dist_init_attempts is not None:
            options["dist_init_attempts"] = command.dist_init_attempts
    return CollectConfig(
        gpu=plan.platform.gpu,
        perfdb_dir=str(perfdb_dir),
        backend=plan.platform.framework,
        collect_plan=work.plan,
        options=options,
        **execution,
        parallel_workers=plan.launch["parallel_workers"],
    )


def plan_units(
    plan: CompletePlan, perfdb_dir: Path, command: Command | None = None
) -> list[tuple[CollectConfig, list[WorkUnit]]]:
    """Return the collection of every part of a complete plan with its work units.

    The parts are in the order of the plan. The units of a part are the work its
    collection is routed to (:func:`simopus.sdk.plan_work`), so code that reads what a
    job reaches, its Collections, run points and tasks, reads here what the collect
    command checks and collects. ``perfdb_dir`` is the PerfDB directory of the
    collections, and ``command`` gives them the execution options of a collect command.

    Example:
        The plan of a job with entries of DeepSeek-R1 and an ``op`` entry of GEMM shapes
        has two parts -> ``[(config, units), (config, units)]``: the collection of the
        model with a unit for each Collection its work reaches, such as
        ``deepseek-r1/mla_decode``, then the collection of the operations with the unit
        of ``generic/gemm``.
    """
    configs = [work_config(plan, work, perfdb_dir, command) for work in plan.works]
    return [(config, plan_work(config)) for config in configs]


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


@dataclass(frozen=True)
class JobRequirements:
    """What a collect job needs on a GPU model, as its plan for that GPU says.

    ``devices`` is the most GPUs one point of the job occupies, and at least its parallel
    workers. ``checkpoint`` says whether a collection reads the directory of its model,
    for weights or only a tokenizer. ``model`` is the one model of the job, or ``None``;
    ``checkpoint_entries`` are the entries of the job that take that directory.
    """

    devices: int
    checkpoint: bool
    model: str | None
    checkpoint_entries: tuple[str, ...]


def job_requirements(path: Path, platform: Platform) -> JobRequirements:
    """Return what the collect job of the file ``path`` needs on ``platform``.

    The plan reads the operation registry of the PerfDB that ``SIMOPUS_PERFDB_DIR`` names.

    Example:
        ``job_requirements(Path("docs/examples/collector/kimi-k3-tp8/kimi-k3-tp8.yaml"),
        Platform("mi355x", "0.5.22"))`` -> ``JobRequirements(devices=8, checkpoint=True,
        model="moonshotai/Kimi-K3", checkpoint_entries=("model",))``
    """
    command, _text = parse_command(["--config", str(path)])
    job = command.job()
    plan = complete_plan(job, platform, base=path.parent)
    devices, checkpoint = job.parallel_workers, False
    for config, units in plan_units(plan, resolve_perfdb_dir()):
        checkpoint |= bool(checkpoint_readers(config, units))
        for unit in units:
            task = unit.collection.task
            devices = max(
                devices, *(task.devices(point, config.options) for point in unit.points)
            )
    models = sorted({work.model for work in plan.works if work.model is not None})
    return JobRequirements(
        devices=devices,
        checkpoint=checkpoint,
        model=models[0] if len(models) == 1 else None,
        checkpoint_entries=tuple(
            name for name, entry in job.collect.items() if entry.model is not None
        ),
    )


def _check_launch(
    plan: CompletePlan, parts: list[tuple[CollectConfig, list[WorkUnit]]]
) -> None:
    """Refuse a launch parameter no Collection of the plan reads.

    Raises:
        JobError: naming the parameter.
    """
    read: dict[str, frozenset[str] | None] = {}
    for _config, units in parts:
        for unit in units:
            for option, keys in unit.collection.task.reads().items():
                known = read.get(option, frozenset())
                read[option] = None if keys is None or known is None else known | keys
    for parameter, option in _LAUNCH_OPTIONS.items():
        value = plan.launch[parameter]
        if not value:
            continue
        if option not in read:
            raise JobError(f"{parameter}: no Collection the job reaches reads it")
        keys = read[option]
        if keys is not None and set(value) - keys:
            raise JobError(
                f"{parameter}: no Collection the job reaches reads "
                f"{sorted(set(value) - keys)}"
            )


def _write(document: dict[str, Any], path: Path, job: Path | None) -> None:
    if job is not None and path.resolve() == job.resolve():
        raise UsageError(f"--write-plan {path} would replace the job file")
    text = (
        json.dumps(document, indent=2) + "\n"
        if path.suffix == ".json"
        else yaml.safe_dump(document, sort_keys=False)
    )
    path.write_text(text, encoding="utf-8")
    write_text(sys.stderr, f"plan written: {path}\n")


def _check_without_platform(job: Job, perfdb_dir: Path | None) -> list[str]:
    """Check a job where no GPU is visible; return what could not be checked.

    The models and Collections of the job are checked, and with a PerfDB the operations
    it names, as the collection would check them.

    Raises:
        JobError: the job names an unknown model, Collection, operation or field.
    """
    notes = [
        "no GPU is visible: kernel sources, the run points of grids, launch parameters "
        "against the Collections, weights, devices and memory were not checked"
    ]
    for name, entry in job.collect.items():
        if entry.model is None:
            continue
        try:
            DEFAULT_REGISTRY.entry_for_model(entry.model)
        except KeyError as error:
            raise JobError(f"collect.{name}: {error.args[0]}") from error
        if entry.collections:
            collections_of(entry.model, entry.collections)
    if perfdb_dir is None:
        notes.append(
            "the command names no PerfDB: the operations and their fields were not "
            "checked"
        )
        return notes
    with use_database(require_perfdb(perfdb_dir)):
        operation_plan(job)
    return notes


def _perfdb_dir(given: Path | None, *, optional: bool) -> Path | None:
    """Return the PerfDB directory of the command, or ``None`` when it does without.

    ``--perfdb-dir`` names the directory, then ``SIMOPUS_PERFDB_DIR``, and what they
    name must hold a PerfDB. A command that names none has no PerfDB to collect into:
    it does without when the PerfDB is ``optional`` for it and is refused otherwise.

    Raises:
        PerfDBLocationError: the named path is not a directory that holds
            ``perfdb.sqlite``, or the command names none and needs a PerfDB.
    """
    named = given is not None or getenv(PERFDB_DIR_ENVIRONMENT, "").strip()
    if optional and not named:
        return None
    return require_perfdb(given).parent


def run(argv: list[str]) -> int:
    """Execute ``simopus collector --run`` and return its exit status.

    A collection writes the standard output of its workers to standard output and then,
    as the last line, one JSON object: ``{"status": "collection_complete", "database",
    "invocation_id", "runs": [{"run_id", "model", "collections", "status", "rows"},
    ...]}``. A dry run prints the assessment of every part and exits 0 without a
    known blocker, 1 for a blocker or an invalid job and 2 for an incomplete assessment.
    A command line that is not valid exits 2.
    """
    try:
        command, text = parse_command(argv)
        platform = observed_platform(
            observe_collection_node(),
            command.framework_build,
        )
        # Only a job that is checked where no GPU is visible goes without a PerfDB. A
        # collection without a PerfDB is refused for that, also where no GPU is visible.
        perfdb_dir = _perfdb_dir(
            command.perfdb_dir,
            optional=command.dry_run and command.plan is None and platform is None,
        )
        if platform is None and not command.dry_run:
            raise JobError(
                "no GPU is visible: run the collection in the collector container, or "
                "add --dry-run to check the job"
            )
        if command.plan is not None:
            document = read_document(command.plan)[0]
            # The operations of the plan are read with the registry of that PerfDB.
            with use_database(require_perfdb(perfdb_dir)):
                plan = CompletePlan.from_dict(document)
            if platform is not None and (platform.gpu, platform.release) != (
                plan.platform.gpu,
                plan.platform.release,
            ):
                raise JobError(
                    f"the plan is for {plan.platform.gpu} and {plan.platform.framework} "
                    f"{plan.platform.release}; this machine has {platform.gpu} and "
                    f"{platform.framework} {platform.release}"
                )
        else:
            job = command.job()
            source = {"description": job.description, "job": text, "command": argv}
            base = (
                Path(command.config).resolve().parent if command.config else Path.cwd()
            )
            if platform is None:
                notes = _check_without_platform(job, perfdb_dir)
                if command.write_plan is not None:
                    raise JobError(
                        "the complete plan needs the GPU and the framework release, "
                        "which are not visible here"
                    )
                print("The job is valid as far as it was checked.")
                for note in notes:
                    print(f"[not checked] {note}")
                return EXIT_STATUS["incomplete"]
            with use_database(require_perfdb(perfdb_dir)):
                plan = complete_plan(job, platform, base=base, source=source)
        with use_database(require_perfdb(perfdb_dir)):
            parts = plan_units(plan, perfdb_dir, command)
            _check_launch(plan, parts)
            resolved = resolve_checkpoints(plan, parts, dry_run=command.dry_run)
            if resolved is not plan:
                plan = resolved
                parts = plan_units(plan, perfdb_dir, command)
            if command.write_plan is not None:
                _write(plan.to_dict(), command.write_plan, command.config)
            configs = [config for config, _units in parts]
            if command.dry_run:
                return max(
                    (print_assessment(assess_collection(config)) for config in configs),
                    key=lambda status: (status == 1, status),
                )
            for config in configs:
                report_before_collection(assess_collection(config))
        invocation_id = start_invocation(
            perfdb_dir,
            ["simopus", "collector", "--run", *argv],
            plan=plan.to_dict(),
            image=command.image or collector_image(),
        )
        runs: list[dict[str, Any]] = []
        try:
            for work, config in zip(plan.works, configs):
                collected = collect_runs(
                    config, invocation_id=invocation_id, output=sys.stderr
                )
                # One run per part of the plan: its Collections are told together.
                runs.append(
                    {
                        "run_id": collected[0]["run_id"],
                        "model": work.model,
                        # A Collection that starts its target more than once is one name.
                        "collections": list(
                            dict.fromkeys(
                                f"{c['collection_adapter']}/{c['collection']}"
                                for c in collected
                            )
                        ),
                        "status": collected[-1]["status"],
                        "rows": sum(c["rows"] for c in collected),
                    }
                )
        finally:
            if runs:
                write_text(
                    sys.stderr, f"runs ended: {[run['run_id'] for run in runs]}\n"
                )
        result = {
            "status": "collection_complete",
            "database": str(require_perfdb(perfdb_dir)),
            "invocation_id": invocation_id,
            "runs": runs,
        }
        # One line, the last of standard output, which the workers wrote to before.
        write_text(sys.stdout, json.dumps(result, sort_keys=True) + "\n")
        return 0
    except UsageError as error:
        write_text(sys.stderr, f"simopus collector --run: {error}\n")
        return 2
    except (JobError, OSError, RuntimeError, ValueError, KeyError) as error:
        write_text(sys.stderr, str(error).strip('"') + "\n")
        return 1


__all__ = ["JobRequirements", "job_requirements", "plan_units", "run", "work_config"]
