"""The collect job: what ``simopus collector --run`` collects, from a file and the command line.

A job is declared once, as the models of this module. The declaration validates a job file
(YAML or JSON), gives every parameter its command-line option and its help text, and a
value on the command line replaces the value of the file::

    schema_version: 3
    description: DeepSeek-R1 bring-up, plus a GEMM sweep.
    collect:
      r1:
        model: deepseek-ai/DeepSeek-R1
        grid: {batch_size: [1], prefill_extend_len: [128], decode_prefix_len: [128]}
      gemm_sweep:
        op: gemm
        grid: {m: [1, 128], n: [4096], k: [4096], quant: [bfloat16]}

``collect`` maps a name the author chooses to an entry. An entry names its subject, a
``model`` or an ``op``, and its ``grid``:

* ``model`` - every operation of the model over the grid; the run belongs to the model.
  The axes are those of :class:`ModelGrid`.
* ``op`` - one operation that belongs to no model; the axes are the plan fields of the
  operation.

A job names no GPU, no framework version and no PerfDB directory: the first two are
observed where the job runs, and the directory is an option of the command. A job holds no
credential: a key or a server argument whose name is credential-shaped is refused.
"""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import (
    BaseSettings,
    CliSuppress,
    InitSettingsSource,
    SettingsConfigDict,
    SettingsError,
)

from simopus.schema import ExecMode, KvCacheDtype, TargetAttentionVariant
from simopus.sdk import declared_software_versions
from simopus.utils.config_io import expand_ranges, read_config_mapping, unique_pairs
from simopus.utils.validation import require_unique

JOB_SCHEMA_VERSION = 3
# The largest job or plan file that is read.
MAX_DOCUMENT_BYTES = 16 * 1024 * 1024


def _credential_name(name: str) -> bool:
    """True for a credential-shaped name: its last word is TOKEN or KEY, or one of its
    words is SECRET or PASSWORD (``api_key``, ``--hf-token``, not ``max_total_tokens``)."""
    words = name.upper().replace("-", "_").strip("_").split("_")
    return words[-1] in ("TOKEN", "KEY") or "SECRET" in words or "PASSWORD" in words


def _credential_keys(value: Any, path: str) -> list[str]:
    """Return the paths of the credential-shaped keys of a nested mapping."""
    if isinstance(value, dict):
        found = []
        for key, item in value.items():
            here = f"{path}.{key}"
            found += (
                [here] if _credential_name(str(key)) else _credential_keys(item, here)
            )
        return found
    if isinstance(value, list):
        return [
            p
            for i, item in enumerate(value)
            for p in _credential_keys(item, f"{path}[{i}]")
        ]
    return []


class ModelGrid(BaseModel):
    """The axes of a model entry. Every axis is a list; the entry is their product."""

    model_config = ConfigDict(extra="forbid")

    batch_size: list[PositiveInt] = Field(
        min_length=1, description="Requests of a forward"
    )
    prefill_extend_len: list[PositiveInt] | None = Field(
        None,
        min_length=1,
        description="Tokens a prefill forward adds to a request; given: prefill is collected",
    )
    prefill_prefix_len: list[NonNegativeInt] = Field(
        [0],
        min_length=1,
        description="Tokens of a request in the KV cache before a prefill forward",
    )
    decode_prefix_len: list[NonNegativeInt] | None = Field(
        None,
        min_length=1,
        description="Tokens of a request in the KV cache before a decode forward; "
        "given: decode is collected",
    )
    target_attention_variant: list[TargetAttentionVariant] | None = Field(
        None,
        min_length=1,
        description="DSpark target graphs to collect at each decode prefix. "
        "By default the model derives one graph from the prefix.",
    )
    tp_size: list[PositiveInt] = Field(
        [1],
        min_length=1,
        description="Ranks of the tensor-parallel group of the attention",
    )
    attention_dp_size: list[PositiveInt] = Field(
        [1],
        min_length=1,
        description="Attention data-parallel size: copies of the attention, each on "
        "tp_size ranks",
    )
    moe_ep_size: list[PositiveInt] = Field(
        [1],
        min_length=1,
        description="Expert-parallel size of the MoE, which runs on tp_size * "
        "attention_dp_size ranks",
    )
    prefill_exec_mode: list[ExecMode] | None = Field(
        None,
        min_length=1,
        description="Execution modes of prefill; omitted: every mode an operation has",
    )
    decode_exec_mode: list[ExecMode] | None = Field(
        None,
        min_length=1,
        description="Execution modes of decode; omitted: every mode an operation has",
    )
    kv_cache_dtype: list[KvCacheDtype] | None = Field(
        None, min_length=1, description="KV-cache storage; omitted: the model's own"
    )

    @model_validator(mode="after")
    def _names_a_phase(self) -> ModelGrid:
        if self.target_attention_variant is not None:
            if self.decode_prefix_len is None:
                raise ValueError("target_attention_variant requires decode_prefix_len")
            require_unique(self.target_attention_variant, "target_attention_variant")
        if self.prefill_extend_len is None and self.decode_prefix_len is None:
            raise ValueError(
                "name prefill_extend_len to collect prefill, decode_prefix_len to "
                "collect decode, or both"
            )
        return self


class Entry(BaseModel):
    """One entry of ``collect``: a subject and its grid."""

    model_config = ConfigDict(extra="forbid")

    model: str | None = Field(
        None, description="Model whose operations are collected; the run belongs to it"
    )
    op: str | None = Field(
        None, description="Operation collected without a model; the run has none"
    )
    grid: dict[str, list[int | str]] = Field(
        description="Axis -> values; the entry is their product. A model takes the "
        "model grid axes, an op its own plan fields",
    )
    collections: list[str] = Field(
        [], description="Model entry: keep only these Collections"
    )
    checkpoint: Path | None = Field(
        None,
        description="Local model directory. Only tasks loading trained weights can "
        "fetch a missing checkpoint from the Hub.",
    )

    @field_validator("grid", mode="before")
    @classmethod
    def _expand_ranges(cls, grid: Any) -> Any:
        return expand_ranges(grid) if isinstance(grid, dict) else grid

    @model_validator(mode="after")
    def _one_subject(self) -> Entry:
        if (self.model is None) == (self.op is None):
            raise ValueError("name exactly one of model and op")
        if self.op is not None and (self.collections or self.checkpoint):
            raise ValueError("an op entry takes a grid and nothing else")
        if len(set(self.collections)) != len(self.collections):
            raise ValueError("collections names a Collection twice")
        if self.model is not None:
            ModelGrid.model_validate(self.grid)
        return self

    def model_grid(self) -> ModelGrid:
        """Return the grid of a model entry with its defaults filled in."""
        return ModelGrid.model_validate(self.grid)


class Job(BaseModel):
    """What a job file may hold."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[3] = Field(3, description="Version of the job format")
    description: str = Field("", description="What the job collects")
    collect: dict[str, Entry] = Field({}, description="Named entries: what to collect")
    parallel_workers: PositiveInt = Field(
        1,
        description="Worker processes for a Collection whose run points may be "
        "spread over GPUs",
    )
    timeout: PositiveFloat | None = Field(
        None,
        description="Seconds one pass of an Engine Collection may take; omitted: the "
        "Collection's own",
    )
    server_arguments: str = Field(
        "", description="Further sglang.launch_server arguments of a server Collection"
    )
    engine_arguments: dict[str, Any] = Field(
        {},
        description="ServerArgs fields that replace those of an Engine Collection; "
        "Kimi-K3 trace_decode takes their load_format",
    )
    acceptance_law: Literal["dspark_match_expected_351_v1", "natural"] | None = Field(
        None,
        description="How the server of a DeepSeek V4.1 Engine Collection accepts the "
        "tokens its draft proposes; omitted: dspark_match_expected_351_v1",
    )

    @model_validator(mode="after")
    def _holds_no_credential(self) -> Job:
        try:
            # The arguments the server task gives the server.
            arguments = shlex.split(self.server_arguments)
        except ValueError as error:
            raise ValueError(f"server_arguments: {error}") from error
        names = _credential_keys(self.engine_arguments, "engine_arguments") + [
            f"server_arguments {token.partition('=')[0]}"
            for token in arguments
            if token.startswith("-") and _credential_name(token.partition("=")[0])
        ]
        if names:
            raise ValueError(
                f"{', '.join(names)}: a credential-shaped name; a job is stored with "
                "its runs, so give credentials to the container, not to the job"
            )
        return self


class Command(Job, BaseSettings):
    """The options of ``simopus collector --run``: the job, and how it is run."""

    model_config = SettingsConfigDict(
        extra="forbid",
        cli_kebab_case=True,
        cli_implicit_flags=True,
        cli_hide_none_type=True,
        cli_prog_name="simopus collector --run",
    )

    # The version belongs to the file, not to the command line.
    schema_version: CliSuppress[Literal[3]] = 3
    config: Path | None = Field(None, description="Job file (YAML or JSON)")
    plan: Path | None = Field(
        None,
        description="Complete plan to collect; job parameters are already fixed",
    )
    dry_run: bool = Field(
        False, description="Validate and assess the collection, then stop"
    )
    write_plan: Path | None = Field(
        None, description="Write the complete plan of the job to this file"
    )
    perfdb_dir: Path | None = Field(
        None, description="Directory of the PerfDB; omitted: SIMOPUS_PERFDB_DIR"
    )

    parallel_gpus: tuple[NonNegativeInt, ...] | None = Field(
        None,
        min_length=1,
        description="Logical device indices for independent workers, in worker order",
    )
    worker_stagger_sec: float | None = Field(
        None,
        ge=0,
        allow_inf_nan=False,
        description="Seconds between initial launches on parallel devices; omitted: 2",
    )
    dist_init_attempts: PositiveInt | None = Field(
        None,
        description="Total rendezvous attempts for an attention module ModelRunner; omitted: 12",
    )

    framework_build: str | None = Field(
        None,
        description="Exact framework build on this host; omitted: installed distribution",
    )
    operator_library: dict[str, str] = Field(
        {},
        description="Declare a library version on this host (NAME=VERSION, repeatable); omitted libraries are detected",
    )
    image: str | None = Field(
        None,
        min_length=1,
        description="Runtime image to record for this invocation; omitted: built-in image identifier, when available",
    )

    @model_validator(mode="after")
    def _local_versions(self) -> Command:
        self.framework_build, self.operator_library = declared_software_versions(
            self.framework_build, self.operator_library
        )
        return self

    def job(self) -> Job:
        """Return the job the command runs: the file with the command-line values."""
        return Job.model_validate(self.model_dump(include=set(Job.model_fields)))


class JobError(ValueError):
    """A job file or a command line that does not describe a collection."""


class UsageError(JobError):
    """A command line that is not valid: the command exits 2."""


def read_document(path: Path) -> tuple[dict[str, Any], str, Path]:
    """Return the mapping a YAML or JSON file holds, its text and the file it names.

    A link is followed: the file it names is read, and relative paths of the document
    start at that file's directory. A key given twice is refused.

    Raises:
        JobError: the file cannot be read or holds no mapping.
    """
    try:
        resolved = path.resolve(strict=True)
        data, text = read_config_mapping(
            resolved, label="file", max_bytes=MAX_DOCUMENT_BYTES
        )
    except OSError as error:
        raise JobError(f"{path}: {error.strerror or error}") from error
    except ValueError as error:
        raise JobError(f"{path}: {error}") from error
    return data, text, resolved


def _problems(error: Exception) -> str:
    """Return the problems of a validation error, one per line, without library links."""
    if isinstance(error, ValidationError):
        return "\n".join(
            f"{'.'.join(str(part) for part in problem['loc']) or 'job'}: "
            f"{problem['msg'].removeprefix('Value error, ')}"
            for problem in error.errors()
        )
    return str(error)


# Options whose JSON mappings are merged into the file, every occurrence in turn.
_MERGED = ("--collect", "--engine-arguments")
# Options whose value may start with a dash (``--server-arguments --disable-cuda-graph``).
_TEXT = ("--server-arguments", "--description")
# Options given at most once.
_ONCE = (
    "--config",
    "--plan",
    "--write-plan",
    "--perfdb-dir",
    "--framework-build",
    "--image",
)


def _merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    """Return ``base`` with ``update`` merged into it: mappings key by key, other values
    replaced."""
    merged = dict(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _mapping(name: str, value: str) -> dict[str, Any]:
    """Return the JSON mapping of a merged option.

    Raises:
        UsageError: the value is not a JSON mapping, or names a key twice.
    """
    try:
        document = json.loads(value, object_pairs_hook=unique_pairs)
    except ValueError as error:
        raise UsageError(f"{name}: not a JSON mapping: {error}") from error
    if not isinstance(document, dict):
        raise UsageError(f"{name}: not a JSON mapping")
    return document


def _pairs(argv: list[str]) -> list[tuple[str, str | None]]:
    """Return ``(option, value)`` of the merged and text options, ``(argument, None)``
    of every other argument; ``--name value`` and ``--name=value`` are one pair."""
    pairs: list[tuple[str, str | None]] = []
    position = 0
    while position < len(argv):
        name, equals, value = argv[position].partition("=")
        if name in _MERGED + _TEXT and not equals and position + 1 < len(argv):
            value, equals = argv[position + 1], "="
            position += 1
        known = name in _MERGED + _TEXT and equals
        pairs.append((name, value) if known else (argv[position], None))
        position += 1
    return pairs


def _split(
    argv: list[str],
) -> tuple[list[str], dict[str, list[dict[str, Any]]], str | None]:
    """Separate the merged JSON options from the rest of ``argv``.

    Returns the remaining arguments (text options joined to their value), the mappings of
    every merged option in the order given, and the job file.

    Raises:
        UsageError: a merged value is not a JSON mapping, or an option is given twice.
    """
    rest: list[str] = []
    merged: dict[str, list[dict[str, Any]]] = {name: [] for name in _MERGED}
    for name, value in _pairs(argv):
        if value is None:
            rest.append(name)
        elif name in _MERGED:
            merged[name].append(_mapping(name, value))
        else:
            rest.append(f"{name}={value}")
    given = [argument.partition("=")[0] for argument in rest]
    twice = sorted(name for name in _ONCE if given.count(name) > 1)
    if twice:
        raise UsageError(f"{', '.join(twice)} may be given once")
    config = next(
        (
            rest[position + 1]
            if argument == "--config"
            else argument[len("--config=") :]
            for position, argument in enumerate(rest)
            if (argument == "--config" and position + 1 < len(rest))
            or argument.startswith("--config=")
        ),
        None,
    )
    return rest, merged, config


def _anchor(data: dict[str, Any], base: Path) -> None:
    """Make the relative checkpoint of the entries of ``data`` start at ``base``."""
    for entry in data.get("collect", {}).values():
        if isinstance(entry, dict) and entry.get("checkpoint") is not None:
            entry["checkpoint"] = base / Path(entry["checkpoint"])


def _check_combination(command: Command, argv: list[str]) -> None:
    """Refuse a command line whose options do not go together.

    Raises:
        UsageError: ``--plan`` with an option of a job, or nothing to collect.
    """
    if command.plan is not None:
        others = {
            argument.partition("=")[0] for argument in argv if argument.startswith("--")
        } - {
            "--plan",
            "--dry-run",
            "--perfdb-dir",
            "--framework-build",
            "--operator-library",
            "--image",
            "--parallel-gpus",
            "--worker-stagger-sec",
            "--dist-init-attempts",
        }
        if others:
            raise UsageError(
                f"--plan already specifies the job (given: {', '.join(sorted(others))})"
            )
    elif not command.collect:
        raise UsageError(
            "nothing to collect: give a job file with --config, entries with "
            "--collect, or a complete plan with --plan"
        )


def parse_command(argv: list[str]) -> tuple[Command, str | None]:
    """Return the command ``argv`` describes, and the text of its job file.

    The values of the command line replace those of the file. Every ``--collect`` and
    ``--engine-arguments`` is a JSON mapping merged into the file's mapping key by key,
    in the order given, so two of them may change different fields of one entry. A
    relative path of an entry starts at the directory of the job file (of the file a
    link names), or at the working directory without a file.

    Example:
        ``parse_command(["--config", "job.yaml", "--parallel-workers", "4"])`` -> the job
        of ``job.yaml`` with four parallel workers, and the text of ``job.yaml``.

    Raises:
        JobError: the file or the command line is not valid; the message names each
            problem by the path of its parameter.
    """
    rest, merged, path = _split(argv)
    data: dict[str, Any] = {}
    text = None
    base = Path.cwd()
    if path is not None:
        document, text, resolved = read_document(Path(path))
        base = resolved.parent
        try:
            data = Job.model_validate(document).model_dump(exclude_unset=True)
        except ValidationError as error:
            raise JobError(f"{path}:\n{_problems(error)}") from error
    for name, field in (
        ("--collect", "collect"),
        ("--engine-arguments", "engine_arguments"),
    ):
        for update in merged[name]:
            data[field] = _merge(data.get(field, {}), update)
    _anchor(data, base)

    # The docstring is the description that `simopus collector --run --help` prints. It
    # stays on one line: Python before 3.13 keeps the indentation of a further line.
    class Bound(Command):
        """Collect a job or a complete plan into new runs of the PerfDB."""

        @classmethod
        def settings_customise_sources(
            cls, settings_cls: type[BaseSettings], init_settings: Any, **_: Any
        ) -> tuple[Any, ...]:
            # The file is below the command line.
            return (init_settings, InitSettingsSource(settings_cls, init_kwargs=data))

    try:
        command = Bound(_cli_parse_args=rest, _cli_exit_on_error=False)  # type: ignore[call-arg]
    except SettingsError as error:
        raise UsageError(_problems(error)) from error
    except ValidationError as error:
        raise JobError(_problems(error)) from error
    _check_combination(command, argv)
    return command, text


__all__ = [
    "JOB_SCHEMA_VERSION",
    "Command",
    "Entry",
    "Job",
    "JobError",
    "ModelGrid",
    "UsageError",
    "parse_command",
    "read_document",
]
