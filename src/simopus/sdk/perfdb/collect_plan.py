"""Shared CollectPlan records, identity checks and persistence."""

from __future__ import annotations
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from simopus.schema import (
    COLLECT_PLAN_SCHEMA_VERSION,
    SchemaValidationError,
    require_exact_fields,
    require_schema_version,
    require_string,
)
from simopus.utils.config_io import load_document
from simopus.sdk.contracts import COLLECTED_BACKEND
from simopus.sdk.perfdb.op_registry import (
    spec_by_plan_op,
    spec_by_registry,
    validate_kernel_source,
)


@dataclass(frozen=True, slots=True)
class CollectTarget:
    """The GPU, backend and framework version a CollectPlan is generated for.

    The models that are supported and the kernel a model needs depend on them. The plan
    itself does not carry them: a collection records the GPU it runs on and the framework
    build it finds.
    """

    gpu: str
    backend: str
    version: str
    profile: str = "framework"

    @property
    def key(self) -> str:
        return f"{self.gpu}_{self.backend}_{self.version}_{self.profile}"


@dataclass(frozen=True, slots=True)
class CollectTaskGroup:
    """One collected op at one quant: the deduped shape set + kernel sources to sweep."""

    op: str
    quant: str | None
    kernel_sources: tuple[str, ...]
    shapes: list[dict[str, Any]]

    def __post_init__(self) -> None:
        if not self.op:
            raise ValueError("collect_plan task op must be non-empty")
        if self.quant is not None and not isinstance(self.quant, str):
            raise ValueError("collect_plan task quant must be a string or null")
        if not self.kernel_sources:
            raise ValueError(
                f"collect_plan task {self.op!r} must declare at least one kernel source"
            )
        if len(self.kernel_sources) != len(set(self.kernel_sources)):
            raise ValueError(
                f"collect_plan task {self.op!r} contains duplicate kernel sources"
            )
        if not self.shapes:
            raise ValueError(
                f"collect_plan task {self.op!r} must declare at least one shape"
            )

        spec = spec_by_plan_op(self.op)
        shape_keys: set[tuple] = set()
        executable_keys: set[tuple] = set()
        for shape in self.shapes:
            normalized = spec.normalize_plan_shape(shape)
            shape_quant = normalized.get("quant", normalized.get("attn_dtype"))
            if self.quant is not None and str(shape_quant) != self.quant:
                raise ValueError(
                    f"collect_plan task {self.op!r} quant {self.quant!r} does not match "
                    f"shape quant {shape_quant!r}"
                )
            shape_key = _shape_key(normalized)
            if shape_key in shape_keys:
                raise ValueError(
                    f"collect_plan task {self.op!r} contains duplicate normalized shapes"
                )
            shape_keys.add(shape_key)
            executable_key = _executable_key(self.op, normalized)
            if executable_key in executable_keys:
                raise ValueError(
                    f"collect_plan task {self.op!r} contains duplicate executable shape identity"
                )
            executable_keys.add(executable_key)

    def to_dict(self) -> dict[str, Any]:
        return {
            "op": self.op,
            "quant": self.quant,
            "kernel_source": list(self.kernel_sources),
            "shapes": [dict(shape) for shape in self.shapes],
        }

    def normalized_shapes(self) -> tuple[dict[str, Any], ...]:
        spec = spec_by_plan_op(self.op)
        return tuple(spec.normalize_plan_shape(shape) for shape in self.shapes)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CollectTaskGroup:
        require_exact_fields(
            data,
            contract="collect_plan.task",
            required={"op", "quant", "kernel_source", "shapes"},
        )
        quant = data["quant"]
        kernel_sources = data["kernel_source"]
        shapes = data["shapes"]
        if quant is not None and not isinstance(quant, str):
            raise SchemaValidationError(
                "collect_plan.task.quant must be a string or null"
            )
        if (
            not isinstance(kernel_sources, list)
            or not kernel_sources
            or any(
                not isinstance(kernel_source, str) or not kernel_source
                for kernel_source in kernel_sources
            )
        ):
            raise SchemaValidationError(
                "collect_plan.task.kernel_source must be a non-empty string list"
            )
        if (
            not isinstance(shapes, list)
            or not shapes
            or any(not isinstance(shape, Mapping) for shape in shapes)
        ):
            raise SchemaValidationError(
                "collect_plan.task.shapes must be a non-empty list of mappings"
            )
        op = require_string(data["op"], contract="collect_plan.task", field_name="op")
        try:
            spec = spec_by_plan_op(op)
            normalized = [spec.normalize_plan_shape(shape) for shape in shapes]
        except (KeyError, ValueError) as exc:
            raise SchemaValidationError(
                f"collect_plan task {op!r} has invalid shape: {exc}"
            ) from exc
        for shape in normalized:
            shape_quant = shape.get("quant", shape.get("attn_dtype"))
            if quant is not None and str(shape_quant) != quant:
                raise SchemaValidationError(
                    f"collect_plan task {op!r} quant {quant!r} does not match "
                    f"shape quant {shape_quant!r}"
                )
        try:
            return cls(
                op=op,
                quant=quant,
                kernel_sources=tuple(kernel_sources),
                shapes=[dict(shape) for shape in shapes],
            )
        except ValueError as exc:
            raise SchemaValidationError(str(exc)) from exc


@dataclass(frozen=True, slots=True)
class CollectPlan:
    """A collection set: the tasks of its models, or of operations named
    without a model (``models`` is then empty)."""

    models: tuple[str, ...]
    tasks: tuple[CollectTaskGroup, ...]
    provenance: Mapping[str, Any] = field(default_factory=dict)
    companion_ops: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.companion_ops and not self.models:
            raise ValueError(
                "collect_plan companion ops take their inputs from the plan's models; "
                "collect_plan.models must be non-empty"
            )
        if len(self.models) != len(set(self.models)):
            raise ValueError("collect_plan.models contains duplicate models")
        if not self.tasks and not self.companion_ops:
            raise ValueError(
                "executable collect_plan needs at least one task or companion op"
            )
        if len(self.companion_ops) != len(set(self.companion_ops)):
            raise ValueError(
                "collect_plan.companion_ops contains duplicate companion ops"
            )
        for companion in self.companion_ops:
            try:
                spec = spec_by_registry(companion)
            except KeyError as exc:
                raise ValueError(
                    f"collect_plan contains unknown companion op {companion!r}"
                ) from exc
            if spec.graph_op is not None or spec.plan_op is not None:
                raise ValueError(
                    f"collect_plan companion {companion!r} must not duplicate a graph task"
                )

        task_identities: set[tuple[str, str | None, tuple[str, ...]]] = set()
        executable_identities: set[tuple[str, str, tuple]] = set()
        for task in self.tasks:
            task_identity = (task.op, task.quant, tuple(sorted(task.kernel_sources)))
            if task_identity in task_identities:
                raise ValueError(
                    "collect_plan contains duplicate task identity "
                    f"(op={task.op!r}, quant={task.quant!r}, "
                    f"kernel_sources={task_identity[2]!r})"
                )
            task_identities.add(task_identity)

            spec = spec_by_plan_op(task.op)
            for shape in task.shapes:
                normalized = spec.normalize_plan_shape(shape)
                shape_quant = normalized.get("quant", normalized.get("attn_dtype"))
                if task.quant is not None and str(shape_quant) != task.quant:
                    raise ValueError(
                        f"collect_plan task {task.op!r} quant {task.quant!r} does not "
                        f"match shape quant {shape_quant!r}"
                    )
                exec_mode = (
                    str(normalized.get("exec_mode"))
                    if normalized.get("exec_mode") is not None
                    else None
                )
                explicit_source = normalized.get("kernel_source")
                expected_kernel_sources = _collect_kernel_sources(
                    COLLECTED_BACKEND,
                    task.op,
                    task.quant,
                    exec_mode,
                    explicit_source=explicit_source,
                )
                if not set(task.kernel_sources).issubset(expected_kernel_sources):
                    raise ValueError(
                        f"collect_plan task {task.op!r} kernel sources "
                        f"{sorted(task.kernel_sources)!r} are outside dispatch "
                        f"{sorted(expected_kernel_sources)!r}"
                    )
                shape_identity = _executable_key(task.op, normalized)
                for kernel_source in task.kernel_sources:
                    executable_identity = (task.op, kernel_source, shape_identity)
                    if executable_identity in executable_identities:
                        raise ValueError(
                            "collect_plan contains duplicate executable plan identity "
                            f"(op={task.op!r}, kernel_source={kernel_source!r}, "
                            f"shape={dict(shape_identity)!r})"
                        )
                    executable_identities.add(executable_identity)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": COLLECT_PLAN_SCHEMA_VERSION,
            "models": list(self.models),
            "op_kernel_sources": {
                op: sorted(
                    {
                        kernel_source
                        for task in self.tasks
                        if task.op == op
                        for kernel_source in task.kernel_sources
                    }
                )
                for op in sorted({task.op for task in self.tasks})
            },
            "tasks": [t.to_dict() for t in self.tasks],
            "companion_ops": list(self.companion_ops),
            "provenance": dict(self.provenance),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CollectPlan:
        require_schema_version(
            data,
            contract="collect_plan",
            expected=COLLECT_PLAN_SCHEMA_VERSION,
        )
        require_exact_fields(
            data,
            contract="collect_plan",
            required={
                "schema_version",
                "models",
                "op_kernel_sources",
                "tasks",
                "companion_ops",
                "provenance",
            },
        )
        models = data["models"]
        tasks = data["tasks"]
        companion_ops = data["companion_ops"]
        provenance = data["provenance"]
        if not isinstance(models, list) or any(
            not isinstance(model, str) or not model for model in models
        ):
            raise SchemaValidationError(
                "collect_plan.models must be a list of non-empty strings"
            )
        if not isinstance(tasks, list):
            raise SchemaValidationError("collect_plan.tasks must be a list")
        if not isinstance(companion_ops, list) or any(
            not isinstance(op, str) or not op for op in companion_ops
        ):
            raise SchemaValidationError(
                "collect_plan.companion_ops must be a list of non-empty strings"
            )
        if not isinstance(provenance, Mapping):
            raise SchemaValidationError("collect_plan.provenance must be a mapping")
        try:
            plan = cls(
                models=tuple(models),
                tasks=tuple(
                    CollectTaskGroup.from_dict(_require_task_mapping(task))
                    for task in tasks
                ),
                companion_ops=tuple(companion_ops),
                provenance=dict(provenance),
            )
        except ValueError as exc:
            raise SchemaValidationError(str(exc)) from exc
        op_kernel_sources = data["op_kernel_sources"]
        if (
            not isinstance(op_kernel_sources, Mapping)
            or op_kernel_sources != plan.to_dict()["op_kernel_sources"]
        ):
            raise SchemaValidationError(
                "collect_plan.op_kernel_sources must exactly match the union of "
                "the task kernel sources"
            )
        return plan


def _require_task_mapping(value: Any) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SchemaValidationError("collect_plan task must be a mapping")
    return value


def _freeze_shape_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return tuple(
            sorted((str(key), _freeze_shape_value(item)) for key, item in value.items())
        )
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_shape_value(item) for item in value)
    return value


def _shape_key(shape: Mapping[str, Any]) -> tuple:
    return tuple(
        sorted((str(key), _freeze_shape_value(value)) for key, value in shape.items())
    )


def _executable_key(op: str, shape: Mapping[str, Any]) -> tuple:
    """Return what a work item of ``op`` at ``shape`` executes: its identity fields.

    Shapes that differ only in fields outside the identity, such as the
    ``residual_hidden_size`` two models give the same attention shape, are one work item.
    """
    return _shape_key(spec_by_plan_op(op).plan_identity(shape))


def _collect_kernel_sources(
    backend: str,
    op: str,
    quant: str | None,
    exec_mode: str | None = None,
    *,
    explicit_source: str | None = None,
) -> tuple[str, ...]:
    """Kernel sources to sweep for ``(op, quant)`` from the dispatch table."""
    spec = spec_by_plan_op(op)
    if op == "allreduce" and spec.kernel_source_kind == "operator_library":
        # The all-reduce Collection executes RCCL whatever a shape names.
        if explicit_source not in (None, "rccl"):
            raise ValueError(
                f"{op!r} is collected with 'rccl' only, not {explicit_source!r}"
            )
        return ("rccl",)
    # A framework module is dispatched unless it says why it has no dispatch row.
    dispatched = (
        spec.kernel_source_kind == "framework_module"
        and not spec.dispatch_exempt_reason
    )
    if explicit_source is not None:
        validate_kernel_source(explicit_source, spec=spec, backend=backend)
        if not dispatched:
            return (explicit_source,)
    # An operation without dispatch rows is not routed. A dispatched framework module
    # always is: its missing row is an error below, not an empty sweep.
    if not spec.dispatch_routed and not dispatched:
        return ()
    from simopus.sdk.perfdb.dispatch import collect_kernel_sources

    sources = tuple(
        collect_kernel_sources(
            op=op,
            quant=spec.resolve_dispatch_quant(quant),
            exec_mode=exec_mode,
            require=True,
        )
    )
    for source in sources:
        validate_kernel_source(source, spec=spec, backend=backend)
    if explicit_source is not None:
        if explicit_source not in sources:
            raise ValueError(
                f"Source {explicit_source!r} is outside dispatch for {op!r}"
            )
        return (explicit_source,)
    return sources


# Cap on the token-like dimension of collected shapes. The scan grid's Cartesian product of
# B × S reaches batch*seq = 256*4096 ≈ 1M tokens — a prefill point no real deployment runs,
# and large enough to fault the GPU (HBM OOM / memory-access fault) during collection. Drop
# shapes whose token dimension exceeds this cap (65536 matches the MoE token grid ceiling).
MAX_COLLECT_TOKENS = 65536
_MAX_ALLREDUCE_MESSAGE_BYTES = 256 * 1024 * 1024


def collected_token_count(dispatch_op: str, shape: Mapping[str, Any]) -> int | None:
    """Tokens the collector must allocate for ``shape``.

    Prefill MLA keeps the cached prefix resident, so its budget is
    ``batch * (extend + prefix)``. Other ops are charged on their declared
    token fields; KDA prefill is already stored as the extend length.
    """
    spec = spec_by_plan_op(dispatch_op)
    num_tokens = spec.token_count(shape)
    if dispatch_op != "mla_prefill_module" or num_tokens is None:
        return num_tokens
    normalized = spec.normalize_plan_shape(shape)
    prefix = normalized.get("prefix_len", 0)
    if not isinstance(prefix, int) or prefix <= 0:
        return num_tokens
    return int(normalized["batch_size"]) * (int(normalized["extend_len"]) + prefix)


def _exceeds_token_cap(dispatch_op: str, shape: Mapping[str, Any]) -> bool:
    """True if ``shape``'s token dimension exceeds :data:`MAX_COLLECT_TOKENS`."""
    num_tokens = collected_token_count(dispatch_op, shape)
    return num_tokens is not None and num_tokens > MAX_COLLECT_TOKENS


def _exceeds_allreduce_message_cap(dispatch_op: str, shape: Mapping[str, Any]) -> bool:
    """True when one device-local all-reduce tensor exceeds the executable cap."""
    if dispatch_op != "allreduce":
        return False
    try:
        return int(shape["size_bytes"]) > _MAX_ALLREDUCE_MESSAGE_BYTES
    except (KeyError, TypeError, ValueError):
        return True


_MLA_MODULE_OPS = frozenset(
    {"mla_prefill_module", "mla_extend_module", "mla_decode_module"}
)


def _invalid_mla_head_count(dispatch_op: str, shape: Mapping[str, Any]) -> bool:
    """True if an MLA module shape uses a non-power-of-two per-rank head count.

    The generic Aiter MLA path requires ``num_heads`` in a power-of-two set.
    A model may explicitly select an evidenced kernel source (Kimi-K3 uses the
    SGLang Triton path for 24 local heads), in which case that source owns shape
    validation during silicon collection.
    """
    if dispatch_op not in _MLA_MODULE_OPS:
        return False
    if shape.get("kernel_source") == "triton":
        return False
    heads = shape.get("num_heads")
    if not isinstance(heads, int):
        return False
    return heads <= 0 or (heads & (heads - 1)) != 0


PlanShapes = dict[
    tuple[str, tuple], dict[tuple[str | None, tuple[str, ...]], dict[str, Any]]
]


def _record_shape(
    grouped: PlanShapes,
    op: str,
    quant: str | None,
    sources: tuple[str, ...],
    shape: dict[str, Any],
) -> None:
    sweeps = grouped.setdefault((op, _executable_key(op, shape)), {})
    sweeps.setdefault((quant, sources), shape)


def add_plan_shape(
    grouped: PlanShapes,
    backend: str,
    op: str,
    shape: dict[str, Any],
    *,
    strict: bool,
    expand_exec_modes: bool,
    default_exec_mode: str | None = None,
    dispatch_cache: dict | None = None,
) -> None:
    """Add one shape of ``op`` to ``grouped``, the task groups of a plan being built.

    The shape is checked against the collector's size limits, expanded into the execution
    modes of the operation when ``expand_exec_modes`` (otherwise it keeps its own mode, or
    ``default_exec_mode``) and filed under the kernel sources dispatch selects for it.
    A shape over a limit is dropped, or refused when ``strict``. A shape whose identity
    fields equal those of a shape already filed for a kernel source is the same work
    item for that source. The first shape is kept.

    Example:
        ``add_plan_shape(grouped, "sglang", "gemm", {"m": 1, "n": 4096, "k": 4096,
        "quant": "bfloat16"}, strict=True, expand_exec_modes=True)`` files the shape once
        as ``eager`` and once as ``cuda_graph``.

    Raises:
        ValueError: a strict shape exceeds a limit, or names an execution mode its
            operation does not have.
    """
    if (
        _exceeds_token_cap(op, shape)
        or _exceeds_allreduce_message_cap(op, shape)
        or _invalid_mla_head_count(op, shape)
    ):
        if strict:
            raise ValueError(f"{op} shape exceeds collector shape constraints: {shape}")
        return
    spec = spec_by_plan_op(op)
    if spec.plan_exec_modes and not expand_exec_modes and default_exec_mode is not None:
        shape.setdefault("exec_mode", default_exec_mode)
    shapes = [shape]
    if spec.plan_exec_modes and expand_exec_modes:
        shapes = [{**shape, "exec_mode": mode} for mode in spec.plan_exec_modes]
    elif spec.plan_exec_modes and shape.get("exec_mode") not in spec.plan_exec_modes:
        raise ValueError(f"{op} does not support exec_mode={shape.get('exec_mode')!r}")
    for concrete in shapes:
        quant = concrete.get("quant", concrete.get("attn_dtype"))
        task_quant = quant if isinstance(quant, str) else None
        exec_mode = concrete.get("exec_mode")
        source = concrete.get("kernel_source")
        key = (backend, op, task_quant, exec_mode, source)
        if dispatch_cache is None or key not in dispatch_cache:
            kernel_sources = _collect_kernel_sources(
                backend,
                op,
                task_quant,
                exec_mode if isinstance(exec_mode, str) else None,
                explicit_source=source,
            )
            if dispatch_cache is not None:
                dispatch_cache[key] = kernel_sources
        else:
            kernel_sources = dispatch_cache[key]
        _record_shape(grouped, op, task_quant, kernel_sources, concrete)


def grouped_tasks(grouped: PlanShapes) -> tuple[CollectTaskGroup, ...]:
    """Emit the first shape for each (operation, identity, source) in plan order."""
    groups: dict[tuple, tuple[tuple[str, ...], dict]] = {}
    for (op, identity), sweeps in grouped.items():
        covered: set[str] = set()
        for (quant, sources), shape in sweeps.items():
            remaining = tuple(source for source in sources if source not in covered)
            if sources and not remaining:
                continue
            covered.update(remaining)
            # Source order does not distinguish task groups. Keep the first sweep's order.
            _, shapes = groups.setdefault(
                (op, quant, frozenset(remaining)), (remaining, {})
            )
            shapes[identity] = shape

    tasks = (
        CollectTaskGroup(
            op=op,
            quant=quant,
            kernel_sources=kernel_sources,
            shapes=[shapes[key] for key in sorted(shapes)],
        )
        for (op, quant, _), (kernel_sources, shapes) in groups.items()
    )
    return tuple(
        sorted(tasks, key=lambda task: (task.op, task.quant or "", task.kernel_sources))
    )


def operation_collect_plan(
    operations: Mapping[str, list[Mapping[str, Any]]],
) -> CollectPlan:
    """Return the plan that collects operations at shapes named without a model.

    ``operations`` maps an operation to its shapes, in the plan fields of the operation.
    A shape without ``exec_mode`` is planned in every execution mode of its operation and
    a shape without ``kernel_source`` in every kernel source dispatch selects, as a plan
    generated from a model is.

    Example:
        ``operation_collect_plan({"gemm": [{"m": 128, "n": 4096, "k": 4096, "quant":
        "bfloat16"}]})`` -> a plan without
        models whose one task group holds the shape as ``eager`` and as ``cuda_graph``.

    Raises:
        KeyError: an operation is not a collected operation of the registry.
        ValueError: the rows of an operation belong to a model, or a shape names a field
            the operation does not have, misses a field, has a field of another type
            or exceeds a collector limit.
        DispatchConfigError: a shape has no dispatch row.
    """
    from simopus.sdk.perfdb.op_rows import row_class_of

    grouped: PlanShapes = {}
    cache: dict = {}
    for op, shapes in operations.items():
        spec = spec_by_plan_op(op)
        if row_class_of(spec.name).columns_of("model"):
            raise ValueError(
                f"{op!r} is a module of a model: collect it through a model entry"
            )
        known = {field.name for field in spec.plan_fields} | {"kernel_source"}
        for shape in shapes:
            unknown = sorted(set(shape) - known)
            if unknown:
                raise ValueError(
                    f"{op!r} has no field {unknown}; it has {sorted(known)}"
                )
            add_plan_shape(
                grouped,
                COLLECTED_BACKEND,
                op,
                spec.normalize_plan_shape(shape),
                strict=True,
                expand_exec_modes="exec_mode" not in shape,
                dispatch_cache=cache,
            )
    return CollectPlan(
        models=(),
        tasks=grouped_tasks(grouped),
        provenance={"generated_from": "operation shapes"},
    )


def merge_collect_plans(plans: Sequence[CollectPlan]) -> CollectPlan:
    """Return one plan that holds the work of ``plans``, each work item once.

    The result has their models and companion operations in the order they first appear.

    Example:
        The prefill plan and the decode plan of one model -> one plan of that model
        whose GEMM task group holds the shapes of both.

    Raises:
        ValueError: no plan is given.
    """
    if not plans:
        raise ValueError("merging needs at least one plan")
    grouped: PlanShapes = {}
    for plan in plans:
        for task in plan.tasks:
            for shape in task.shapes:
                _record_shape(grouped, task.op, task.quant, task.kernel_sources, shape)
    return CollectPlan(
        models=tuple(dict.fromkeys(m for plan in plans for m in plan.models)),
        tasks=grouped_tasks(grouped),
        provenance={"merged": [dict(plan.provenance) for plan in plans]},
        companion_ops=tuple(
            dict.fromkeys(op for plan in plans for op in plan.companion_ops)
        ),
    )


def load_collect_plan(path: str | Path, *, text: str | None = None) -> CollectPlan:
    """Load one JSON/YAML CollectPlan through the strict parser.

    ``text`` is the content of the file when the caller has read it already; the file is
    then not read again. The suffix of ``path`` says whether the plan is YAML or JSON.
    """
    source = Path(path)
    payload = load_document(source, text=text)
    if not isinstance(payload, Mapping):
        raise SchemaValidationError(f"{source}: collect_plan payload must be a mapping")
    return CollectPlan.from_dict(payload)


def write_collect_plan(plan: CollectPlan, out_dir: str | Path) -> dict[str, Path]:
    """Write ``collect_plan.json`` (+ ``.yaml`` if PyYAML present) and ``collect_plan_summary.md``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = plan.to_dict()
    written: dict[str, Path] = {}

    json_path = out / "collect_plan.json"
    json_path.write_text(json.dumps(data, indent=2, sort_keys=False), encoding="utf-8")
    written["json"] = json_path

    try:
        import yaml  # type: ignore

        yaml_path = out / "collect_plan.yaml"
        yaml_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        written["yaml"] = yaml_path
    except ImportError:
        pass

    md_path = out / "collect_plan_summary.md"
    md_path.write_text(collect_plan_summary_md(plan), encoding="utf-8")
    written["summary"] = md_path
    return written


def collect_plan_summary_md(plan: CollectPlan) -> str:
    """Human-readable review summary (reviewers sign off on this, not the raw grid)."""
    total = sum(len(t.shapes) * max(1, len(t.kernel_sources)) for t in plan.tasks)
    lines = [
        f"# Collect plan summary — {', '.join(plan.models)}",
        "",
        f"- models: {', '.join(plan.models)}",
        f"- ops: {', '.join(sorted({t.op for t in plan.tasks}))}",
        f"- companion ops (non-op-graph, estimator-required): {', '.join(plan.companion_ops) or '-'}",
        f"- estimated tasks (shape × kernel source): {total}",
        "",
        "| op | quant | kernel sources | shapes |",
        "|----|-------|----------------|--------|",
    ]
    for t in plan.tasks:
        lines.append(
            f"| {t.op} | {t.quant or '-'} | {', '.join(t.kernel_sources)} | "
            f"{len(t.shapes)} |"
        )
    return "\n".join(lines) + "\n"
