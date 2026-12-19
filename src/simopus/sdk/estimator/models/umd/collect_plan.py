"""Stage (B): generate a collect plan from UMDs over a scan grid (UMD doc §3, §5.2).

Collection is **model-decoupled**: given a platform and the set of supported models targeting
it, expand each model's op-graph symbolic shapes over the family scan grid, **union + dedup**
the concrete ``(op, shape, kernel_source)`` tasks, and emit a self-contained ``collect_plan``
(+ human summary). The same op-graph drives prediction (§3, one graph two directions).

This module produces the plan of a model entry of a collect job; ``simopus collector --run``
collects it.
"""

from __future__ import annotations

from simopus.sdk.perfdb.collect_plan import (
    CollectPlan as CollectPlan,
    CollectTaskGroup as CollectTaskGroup,
    PlanShapes,
    add_plan_shape as add_plan_shape,
    grouped_tasks as grouped_tasks,
    _freeze_shape_value as _freeze_shape_value,
    _require_task_mapping as _require_task_mapping,
    _shape_key as _shape_key,
    collect_plan_summary_md as collect_plan_summary_md,
    load_collect_plan as load_collect_plan,
    write_collect_plan as write_collect_plan,
)

from collections.abc import Iterable, Mapping, Sequence
from itertools import chain, product
from typing import Any

from simopus.schema import UnsupportedParallelLayoutError, UnsupportedWorkPointError
from simopus.sdk.contracts.runtime.parallelism import resolve_sglang_parallel_layout
from simopus.sdk.estimator.models.umd.description import (
    ModelDescription,
    OpGraph,
    OpNode,
    bind_runtime_point,
    build_model_description,
    family_spec,
    validate_op_graph,
)
from simopus.sdk.estimator.models.umd.expr import (
    NonIntegralShapeError,
    evaluate,
    evaluate_shape,
)
from simopus.sdk.estimator.models.umd.mla_kernel_overrides import (
    apply_mla_kernel_source_override,
)
from simopus.sdk.estimator.models.umd.scan_grids import (
    get_prefix_extend_scan_points,
    get_prompt_scan_points,
    get_scan_grid,
    get_worker_scan_points,
    validate_scan_grid,
)
from simopus.sdk.estimator.models.umd.support_registry import (
    DEFAULT_REGISTRY,
    SupportRegistry,
)
from simopus.sdk.perfdb.collect_plan import CollectTarget
from simopus.sdk.perfdb.op_registry import (
    graph_to_dispatch,
    non_collected_graph_ops,
)

# Non-op-graph ops the estimator still needs collected for this platform (UMD §7.2): these
# are not produced by any model's op-graph (no symbolic shape sweep) but every registered
# estimator consumes them, so the platform collect set is incomplete without them. The
# collector derives their inputs from the plan models, not graph task shapes.
#   - predictor_calibration: per-layer UMD micro-overhead calibration; missing it makes
#     decode prediction optimistic (micro overhead falls back to the HF-config prior).
DEFAULT_COMPANION_OPS: tuple[str, ...] = ("predictor_calibration",)

# What a server does with a prompt before its scheduler sees the request is no node of
# an op-graph: no forward pays for it. A prompt reaches the server as a chat message or
# as token ids, which are the kernel sources of the operation.
PROMPT_OP = "server_prompt"
PROMPT_KERNEL_SOURCES: tuple[str, ...] = ("sglang_chat", "sglang_generate")


# --- shape / grid helpers ------------------------------------------------------------
def _referenced_vars(expr: Any) -> set[str]:
    """Variable names referenced by an expression tree (``lit`` args are literals, skipped)."""
    if isinstance(expr, str):
        return {expr}
    if isinstance(expr, (list, tuple)):
        if not expr:
            return set()
        if expr[0] == "lit":
            return set()
        out: set[str] = set()
        for sub in expr[1:]:
            out |= _referenced_vars(sub)
        return out
    return set()


def _phase_scan_vars(
    nodes: Sequence[OpNode], grid: Mapping[str, Sequence[int | str]]
) -> list[str]:
    """Grid variables actually referenced by this phase's node shapes/conditions."""
    referenced: set[str] = set()
    for node in nodes:
        for value in node.shape.values():
            referenced |= _referenced_vars(value)
        if node.cond is not None:
            referenced |= _referenced_vars(node.cond)
    # S, E and T are linked by bind_extend_runtime, rather than independent
    # graph variables. Include authored E/P even when a node references S/T.
    if referenced & {"S", "E", "T"}:
        referenced.update({"S", "E", "P"})
    # The family binder derives moe_tp_size from tp, attention_dp_size and ep.
    if "moe_tp_size" in referenced:
        referenced.update({"tp", "attention_dp_size", "ep"})
    return [v for v in grid if v in referenced]


# Published Kimi serving admits requests under a 16384-token chunk. The packed
# batch is ``chunk // extend`` and is not always on the power-of-two grid.
_KIMI_PUBLISHED_CHUNK_TOKENS = 16384
# Exact (prefix, extend) queries of a 32k prompt on a cached prefix and of the cold
# 48k/64k walks. These stay off the Cartesian prefix grid: S is the visible length,
# and the plan stores the extend S-P.
_KIMI_LONG_CHUNK_QUERIES = (
    (0, 16384),
    (512, 16384),
    (2048, 16384),
    (8192, 16384),
    (16384, 16384),
    (16896, 15872),
    (18432, 14336),
    (24576, 8192),
    (32768, 16384),
    (49152, 16384),
)


def _kimi_prefill_chunk_points(
    points: Iterable[Mapping[str, Any]],
    grid: Mapping[str, Sequence[int | str]],
) -> list[dict[str, Any]]:
    """Measure every batch a 16K Kimi chunk schedule forwards.

    A 1536-token extend packs 10 requests, and a 16-request drain finishes
    with a 6-request tail. Neither batch is on the power-of-two grid, so
    prediction would otherwise interpolate the wave that produces TTFT or
    the tail that stalls decode.
    """
    materialized = [dict(point) for point in points]
    batches = {
        int(value)
        for value in grid.get("B", ())
        if isinstance(value, int) and not isinstance(value, bool)
    }
    if not batches:
        return materialized
    largest = max(batches)
    seen: set[tuple[tuple[str, Any], ...]] = set()
    extras: list[dict[str, Any]] = []

    def add(point: Mapping[str, Any], batch: int) -> None:
        if batch in batches or batch < 1 or batch > largest:
            return
        extra = dict(point)
        extra["B"] = batch
        key = tuple(sorted(extra.items()))
        if key in seen:
            return
        seen.add(key)
        extras.append(extra)

    for point in materialized:
        visible = point.get("S")
        prefix = point.get("P", 0)
        if not isinstance(visible, int) or isinstance(visible, bool):
            continue
        if not isinstance(prefix, int) or isinstance(prefix, bool):
            continue
        extend = visible - prefix
        if extend < 1:
            continue
        packed = _KIMI_PUBLISHED_CHUNK_TOKENS // extend
        if packed < 1 or packed > largest:
            continue
        add(point, packed)
        for batch in batches:
            if batch <= packed:
                continue
            add(point, batch % packed)
    return _kimi_long_prefix_chunk_points(materialized + extras)


def _kimi_long_prefix_chunk_points(
    points: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Add exact long-prefix chunks for one- and two-request scheduler waves."""
    materialized = [dict(point) for point in points]
    layouts: list[Mapping[str, Any]] = []
    seen_layout: set[tuple[Any, Any]] = set()
    for point in materialized:
        key = (point.get("tp"), point.get("ep"))
        if key in seen_layout:
            continue
        seen_layout.add(key)
        layouts.append(point)
    if not layouts:
        return materialized
    seen = {tuple(sorted(point.items())) for point in materialized}
    extras: list[dict[str, Any]] = []
    for template in layouts:
        for prefix, extend in _KIMI_LONG_CHUNK_QUERIES:
            batches = (1, 2) if prefix < 32768 else (1,)
            for batch in batches:
                extra = dict(template)
                extra["B"] = batch
                extra["P"] = prefix
                extra["S"] = prefix + extend
                key = tuple(sorted(extra.items()))
                if key in seen:
                    continue
                seen.add(key)
                extras.append(extra)
    return materialized + extras


# The V4 PD recipes time an 8k and a 16k prefill. The family sequence grid
# jumps from 8192 to 65536, so those forwards would otherwise interpolate
# across that gap. 9216 and 17408 are the first anchors above the 8k-1k and
# 16k-1k decode walks (isl + 1024 - 2). This is one transfer of the full KV,
# not a second 8k prefix extend.
_V4_PD_PREFILL_BATCH = 1
_V4_PD_PREFILL_ISL = 16384
_V4_PD_DECODE_BATCHES = (1, 2, 4, 8)
_V4_PD_DECODE_PREFIX_LENS = (9216, 16384, 17408)


def _v4_pd_scenario_points(
    points: Iterable[Mapping[str, Any]],
    *,
    prefill: bool,
) -> list[dict[str, Any]]:
    """Add the 16k-1k prefill and the anchors just above each published decode walk."""
    materialized = [dict(point) for point in points]
    seen = {tuple(sorted(point.items())) for point in materialized}
    extras: list[dict[str, Any]] = []

    def add(point: Mapping[str, Any], **updates: int) -> None:
        extra = dict(point)
        extra.update(updates)
        key = tuple(sorted(extra.items()))
        if key in seen:
            return
        seen.add(key)
        extras.append(extra)

    if prefill:
        templates: dict[tuple, Mapping[str, Any]] = {}
        for point in materialized:
            if point.get("B") != _V4_PD_PREFILL_BATCH:
                continue
            identity = tuple(
                sorted(
                    (key, value)
                    for key, value in point.items()
                    if key not in {"B", "S"}
                )
            )
            templates.setdefault(identity, point)
        for point in templates.values():
            add(point, B=_V4_PD_PREFILL_BATCH, S=_V4_PD_PREFILL_ISL)
    else:
        templates = {}
        for point in materialized:
            batch = point.get("B")
            if batch not in _V4_PD_DECODE_BATCHES:
                continue
            identity = tuple(
                sorted(
                    (key, value)
                    for key, value in point.items()
                    if key not in {"B", "G"}
                )
            )
            templates.setdefault((batch, identity), point)
        for (batch, _identity), point in templates.items():
            for prefix_len in _V4_PD_DECODE_PREFIX_LENS:
                add(point, B=batch, G=prefix_len)
    return materialized + extras


def _missing_axes(
    nodes: Sequence[OpNode], grid: Mapping[str, Sequence[int | str]]
) -> list[str]:
    """Return the workload axes the nodes of a phase use and ``grid`` does not name.

    A prefill length is named as ``S`` or as ``E``; a cached prefix ``P`` defaults to 0.

    Example:
        Decode nodes that use ``B`` and ``G`` with a grid of ``B`` only -> ``["G"]``.
    """
    referenced: set[str] = set()
    for node in nodes:
        for value in node.shape.values():
            referenced |= _referenced_vars(value)
        if node.cond is not None:
            referenced |= _referenced_vars(node.cond)
    missing = sorted((referenced & {"B", "G"}) - set(grid))
    if referenced & {"S", "E", "T"} and not {"S", "E"} & set(grid):
        missing.append("S or E")
    return missing


def _iter_points(
    grid: Mapping[str, Sequence[int | str]], scan_vars: Sequence[str]
) -> Iterable[dict[str, int | str]]:
    if not scan_vars:
        yield {}
        return
    for combo in product(*(grid[v] for v in scan_vars)):
        yield dict(zip(scan_vars, combo))


# --- generator -----------------------------------------------------------------------
def _materialize_graph_point(
    grouped: PlanShapes,
    *,
    target: CollectTarget,
    model_desc: ModelDescription,
    nodes: Sequence[OpNode],
    point: Mapping[str, Any],
    strict: bool = False,
    dispatch_cache: dict | None = None,
    expand_exec_modes: bool = True,
) -> None:
    """The common graph-to-collection seam for grid and explicit measured domains."""
    try:
        env = bind_runtime_point(model_desc, point)
    except UnsupportedWorkPointError:
        if strict:
            raise
        return  # invalid parallel layout for this point
    # Nodes that never map to a collected perf table.
    non_collected = non_collected_graph_ops()
    for node in nodes:
        if node.op in non_collected:
            continue
        if node.cond is not None:
            if not evaluate(node.cond, env):
                continue
        try:
            shape = evaluate_shape(node.shape, env)
        except NonIntegralShapeError:
            if strict:
                raise
            continue  # divisibility / invalid layout
        dispatch_op = graph_to_dispatch(node.op)
        if dispatch_op == "mla_extend_module" and shape["kv_cache_dtype"] != "fp8":
            raise ValueError(
                "mla_extend_module currently requires kv_cache_dtype='fp8'; "
                "set grid.kv_cache_dtype: [fp8] for positive-prefix collection"
            )
        shape = apply_mla_kernel_source_override(
            shape,
            op=dispatch_op,
            gpu=target.gpu,
            sglang_version=target.version,
        )
        add_plan_shape(
            grouped,
            target.backend,
            dispatch_op,
            shape,
            strict=strict,
            expand_exec_modes=expand_exec_modes,
            default_exec_mode=env["exec_mode"],
            dispatch_cache=dispatch_cache,
        )


def generate_collect_plan(
    capability_key: str,
    *,
    version: str,
    registry: SupportRegistry = DEFAULT_REGISTRY,
    models: Sequence[str] | None = None,
    backend: str | None = None,
    scan_grid: Mapping[str, Sequence[int | str]] | None = None,
    model_scan_grids: Mapping[str, Mapping[str, Sequence[int | str]]] | None = None,
    phases: Sequence[str] = ("prefill", "decode"),
) -> CollectPlan:
    """Expand supported models' op-graphs over the scan grid into one platform collect plan.

    Args:
        capability_key: Registry capability key (gpu × backend × profile).
        version: Explicit framework version for this exact collection target.
        registry: Support registry (default = committed :data:`DEFAULT_REGISTRY`).
        models: Optional subset of HF ids (default = all models registered for the platform).
        backend: Override backend for ``build_model_description`` (default = platform backend).
        scan_grid: Optional authored axes of every model; see below.
        model_scan_grids: Optional model-specific axes that replace those of ``scan_grid``.
        phases: Model phases to expand. Use separate calls for independent PD grids.

    An explicit grid scopes that model's workload to its graph expansion: no point is
    added to it and no axis takes a family default. Cached prefix defaults to zero and
    the parallel sizes ``tp``, ``attention_dp_size`` and ``ep`` to 1; a phase whose
    work uses an axis the grid does not name is refused. The MoE runs on the
    ``tp * attention_dp_size`` ranks of the attention, so ``ep`` divides that width
    and the expert count; a family whose operations do not describe attention data
    parallelism takes ``attention_dp_size`` 1. Choose S/P or E/P; the other prefill
    length is derived. Measured requirements include branches of each explicitly
    selected exec_mode.
    Omitting exec_mode preserves the model's existing serving defaults.
    A DSpark decode grid can select one or both target graphs at each G with
    ``target_attention_variant``. Omit it to derive the graph from each prefix.

    With its prefill phase, a family whose server-side prompt handling is collected
    (``get_prompt_scan_points``) also gets the ``server_prompt`` shapes of those
    prompts, or of the prefill points of its explicit grid.
    """
    if (
        isinstance(phases, str)
        or not phases
        or len(set(phases)) != len(phases)
        or any(phase not in {"prefill", "decode"} for phase in phases)
    ):
        raise ValueError("phases must select prefill and/or decode without duplicates")
    capability = registry.capability(capability_key)
    target = capability.collection_target(version)
    entries = registry.entries_for_capability(capability_key)
    if models is not None:
        if len(models) != len(set(models)):
            raise ValueError("models contains duplicate model identities")
        wanted = set(models)
        entries = [e for e in entries if e.model in wanted]
        missing = wanted - {e.model for e in entries}
        if missing:
            raise KeyError(
                f"models not registered for capability {capability_key!r}: {sorted(missing)}"
            )
        unsupported_models = sorted(
            entry.model for entry in entries if not entry.supports_version(version)
        )
        if unsupported_models:
            raise ValueError(
                f"models do not support framework version {version!r} on capability "
                f"{capability_key!r}: {unsupported_models}"
            )
    else:
        entries = [entry for entry in entries if entry.supports_version(version)]
    if not entries:
        raise ValueError(f"no supported models for capability {capability_key!r}")

    global_grid = validate_scan_grid(scan_grid) if scan_grid is not None else None
    per_model_grids: dict[str, dict[str, list[int | str]]] = {}
    if model_scan_grids is not None:
        if not isinstance(model_scan_grids, Mapping) or not model_scan_grids:
            raise ValueError("model_scan_grids must be a nonempty mapping")
        if any(not isinstance(model, str) for model in model_scan_grids):
            raise ValueError("model_scan_grids keys must be model identity strings")
        unused = set(model_scan_grids) - {entry.model for entry in entries}
        if unused:
            raise ValueError(
                "model_scan_grids contains models outside the selected supported set: "
                f"{sorted(unused)}"
            )
        per_model_grids = {
            model: validate_scan_grid(grid, label=f"model_scan_grids[{model!r}]")
            for model, grid in model_scan_grids.items()
        }

    grouped: PlanShapes = {}

    dispatch_cache: dict = {}
    explicit_grids: dict[str, dict[str, list[int | str]]] = {}
    for entry in entries:
        desc = build_model_description(
            entry.model,
            backend=backend or target.backend,
            family=entry.family,
        )
        op_graph: OpGraph | None = desc.op_graph
        if op_graph is None:
            raise NotImplementedError(
                f"family {entry.family!r} ({entry.model}) has no collectable op-graph"
            )
        unimplemented_ops = sorted(
            {
                node.op
                for node in (*op_graph.prefill, *op_graph.decode)
                if node.op in non_collected_graph_ops() and node.op != "const_latency"
            }
        )
        if unimplemented_ops:
            raise NotImplementedError(
                f"family {entry.family!r} ({entry.model}) has unimplemented collect-plan "
                f"operations: {unimplemented_ops}"
            )
        if desc.geometry.get("silicon_collection") == "unimplemented":
            raise NotImplementedError(
                f"{entry.model}: UMD identity is registered, but silicon collectors for "
                "its compression-ratio groups are not implemented"
            )
        spec = family_spec(entry.family)
        explicit_grid = global_grid is not None or entry.model in per_model_grids
        # An authored grid collects what it names: it starts from no family default.
        grid = (
            {
                axis: [1]
                for axis in ("tp", "ep")
                if axis == "tp" or axis in spec.runtime_vars
            }
            if explicit_grid
            else get_scan_grid(entry.family, override=entry.scan_grid_override or None)
        )
        authored_axes: set[str] = set()
        for override in (global_grid, per_model_grids.get(entry.model)):
            if override is not None:
                authored_axes.update(override)
                if "E" in override:
                    grid.pop("S", None)
                elif "S" in override:
                    grid.pop("E", None)
                grid.update(override)
        # A parallel axis the family does not bind takes 1.
        for axis in ("ep", "attention_dp_size"):
            if axis not in spec.runtime_vars and any(
                size != 1 for size in grid.get(axis, [1])
            ):
                raise ValueError(
                    f"{entry.model}: {axis} is not applicable; use {axis}: [1]"
                )
        if explicit_grid and "ep" in spec.runtime_vars:
            experts = desc.geometry.get("num_experts")
            inter = desc.geometry.get("moe_intermediate_size")
            for tp, dp, ep in product(
                grid.get("tp", [1]),
                grid.get("attention_dp_size", [1]),
                grid.get("ep", [1]),
            ):
                width = int(tp) * int(dp)
                try:
                    layout = resolve_sglang_parallel_layout(
                        attention_tp=int(tp),
                        attention_dp_size=int(dp),
                        ep_size=int(ep),
                    )
                except UnsupportedParallelLayoutError:
                    layout = None
                # The MoE runs on the tp * attention_dp_size ranks of the attention.
                # For estimates the resolver also reads a logical TP1/EP>1 layout and
                # infers its attention DP; a collect job names a layout SGLang launches.
                if layout is None or layout.attention_dp != int(dp):
                    raise ValueError(
                        f"{entry.model}: collection ep {ep} must divide "
                        f"tp * attention_dp_size = {width}"
                    )
                if isinstance(experts, int) and experts % int(ep):
                    raise ValueError(
                        f"{entry.model}: collection ep {ep} must divide the "
                        f"model's expert count {experts}"
                    )
                if isinstance(inter, int) and inter % layout.moe_tp_size:
                    raise ValueError(
                        f"{entry.model}: the MoE width tp * attention_dp_size / ep "
                        f"= {layout.moe_tp_size} must divide the model's "
                        f"moe_intermediate_size {inter}"
                    )
        if any(int(prefix) > 0 for prefix in grid.get("P", ())):
            if entry.model not in spec.prefix_extend_models:
                raise ValueError(
                    f"{entry.model}: positive P is not supported by this family's "
                    "prefix-aware prediction/collection contract"
                )
        if explicit_grid:
            explicit_grids[entry.model] = {
                key: list(values) for key, values in grid.items()
            }
        phase_nodes = {"prefill": op_graph.prefill, "decode": op_graph.decode}
        scan_vars = {
            phase: _phase_scan_vars(phase_nodes[phase], grid) for phase in phases
        }
        if (
            "target_attention_variant" in authored_axes
            and "target_attention_variant" not in scan_vars.get("decode", ())
        ):
            raise ValueError(
                f"{entry.model}: target_attention_variant applies only to DSpark decode"
            )
        for phase, nodes in phase_nodes.items():
            if phase not in phases:
                continue
            missing = _missing_axes(nodes, grid) if explicit_grid else []
            if missing:
                raise ValueError(
                    f"{entry.model}: the {phase} work needs the grid axes "
                    f"{missing}, which the grid does not name"
                )
            points: Iterable[Mapping[str, Any]] = (
                not explicit_grid and get_worker_scan_points(entry.family, phase)
            ) or _iter_points(grid, scan_vars[phase])
            if (
                not explicit_grid
                and nodes is op_graph.prefill
                and entry.model in spec.prefix_extend_models
            ):
                points = chain(
                    points,
                    get_prefix_extend_scan_points(
                        entry.family,
                        model=entry.model,
                        gpu=target.gpu,
                        backend=target.backend,
                        version=target.version,
                    ),
                )
            if (
                not explicit_grid
                and entry.family == "KIMIK3"
                and nodes is op_graph.prefill
            ):
                points = _kimi_prefill_chunk_points(points, grid)
            if not explicit_grid and entry.family == "DEEPSEEKV4":
                points = _v4_pd_scenario_points(
                    points, prefill=nodes is op_graph.prefill
                )
            for point in points:
                _materialize_graph_point(
                    grouped,
                    target=target,
                    model_desc=desc,
                    nodes=nodes,
                    point=point,
                    strict=explicit_grid,
                    dispatch_cache=dispatch_cache,
                    expand_exec_modes="exec_mode" not in authored_axes,
                )
        prompts: Iterable[Mapping[str, Any]] = get_prompt_scan_points(entry.family)
        if prompts and "prefill" in phases:
            if explicit_grid:
                # A grid names its prompts with its prefill points.
                prompts = _iter_points(grid, scan_vars["prefill"])
            for point in prompts:
                # B prompts of S tokens each, however they reach the server.
                env = bind_runtime_point(desc, point)
                for kernel_source in PROMPT_KERNEL_SOURCES:
                    add_plan_shape(
                        grouped,
                        target.backend,
                        PROMPT_OP,
                        {
                            "kernel_source": kernel_source,
                            "batch_size": env["B"],
                            "seq_len": env["S"],
                        },
                        strict=True,
                        expand_exec_modes=False,
                        dispatch_cache=dispatch_cache,
                    )

    tasks = grouped_tasks(grouped)

    provenance = {
        "generated_from": "UMD op-graph x scan grid",
        "models": [e.model for e in entries],
        "coverage_diff": "none",  # always the full plan
    }
    if set(phases) != {"prefill", "decode"}:
        provenance["phases"] = list(phases)
    if explicit_grids:
        provenance["coverage_scope"] = "explicit_grid"
        provenance["explicit_model_grids"] = explicit_grids
        provenance["default_envelope_models"] = [
            entry.model for entry in entries if entry.model not in explicit_grids
        ]
    return CollectPlan(
        models=tuple(e.model for e in entries),
        tasks=tasks,
        provenance=provenance,
        companion_ops=DEFAULT_COMPANION_OPS,
    )


# --- serialization -------------------------------------------------------------------
def generate_prepared_collect_plan(
    *,
    model: str,
    target: CollectTarget,
    forward_mode: str,
    execution_profile: Any,
    cases: Sequence[Mapping[str, Any]],
    native_segment_assets=None,
) -> CollectPlan:
    """Expand explicit prepared family graphs through the same grid materializer."""
    from simopus.sdk.contracts.runtime.extend import ExtendRequestShape

    if target.profile != "framework":
        raise ValueError("prepared collection requires a framework target")
    description = build_model_description(model, backend=target.backend)
    if native_segment_assets is not None:
        from simopus.sdk.estimator.operations.compute.segment.assets import (
            NativeSegmentAssets,
        )

        if type(native_segment_assets) is not NativeSegmentAssets:
            raise TypeError("native_segment_assets must come from the SDK asset loader")
        if native_segment_assets.source_policy.gpu_sku != target.gpu:
            raise ValueError("native segment source GPU differs from collection target")
        description = native_segment_assets.bind_description(description)
    prepare = family_spec(description.family).prepare_forward
    if prepare is None or forward_mode not in {"EXTEND", "DECODE"} or not cases:
        raise ValueError(
            "explicit prepared collection requires a family callback and cases"
        )
    grouped: PlanShapes = {}
    dispatch_cache: dict = {}
    provenance_cases = []
    for case in cases:
        if set(case) != {"requests", "runtime"} or not isinstance(
            case["runtime"], Mapping
        ):
            raise ValueError("prepared collection case requires requests and runtime")
        requests = tuple(case["requests"])
        if not requests or any(
            type(request) is not ExtendRequestShape for request in requests
        ):
            raise TypeError("prepared collection requires typed ordered request shapes")
        prepared, point = prepare(
            description,
            forward_mode,
            requests,
            execution_profile,
            dict(case["runtime"]),
        )
        if (
            prepared.model,
            prepared.family,
            prepared.architecture,
            prepared.backend,
        ) != (
            description.model,
            description.family,
            description.architecture,
            description.backend,
        ):
            raise ValueError(
                "prepared collection callback changed the bound model identity"
            )
        if prepared.op_graph is None:
            raise ValueError("prepared collection callback did not declare a graph")
        nodes = (
            prepared.op_graph.prefill
            if forward_mode == "EXTEND"
            else prepared.op_graph.decode
        )
        _materialize_graph_point(
            grouped,
            target=target,
            model_desc=prepared,
            nodes=nodes,
            point=point,
            strict=True,
            dispatch_cache=dispatch_cache,
        )
        provenance_cases.append(
            {
                "requests": [request.to_dict() for request in requests],
                "runtime": dict(case["runtime"]),
            }
        )
    tasks = grouped_tasks(grouped)
    if not tasks:
        raise ValueError("prepared graph produced no collectable tasks")
    return CollectPlan(
        models=(model,),
        tasks=tasks,
        companion_ops=(),
        provenance={
            "generated_from": "UMD prepared family graphs",
            "forward_mode": forward_mode,
            "execution_profile": execution_profile.to_dict(),
            "cases": provenance_cases,
            **(
                {"native_segment_assets": native_segment_assets.to_dict()}
                if native_segment_assets is not None
                else {}
            ),
        },
    )


def generate_module_collect_plan(
    *,
    target: CollectTarget,
    prepared: Sequence[tuple[ModelDescription, Mapping[str, Any]]],
) -> CollectPlan:
    """Materialize explicit modules/compositions, not whole-forward coverage."""
    if target.profile != "framework" or not prepared:
        raise ValueError(
            "module collection requires a framework target and module graphs"
        )
    grouped: PlanShapes = {}
    dispatch_cache: dict = {}
    models = []
    provenance = []
    has_composition = False
    for description, point in prepared:
        scope = description.extra.get("modeled_scope")
        if scope not in {"module", "module_composition"}:
            raise ValueError("module collection requires an explicit module scope")
        graph = description.op_graph
        if graph is None:
            raise ValueError("module collection requires a declared graph")
        if scope == "module" and len(graph.prefill) + len(graph.decode) != 1:
            raise ValueError("module collection requires one declared module per graph")
        if scope == "module_composition":
            validate_op_graph(graph)
            if (
                not (*graph.prefill, *graph.decode)
                or graph.layer_repeat != {"all": 1}
                or any(
                    node.count != 1
                    or node.cond is not None
                    or node.layer_group != "all"
                    for node in (*graph.prefill, *graph.decode)
                )
                or any(
                    composition != ["sum", *[["node", node.id] for node in nodes]]
                    for nodes, composition in (
                        (graph.prefill, graph.prefill_composition),
                        (graph.decode, graph.decode_composition),
                    )
                )
            ):
                raise ValueError("module composition requires source-order sum/count1")
            has_composition = True
        _materialize_graph_point(
            grouped,
            target=target,
            model_desc=description,
            nodes=(*graph.prefill, *graph.decode),
            point=point,
            strict=True,
            dispatch_cache=dispatch_cache,
        )
        if description.model not in models:
            models.append(description.model)
        provenance.append(
            {
                "model": description.model,
                "runtime": dict(point),
                "module": dict(description.extra),
            }
        )
    tasks = grouped_tasks(grouped)
    return CollectPlan(
        models=tuple(models),
        tasks=tasks,
        companion_ops=(),
        provenance={
            "generated_from": "UMD module graphs",
            "modeled_scope": "module_composition" if has_composition else "module",
            "cases": provenance,
        },
    )
