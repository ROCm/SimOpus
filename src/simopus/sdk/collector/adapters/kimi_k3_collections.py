"""Kimi-K3 Collections that need a rank group: LatentMoE and the decode components.

``latent_moe``
    The complete LatentMoE module (``KimiK3MoE.forward``) with synthetic weights, in a
    ``torchrun`` group of ``moe_tp_size * moe_ep_size`` ranks — one rank included, so
    every width takes the same path. One region, ``forward``, timed with CUDA events on
    every rank: ten forwards one by one in a rank group, one window of ten forwards on a
    single rank (:func:`latent_moe_schedule`). The row of a run point is the mean over
    the forwards of the time the slowest rank took (:func:`reduce_latent_moe`).

``trace_decode``
    Decode steps of the full model of the checkpoint on eight tensor-parallel ranks,
    at the expert-parallel size ``moe_ep_size`` of its run point, replayed from its CUDA
    graph. Every size is launched twice. The pass ``step`` times consecutive steps by the
    wall clock, with no profiler and no mark in the graphs: the time a step takes. The pass
    ``trace`` replays them under a ``rocprofv3`` kernel trace: how that time divides
    among the components. The trace is not the time, because the kernels of a traced
    step are busy longer than the whole untraced step takes. The ranks take the
    ``load_format`` of the job's ``engine_arguments``: with ``dummy`` the weights are
    random and the checkpoint needs only its configuration. ``decode`` is the
    region the task marks around the step; the other regions are boundaries inside the
    model, marked while the graph of the traced launch is captured so their marker
    kernels replay with it:

    =========================  =======================================================
    ``decoder_layer``          ``KimiK3DecoderLayer.forward``
    ``kda_attention``          ``KimiK3DeltaAttention.forward``
    ``mla_attention``          ``KimiK3MLAAttention.forward``
    ``mlp``                    ``KimiK3MLP.forward``: the MLP of a dense layer, and the
                               shared experts inside a MoE
    ``moe``                    ``KimiK3MoE.forward``
    ``moe_routed``             ``KimiK3MoE._forward_routed``
    ``moe_routed_deferred``    ``KimiK3MoE._forward_routed_deferred``
    ``moe_shared``             ``KimiK3MoE._forward_shared``
    ``moe_shared_experts``     ``KimiK3MoE._forward_shared_experts``
    ``moe_expert``             the forward of the routed-expert class
    =========================  =======================================================

    Every occurrence is recorded as it is, nested as the model nests its calls, with the
    GPU kernel events inside it. A plan lists one work item per component and batch size;
    all components of a batch size come from the same decode steps, so they share one run
    point (:func:`run_point_inputs`) and its reduction writes one row per component
    (:func:`reduce_trace_decode`): the share of the kernels of the component in the
    kernel time of a traced step, times the untraced step, per layer that holds the
    component.

The routed-expert class is chosen by SGLang when the model is built, so no import path
names it: :func:`routed_expert_marks` marks its forward as ``moe_expert`` from the fixture.
Where the model reaches the experts through ``_forward_routed`` that occurrence lies inside
a ``moe_routed`` one, otherwise directly inside a ``moe`` one.
"""

from __future__ import annotations

import copy
import json
import re
import statistics
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from functools import wraps
from typing import Any

from simopus.sdk.collector.attach.locators import Call, GraphNode, Marked
from simopus.sdk.collector.adapters.base import Collection, Pass, Region, WorkItem
from simopus.sdk.collector.records import KernelEvent, RunPoint, Sample
from simopus.sdk.collector.reduce import (
    Collected,
    Reduction,
    ReductionError,
    by_repetition,
    per_call_ms,
)
from simopus.sdk.collector.tasks.torchrun import TorchrunTask
from simopus.sdk.collector.timers.rocprof import RocprofTimer
from simopus.sdk.collector.timers.simple import SimpleTimer
from simopus.sdk.collector.timers.trace import union_duration

LATENT_MOE_OP = "kimik3_latent_moe_prefill_module"
# The module runs the same forward for prefill and decode token counts; the plan names
# the phase through the operation.
LATENT_MOE_OPS = (LATENT_MOE_OP, "kimik3_latent_moe_decode_module")
COMPONENT_OP = "kimik3_decode_component"
COMPONENT_RANKS = 8

_BENCH = "simopus.sdk.collector.sglang.moe"
_MODEL = "sglang.srt.models.kimi_k3"
_MOE = f"{_MODEL}.KimiK3MoE"

FORWARD_REGION = "forward"
DECODE_REGION = "decode"
LAYER_REGION = "decoder_layer"
KDA_REGION = "kda_attention"
MLA_REGION = "mla_attention"
MLP_REGION = "mlp"
MOE_REGION = "moe"
ROUTED_REGION = "moe_routed"
ROUTED_DEFERRED_REGION = "moe_routed_deferred"
SHARED_REGION = "moe_shared"
SHARED_EXPERTS_REGION = "moe_shared_experts"
EXPERT_REGION = "moe_expert"
# The region the task marks comes first; the others are marked inside the graph. The
# position of a region numbers its marker kernels, so new regions are appended.
COMPONENT_REGIONS = (
    Region.around(DECODE_REGION, Call("decode")),
    Region.around(LAYER_REGION, GraphNode(f"{_MODEL}.KimiK3DecoderLayer", "forward")),
    Region.around(KDA_REGION, GraphNode(f"{_MODEL}.KimiK3DeltaAttention", "forward")),
    Region.around(MLA_REGION, GraphNode(f"{_MODEL}.KimiK3MLAAttention", "forward")),
    Region.around(MLP_REGION, GraphNode(f"{_MODEL}.KimiK3MLP", "forward")),
    Region.around(MOE_REGION, GraphNode(_MOE, "forward")),
    Region.around(ROUTED_REGION, GraphNode(_MOE, "_forward_routed")),
    Region.around(ROUTED_DEFERRED_REGION, GraphNode(_MOE, "_forward_routed_deferred")),
    Region.around(SHARED_REGION, GraphNode(_MOE, "_forward_shared")),
    Region.around(SHARED_EXPERTS_REGION, GraphNode(_MOE, "_forward_shared_experts")),
    # Marked by routed_expert_marks while the graphs are captured.
    Region.around(EXPERT_REGION, Marked(in_graph=True)),
)

# The serving configuration the components describe. The fixture adds what follows from
# the launch: model directory, quantization, TP and EP widths and the decode graphs.
COMPONENT_SERVER_ARGS: Mapping[str, Any] = {
    "dp_size": 1,
    "pp_size": 1,
    "dtype": "bfloat16",
    "kv_cache_dtype": "fp8_e4m3",
    "mem_fraction_static": 0.88,
    "max_total_tokens": 8192,
    "chunked_prefill_size": 16384,
}
# Tokens of the synthetic prompt each request is extended with before it decodes.
COMPONENT_INPUT_LEN = 16
# Steps a batch decodes before the measured ones. With the trained weights a step grows
# while the requests decode their first tokens: at 64 requests it is steady from about
# the fifteenth step on.
UNMEASURED_STEPS = 20
# The time of a decode step: its ranks hold no profiler and no mark in their graphs. A
# sample spans twenty consecutive steps, as a server runs them: the ranks meet at their
# barrier before the first one only, so that a rank leaving the barrier late counts once.
STEP_PASS = Pass(
    "step",
    warmups=UNMEASURED_STEPS,
    repetitions=3,
    window=20,
    only=(DECODE_REGION,),
    timer=SimpleTimer("perf_counter"),
)
# How a decode step divides among the components: the kernel trace.
TRACE_PASS = Pass("trace", warmups=UNMEASURED_STEPS, repetitions=3)


def run_point_inputs(item: WorkItem, inputs: Mapping[str, Any]) -> dict[str, Any]:
    """Return the run-point inputs of a work item, from the inputs it has by default.

    A component work item names one component of a decode step. Every component of a
    batch size is recorded by the same decode steps, so the component is not an input:
    the work items of one batch size become one run point.

    Example:
        ``run_point_inputs(WorkItem("kimik3_decode_component", shape), {"component":
        "micro", "batch_size": 4, "tp_size": 8, "exec_mode": "cuda_graph",
        "moe_ep_size": 1})`` -> ``{"batch_size": 4, "tp_size": 8, "exec_mode":
        "cuda_graph", "moe_ep_size": 1}``
    """
    mapped = dict(inputs)
    if item.op == COMPONENT_OP:
        mapped.pop("component", None)
    return mapped


def runtime_model_config(original: Mapping[str, Any]) -> dict[str, Any]:
    """Return the configuration SGLang's native Kimi-K3 model loads a checkpoint with.

    The checkpoint repeats ``hidden_size`` at the top level, which the native
    configuration exposes as a read-only property of the text backbone, and it maps its
    classes to remote code (``auto_map``), which the native model replaces. ``original``
    is left as it is.

    Raises:
        ValueError: the top-level ``hidden_size`` differs from the text backbone's.
    """
    config = copy.deepcopy(dict(original))
    if "hidden_size" in config:
        if config["hidden_size"] != config["text_config"]["hidden_size"]:
            raise ValueError("the outer hidden_size differs from the text backbone's")
        del config["hidden_size"]
    _strip_remote_mapping(config)
    return config


def _strip_remote_mapping(config: dict[str, Any]) -> None:
    config.pop("auto_map", None)
    for value in config.values():
        if isinstance(value, dict):
            _strip_remote_mapping(value)


def geometry(config: Mapping[str, Any]) -> dict[str, int]:
    """Return the layer counts of a Kimi-K3 configuration.

    Example: the released model ->
    ``{"layers": 93, "kda_layers": 69, "mla_layers": 24, "dense_layers": 1}``
    """
    text = config["text_config"]
    return {
        "layers": text["num_hidden_layers"],
        "kda_layers": len(text["linear_attn_config"]["kda_layers"]),
        "mla_layers": len(text["linear_attn_config"]["full_attn_layers"]),
        "dense_layers": text["first_k_dense_replace"],
    }


def component_facts(config: Mapping[str, Any], runner: Any) -> dict[str, Any]:
    """Return what a component run records about the model it loaded.

    ``loaded_layers`` counts the decoder layers of the loaded model, which is smaller than
    the configured number when the runtime truncates the model.
    """
    return {
        "geometry": geometry(config),
        "loaded_layers": sum(
            type(module).__name__ == "KimiK3DecoderLayer"
            for module in runner.model.modules()
        ),
    }


@contextmanager
def routed_expert_marks(marker: Any, region: str = EXPERT_REGION) -> Iterator[None]:
    """Mark the forward of the routed-expert class as ``region`` while the context is open.

    ``KimiK3MoE`` builds its experts from the class ``get_moe_impl_class`` returns, so the
    class is only known while the model is built. Every class the factory returns gets its
    ``forward`` wrapped; the wrappers and the factory are restored on exit.

    Example::

        with routed_expert_marks(context.marker):
            runner = build_the_model_and_capture_its_graphs()
    """
    from sglang.srt.models import kimi_k3

    factory = kimi_k3.get_moe_impl_class
    wrapped: list[tuple[Any, Any]] = []

    def marked(forward: Any) -> Any:
        @wraps(forward)
        def call(*args: Any, **kwargs: Any) -> Any:
            marker.begin(region)
            try:
                return forward(*args, **kwargs)
            finally:
                marker.end(region)

        return call

    def marking_factory(*args: Any, **kwargs: Any) -> Any:
        cls = factory(*args, **kwargs)
        if all(cls is not seen for seen, _ in wrapped):
            original = cls.forward
            wrapped.append((cls, original))
            cls.forward = marked(original)
        return cls

    kimi_k3.get_moe_impl_class = marking_factory
    try:
        yield
    finally:
        kimi_k3.get_moe_impl_class = factory
        for cls, original in reversed(wrapped):
            cls.forward = original


@contextmanager
def _component_scope(context: Any) -> Iterator[dict[str, Any]]:
    """What surrounds the model of the component Collection while it is built and driven."""
    from simopus.sdk.collector.sglang.moe.kimik3_latent_moe_bench import (
        mxfp4_aiter_dispatch,
    )

    # The routed experts are marked in the launch whose passes mark them: the traced one.
    marked = any(region.name == EXPERT_REGION for region in context.collection.regions)
    marks = routed_expert_marks(context.marker) if marked else nullcontext()
    # Serving runs the MXFP4 experts through AITER.
    with mxfp4_aiter_dispatch() as dispatch, marks:
        yield {"mxfp4_dispatch": dict(dispatch)}


def decode_graphs(context: Any) -> Any:
    """Fixture of ``trace_decode``: the full model with its decode graphs."""
    from simopus.sdk.collector.sglang.moe.kimik3_decode_bench import (
        open_decode_graphs,
    )

    return open_decode_graphs(
        context,
        server_args=COMPONENT_SERVER_ARGS,
        rewrite_config=runtime_model_config,
        scope=_component_scope,
        describe=component_facts,
        input_len=COMPONENT_INPUT_LEN,
    )


# ---------------------------------------------------------------------------- reduction

# The model the component rows describe; they are per layer of this model.
COMPONENT_MODEL = "moonshotai/Kimi-K3"

# The components a decode step is split into, one row each. A kernel belongs to the
# component of the innermost occurrence that holds it; an all-reduce kernel is
# ``custom_allreduce`` wherever it runs.
COMPONENTS = (
    "outside_layers",
    "micro",
    "kda_compute",
    "dense_ffn_compute",
    "moe_front_tail",
    "moe_routed",
    "moe_shared",
    "custom_allreduce",
)
# The MLA module is measured on its own (``mla_decode``), so its kernels are no row.
_MLA_KERNELS = "mla_attention"
_COMPONENT_OF_REGION = {
    DECODE_REGION: "outside_layers",
    LAYER_REGION: "micro",
    KDA_REGION: "kda_compute",
    MLA_REGION: _MLA_KERNELS,
    # The MLP of a dense layer; inside a MoE the same class is the shared experts.
    MLP_REGION: "dense_ffn_compute",
    MOE_REGION: "moe_front_tail",
    ROUTED_REGION: "moe_routed",
    ROUTED_DEFERRED_REGION: "moe_routed",
    EXPERT_REGION: "moe_routed",
    SHARED_REGION: "moe_shared",
    SHARED_EXPERTS_REGION: "moe_shared",
}
_MOE_SCOPES = frozenset({MOE_REGION, SHARED_REGION, SHARED_EXPERTS_REGION})
# Kernels of the tensor-parallel all-reduce. AITER names them
# ``aiter::cross_device_reduce_*`` or ``aiter::ar_*`` (for example
# ``aiter::ar_ll_gfx9<std::bfloat16_t, 8, 256>``), depending on the release.
_COLLECTIVE = re.compile(
    r"(?:all_?reduce|aiter::cross_device_reduce_|aiter::ar_[a-z0-9_]+<)", re.IGNORECASE
)
# Kernels in which a rank waits for the other ranks: the all-reduce, and the all-gather
# of the logits (``aiter::allgather_vec``), which stays with the component that holds it.
_WAITS_FOR_RANKS = re.compile(rf"(?:{_COLLECTIVE.pattern}|all_?gather)", re.IGNORECASE)


def latent_moe_schedule(point: RunPoint, pass_: Pass) -> Pass:
    """Return the pass as one LatentMoE run point executes it.

    * Without a graph the point warms up twice as long: the builder runs ``warmups``
      eager forwards before it captures a graph, and eager execution has nothing in
      their place.
    * A single rank times all forwards in one window. A rank group times them one by
      one, because the slowest rank is found per forward.

    Example:
        ``Pass("main", warmups=5, repetitions=10)`` for ``moe_tp_size=1, moe_ep_size=1,
        exec_mode="eager"`` -> ``Pass("main", warmups=10, repetitions=1, window=10)``
    """
    inputs = point.inputs
    if str(inputs.get("exec_mode")) != "cuda_graph":
        pass_ = replace(pass_, warmups=2 * pass_.warmups)
    if int(inputs["moe_tp_size"]) * int(inputs["moe_ep_size"]) == 1:
        pass_ = replace(pass_, repetitions=1, window=pass_.repetitions)
    return pass_


def slowest_rank_mean_ms(samples: Sequence[Sample], *, ranks: int) -> float:
    """Reduce the samples of one region of a rank group to a latency in milliseconds.

    The ranks execute a call together, so the call takes as long as its slowest rank:
    every repetition is reduced to the largest time per call among the ranks, and the
    result is the mean over the repetitions.

    Example:
        Two ranks with 1.0 and 1.2 ms in repetition 0 and 1.4 and 1.1 ms in repetition
        1 -> mean(1.2, 1.4) = ``1.3``

    Raises:
        ReductionError: there is no sample, or a repetition has not one sample per rank.
    """
    slowest = []
    for repetition, group in sorted(by_repetition(samples).items()):
        if sorted(sample.rank for sample in group) != list(range(ranks)):
            raise ReductionError(
                f"repetition {repetition} has samples of ranks "
                f"{sorted(sample.rank for sample in group)}, not one of each of {ranks}"
            )
        slowest.append(max(per_call_ms(sample) for sample in group))
    if not slowest:
        raise ReductionError("no sample to reduce")
    return statistics.fmean(slowest)


def reduce_latent_moe(collected: Collected) -> Reduction:
    """One ``MoeModule`` row per executed run point.

    The row holds the plan shape and the mean, over the timed forwards, of the time the
    slowest rank took (:func:`slowest_rank_mean_ms`); on a single rank that is the time
    per forward of its one window. A run point the stack could not execute (fact
    ``unsupported``) has no row.

    Raises:
        ReductionError: a run point cannot be reduced.
    """
    rows = []
    for point in collected.points:
        if collected.facts(point, "unsupported"):
            continue
        ranks = collected.collection.task.world_size(point)
        try:
            latency = slowest_rank_mean_ms(
                collected.samples(point, FORWARD_REGION), ranks=ranks
            )
        except ReductionError as error:
            raise ReductionError(f"run point {point.index}: {error}") from None
        rows.append(collected.row(point.op, point.inputs, latency_ms=round(latency, 4)))
    return Reduction(rows=rows)


# Kernel events by the key of the occurrence that holds them.
EventsBySample = Mapping[int | None, Sequence[KernelEvent]]


def _interval(sample: Sample) -> tuple[int, int]:
    """Return ``(start, end)`` of an occurrence on the trace clock, in nanoseconds."""
    start = sample.start_ns or 0
    return start, start + sample.duration_ns


def step_components_ms(
    samples: Sequence[Sample], events: EventsBySample, layers: Mapping[str, int]
) -> dict[str, float]:
    """Return the component times of one decode step on one rank, in milliseconds.

    ``samples`` are the occurrences of the step (the ``decode`` occurrence and those
    nested in it), ``events`` the kernel events by the key of the occurrence that holds
    them and ``layers`` the layer counts of the model (:func:`geometry`).

    The time of a component is the GPU busy time of its kernels (overlapping kernels
    count once), divided by the number of layers that hold the component;
    ``custom_allreduce`` is divided by the collectives of a step, two per layer and one
    more. Routed and shared experts run side by side and prediction adds the longer of
    the two, so the time their kernels are busy beyond it counts as ``moe_front_tail``.

    Example:
        A step of a 93-layer model whose ``decoder_layer`` occurrences hold 1.86 ms of
        kernels outside the modules of the layers -> ``{"micro": 0.02, ...}``

    Raises:
        ReductionError: a required component or MLA has no kernel observations.
    """
    moe_scopes = [
        _interval(sample) for sample in samples if sample.region in _MOE_SCOPES
    ]
    intervals: dict[str, list[tuple[int, int]]] = {
        name: [] for name in (*COMPONENTS, _MLA_KERNELS)
    }
    for sample in samples:
        component = _COMPONENT_OF_REGION[sample.region]
        if sample.region == MLP_REGION and any(
            start <= _interval(sample)[0] < end for start, end in moe_scopes
        ):
            component = "moe_shared"
        for event in events.get(sample.key, ()):
            name = "custom_allreduce" if _COLLECTIVE.search(event.name) else component
            intervals[name].append((event.start_ns, event.start_ns + event.duration_ns))
    busy = {name: union_duration(found) / 1e6 for name, found in intervals.items()}
    branches = union_duration(intervals["moe_routed"] + intervals["moe_shared"]) / 1e6
    busy["moe_front_tail"] += branches - max(busy["moe_routed"], busy["moe_shared"])
    moe_layers = layers["layers"] - layers["dense_layers"]
    holders = {
        "outside_layers": 1,
        "micro": layers["layers"],
        "kda_compute": layers["kda_layers"],
        "dense_ffn_compute": layers["dense_layers"],
        "moe_front_tail": moe_layers,
        "moe_routed": moe_layers,
        "moe_shared": moe_layers,
        "custom_allreduce": 2 * layers["layers"] + 1,
    }
    # The front and tail also include work derived from the observed MoE branches.
    empty = [
        name for name in COMPONENTS if name != "moe_front_tail" and not intervals[name]
    ]
    if empty:
        raise ReductionError(f"the components {empty} have no kernel observations")
    if not intervals[_MLA_KERNELS] or layers["mla_layers"] < 1:
        raise ReductionError("no kernel of the MLA layers was seen")
    return {name: busy[name] / holders[name] for name in COMPONENTS}


def step_kernel_ms(samples: Sequence[Sample], events: EventsBySample) -> float:
    """Return the time the GPU of one rank is busy in one decode step, in milliseconds.

    All kernels of the step count, those of the MLA layers included; overlapping
    kernels count once.

    Example: kernels at 0 to 4 ms, 3 to 5 ms and 8 to 9 ms -> ``6.0``.
    """
    return (
        union_duration(
            (event.start_ns, event.start_ns + event.duration_ns)
            for sample in samples
            for event in events.get(sample.key, ())
        )
        / 1e6
    )


def without_waits(
    steps: Sequence[Sequence[Sample]], events: EventsBySample
) -> dict[int | None, list[KernelEvent]]:
    """Return the kernel events of one decode step of every rank without waiting time.

    ``steps`` holds the occurrences of the step on each rank. A rank that reaches a
    collective before the others waits inside its kernel: the kernel of the rank that
    arrives last holds the cost of the collective, and the kernels of the others hold
    waiting time on top, in which the ranks they wait for compute. Every collective
    kernel therefore gets its shortest duration among the ranks. The ranks replay the
    same graph, so the n-th collective kernel of one rank is the n-th of every rank.

    Example:
        The first all-reduce of a step takes 0.3 ms on rank 0 and 0.01 ms on rank 1 ->
        0.01 ms on both.

    Raises:
        ReductionError: the ranks ran different numbers of collective kernels.
    """
    collectives = [
        sorted(
            (
                event
                for sample in samples
                for event in events.get(sample.key, ())
                if _WAITS_FOR_RANKS.search(event.name)
            ),
            key=lambda event: event.start_ns,
        )
        for samples in steps
    ]
    counts = sorted({len(found) for found in collectives})
    if len(counts) != 1:
        raise ReductionError(
            f"the ranks ran different numbers of collective kernels: {counts}"
        )
    shortest = {
        id(event): min(found[position].duration_ns for found in collectives)
        for found in collectives
        for position, event in enumerate(found)
    }
    return {
        sample.key: [
            replace(event, duration_ns=shortest.get(id(event), event.duration_ns))
            for event in events.get(sample.key, ())
        ]
        for samples in steps
        for sample in samples
    }


def _model_layers(collected: Collected, point: RunPoint) -> dict[str, int]:
    """Return the layer counts every rank recorded for ``point``.

    Raises:
        ReductionError: the ranks disagree, the model was loaded with fewer layers than
            it is configured with, or the checkpoint is not one of the model.
    """
    from simopus.sdk.estimator.models.model_config import load_model_config

    recorded = {
        json.dumps(fact.value, sort_keys=True)
        for fact in collected.facts(point, "geometry")
    }
    if len(recorded) != 1:
        raise ReductionError(
            f"the ranks recorded {len(recorded)} model geometries, not one"
        )
    layers: dict[str, int] = json.loads(recorded.pop())
    loaded = {fact.value for fact in collected.facts(point, "loaded_layers")}
    if loaded != {layers["layers"]}:
        raise ReductionError(
            f"the model has {layers['layers']} layers but {sorted(loaded)} were loaded"
        )
    if layers != geometry(load_model_config(COMPONENT_MODEL)):
        raise ReductionError(
            f"the checkpoint has the layer counts {layers}, not those of "
            f"{COMPONENT_MODEL}"
        )
    return layers


def component_latencies_ms(
    collected: Collected, point: RunPoint, events: EventsBySample
) -> dict[str, float]:
    """Return the component latencies of one run point, in milliseconds.

    The untraced steps give the time and the traced steps divide it:

    * The decode step is the mean, over the samples of the pass ``step``, of the time
      per step the slowest rank took (:func:`slowest_rank_mean_ms`).
    * A traced step is taken without the time its ranks wait for each other
      (:func:`without_waits`) and from one rank, the rank whose GPU was busy longest
      then (:func:`step_kernel_ms`): the rank the others wait for. There a component
      has a share of the kernel time of the step (:func:`step_components_ms`).
    * The latency of a component is its mean share over the traced steps times the
      decode step.

    The kernels of the MLA layers have a share and no row, so the rows of a run point
    compose to the decode step without its MLA layers.

    Raises:
        ReductionError: naming what cannot be reduced.
    """
    layers = _model_layers(collected, point)
    ranks = collected.collection.task.world_size(point)
    try:
        decode_step = slowest_rank_mean_ms(
            collected.samples(point, DECODE_REGION, pass_label=STEP_PASS.label),
            ranks=ranks,
        )
    except ReductionError as error:
        raise ReductionError(f"the untraced steps: {error}") from None
    steps: dict[tuple[int, int], list[Sample]] = {}
    for sample in collected.samples(point, pass_label=TRACE_PASS.label):
        steps.setdefault((sample.repetition, sample.rank), []).append(sample)
    expected = {
        (repetition, rank)
        for repetition in range(TRACE_PASS.repetitions)
        for rank in range(ranks)
    }
    if set(steps) != expected:
        raise ReductionError(
            f"{len(steps)} traced decode step(s) were recorded, not "
            f"{TRACE_PASS.repetitions} on each of {ranks} ranks"
        )
    shares = []
    for repetition in range(TRACE_PASS.repetitions):
        try:
            computing = without_waits(
                [steps[repetition, rank] for rank in range(ranks)], events
            )
        except ReductionError as error:
            raise ReductionError(f"step {repetition}: {error}") from None
        traced = []
        for rank in range(ranks):
            samples = steps[repetition, rank]
            try:
                components = step_components_ms(samples, computing, layers)
            except ReductionError as error:
                raise ReductionError(
                    f"step {repetition}, rank {rank}: {error}"
                ) from None
            traced.append((step_kernel_ms(samples, computing), components))
        kernel_ms, components = max(traced, key=lambda step: step[0])
        if kernel_ms == 0:
            raise ReductionError(
                f"step {repetition}: no kernel time for computing shares"
            )
        shares.append({name: components[name] / kernel_ms for name in COMPONENTS})
    return {
        name: decode_step * statistics.fmean(share[name] for share in shares)
        for name in COMPONENTS
    }


def reduce_trace_decode(collected: Collected) -> Reduction:
    """One ``TraceDecode`` row per component of every executed run point.

    A run point is one batch size; its rows hold the component, the plan shape and the
    latency of :func:`component_latencies_ms`.

    Raises:
        ReductionError: naming the run point that cannot be reduced.
    """
    events: dict[int | None, list[KernelEvent]] = {}
    for event in collected.records.kernel_events:
        events.setdefault(event.sample, []).append(event)
    rows = []
    for point in collected.points:
        if collected.facts(point, "unsupported"):
            continue
        try:
            latencies = component_latencies_ms(collected, point, events)
        except ReductionError as error:
            raise ReductionError(f"run point {point.index}: {error}") from None
        for name in COMPONENTS:
            rows.append(
                collected.row(
                    COMPONENT_OP,
                    {**point.inputs, "component": name},
                    latency_ms=round(latencies[name], 6),
                )
            )
    return Reduction(rows=rows)


LATENT_MOE = Collection(
    name="latent_moe",
    ops=LATENT_MOE_OPS,
    summary=(
        "The complete LatentMoE module with synthetic weights, in a rank group of "
        "moe_tp_size * moe_ep_size ranks."
    ),
    task=TorchrunTask(
        builder=f"{_BENCH}.kimik3_latent_moe_bench:prepare_latent_moe",
        fixture=f"{_BENCH}.kimik3_latent_moe_bench:latent_moe_group",
        ranks=("moe_tp_size", "moe_ep_size"),
        # A rank group builds its parallel groups once: one placement per launch.
        launch=("moe_ep_size",),
        exit="hard",
    ),
    timer=SimpleTimer("cuda_event"),
    regions=(Region.around(FORWARD_REGION, Call("forward")),),
    passes=(Pass("main", warmups=5, repetitions=10),),
    schedule=latent_moe_schedule,
    reduce=reduce_latent_moe,
)

TRACE_DECODE = Collection(
    name="trace_decode",
    ops=(COMPONENT_OP,),
    summary=(
        "Decode steps of the full model of the checkpoint on eight ranks: timed "
        "untraced, and divided among the model's components by a kernel trace."
    ),
    task=TorchrunTask(
        builder=f"{_BENCH}.kimik3_decode_bench:prepare_decode",
        fixture="simopus.sdk.collector.adapters.kimi_k3_collections:decode_graphs",
        ranks=COMPONENT_RANKS,
        # The model of a launch is built at one expert-parallel size.
        launch=("moe_ep_size",),
        exit="clean",
        # The checkpoint option is checked before eight ranks and the profiler start.
        check=f"{_BENCH}.kimik3_decode_bench:require_checkpoint",
        checkpoint="checkpoint",
        server_args="engine",
    ),
    timer=RocprofTimer(),
    regions=COMPONENT_REGIONS,
    passes=(STEP_PASS, TRACE_PASS),
    reduce=reduce_trace_decode,
)

COLLECTIONS: tuple[Collection, ...] = (LATENT_MOE, TRACE_DECODE)
