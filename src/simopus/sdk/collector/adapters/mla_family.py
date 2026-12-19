"""Shared decisions of the models whose attention is measured as one whole module.

MLA (DeepSeek-R1), DSA (DeepSeek-V3.2, GLM-5.2) and the attention of Kimi-K3 and
GLM-5.3-Flash are collected the same way: a dummy-weight SGLang ``ModelRunner`` is built
from the bundled model configuration, and the attention module of its first layer is
called directly on a synthetic forward batch (simple task, ``cuda_event`` clock, one region
around the module).

The base classes here declare the Collections the models share and the model-specific code
the runner fixture asks for
(:class:`~simopus.sdk.collector.sglang.attention.mla_module_bench.RunnerDecisions`):

* :class:`MlaModules` — prefill and decode; what every model of the group does.
* :class:`MlaExtendModules` — adds prefix extend and ragged prefix extend.
* :class:`DsaModules` — the sparse-attention variant: a different architecture name, its
  own backends, a paged KV allocator, an indexer that needs care inside a CUDA graph.
* :class:`KdaModules` — adds the delta-attention (KDA) module of a hybrid model, timed on
  the same runner.

A model class sets ``name`` and ``model`` and writes only what differs.

Every Collection here has one row per run point as its measurement (:func:`reduce_modules`):
the columns are the plan shape, ``num_heads`` is the head count of the one rank the module
runs on, and ``exec_mode`` says whether the forward was timed eagerly or as the replay of
a CUDA graph. The statistic differs by path:

==============  =====================================  =================================
Collection      timed after warmup                     latency of the row
==============  =====================================  =================================
prefill         10 forwards, one sample each           mean of the last 8
decode          2 windows of 10 forwards               per-forward time of the last one
extend          30 forwards (31 replays of a graph),   median of the last 30
                one sample each
==============  =====================================  =================================

Example::

    class DeepSeekR1(MlaExtendModules):
        name = "deepseek-r1"
        model = "deepseek-ai/DeepSeek-R1"
"""

from __future__ import annotations

import json
import types
from collections.abc import Mapping
from dataclasses import replace
from functools import partial
from typing import Any, ClassVar

from simopus.sdk.collector.attach.locators import Call
from simopus.sdk.collector.execution.errors import UnsupportedSiliconCase
from simopus.sdk.collector.adapters.base import (
    Collection,
    CollectionAdapter,
    Pass,
    Region,
    Schedule,
    WorkItem,
)
from simopus.sdk.collector.records import RunPoint
from simopus.sdk.collector.reduce import (
    Collected,
    Reducer,
    Reduction,
    ReductionError,
    Statistic,
    latency_ms,
)
from simopus.sdk.collector.tasks.simple import SimpleTask
from simopus.sdk.collector.timers.simple import SimpleTimer

_ATTENTION = "simopus.sdk.collector.sglang.attention"
_FIXTURE = f"{_ATTENTION}.mla_module_bench:module_runner"
# The one pass and the one region of every module Collection.
PASS = "main"
REGION = "module"
_MODULE = (Region.around(REGION, Call("module")),)

FP8_BLOCK_QUANTIZATION: Mapping[str, Any] = types.MappingProxyType(
    {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [128, 128],
        "fmt": "e4m3",
    }
)


# The head counts the Aiter MLA kernel is built for. Any other count aborts the process
# instead of raising.
AITER_MLA_HEAD_COUNTS = frozenset({4, 8, 16, 32, 64, 128})


# ---------------------------------------------------------------------------- reduction


def module_latency_ms(
    collected: Collected, point: RunPoint, *, timed: int, statistic: Statistic
) -> float:
    """Reduce the last ``timed`` repetitions of one run point to a latency in milliseconds.

    The repetitions before them run in the timed mode but are left out: the first forwards
    after warmup, and the first replays of a captured graph, are slower than the ones that
    follow.

    The task times the module once in every repetition of the pass as it is scheduled
    for the run point, in order, and a module Collection has no other pass and no other
    region. Records of an executed run point that hold fewer samples, more, or others
    are not a measurement of it, also when the samples that differ are among those
    left out.

    Example:
        Samples of 9, 7, 2, 2, 2, 2, 2, 2, 2, 4 ms, ``timed=8``, ``"mean"`` -> ``2.25``

    Raises:
        ReductionError: the samples of the run point are not one of the region for every
            repetition of its pass, in order;
            or the pass has fewer repetitions than ``timed``, or ``timed`` is below 1.
    """
    samples = collected.samples(point)
    (pass_,) = collected.collection.passes_for(point)
    if not 0 < timed <= pass_.repetitions:
        raise ReductionError(
            f"run point {point.index}: the pass {pass_.label!r} has "
            f"{pass_.repetitions} repetition(s), of which the last {timed} cannot "
            "be reduced"
        )
    repetitions = [sample.repetition for sample in samples]
    others = sum(
        (sample.pass_label, sample.region) != (pass_.label, REGION)
        for sample in samples
    )
    if others or repetitions != list(range(pass_.repetitions)):
        raise ReductionError(
            f"run point {point.index}: {len(samples)} sample(s), of the repetitions "
            f"{repetitions}, {others} of them of another pass or region, where the "
            f"pass {pass_.label!r} has {pass_.repetitions} repetition(s) with one "
            f"sample of the region {REGION!r} each"
        )
    return latency_ms(samples[-timed:], inner=statistic)


def reduce_modules(
    collected: Collected,
    *,
    timed: int,
    statistic: Statistic,
    ragged: bool = False,
) -> Reduction:
    """One row per executed run point of a module Collection.

    The row holds the plan fields of the run point and the latency of
    :func:`module_latency_ms`. A ``ragged`` point is a batch of requests with their own
    lengths; its row holds the index of the run point and the requests as
    ``[[prefix_len, extend_len], ...]``. A run point the stack could not execute (fact
    ``unsupported``) has no row, and its samples are not looked at. An executed run
    point whose samples are not those of its pass fails the reduction, and the worker
    of the reduction then stores no row.

    Example:
        ``partial(reduce_modules, timed=8, statistic="mean")``
    """
    rows = []
    for point in collected.points:
        if collected.facts(point, "unsupported"):
            continue
        identity = dict(point.inputs)
        if ragged:
            identity["point"] = point.index
            identity["requests"] = [
                [int(prefix), int(extend)]
                for prefix, extend in zip(
                    identity["prefix_lens"], identity["extend_lens"]
                )
            ]
        rows.append(
            collected.row(
                point.op,
                identity,
                latency_ms=round(
                    module_latency_ms(
                        collected, point, timed=timed, statistic=statistic
                    ),
                    4,
                ),
            )
        )
    return Reduction(rows=rows)


# Ten forwards are timed one by one; the row is the mean of the last eight.
PREFILL_PASS = Pass(PASS, warmups=5, repetitions=10)
reduce_prefill = partial(reduce_modules, timed=8, statistic="mean")
# A decode forward is short, so one sample spans ten of them. The first window settles
# the timed mode; the row is the time per forward of the second.
DECODE_PASS = Pass(PASS, warmups=10, repetitions=2, window=10)
reduce_decode = partial(reduce_modules, timed=1, statistic="mean")
# Thirty forwards are timed one by one; the row is their median.
EXTEND_PASS = Pass(PASS, warmups=10, repetitions=30)
EXTEND_TIMED = EXTEND_PASS.repetitions


def extend_schedule(point: RunPoint, pass_: Pass) -> Pass:
    """Time one replay more of a captured graph: its first replay is left out."""
    if point.inputs.get("exec_mode") != "cuda_graph":
        return pass_
    return replace(pass_, repetitions=pass_.repetitions + 1)


def reduce_extend(*, ragged: bool = False) -> Reducer:
    """Return the reduction of a prefix-extend Collection: the median of the timed forwards."""
    return partial(
        reduce_modules, timed=EXTEND_TIMED, statistic="median", ragged=ragged
    )


# ---------------------------------------------------------------------------- Collections


def module_collection(
    name: str,
    op: str,
    builder: str,
    pass_: Pass,
    summary: str,
    *,
    reduce: Reducer,
    schedule: Schedule | None = None,
) -> Collection:
    """Return a Collection that times one attention module with the runner fixture.

    Example:
        ``module_collection("mla_prefill", "mla_prefill_module", "prepare_prefill",
        PREFILL_PASS, "...", reduce=reduce_prefill)``
    """
    return Collection(
        name=name,
        ops=(op,),
        summary=summary,
        task=SimpleTask(
            builder=f"{_ATTENTION}.mla_module_silicon:{builder}",
            fixture=_FIXTURE,
            spread=True,
            isolate_sources=True,
            isolate_points=True,
        ),
        timer=SimpleTimer("cuda_event"),
        regions=_MODULE,
        passes=(pass_,),
        schedule=schedule,
        reduce=reduce,
    )


PREFILL = module_collection(
    "mla_prefill",
    "mla_prefill_module",
    "prepare_prefill",
    PREFILL_PASS,
    "The attention module on the prefill path, after an allocated prefix.",
    reduce=reduce_prefill,
)
DECODE = module_collection(
    "mla_decode",
    "mla_decode_module",
    "prepare_decode",
    DECODE_PASS,
    "The attention module on the decode path: one token per request over a prefix.",
    # A decode row is one new token per request over ``prefix_len`` cached tokens.
    reduce=reduce_decode,
)
EXTEND = module_collection(
    "mla_extend",
    "mla_extend_module",
    "prepare_extend",
    EXTEND_PASS,
    "The attention module extending a prefix whose KV a real forward wrote.",
    reduce=reduce_extend(),
    schedule=extend_schedule,
)
RAGGED_EXTEND = module_collection(
    "mla_ragged_extend",
    "mla_ragged_extend_module",
    "prepare_ragged_extend",
    EXTEND_PASS,
    "Prefix extend with its own prefix and extend length per request.",
    reduce=reduce_extend(ragged=True),
    schedule=extend_schedule,
)
# Delta attention is timed and reduced like MLA on the same path; its rows have the
# columns of the delta-attention operations (no ``prefix_len``).
KDA_PREFILL = module_collection(
    "kda_prefill",
    "kda_prefill_module",
    "prepare_prefill",
    PREFILL_PASS,
    "The delta-attention module on the prefill path.",
    reduce=reduce_prefill,
)
KDA_DECODE = module_collection(
    "kda_decode",
    "kda_decode_module",
    "prepare_decode",
    DECODE_PASS,
    "The delta-attention module on the decode path: one token per request.",
    reduce=reduce_decode,
)
KDA = frozenset({KDA_PREFILL.name, KDA_DECODE.name})


class MlaModules(CollectionAdapter):
    """A model whose attention module is timed on a dummy-weight runner.

    Class attributes read by the runner fixture:
        dummy_layers: Layers of the dummy model.
        kv_page_size: Page size of the model's KV allocator.
        module_path: The measured module, below ``runner.model``.

    Class attributes of the configuration rewrite:
        fp8_block_quantization: The ``quantization_config`` written for ``fp8_block``.
        keeps_compressed_tensors: A model that ships ``compressed-tensors`` weights keeps
            that quantization for ``fp8_block`` instead of being rewritten.
    """

    collections = (PREFILL, DECODE)

    dummy_layers: ClassVar[int] = 2
    kv_page_size: ClassVar[int] = 1
    module_path: ClassVar[str] = "model.layers.0.self_attn"
    fp8_block_quantization: ClassVar[Mapping[str, Any]] = FP8_BLOCK_QUANTIZATION
    keeps_compressed_tensors: ClassVar[bool] = True

    # ------------------------------------------------------------------ before the load

    def build_config(
        self,
        config: dict[str, Any],
        collection: Collection,
        inputs: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Give the configuration the GEMM precision of the run point (``inputs["quant"]``).

        The dummy weights are built at the requested precision, not at the precision the
        model ships with: ``bfloat16`` drops the quantization section, ``fp8_block``
        replaces it by block-scaled FP8. Any other precision keeps the model's own.
        """
        quant = None if inputs is None else inputs.get("quant")
        if quant == "bfloat16":
            config.pop("quantization_config", None)
        elif quant == "fp8_block":
            shipped = config.get("quantization_config")
            method = shipped.get("quant_method") if isinstance(shipped, dict) else None
            if not (self.keeps_compressed_tensors and method == "compressed-tensors"):
                config["quantization_config"] = dict(self.fp8_block_quantization)
        return config

    def server_args(
        self,
        collection: Collection,
        inputs: Mapping[str, Any],
        config: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Return the ``ServerArgs`` fields of the model: here its quantization method."""
        quant = inputs.get("quant")
        if quant == "nvfp4":
            return {"quantization": "modelopt_fp4"}
        if quant == "fp8_block":
            return {"quantization": str(config["quantization_config"]["quant_method"])}
        return {}

    def model_overrides(
        self, collection: Collection, inputs: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Return extra ``json_model_override_args`` (layers and heads are generic)."""
        return {}

    def check_point(self, collection: Collection, inputs: Mapping[str, Any]) -> None:
        """Reject a head count the Aiter MLA kernel is not built for."""
        heads = int(inputs["num_heads"])
        if (
            inputs.get("kernel_source") == "aiter"
            and heads not in AITER_MLA_HEAD_COUNTS
        ):
            raise UnsupportedSiliconCase(
                f"the Aiter MLA kernel supports {sorted(AITER_MLA_HEAD_COUNTS)} heads, "
                f"not {heads}"
            )

    def kv_token_floor(self, collection: Collection, inputs: Mapping[str, Any]) -> int:
        """Return the fewest KV slots the runner of this run point is built with."""
        return 0

    def before_load(self, collection: Collection, inputs: Mapping[str, Any]) -> None:
        """Install the Aiter MLA reduction that works with the collector's head counts."""
        from simopus.sdk.collector.sglang.attention.aiter_mla_compat import (
            install_aiter_mla_reduce_compat,
        )

        install_aiter_mla_reduce_compat()

    # ------------------------------------------------------------------ CUDA graph

    def before_graph(
        self, module: Any, collection: Collection, inputs: Mapping[str, Any]
    ) -> None:
        """Ready ``module`` for capture into a CUDA graph; nothing to do for dense MLA."""


class MlaExtendModules(MlaModules):
    """MLA models that are also measured extending a cached prefix."""

    collections = (PREFILL, DECODE, EXTEND, RAGGED_EXTEND)

    # The KV capacity used for prefix measurements, before allocator headroom.
    prefix_kv_tokens: ClassVar[int] = 8 * (8192 + 1024)

    def inputs(self, collection: Collection, item: WorkItem) -> Mapping[str, Any]:
        """Add the per-request lengths of a ragged batch (``request_shape_json``)."""
        inputs = dict(super().inputs(collection, item))
        if collection.name == RAGGED_EXTEND.name:
            requests = json.loads(str(inputs["request_shape_json"]))["requests"]
            inputs["extend_lens"] = [int(request["extend_len"]) for request in requests]
            inputs["prefix_lens"] = [int(request["prefix_len"]) for request in requests]
        return inputs

    def kv_token_floor(self, collection: Collection, inputs: Mapping[str, Any]) -> int:
        # A decode point is no point of the prefix matrix: its ``prefix_len`` is what it
        # decodes over.
        if collection.name == DECODE.name:
            return 0
        prefixed = "prefix_lens" in inputs or int(inputs.get("prefix_len", 0)) > 0
        return self.prefix_kv_tokens if prefixed else 0


class DsaModules(MlaModules):
    """Models with DeepSeek sparse attention (an indexer selects the KV each query reads).

    SGLang loads them as ``deepseek_v3`` and recognizes the sparse variant by the indexer
    fields of the configuration, which stay in place.
    """

    # SGLang's sparse-attention allocator hands out 64-slot pages.
    kv_page_size: ClassVar[int] = 64
    # Sparse prefill and decode run through this backend, independent of the generic
    # attention backend, as in serving.
    dsa_backend: ClassVar[str] = "tilelang"
    # SGLang's decode CUDA graphs cover batches up to this size.
    decode_graph_max_batch: ClassVar[int] = 256

    def build_config(
        self,
        config: dict[str, Any],
        collection: Collection,
        inputs: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        config["architectures"] = ["DeepseekV3ForCausalLM"]
        config["model_type"] = "deepseek_v3"
        return super().build_config(config, collection, inputs)

    def server_args(
        self,
        collection: Collection,
        inputs: Mapping[str, Any],
        config: Mapping[str, Any],
    ) -> dict[str, Any]:
        return {
            **super().server_args(collection, inputs, config),
            "dsa_prefill_backend": self.dsa_backend,
            "dsa_decode_backend": self.dsa_backend,
        }

    def before_load(self, collection: Collection, inputs: Mapping[str, Any]) -> None:
        # The TileLang path never reaches the Aiter reduction.
        if self.dsa_backend != "tilelang":
            super().before_load(collection, inputs)

    def after_load(self, target: Any, collection: Collection) -> None:
        make_indexer_rope_contiguous(target)

    def before_graph(
        self, module: Any, collection: Collection, inputs: Mapping[str, Any]
    ) -> None:
        if collection.name == DECODE.name:
            batch_size = int(inputs["batch_size"])
            if not 0 < batch_size <= self.decode_graph_max_batch:
                raise UnsupportedSiliconCase(
                    f"decode CUDA graphs cover batches up to "
                    f"{self.decode_graph_max_batch}, not {batch_size}"
                )
        use_eager_indexer_gates(module)


class KdaModules(MlaModules):
    """Hybrid models whose delta-attention (KDA) module is timed beside their full attention.

    The KDA Collections use the runner fixture of the full-attention Collections. The model
    class builds their stack: a delta-attention layer first, then a full-attention layer,
    which keeps SGLang's KV pool non-empty.
    """

    collections = (PREFILL, DECODE, KDA_PREFILL, KDA_DECODE)

    def inputs(self, collection: Collection, item: WorkItem) -> Mapping[str, Any]:
        """Delta attention keeps convolution state where MLA keeps a KV cache, so its state
        dtype is the cache dtype of the runner."""
        inputs = dict(super().inputs(collection, item))
        if collection.name in KDA:
            inputs["kv_cache_dtype"] = inputs["conv_state_dtype"]
        return inputs

    def check_point(self, collection: Collection, inputs: Mapping[str, Any]) -> None:
        """Delta attention does not run the MLA kernel, so its head count is free."""
        if collection.name not in KDA:
            super().check_point(collection, inputs)

    def server_args(
        self,
        collection: Collection,
        inputs: Mapping[str, Any],
        config: Mapping[str, Any],
    ) -> dict[str, Any]:
        # A stack without delta-attention layers has no recurrent state per request, and
        # SGLang's ratio-based sizing rejects that; size both pools by the batch instead.
        requests = max(1, int(inputs["batch_size"]))
        return {
            **super().server_args(collection, inputs, config),
            "max_running_requests": requests,
            "max_mamba_cache_size": requests,
        }


# ---------------------------------------------------------------------------- DSA indexer


def compute_capability() -> int:
    """Return the compute capability of the current device as ``major * 10 + minor``.

    Example:
        ``compute_capability()`` -> ``100`` on an SM 10.0 device, ``0`` without a device
    """
    try:
        import torch

        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(torch.cuda.current_device())
            return int(major) * 10 + int(minor)
    except Exception:  # noqa: BLE001 - no device, no capability
        pass
    return 0


def make_indexer_rope_contiguous(runner: Any) -> None:
    """Pass contiguous tensors to the indexer's rotary embedding (SM >= 10.0 only).

    The indexer splits its query and key into views; the JIT RoPE kernel of those devices
    rejects non-contiguous inputs.
    """
    if compute_capability() < 100:
        return
    for layer in runner.model.model.layers:
        indexer = getattr(getattr(layer, "self_attn", None), "indexer", None)
        if indexer is None:
            continue
        # A multi-platform wrapper holds the actual module.
        rotary_emb = getattr(getattr(indexer, "_module", indexer), "rotary_emb", None)
        if rotary_emb is None:
            continue
        rotary_emb.forward = _contiguous_forward(rotary_emb.forward)


def _contiguous_forward(original: Any) -> Any:
    def forward(
        positions: Any, query: Any, key: Any, fused_set_kv_buffer_arg: Any = None
    ) -> Any:
        return original(
            positions.contiguous(),
            query.contiguous(),
            key.contiguous() if key is not None else key,
            fused_set_kv_buffer_arg,
        )

    return forward


def use_eager_indexer_gates(module: Any) -> None:
    """Bind the indexer's compiled gate helpers to their uncompiled originals.

    Capturing the attention module alone would compile those helpers lazily inside the
    graph capture, which fails on a CPU-to-device copy. The originals compute the same.
    The change stays on the module.
    """
    indexer = getattr(module, "indexer", None)
    if indexer is None:
        return
    actual = getattr(indexer, "_module", indexer)
    for name in (
        "_project_and_scale_head_gates",
        "_get_logits_head_gate",
        "_apply_q_scale_and_softmax_scale",
    ):
        bound = getattr(actual, name, None)
        if bound is None:
            continue
        raw = getattr(bound, "__wrapped__", None)
        if raw is None:
            raw = getattr(getattr(type(actual), name, None), "__wrapped__", None)
        if raw is not None:
            setattr(actual, name, types.MethodType(raw, actual))


__all__ = [
    "AITER_MLA_HEAD_COUNTS",
    "DECODE",
    "DECODE_PASS",
    "EXTEND",
    "EXTEND_PASS",
    "FP8_BLOCK_QUANTIZATION",
    "KDA",
    "KDA_DECODE",
    "KDA_PREFILL",
    "PASS",
    "PREFILL",
    "PREFILL_PASS",
    "RAGGED_EXTEND",
    "REGION",
    "DsaModules",
    "KdaModules",
    "MlaExtendModules",
    "MlaModules",
    "compute_capability",
    "extend_schedule",
    "make_indexer_rope_contiguous",
    "module_latency_ms",
    "module_collection",
    "reduce_decode",
    "reduce_extend",
    "reduce_modules",
    "reduce_prefill",
    "use_eager_indexer_gates",
]
