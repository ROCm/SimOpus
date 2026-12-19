"""The DSpark worker of DeepSeek V4.1: its runtime and the readers of its stored rows.

A native run stores, per work of the DSpark worker, the requests and the segments with their
latencies (row classes ``DsparkSegmentPrefill`` and ``DsparkSegmentDecode``). The segment
operation looks a measured point up by the query that names the work of a forward
(:class:`~simopus.sdk.perfdb.dspark_segment.NativeSegmentQuery`), so this module builds that
query for every stored row with the same code that names a projected request.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, get_args

from packaging.version import InvalidVersion, Version

from simopus.schema import TargetAttentionVariant
from simopus.sdk.contracts.database import DatabaseProfile
from simopus.sdk.contracts.runtime.forward_input import NativeForwardInput
from simopus.sdk.perfdb.database import PerfDB
from simopus.sdk.perfdb.dspark_segment import (
    ARCHITECTURE,
    KINDS,
    MODEL,
    OP,
    NativeSegmentQuery,
)
from simopus.sdk.perfdb.row_schema import require_latency_ms
from simopus.sdk.perfdb.schema import (
    UNRECORDED,
    DsparkSegmentDecode,
    DsparkSegmentPrefill,
)

# Exact identities for the complete native V4.1 static DSpark step. The unit is one
# distributed speculative iteration, including draft, target and accept/commit work.
# Nested native segments must never be added to this cost.
FULL_FORWARD_REALIZATION = "dsv41_dspark_native_step_v1"
COMPONENT_REALIZATION = "complete_native_step_v1"
NATIVE_RUNTIME_ENVIRONMENT = {
    "SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE": "1",
    "SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT": "per_rank",
    "SGLANG_SIMULATE_ACC_LEN": "0",
    "SGLANG_USE_AITER": "1",
    "SGLANG_USE_ROCM700A": "0",
    "TRITON_HIP_USE_ASYNC_COPY": "0",
    "ROCM_QUICK_REDUCE_QUANTIZATION": "INT8",
    "SGLANG_OPT_HIP_OPUS_SPARSE_PREFILL": "true",
    "SGLANG_OPT_HIP_FLYDSL_MXFP8": "1",
    "AITER_BF16_FP8_MOE_BOUND": "0",
    "TORCH_BLAS_PREFER_HIPBLASLT": "1",
    "HSA_NO_SCRATCH_RECLAIM": "0",
    "GPU_MAX_HW_QUEUES": "2",
    "SGLANG_OPT_USE_MULTI_STREAM_OVERLAP": "False",
    "SGLANG_ROCM_USE_MULTI_STREAM": None,
}


def _release_from(version: str, first: tuple[int, int, int]) -> bool:
    """Whether the SGLang version string ``version`` names a release in ``>=first,<0.6``."""
    try:
        release = Version(version).release
    except InvalidVersion:
        return False
    return first <= release < (0, 6)


def is_native_release(version: str) -> bool:
    """Whether the SGLang version string ``version`` names a release native V4.1
    measurements are taken with: ``>=0.5.21,<0.6``, development builds included.

    Example:
        ``is_native_release("0.5.21.dev20261013+g74e0a47863")`` -> ``True``
    """
    return _release_from(version, (0, 5, 21))


def is_source_work_release(version: str) -> bool:
    """Whether the SGLang version string ``version`` names a release whose source-work
    call graph the contract describes: ``>=0.5.22,<0.6``, development builds included.

    Example:
        ``is_source_work_release("0.5.22.dev20261029+g1ab008f5b0")`` -> ``True``
    """
    return _release_from(version, (0, 5, 22))


def require_native_runtime_stack(database: Any, *, label: str) -> None:
    """Refuse a stack that native V4.1 measurements cannot have been taken with.

    The stack of ``database`` must be SGLang at a build in ``>=0.5.21,<0.6``: the stack
    its runs recorded, or in ``SOL`` the one its caller names.

    Example:
        A stack ``{"framework": "sglang", "framework_build": "0.5.23.dev1+gabc1234",
        ...}`` is accepted.
    """
    stack = database.stack
    if stack["framework"] != "sglang" or type(stack["framework_build"]) is not str:
        raise ValueError(f"{label} requires an SGLang runtime stack")
    if not is_native_release(stack["framework_build"]):
        raise ValueError(f"{label} requires an SGLang runtime in >=0.5.21,<0.6")


# Fixed fields of the runtime of the native worker segments.
RUNTIME = dict(
    gpu_sku="mi355x",
    backend="sglang",
    model_path=MODEL,
    architecture=ARCHITECTURE,
    quant="fp4",
    tp_size=2,
    attention_dp_size=1,
    expert_parallel_size=1,
    monokernel_backend="amd",
    decode_graph_backend="full",
    prefill_graph_backend="disabled",
    kv_page_size=256,
    draft_width=5,
    verify_width=6,
    candidate_span=16384,
    aiter_bf16_fp8_moe_bound=0,
)

# The acceptance law of the TP2/TP4 golden351 segment family.
GOLDEN_LAW = "dspark_match_expected_351_v1"

# Sampling settings of the greedy requests the ``dspark_segments`` Collection measures a
# prefill with, as SGLang normalizes them. A stored request holds ``max_new_tokens``;
# every other setting is the same for every request of a phase (``segments_sampling``).
SEGMENTS_SAMPLING: Mapping[str, Any] = {
    "beam_width": None,
    "custom_params": None,
    "ebnf": None,
    "ebnf_full_assistant": False,
    "frequency_penalty": 0.0,
    "ignore_eos": True,
    "is_normalized": True,
    "json_schema": None,
    "logit_bias": None,
    "min_new_tokens": 0,
    "min_p": 0.0,
    "n": 1,
    "no_stop_trim": False,
    "presence_penalty": 0.0,
    "regex": None,
    "repetition_penalty": 1.0,
    "sampling_seed": None,
    "skip_special_tokens": True,
    "spaces_between_special_tokens": True,
    "stop": None,
    "stop_regex": None,
    "stop_regex_max_len": 0,
    "stop_regex_strs": [],
    "stop_str_max_len": 0,
    "stop_strs": [],
    "stop_token_ids": None,
    "stream_interval": None,
    "structural_tag": None,
    "temperature": 1.0,
    "top_k": 1,
    "top_p": 1.0,
    "watermark": None,
}
# What SGLang makes of a request that names no ``top_k``: every token of the vocabulary.
_ALL_TOKENS = 1 << 30


def segments_sampling(phase: str) -> dict[str, Any]:
    """Return the sampling settings of the requests of a stored work, without the budget.

    The requests of a decode work name no sampling parameter, as those of the benchmark
    do, so the server samples from every token.

    Example:
        ``segments_sampling("decode")["top_k"]`` -> ``1073741824``
    """
    if phase == "decode":
        return {**SEGMENTS_SAMPLING, "top_k": _ALL_TOKENS}
    return dict(SEGMENTS_SAMPLING)


# The attention variants a target graph is captured in.
TARGET_VARIANTS = get_args(TargetAttentionVariant)


def graph_key(size: int, attention_variant: str | None) -> dict[str, Any]:
    """Return the key of a captured graph of ``size`` requests."""
    return {
        "attention_variant": attention_variant,
        "size": size,
        "stream_idx": None,
        "variant_label": None,
    }


def segment_queries(
    *,
    tp_size: int,
    phase: str,
    requests: list[list[int]],
    decode: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the query of every segment of one stored work, by segment kind.

    ``phase`` is ``prefill`` or ``decode``. ``requests`` is ``[[prefix_len, extend_len,
    max_new_tokens], ...]``; ``decode`` holds the decode facts of a decode work.
    """
    decode = decode or {}
    native = NativeForwardInput.from_dict(
        {
            "schema_version": 2,
            "tp_size": tp_size,
            "attention_dp_size": 1,
            "sampling_recipe": {
                "per_attention_dp": [
                    [
                        {**segments_sampling(phase), "max_new_tokens": max_new_tokens}
                        for _prefix, _extend, max_new_tokens in requests
                    ]
                ],
            },
            "groups": [
                {
                    "attention_dp_rank": 0,
                    "phase": phase,
                    "requests": [
                        {"extend_len": extend_len, "prefix_len": prefix_len}
                        for prefix_len, extend_len, _tokens in requests
                    ],
                    "target_seq_len_upper_bound": decode.get(
                        "target_seq_len_upper_bound"
                    ),
                }
            ],
        }
    )
    size = decode.get("capture_size")
    matches = decode.get("buffer_device_matches")
    return {
        kind: NativeSegmentQuery.from_graph_work(
            segment_kind=kind,
            native_forward_input=native,
            buffer_capacity=decode.get("buffer_capacity"),
            buffer_device_matches=None if matches is None else bool(matches),
            draft_capture_key=None if size is None else graph_key(size, None),
            target_capture_key=None
            if size is None
            else graph_key(size, decode["target_attention_variant"]),
            verify_plan_cpu_max_seq_len=decode.get("verify_plan_cpu_max_seq_len"),
        )
        for kind in KINDS[phase]
    }


def stored_segment_rows(database: Any) -> list[dict[str, Any]] | None:
    """Return the measured worker segments ``database`` serves, or ``None`` when it has none.

    Each row has ``run_id``, ``segment_kind``, ``module_variant`` (the query text of its
    work) and ``latency_ms``. Rows come by run, work and segment; the rows of the run that
    ended last come last.
    """
    found = []
    for phase, row_class in (
        ("prefill", DsparkSegmentPrefill),
        ("decode", DsparkSegmentDecode),
    ):
        for row in database.rows(row_class) or ():
            found.append((phase, row))
    if not found:
        return None
    order = {
        kind: index for kinds in KINDS.values() for index, kind in enumerate(kinds)
    }
    # The runs a PerfDB reads are in the order they ended.
    ended = {run_id: index for index, run_id in enumerate(database.run_ids)}
    found.sort(
        key=lambda item: (
            ended[item[1]["run_id"]],
            item[1]["point"],
            order[item[1]["segment_kind"]],
        )
    )
    queries: dict[tuple[int, int], dict[str, Any]] = {}
    rows = []
    for phase, row in found:
        work = (row["run_id"], row["point"])
        if work not in queries:
            queries[work] = segment_queries(
                tp_size=row["tp_size"],
                phase=phase,
                requests=row["requests"],
                decode=row if phase == "decode" else None,
            )
        rows.append(
            {
                "run_id": row["run_id"],
                "segment_kind": row["segment_kind"],
                "module_variant": queries[work][row["segment_kind"]].module_variant,
                "latency_ms": row["latency_ms"],
            }
        )
    return rows


def source_facts(database: Any, tp_size: int) -> dict[str, Any]:
    """Return what the rows of ``tp_size`` were measured under, as a source policy holds it.

    ``golden_law`` is the acceptance law, ``None`` for no law;
    ``reference_needs_cpu_seq_lens`` tells whether the attention backend of the Engine
    needed the sequence lengths on the CPU. The rows are those of the runs ``database``
    reads.

    Raises:
        PerfDataNotAvailableError: no run of ``tp_size`` holds rows.
        ValueError: runs of ``tp_size`` that hold rows recorded different facts.

    Example:
        ``source_facts(database, 2)`` ->
        ``{"golden_law": "dspark_match_expected_351_v1", "reference_needs_cpu_seq_lens": False}``
    """
    facts = {
        row["run_id"]: (row["acceptance_law"], bool(row["has_cpu_seq_lens"]))
        for row_class in (DsparkSegmentPrefill, DsparkSegmentDecode)
        for row in database.rows(row_class, tp_size=tp_size) or ()
    }
    if not facts:
        raise database.perf_data_not_available(
            OP, f"no run of TP size {tp_size} holds worker-segment rows"
        )
    if len(set(facts.values())) > 1:
        raise ValueError(
            f"the runs of TP size {tp_size} recorded different acceptance laws or "
            f"CPU-mirror facts: {dict(sorted(facts.items()))}"
        )
    law, needs_cpu_seq_lens = next(iter(facts.values()))
    return {
        "golden_law": None if law == UNRECORDED else law,
        "reference_needs_cpu_seq_lens": needs_cpu_seq_lens,
    }


def require_database(database: PerfDB) -> None:
    """Require the original operation's database before loading or cache reuse."""
    if database.system_spec.gpu_sku != database.system:
        raise ValueError("native segment system GPU differs from the silicon stack")
    if database.profile != DatabaseProfile.FRAMEWORK:
        raise ValueError("native segments require a framework PerfDB")
    require_native_runtime_stack(database, label="native segment")


def read_table(database: PerfDB) -> list[tuple[int, NativeSegmentQuery, float]]:
    """Read the measured rows ``database`` serves: ``(run_id, query, latency_ms)`` each.

    The query of a row describes the work its run measured. The rows of one run are
    together, and the rows of the run that ended last come last. The collection run that
    wrote a row verified it against its source evidence, so the rows are read as stored.
    Runs without worker-segment rows, and a ``PerfDB`` in ``SOL``, give no row.
    """
    require_database(database)
    rows = []
    for row in stored_segment_rows(database) or ():
        latency = require_latency_ms(row)
        if latency <= 0:
            raise ValueError("native segment finalized row must be strictly positive")
        query = NativeSegmentQuery(row["segment_kind"], row["module_variant"])
        rows.append((row["run_id"], query, latency))
    return rows
