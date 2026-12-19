"""DeepSeek V4.1 Flash: what the ``dspark_segments`` Collection observes and the rows it writes.

The ``dspark_segments`` Collection times the disjoint segments of one speculative worker call
in a resident Engine (:mod:`simopus.sdk.collector.adapters.deepseek_v41_flash`). This module holds
the decisions that turn its records into what prediction reads:

Run points (:func:`segment_point`)
    The run point that measures the work a plan item names: a prefill forward of equal
    requests, or the steady decode step after a prompt, with the sampling the rows
    stand for and the output budget that selects the target graph of the work.

Observations (:data:`OBSERVATIONS`)
    What decides the cost of a worker call, read on the host: the requests, their
    normalized sampling parameters, the proposal buffer and the verify-plan lengths at
    the entry of the call; the length bound each target graph selection sees; the key of
    every graph the call replays.

Facts of the run (:func:`run_facts`)
    Read once per rank when the Engine is up: tensor-parallel size, the graphs each
    worker role captured, request pool size, padding, sampler capacity, the acceptance
    law of the process and what the source-work support of the run follows from.

The reduction (:func:`reduce_dspark_segments`)
    One ``DsparkSegmentPrefill`` or ``DsparkSegmentDecode`` row per segment and work of the
    run, each with the engine set-up of the run. The work of a row is taken from the
    query the contract builds for the observed forward
    (:class:`~simopus.sdk.perfdb.dspark_segment.NativeSegmentQuery`), so a stored row
    answers exactly the query prediction builds for the same work.

A row
    ``latency_ms`` is the median, over the forwards of one work, of the segment's time on
    the slowest tensor-parallel rank. A decode row is the steady decode step of requests
    that answer a text: the decode step of a server rises over the first rounds after a
    prefill and then stays, so the decode forwards of a step become rows from round 161
    on, and a step of fewer rounds gives no decode row. Those forwards share batch,
    sampling, proposal buffer and graphs and differ in the lengths of their requests. The
    requests of the row have the prompt length of the run point; its selector and planner
    bounds are those of the middle forward in the order of the lengths.

The acceptance law
    How the server accepts the tokens its draft proposes, which the job option
    ``acceptance_law`` names (:data:`ACCEPTANCE_ENVIRONMENT`). Under the law of the AgentX
    benchmark (``GOLDEN_LAW``) every decode step accepts 3.51 tokens on average and
    commits the tokens of the draft; a ``natural`` server compares the draft with the
    target and runs other decode steps. The Collection sets the law in the environment of
    its Engine, every rank records the law its process has, and the rows of a run name it.
    The variables of a law are those of the server of the installed SGLang release
    (:func:`acceptance_environment`).

Timing diagnostics
    Over the forwards of a phase, the Collector logs when the
    medians of the segments add up to the median of the whole worker call on every rank
    with a gap above 1%, or when the whole call scatters by more than 8%, as
    (p90 - p10) / median. The warning threshold for ``natural`` decode is 15%.
    All these forwards contribute to the same row statistics.

Example::

    Collection(name="dspark_segments", ..., task=EngineTask(..., facts=run_facts),
            observations=(*worker_observations, *OBSERVATIONS),
            reduce=reduce_dspark_segments)
"""

from __future__ import annotations

import importlib.metadata
import json
import logging
import os
import statistics
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from packaging.version import Version

from simopus.sdk.collector.attach.locators import CallInfo, Edge, Method
from simopus.sdk.collector.adapters.base import Observation
from simopus.sdk.collector.records import Fact, RunPoint, Sample
from simopus.sdk.collector.reduce import (
    Collected,
    Reduction,
    ReductionError,
    per_call_ms,
)
from simopus.sdk.perfdb.dspark import GOLDEN_LAW

_LOG = logging.getLogger("simopus.collector")
OP = "dsv41_dspark_segment_module"
# The decode rounds of a step before the steady decode step: their forwards are no rows.
_STEADY_AFTER = 160
_PARTITION_GAP_WARNING = 0.01
_SCATTER_WARNING = 0.08
_NATURAL_DECODE_SCATTER_WARNING = 0.15
# The pass whose samples and observations become rows.
MEASURED_PASS = "B"
WORKER = Method(
    "sglang.srt.speculative.dspark_components.dspark_worker_v2.DSparkWorkerV2",
    "forward_batch_generation",
)
_SELECT = Method(
    "sglang.srt.layers.attention.graph_variants.Dsv41CandidateGraphVariants", "select"
)
_REPLAY = Method(
    "sglang.srt.model_executor.runner_backend.full_cuda_graph_backend"
    ".FullCudaGraphBackend",
    "replay",
)
# Fields of the key a captured graph is stored under (``ShapeKey``).
GRAPH_KEY_FIELDS = ("size", "stream_idx", "variant_label", "attention_variant")
# ``ServerArgs`` fields and the values a run needs for source-work queries.
SOURCE_WORK_ARGUMENTS: Mapping[str, Any] = {
    "enable_pdmux": False,
    "pdmux_config_path": None,
    "enable_single_batch_overlap": False,
    "enable_two_batch_overlap": False,
    "speculative_algorithm": "DSPARK",
    "speculative_adaptive": False,
    "speculative_adaptive_config": None,
    "speculative_use_block_verification": False,
    "speculative_use_rejection_sampling": False,
    "enable_custom_logit_processor": False,
    "enable_return_hidden_states": False,
    "lora_paths": None,
}
# The variables of the Engine process that are an acceptance law, by the value of
# ``acceptance_law``; ``None`` is a variable the process does not have.
ACCEPTANCE_ENVIRONMENT: Mapping[str, Mapping[str, str | None]] = {
    GOLDEN_LAW: {
        "SGLANG_SIMULATE_ACC_LEN": "3.51",
        "SGLANG_SIMULATE_ACC_METHOD": "match-expected",
        "SGLANG_SIMULATE_ACC_TOKEN_MODE": "real-draft-token",
        "SGLANG_SIMULATE_ACC_GREEDY": "0",
    },
    "natural": {
        "SGLANG_SIMULATE_ACC_LEN": "0",
        "SGLANG_SIMULATE_ACC_METHOD": None,
        "SGLANG_SIMULATE_ACC_TOKEN_MODE": None,
        "SGLANG_SIMULATE_ACC_GREEDY": None,
    },
}


def before_sglang_0522() -> bool:
    """Return whether the installed SGLang distribution is a release before 0.5.22.

    The worker of the model and the server of the benchmark differ there from those of
    0.5.22: the Collection marks the KV injection that worker has and names the
    acceptance variables that server had (:func:`acceptance_environment`). A host
    without SGLang, which plans a collection or reads its rows, starts neither.

    The release is the one the metadata of the installed distribution names
    (``importlib.metadata``); nothing else is read. The build a collect command
    declares with ``--framework-build`` is the build of its plan and of the stack its
    runs record, and does not change the answer. An SGLang that is importable without
    distribution metadata, such as a source tree that is not installed, is read as no
    SGLang is: as not before 0.5.22.

    Example:
        With the distribution ``sglang 0.5.21.dev20261013+g74e0a47863`` installed ->
        ``True``; with SGLang importable from a source tree alone -> ``False``
    """
    try:
        installed = importlib.metadata.version("sglang")
    except importlib.metadata.PackageNotFoundError:
        return False
    return Version(installed).release < (0, 5, 22)


def acceptance_environment(law: str) -> Mapping[str, str | None]:
    """Return the variables of the acceptance law ``law`` in the installed SGLang.

    They are those of ``ACCEPTANCE_ENVIRONMENT``, but for ``SGLANG_SIMULATE_ACC_GREEDY``
    under the law of the benchmark before SGLang 0.5.22. The server of the benchmark of
    such a release does not name the variable, which that release reads as on: the
    server drafts and accepts greedily and samples the bonus token only. The Engine of
    such a release leaves the variable unset as that server did. From 0.5.22 on the law
    names the variable off, which is what that release reads when it is unset too.

    Example:
        ``acceptance_environment("dspark_match_expected_351_v1")`` with SGLang 0.5.21 ->
        the variables of ``ACCEPTANCE_ENVIRONMENT`` with ``SGLANG_SIMULATE_ACC_GREEDY``
        ``None``
    """
    variables = ACCEPTANCE_ENVIRONMENT[law]
    if law == GOLDEN_LAW and before_sglang_0522():
        return {**variables, "SGLANG_SIMULATE_ACC_GREEDY": None}
    return variables


# The sampling parameters of every request of a prefill run point besides
# ``max_new_tokens``: greedy, to the output budget. The requests of a decode run point
# name ``ignore_eos`` only, as the requests of the benchmark name no sampling parameter.
# SGLang normalizes both to the settings the rows of a phase stand for
# (``segments_sampling`` in :mod:`simopus.sdk.perfdb.dspark`), and the reduction
# compares what it observed with them (:func:`work_columns`).
REQUEST_SAMPLING: Mapping[str, Any] = {"temperature": 0.0, "ignore_eos": True}


# The output budget of a request of a prefill run point.
_PREFILL_BUDGET = 1024
# A decode work is measured after a prompt whose last tokens, at most this many, are
# prefilled by the forward before the decode rounds.
_PROMPT_TAIL = 256
# The decode rounds of one step: the reduction takes the rounds after the 160th. The
# output budget is the most they can commit, a verify width each, so every request
# generates through all of them whatever the server accepts, unless the target graph
# needs another budget.
_DECODE_ROUNDS = 320


def _output_budget(prompt_len: int, variant: str) -> int:
    """Return the ``max_new_tokens`` that gives a request its target graph variant.

    The target graph of a decode step is unfiltered while its longest request can end
    within the candidate span: prompt, output budget and two verify widths.

    Raises:
        ValueError: no budget of ``_DECODE_ROUNDS`` rounds gives the variant.
    """
    from simopus.sdk.perfdb.dspark import RUNTIME

    span, verify = RUNTIME["candidate_span"], RUNTIME["verify_width"]
    for budget in (_DECODE_ROUNDS * verify, span):
        unfiltered = prompt_len + budget + 2 * verify <= span
        if unfiltered == (variant == "candidate_unfiltered"):
            return budget
    raise ValueError(
        f"a request of {prompt_len} tokens cannot decode {_DECODE_ROUNDS} rounds on "
        f"the {variant} graph: the candidate span is {span} tokens"
    )


def segment_point(shape: Mapping[str, Any]) -> dict[str, Any]:
    """Return the inputs of the run point that measures the work a plan item names.

    The items of the segments of one worker call give the same inputs: the call is one
    run point. A prefill work is a forward of equal requests, each with ``prefix_len``
    cached tokens and its share of ``num_tokens``. A decode work is the steady step of
    requests whose prompts have ``prefix_len`` tokens: ``_DECODE_ROUNDS`` rounds after
    an untimed prefill, with the output budget that gives the target graph the
    attention variant of the item. Its requests answer a text (``"content": "chat"``,
    :mod:`simopus.sdk.collector.sglang.engine.session`) and are sampled as the server
    samples a request that names no sampling parameter.

    Example:
        ``segment_point({"segment_kind": "prefill_target", "phase": "prefill",
        "tp_size": 2, "batch_size": 4, "prefix_len": 4096, "num_tokens": 1024, ...})``
        -> ``{"tp_size": 2, "batch_size": 4, "prefix_len": 4096, "extend_len": 256,
        "sampling_params": {"max_new_tokens": 1024, "temperature": 0.0,
        "ignore_eos": True}, "phase": "prefill"}``

    Raises:
        ValueError: the segments have no native identity at the tensor-parallel size of
            the work, the new tokens of a prefill work do not divide among its requests,
            a decode work has no prompt, or no output budget gives its variant.
    """
    from simopus.sdk.contracts.runtime.forward_input import NATIVE_LAYOUTS

    tp_size = int(shape["tp_size"])
    if (tp_size, 1) not in NATIVE_LAYOUTS:
        named = ", ".join(str(tp) for tp, _dp in sorted(NATIVE_LAYOUTS))
        raise ValueError(
            f"a work at tp_size {tp_size} stores no row: its segments have a native "
            f"identity at tp_size {named} only"
        )
    batch, tokens = int(shape["batch_size"]), int(shape["prefix_len"])
    inputs: dict[str, Any] = {"tp_size": tp_size, "batch_size": batch}
    if shape["phase"] == "prefill":
        extend, rest = divmod(int(shape["num_tokens"]), batch)
        if rest or extend < 1:
            raise ValueError(
                f"a prefill work of {shape['num_tokens']} new tokens is no forward of "
                f"{batch} equal requests"
            )
        inputs.update(
            prefix_len=tokens,
            extend_len=extend,
            phase="prefill",
            sampling_params={"max_new_tokens": _PREFILL_BUDGET, **REQUEST_SAMPLING},
        )
    else:
        if tokens < 1:
            raise ValueError("a decode work follows a prompt of at least one token")
        budget = _output_budget(tokens, shape["target_attention_variant"])
        tail = min(tokens, _PROMPT_TAIL)
        inputs.update(
            prefix_len=tokens - tail,
            extend_len=tail,
            phase="decode",
            decode_rounds=_DECODE_ROUNDS,
            content="chat",
            sampling_params={"max_new_tokens": budget, "ignore_eos": True},
        )
    return inputs


# ---------------------------------------------------------------------------- host reads


def host_values(value: Any) -> Any:
    """Return ``value`` as plain data when it already lives on the host, else ``None``.

    A device tensor is never read: that would wait for the GPU inside the measured call.
    """
    if value is None or type(value) in (str, int, float, bool):
        return value
    if isinstance(value, (list, tuple)):
        return [host_values(item) for item in value]
    if getattr(getattr(value, "device", None), "type", None) == "cpu":
        return value.tolist()
    return None


def batch_of(call: CallInfo) -> Any:
    """Return the batch a worker call was given, by position or by name."""
    return call.args[1] if len(call.args) > 1 else call.kwargs.get("batch")


def phase_of(call: CallInfo) -> str | None:
    """Return ``"prefill"`` or ``"decode"`` for a worker call that does that work.

    A worker that does not host the draft only forwards to the target, and an idle or
    mixed batch is neither a prefill nor a decode step: such a call has no phase.
    """
    batch = batch_of(call)
    if batch is None or getattr(call.args[0], "_hosts_draft", True) is not True:
        return None
    # The batch names its forward by SGLang's ForwardMode.
    if batch.forward_mode.is_decode():
        return "decode"
    if batch.forward_mode.name == "EXTEND":
        return "prefill"
    return None


def sampling_values(params: Any) -> dict[str, Any]:
    """Return the sampling parameters of one request as plain data, by field name.

    The parameters are the framework's ``SamplingParams`` after the scheduler normalized
    them. A set of stop tokens has no order of its own; it is stored sorted.
    """
    import msgspec  # A dependency of the framework: present wherever a request exists.

    values = {
        name: msgspec.to_builtins(getattr(params, name))
        for name in type(params).__struct_fields__
    }
    # A release before SGLang 0.5.22 marks no output: its parameters hold no watermark.
    values.setdefault("watermark", None)
    if values.get("stop_token_ids") is not None:
        values["stop_token_ids"] = sorted(values["stop_token_ids"])
    plain: dict[str, Any] = json.loads(json.dumps(values, allow_nan=False))
    return plain


# ---------------------------------------------------------------------------- observations


class _Forward:
    """The measured worker call in progress in this scheduler process.

    Graph selections and replays do not say which worker call they belong to, so the
    entry of the call notes its number and phase and its exit forgets them.
    """

    number: int | None = None
    phase: str | None = None


def work_facts(call: CallInfo) -> dict[str, Any] | None:
    """What decides the cost of a worker call, read before the call does anything.

    A decode step verifies a fixed number of tokens per request on top of what each
    request holds in the KV cache. That length is read from the host mirror of the
    sequence lengths or, when the scheduler keeps no mirror, from the length the request
    has committed. ``plan_seq_lens`` are the lengths the worker hands to its verify
    planner, and ``buffer`` describes the proposal buffer the step finds.

    Example (decode, one request)::

        {"work": {"forward_ct": 7, "phase": "decode", "sampling": [{...}],
                  "requests": [{"prefix_len": 512, "extend_len": 6}],
                  "plan_seq_lens": [768], "buffer": {"capacity": 1, "on_batch_device": True}}}
    """
    _Forward.number = _Forward.phase = None
    phase = phase_of(call)
    if phase is None:
        return None
    worker, batch = call.args[0], batch_of(call)
    _Forward.number, _Forward.phase = batch.forward_iter, phase
    work: dict[str, Any] = {
        "forward_ct": batch.forward_iter,
        "phase": phase,
        "sampling": [sampling_values(req.sampling_params) for req in batch.reqs],
    }
    if phase == "prefill":
        work["requests"] = [
            {"prefix_len": prefix, "extend_len": extend}
            for prefix, extend in zip(
                host_values(batch.prefix_lens),
                host_values(batch.extend_lens),
                strict=True,
            )
        ]
        return {"work": work}
    mirror = getattr(batch, "seq_lens_cpu", None)
    lengths = host_values(mirror)
    if lengths is None:
        lengths = [req.kv.kv_committed_len for req in batch.reqs]
    work["requests"] = [
        {"prefix_len": length, "extend_len": worker.verify_num_draft_tokens}
        for length in lengths
    ]
    # The worker plans the verify window from the mirror when the batch has one, else
    # from the lengths the scheduler reserved KV for.
    work["plan_seq_lens"] = host_values(
        mirror
        if mirror is not None
        else getattr(getattr(batch, "spec_info", None), "nxt_kv_lens_cpu", None)
    )
    buffer = worker._proposer._draft_block_ids_buf
    work["buffer"] = (
        None
        if buffer is None
        else {
            "capacity": int(buffer.shape[0]),
            # Where a tensor lives is known on the host; nothing is read from it.
            "on_batch_device": bool(buffer.device == batch.seq_lens.device),
        }
    )
    return {"work": work}


def _leave_forward(call: CallInfo) -> None:
    """Forget the worker call that ends; nothing is recorded."""
    _Forward.number = _Forward.phase = None


def graph_selection_facts(call: CallInfo) -> dict[str, Any] | None:
    """The lengths a target graph selection of a decode step decides from.

    The selector takes the longest sequence of the host mirror and, without a mirror, the
    bound the verify input carries for the requests.
    """
    if _Forward.phase != "decode":
        return None
    batch = call.args[1] if len(call.args) > 1 else call.kwargs.get("forward_batch")
    lengths = host_values(getattr(batch, "seq_lens_cpu", None))
    return {
        "graph_selection": {
            "forward_ct": _Forward.number,
            "max_seq_len": max(lengths) if lengths else None,
            "request_bound": getattr(
                getattr(batch, "spec_info", None),
                "candidate_max_seq_len_upper_bound",
                None,
            ),
        }
    }


def graph_replay_facts(call: CallInfo) -> dict[str, Any] | None:
    """The key and the worker role of a graph a decode step replays."""
    if _Forward.phase != "decode":
        return None
    backend = call.args[0]
    key = call.args[1] if len(call.args) > 1 else call.kwargs["shape_key"]
    return {
        "graph_replay": {
            "forward_ct": _Forward.number,
            "draft": bool(backend._cuda_graph_runner.model_runner.is_draft_worker),
            "key": {name: getattr(key, name) for name in GRAPH_KEY_FIELDS},
        }
    }


OBSERVATIONS = (
    Observation("work", Edge(WORKER, "entry"), work_facts),
    Observation("work_end", Edge(WORKER, "exit"), _leave_forward),
    Observation("graph_selection", Edge(_SELECT, "entry"), graph_selection_facts),
    Observation("graph_replay", Edge(_REPLAY, "entry"), graph_replay_facts),
)


# ---------------------------------------------------------------------------- run facts


def _graph_inventory(model_runner: Any) -> dict[str, Any]:
    """Return the decode graphs one model runner captured and what bounds their use."""
    runner = model_runner.decode_cuda_graph_runner
    inventory: dict[str, Any] = {
        "draft": bool(model_runner.is_draft_worker),
        "request_pool_size": model_runner.req_to_token_pool.size,
        "capture_batches": None,
        "padding_disabled": None,
        "keys": [],
    }
    if runner is not None:
        inventory.update(
            capture_batches=list(runner.capture_bs),
            padding_disabled=runner.disable_padding,
            keys=[
                {name: getattr(key, name) for name in GRAPH_KEY_FIELDS}
                for key in getattr(runner.backend, "_graphs", ())
            ],
        )
    return inventory


def run_facts(scheduler: Any) -> dict[str, Any]:
    """Facts of the Engine as one rank runs it, read once before the first pass.

    Example (part)::

        {"engine": {"tp_size": 2, "sampler_capacity": 64, "needs_cpu_seq_lens": False,
                    "graphs": [{"draft": False, "capture_batches": [1, 2, 4], ...}, ...]}}
    """
    from simopus.sdk.perfdb.dspark_segment import SOURCE_WORK_HELPERS_0522

    worker = scheduler.draft_worker
    runners = [scheduler.tp_worker.model_runner]
    if getattr(worker, "_hosts_draft", False) is True:
        runners.append(worker.draft_model_runner)
    sampler = getattr(getattr(worker, "_proposer", None), "_draft_sampler", None)
    arguments = scheduler.server_args.resolved_dict()
    acceptance = {
        name: os.environ.get(name) for name in ACCEPTANCE_ENVIRONMENT[GOLDEN_LAW]
    }
    return {
        "engine": {
            "tp_size": scheduler.tp_size,
            "sglang_version": getattr(sys.modules.get("sglang"), "__version__", None),
            "graphs": [_graph_inventory(runner) for runner in runners],
            "sampler_capacity": None if sampler is None else sampler.max_bs,
            "needs_cpu_seq_lens": scheduler.future_map.needs_cpu_seq_lens,
            # Variables that are no law are recorded as found: the reduction names them.
            "acceptance_law": next(
                (
                    law
                    for law in ACCEPTANCE_ENVIRONMENT
                    if acceptance_environment(law) == acceptance
                ),
                acceptance,
            ),
            "server_arguments": {
                name: host_values(arguments[name])
                for name in (*SOURCE_WORK_ARGUMENTS, "enable_lora")
                if name in arguments
            },
            "helpers_loaded": {
                name: name in sys.modules for name in SOURCE_WORK_HELPERS_0522
            },
        }
    }


# ---------------------------------------------------------------------------- run columns


def _agreed(values: Sequence[Any], what: str) -> Any:
    """Return the one value all of ``values`` are; a run column holds one value."""
    if not values or any(value is None for value in values):
        raise ReductionError(f"the run facts do not hold {what}")
    if any(value != values[0] for value in values[1:]):
        raise ReductionError(
            f"{what} differs between the ranks or worker roles: {list(values)}"
        )
    return values[0]


def source_work_restrictions(engines: Mapping[int, Mapping[str, Any]]) -> list[str]:
    """Return why the run cannot answer source-work queries; empty when it can.

    Source work needs an SGLang release in ``>=0.5.22,<0.6``, the serving context of
    :data:`SOURCE_WORK_ARGUMENTS` on every rank, and every helper module of the
    source-work call graph loaded on every rank.

    Example:
        ``["rank 1 helper module not loaded: sglang.srt.mem_cache.kv.alloc.runner_ids"]``
    """
    from simopus.sdk.perfdb.dspark import is_source_work_release

    reasons = []
    for version in sorted(
        {str(engine["sglang_version"]) for engine in engines.values()}
    ):
        if not is_source_work_release(version):
            reasons.append(
                "source-work requires an observed SGLang version in >=0.5.22,<0.6 "
                f"(observed {version!r})"
            )
    for rank, engine in sorted(engines.items()):
        arguments = engine["server_arguments"]
        if any(
            name not in arguments
            or type(arguments[name]) is not type(value)
            or arguments[name] != value
            for name, value in SOURCE_WORK_ARGUMENTS.items()
        ) or arguments.get("enable_lora", True) not in (None, False):
            reasons.append(f"rank {rank} source-work runtime context differs")
        reasons.extend(
            f"rank {rank} helper module not loaded: {name}"
            for name, loaded in sorted(engine["helpers_loaded"].items())
            if not loaded
        )
    return reasons


def _graph_key_text(key: Mapping[str, Any]) -> str:
    """Return one captured graph key as text, which a set can hold."""
    return json.dumps(key, sort_keys=True)


def profile_policy(engines: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
    """Return the engine set-up of the run from the facts of its ranks.

    The mapping holds what :func:`run_level_columns` stores with the rows of the run and
    the graphs every rank captured, and the acceptance law the Engine ran under.

    Raises:
        ReductionError: a rank is missing, a value the columns need was not observed,
            the ranks or worker roles disagree on a value one column holds, or the
            acceptance variables of the Engine are those of no law.
    """
    if not engines:
        raise ReductionError("no rank recorded the facts of the run")
    tp_size = _agreed(
        [engine["tp_size"] for engine in engines.values()], "the tensor-parallel size"
    )
    missing = sorted(set(range(tp_size)) - set(engines))
    if missing:
        raise ReductionError(f"rank(s) {missing} recorded no facts of the run")
    graphs = [
        (rank, graph)
        for rank, engine in sorted(engines.items())
        for graph in engine["graphs"]
    ]
    # A decode step replays a draft graph and a target graph on every rank.
    captured = {(rank, graph["draft"]) for rank, graph in graphs if graph["keys"]}
    empty = [
        f"rank {rank} {'draft' if draft else 'target'}"
        for rank in sorted(engines)
        for draft in (False, True)
        if (rank, draft) not in captured
    ]
    if empty:
        raise ReductionError(f"no captured decode graph on {empty}")
    samplers = [engine["sampler_capacity"] for engine in engines.values()]
    if any(capacity is None for capacity in samplers):
        raise ReductionError(
            "the run facts do not hold the capacity of a draft sampler"
        )
    law = _agreed(
        [engine["acceptance_law"] for engine in engines.values()], "the acceptance law"
    )
    if not isinstance(law, str):
        raise ReductionError(
            f"the Engine ran with the acceptance variables {law}, which are those of "
            "no acceptance law"
        )
    return {
        "tp_size": tp_size,
        # A batch has to fit the smallest sampler and the smallest request pool.
        "_sampler_capacity": min(samplers),
        "_request_pool_capacity": min(
            graph["request_pool_size"] for _, graph in graphs
        ),
        "_capture_batches": tuple(
            _agreed(
                [graph["capture_batches"] for _, graph in graphs],
                "the captured batch sizes",
            )
        ),
        "_padding_disabled": _agreed(
            [graph["padding_disabled"] for _, graph in graphs], "the graph padding flag"
        ),
        "reference_needs_cpu_seq_lens": _agreed(
            [engine["needs_cpu_seq_lens"] for engine in engines.values()],
            "whether the scheduler mirrors sequence lengths on the host",
        ),
        "golden_law": law,
        "_source_work_unsupported": tuple(source_work_restrictions(engines)),
        "_capture_keys": tuple(
            (
                rank,
                graph["draft"],
                frozenset(_graph_key_text(key) for key in graph["keys"]),
            )
            for rank, graph in graphs
        ),
    }


# ---------------------------------------------------------------------------- forwards


@dataclass(slots=True)
class _Observed:
    """What one rank observed of one worker call."""

    work: Mapping[str, Any] | None = None
    selections: list[Mapping[str, Any]] = field(default_factory=list)
    replays: list[Mapping[str, Any]] = field(default_factory=list)


def _capture_key(observed: _Observed, *, draft: bool, where: str) -> Mapping[str, Any]:
    keys = [replay["key"] for replay in observed.replays if replay["draft"] is draft]
    if len(keys) != 1:
        raise ReductionError(
            f"{where}: the step replayed {len(keys)} "
            f"{'draft' if draft else 'target'} graph(s); a decode row needs exactly one"
        )
    key: Mapping[str, Any] = keys[0]
    return key


def identity_inputs(observed: _Observed, *, where: str) -> dict[str, Any]:
    """Return what one rank observed of a forward, as the arguments of its identity.

    The keys are those of
    :meth:`~simopus.sdk.perfdb.dspark_segment.NativeSegmentQuery.from_graph_work` plus
    ``phase``, ``requests``, ``sampling`` and ``target_seq_len_upper_bound`` of the
    native forward input. A prefill has no decode input: those are ``None``.

    Raises:
        ReductionError: a decode step whose target graph selections saw different
            lengths, or that did not replay one draft and one target graph.
    """
    work = observed.work
    assert work is not None
    inputs: dict[str, Any] = {
        "phase": work["phase"],
        "requests": work["requests"],
        "sampling": work["sampling"],
        "target_seq_len_upper_bound": None,
        "buffer_capacity": None,
        "buffer_device_matches": None,
        "draft_capture_key": None,
        "target_capture_key": None,
        "verify_plan_cpu_max_seq_len": None,
    }
    if work["phase"] != "decode":
        return inputs
    bounds = [
        selection["request_bound"]
        if selection["max_seq_len"] is None
        else selection["max_seq_len"]
        for selection in observed.selections
    ]
    if not bounds or any(bound != bounds[0] for bound in bounds[1:]):
        raise ReductionError(
            f"{where}: the target graph selections of the step saw the lengths "
            f"{bounds}; one identity needs one"
        )
    buffer, planned = work["buffer"], work["plan_seq_lens"]
    inputs.update(
        target_seq_len_upper_bound=bounds[0],
        buffer_capacity=0 if buffer is None else buffer["capacity"],
        buffer_device_matches=False if buffer is None else buffer["on_batch_device"],
        draft_capture_key=_capture_key(observed, draft=True, where=where),
        target_capture_key=_capture_key(observed, draft=False, where=where),
        verify_plan_cpu_max_seq_len=None if planned is None else max(planned),
    )
    return inputs


def native_queries(inputs: Mapping[str, Any], *, tp_size: int) -> dict[str, Any]:
    """Return the query of every segment of one forward, by segment kind.

    The native forward input and the queries are built by the contract prediction
    projects its own queries with, from observed values in place of projected ones.

    Raises:
        ValueError: the observed work is outside what the contract can name.
    """
    from simopus.sdk.contracts.runtime.forward_input import NativeForwardInput
    from simopus.sdk.perfdb.dspark_segment import KINDS, NativeSegmentQuery

    native = NativeForwardInput.from_dict(
        {
            "schema_version": 2,
            "tp_size": tp_size,
            "attention_dp_size": 1,
            "sampling_recipe": {"per_attention_dp": [list(inputs["sampling"])]},
            "groups": [
                {
                    "attention_dp_rank": 0,
                    "phase": inputs["phase"],
                    "requests": list(inputs["requests"]),
                    "target_seq_len_upper_bound": inputs["target_seq_len_upper_bound"],
                }
            ],
        }
    )
    return {
        kind: NativeSegmentQuery.from_graph_work(
            segment_kind=kind,
            native_forward_input=native,
            buffer_capacity=inputs["buffer_capacity"],
            buffer_device_matches=inputs["buffer_device_matches"],
            draft_capture_key=inputs["draft_capture_key"],
            target_capture_key=inputs["target_capture_key"],
            verify_plan_cpu_max_seq_len=inputs["verify_plan_cpu_max_seq_len"],
        )
        for kind in KINDS[inputs["phase"]]
    }


def _rank_observations(
    facts: Sequence[Fact],
) -> tuple[list[list[int]], dict[int, _Observed]]:
    """Split the facts one rank recorded for one run point.

    Returns the forward numbers of every step, in the order the steps ran, and what the
    rank observed of each forward, by forward number.
    """
    steps: list[list[int]] = []
    observed: dict[int, _Observed] = {}
    for fact in facts:
        if fact.key == "step":
            steps.append(list(fact.value["forward_ids"]))
        elif fact.key == "work":
            observed.setdefault(fact.value["forward_ct"], _Observed()).work = fact.value
        elif fact.key == "graph_selection":
            entry = observed.setdefault(fact.value["forward_ct"], _Observed())
            entry.selections.append(fact.value)
        elif fact.key == "graph_replay":
            entry = observed.setdefault(fact.value["forward_ct"], _Observed())
            entry.replays.append(fact.value)
    return steps, observed


class _Measured(NamedTuple):
    """What was measured of one forward that may become rows."""

    where: str
    # The arguments of its identity (:func:`identity_inputs`).
    inputs: dict[str, Any]
    # Per rank: the time of every segment, by segment kind, and of the whole worker call.
    ranks: tuple[tuple[dict[str, float], float], ...]

    @property
    def times(self) -> dict[str, float]:
        """The time of every segment on the slowest rank, by segment kind."""
        return {
            kind: max(segments[kind] for segments, _whole in self.ranks)
            for kind in self.ranks[0][0]
        }

    @property
    def whole(self) -> float:
        """The time of the whole worker call on the slowest rank."""
        return max(whole for _segments, whole in self.ranks)


def _measured_forwards(
    collected: Collected,
    point: RunPoint,
    facts: Mapping[tuple[int | None, int | None], Sequence[Fact]],
    ranks: Sequence[int],
) -> Iterator[_Measured]:
    """Yield every forward of a run point that may become rows.

    A repetition of the measured pass runs a prefill, decode rounds or both; its prefill
    and its decode rounds from round 161 on may become rows. The ranks
    run the same forwards in the same order; the time of a segment is that of the slowest
    rank. The samples of a segment are in the order of the forwards of its phase. A rank's
    steps are in the order of the passes and their repetitions, which is how a step is
    found to belong to the measured pass. A run point the Engine could not hold was not
    run and yields nothing.
    """
    from simopus.sdk.perfdb.dspark_segment import KINDS

    for rank in ranks:
        for fact in facts.get((point.index, rank), ()):
            if fact.key == "not_run":
                _LOG.warning(
                    "run point %d stores no row: it was not run, its requests may "
                    "hold %d tokens of KV and the Engine holds %d",
                    point.index,
                    fact.value["kv_tokens"],
                    fact.value["engine_kv_tokens"],
                )
                return
    repetitions = [
        (pass_.label, repetition)
        for pass_ in collected.collection.passes_for(point)
        for repetition in range(pass_.repetitions)
    ]
    samples: dict[tuple[int, int, str], list[Sample]] = {}
    for sample in collected.samples(point, pass_label=MEASURED_PASS):
        key = (sample.rank, sample.repetition, sample.region)
        samples.setdefault(key, []).append(sample)
    steps: dict[int, list[list[int]]] = {}
    observed: dict[int, dict[int, _Observed]] = {}
    for rank in ranks:
        steps[rank], observed[rank] = _rank_observations(
            facts.get((point.index, rank), ())
        )
        if len(steps[rank]) != len(repetitions):
            raise ReductionError(
                f"run point {point.index}, rank {rank}: {len(steps[rank])} step(s) "
                f"were recorded for {len(repetitions)} repetition(s)"
            )
    for number, (label, repetition) in enumerate(repetitions):
        if label != MEASURED_PASS:
            continue
        where = f"run point {point.index}, repetition {repetition}"
        forwards = {rank: steps[rank][number] for rank in ranks}
        if len({len(numbers) for numbers in forwards.values()}) != 1:
            raise ReductionError(
                f"{where}: the ranks ran different numbers of forwards"
            )
        earlier: dict[str, int] = {}
        measured = []
        for position in range(len(forwards[ranks[0]])):
            inputs: dict[str, Any] = {}
            for rank in ranks:
                found = observed[rank].get(forwards[rank][position])
                if found is None or found.work is None:
                    raise ReductionError(
                        f"{where}, rank {rank}: forward {position} of the step was "
                        "not observed"
                    )
                seen = identity_inputs(found, where=f"{where}, rank {rank}")
                if rank != ranks[0] and seen != inputs:
                    raise ReductionError(
                        f"{where}: rank {rank} observed other work than rank "
                        f"{ranks[0]} for forward {position} of the step"
                    )
                inputs = seen
            # The place of the forward among the forwards of its phase in the step.
            measured.append((inputs, earlier.get(inputs["phase"], 0)))
            earlier[inputs["phase"]] = measured[-1][1] + 1
        for position, (inputs, place) in enumerate(measured):
            if inputs["phase"] == "decode" and place < _STEADY_AFTER:
                continue
            parts: dict[int, dict[str, float]] = {rank: {} for rank in ranks}
            for kind in KINDS[inputs["phase"]]:
                for rank in ranks:
                    timed = samples.get((rank, repetition, kind), ())
                    if len(timed) != earlier[inputs["phase"]]:
                        raise ReductionError(
                            f"{where}, rank {rank}: {len(timed)} sample(s) of region "
                            f"{kind!r} in pass {MEASURED_PASS!r} for "
                            f"{earlier[inputs['phase']]} {inputs['phase']} forward(s); "
                            "every forward needs exactly one"
                        )
                    parts[rank][kind] = per_call_ms(timed[place])
            wholes = []
            for rank in ranks:
                calls = samples.get((rank, repetition, "forward"), ())
                if len(calls) != len(measured):
                    raise ReductionError(
                        f"{where}, rank {rank}: {len(calls)} sample(s) of the whole "
                        f"worker call in pass {MEASURED_PASS!r} for {len(measured)} "
                        "forward(s); every forward needs exactly one"
                    )
                wholes.append(per_call_ms(calls[position]))
            yield _Measured(
                where,
                inputs,
                tuple((parts[rank], whole) for rank, whole in zip(ranks, wholes)),
            )


def _partition_gap(forwards: Sequence[_Measured]) -> float:
    """Return how far the segments are from the whole worker call, on the worst rank.

    Per rank, the medians of the segments over ``forwards`` are added up and compared with
    the median of the whole call: what the rows store against what they should add up to.
    One stalled call moves no median.
    """
    gaps = []
    for rank in range(len(forwards[0].ranks)):
        segments = sum(
            statistics.median(forward.ranks[rank][0][kind] for forward in forwards)
            for kind in forwards[0].ranks[rank][0]
        )
        whole = statistics.median(forward.ranks[rank][1] for forward in forwards)
        gaps.append(_relative_difference(abs(segments - whole), whole))
    return max(gaps)


def _scatter(values: Sequence[float]) -> float:
    """Return ``(p90 - p10) / median`` of ``values``."""
    ordered = sorted(values)
    last = len(ordered) - 1
    spread = ordered[round(0.9 * last)] - ordered[round(0.1 * last)]
    return _relative_difference(spread, statistics.median(ordered))


def _relative_difference(difference: float, reference: float) -> float:
    if difference == 0:
        return 0.0
    return difference / reference if reference else float("inf")


def _shared_facts(inputs: Mapping[str, Any]) -> str:
    """Return what the forwards of one decode row share, as text."""
    return json.dumps(
        [
            len(inputs["requests"]),
            inputs["sampling"],
            inputs["buffer_capacity"],
            inputs["buffer_device_matches"],
            inputs["draft_capture_key"],
            inputs["target_capture_key"],
        ],
        sort_keys=True,
    )


def _row_forwards(
    collected: Collected,
    point: RunPoint,
    facts: Mapping[tuple[int | None, int | None], Sequence[Fact]],
    ranks: Sequence[int],
    law: str,
) -> Iterator[list[_Measured]]:
    """Yield the forwards of every row work of a run point; the first of each names the work.

    Timing diagnostics summarize the forwards of a phase together. A prefill forward
    is its own work. The decode forwards that share batch, sampling, proposal buffer and
    graphs are one work: the middle one in the order of their lengths, with the prompt
    length of the run point as the prefix of its requests.
    """
    phases: dict[str, list[_Measured]] = {}
    for forward in _measured_forwards(collected, point, facts, ranks):
        phases.setdefault(forward.inputs["phase"], []).append(forward)
    for phase, forwards in phases.items():
        gap = _partition_gap(forwards)
        scatter = _scatter([forward.whole for forward in forwards])
        scatter_warning = (
            _NATURAL_DECODE_SCATTER_WARNING
            if law == "natural" and phase == "decode"
            else _SCATTER_WARNING
        )
        if gap > _PARTITION_GAP_WARNING or scatter > scatter_warning:
            _LOG.warning(
                "run point %d %s timing over %d forward(s): the segment medians differ "
                "from the whole-call median by %.1f%% (warning threshold %.0f%%), and the "
                "whole call scatters by %.1f%% (warning threshold %.0f%%)",
                point.index,
                phase,
                len(forwards),
                gap * 100,
                _PARTITION_GAP_WARNING * 100,
                scatter * 100,
                scatter_warning * 100,
            )
        if phase != "decode":
            yield from ([forward] for forward in forwards)
            continue
        works: dict[str, list[_Measured]] = {}
        for forward in forwards:
            works.setdefault(_shared_facts(forward.inputs), []).append(forward)
        prompt_len = point.inputs["prefix_len"] + point.inputs["extend_len"]
        for members in works.values():
            ordered = sorted(
                members,
                key=lambda forward: sum(
                    request["prefix_len"] for request in forward.inputs["requests"]
                ),
            )
            middle = ordered[len(ordered) // 2]
            named = middle._replace(
                inputs=middle.inputs
                | {
                    "requests": [
                        request | {"prefix_len": prompt_len}
                        for request in middle.inputs["requests"]
                    ]
                }
            )
            yield [named, *(forward for forward in members if forward is not middle)]


# ---------------------------------------------------------------------------- reduction


def reduce_dspark_segments(collected: Collected) -> Reduction:
    """Reduce the ``dspark_segments`` Collection to its rows: one per segment of a measured work.

    The rows are ``DsparkSegmentPrefill`` and ``DsparkSegmentDecode`` objects. A row names
    a work (the requests and, for a decode forward, the decode facts) and holds the median
    latency of the segment over the forwards of that work: the prefill forwards with those
    requests, or the steady decode forwards of a run point that share their decode facts
    but for the lengths. A forward's work comes from what the ranks observed of it, but
    for the prefix of the requests of a decode row, the prompt length of its run point; so
    the forwards of one run point may fall into several rows. ``point`` numbers the
    distinct work of the run in the order it was first measured. Every row repeats the
    engine set-up of the run (:func:`profile_policy`).

    Only the pass ``B`` is read.

    Raises:
        ReductionError: a rank recorded no facts of the run or the ranks disagree on
            them; a rank captured graphs the rows cannot express; a segment of a forward
            has no sample, or more than one, on a rank; the
            ranks observed different work for one forward; the observed work cannot be
            stored.
    """
    if collected.run_id is None or collected.model is None:
        raise ReductionError(
            "a native row names its run and the model of its CollectionAdapter"
        )
    facts: dict[tuple[int | None, int | None], list[Fact]] = {}
    engines: dict[int, Mapping[str, Any]] = {}
    for fact in collected.records.facts:
        facts.setdefault((fact.point, fact.rank), []).append(fact)
        if fact.point is None and fact.key == "engine" and fact.rank is not None:
            engines[fact.rank] = fact.value
    policy = profile_policy(engines)
    require_stored_graphs(policy)
    ranks = list(range(policy["tp_size"]))

    cells: dict[tuple[str, str], tuple[Any, list[float]]] = {}
    for point in collected.points:
        for forwards in _row_forwards(
            collected, point, facts, ranks, policy["golden_law"]
        ):
            named = forwards[0]
            try:
                queries = native_queries(named.inputs, tp_size=policy["tp_size"])
            except (TypeError, ValueError) as error:
                raise ReductionError(
                    f"{named.where}: the observed {named.inputs['phase']} work has no "
                    f"native segment identity: {error}"
                ) from error
            for kind, query in queries.items():
                cells.setdefault((kind, query.module_variant), (query, []))[1].extend(
                    forward.times[kind] for forward in forwards
                )
    run_columns = run_level_columns(policy) | {
        "run_id": collected.run_id,
        "model_path": collected.model,
    }
    points: dict[str, int] = {}
    rows = []
    for (kind, variant), (_query, values) in cells.items():
        try:
            row_class, work = work_columns(json.loads(variant))
        except (KeyError, TypeError, ValueError) as error:
            raise ReductionError(
                f"segment {kind!r}: the observed work cannot be stored: {error}"
            ) from error
        rows.append(
            row_class(
                **run_columns,
                **work,
                point=points.setdefault(variant, len(points)),
                segment_kind=kind,
                latency_ms=statistics.median(values),
            )
        )
    return Reduction(rows=rows)


def require_stored_graphs(policy: Mapping[str, Any]) -> None:
    """Refuse a run whose captured graphs the row classes cannot express.

    A native run stores the batch sizes it captured graphs for, which stand for: every
    rank holds, for every size, the draft graph and the target graph of each attention
    variant. The columns of a run that captured anything else would name graphs it does
    not have.

    Raises:
        ReductionError: naming the first rank and worker role whose graphs differ.
    """
    from simopus.sdk.perfdb.dspark import TARGET_VARIANTS, graph_key

    sizes = policy["_capture_batches"]
    draft = {_graph_key_text(graph_key(size, None)) for size in sizes}
    target = {
        _graph_key_text(graph_key(size, variant))
        for size in sizes
        for variant in TARGET_VARIANTS
    }
    for rank, is_draft, keys in policy["_capture_keys"]:
        if set(keys) != (draft if is_draft else target):
            raise ReductionError(
                f"rank {rank} {'draft' if is_draft else 'target'} worker captured graphs "
                f"other than one per batch size {sorted(sizes)}"
                + (
                    ""
                    if is_draft
                    else f" and attention variant {list(TARGET_VARIANTS)}"
                )
            )


def run_level_columns(policy: Mapping[str, Any]) -> dict[str, Any]:
    """Return the engine set-up columns every row of a native run repeats.

    ``policy`` is the result of :func:`profile_policy`.

    Example (part):
        ``{"tp_size": 2, "sampler_capacity": 64, "capture_sizes": [1, 2, 4]}``
    """
    return {
        "tp_size": policy["tp_size"],
        "request_pool_capacity": policy["_request_pool_capacity"],
        "sampler_capacity": policy["_sampler_capacity"],
        "padding_disabled": int(policy["_padding_disabled"]),
        "has_cpu_seq_lens": int(policy["reference_needs_cpu_seq_lens"]),
        "acceptance_law": policy["golden_law"],
        "supports_source_work": int(not policy["_source_work_unsupported"]),
        "capture_sizes": sorted(policy["_capture_batches"]),
    }


def work_columns(work: Mapping[str, Any]) -> tuple[type, dict[str, Any]]:
    """Return the row class and the work columns of one native segment query document.

    ``work`` is the document a ``NativeSegmentQuery`` names its work with
    (``module_variant``). The requests become ``[[prefix_len, extend_len,
    max_new_tokens], ...]``; a decode forward adds its decode facts. The other sampling
    parameters of a request, as the framework normalized them, must be the setting of
    the Collection, which :func:`segment_point` asks for.

    Raises:
        ValueError: the work holds something the row classes have no column for - a
            sampling setting other than those of its phase
            (:func:`simopus.sdk.perfdb.dspark.segments_sampling`), or a replayed
            graph key with more than a size and an attention variant.
    """
    from simopus.sdk.perfdb.dspark import graph_key, segments_sampling
    from simopus.sdk.perfdb.schema import DsparkSegmentDecode, DsparkSegmentPrefill

    (group,) = work["native_forward_input"]["groups"]
    (recipes,) = work["native_forward_input"]["sampling_recipe"]["per_attention_dp"]
    for recipe in recipes:
        constant = {
            name: value for name, value in recipe.items() if name != "max_new_tokens"
        }
        if constant != segments_sampling(group["phase"]):
            raise ValueError(
                "a request differs from the sampling settings of the dspark_segments "
                "Collection in a field other than max_new_tokens"
            )
    columns: dict[str, Any] = {
        "requests": [
            [request["prefix_len"], request["extend_len"], recipe["max_new_tokens"]]
            for request, recipe in zip(group["requests"], recipes)
        ]
    }
    if group["phase"] == "prefill":
        return DsparkSegmentPrefill, columns
    draft, target = work["draft_capture_key"], work["target_capture_key"]
    size = draft["size"]
    if draft != graph_key(size, None) or target != graph_key(
        size, target["attention_variant"]
    ):
        raise ValueError("a replayed graph key has more than a size and a variant")
    columns.update(
        target_seq_len_upper_bound=group["target_seq_len_upper_bound"],
        buffer_capacity=work["buffer_capacity"],
        buffer_device_matches=int(work["buffer_device_matches"]),
        capture_size=size,
        target_attention_variant=target["attention_variant"],
        verify_plan_cpu_max_seq_len=work["verify_plan_cpu_max_seq_len"],
    )
    return DsparkSegmentDecode, columns


__all__ = [
    "ACCEPTANCE_ENVIRONMENT",
    "GRAPH_KEY_FIELDS",
    "MEASURED_PASS",
    "OBSERVATIONS",
    "OP",
    "REQUEST_SAMPLING",
    "SOURCE_WORK_ARGUMENTS",
    "WORKER",
    "acceptance_environment",
    "batch_of",
    "before_sglang_0522",
    "graph_replay_facts",
    "graph_selection_facts",
    "host_values",
    "identity_inputs",
    "native_queries",
    "phase_of",
    "profile_policy",
    "reduce_dspark_segments",
    "require_stored_graphs",
    "run_facts",
    "run_level_columns",
    "sampling_values",
    "segment_point",
    "source_work_restrictions",
    "work_columns",
    "work_facts",
]
