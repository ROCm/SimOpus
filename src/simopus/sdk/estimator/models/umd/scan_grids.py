"""Per-family default scan grids for UMD-driven collection (UMD doc §7.1).

The registered ``(model, platform)`` set decides *what* is scanned; these are the *default*
ranges per family, which a registered model may override (``scan_grid_override``, §5.4).

The batch (``B``) axis must cover the concurrencies the estimator queries the module tables
at (prefill/decode batch = serving concurrency): the module-level MLA/MoE tables are matched
on exact batch, so a sparse grid makes predict miss (e.g. batch=2). The default therefore
enumerates the small-batch region densely; the token cap in ``collect_plan`` drops the
unrealistic large ``B×S`` corners.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import product

from simopus.schema import COLLECTION_GRID_AXES, COLLECTION_GRID_CHOICES

EXTERNAL_SCAN_AXES = COLLECTION_GRID_AXES


def validate_scan_grid(
    value: Mapping[str, Sequence[int | str]], *, label: str = "scan_grid"
) -> dict[str, list[int | str]]:
    """Validate an authored grid override without changing family defaults.

    Prefill uses either visible length S or new-token length E, with cached
    prefix P (default zero). S=E+P is derived by the shared runtime binder;
    authoring both length axes would create an ambiguous Cartesian product.
    Native request payloads keep their separate input contract.
    """
    if not isinstance(value, Mapping) or not value:
        raise ValueError(f"{label} must be a nonempty grid mapping")
    if any(not isinstance(axis, str) for axis in value):
        raise ValueError(f"{label} axes must be strings")
    unknown = set(value) - EXTERNAL_SCAN_AXES
    if unknown:
        raise ValueError(f"{label} contains unknown axes: {sorted(unknown)}")
    if "S" in value and "E" in value:
        raise ValueError(f"{label} must choose S or E, not both; S = E + P")
    result: dict[str, list[int | str]] = {}
    for axis, values in value.items():
        is_nonempty_sequence = (
            isinstance(values, Sequence)
            and not isinstance(values, (str, bytes))
            and bool(values)
        )
        choices = COLLECTION_GRID_CHOICES.get(axis)
        if choices is not None:
            if not is_nonempty_sequence or any(
                not isinstance(item, str) or item not in choices for item in values
            ):
                raise ValueError(f"{label}.{axis} must choose {' or '.join(choices)}")
        else:
            minimum = 0 if axis in {"G", "P"} else 1
            if not is_nonempty_sequence or any(
                type(item) is not int or item < minimum for item in values
            ):
                raise ValueError(
                    f"{label}.{axis} must be a nonempty sequence of integers >= {minimum}"
                )
        if len(values) != len(set(values)):
            raise ValueError(f"{label}.{axis} contains duplicate values")
        result[axis] = list(values)
    return result


# family -> {runtime_var: [values]}
FAMILY_SCAN_GRID: dict[str, dict[str, list[int]]] = {
    "LLAMA": {
        "B": [1, 2, 4, 8, 16, 32, 64, 128, 256],
        "S": [128, 512, 1024, 4096],
        "G": [0, 1024, 32768],
        "tp": [1, 2, 4, 8],
    },
    "DEEPSEEK": {
        "B": [1, 2, 4, 8, 16, 32, 64, 128, 256],
        "S": [128, 512, 1024, 4096],
        "G": [0, 1024, 32768],
        "tp": [1, 2, 4, 8],
        "ep": [1, 2, 4, 8],
    },
    "QWEN35": {
        "B": [1, 2, 4, 8, 16, 32, 64, 128, 256],
        "S": [128, 512, 1024, 4096],
        "G": [0, 1024, 32768],
        "tp": [1, 2, 4, 8],
        "ep": [1, 2, 4, 8],
    },
    "KIMIK3": {
        "B": [1, 2, 4, 8, 16, 32, 64, 128, 256],
        "S": [128, 512, 1024, 2048, 4096, 8192],
        "G": [0, 1024, 32768, 131072],
        # Family-wide exploratory layouts; the support registry additionally
        # includes serving TP4, whose 24 local MLA heads use the explicit
        # Kimi Triton module path.
        "tp": [3, 6],
        # ``num_experts=896`` is routed-only; shared experts are separate.
        "ep": [1, 2, 4, 8],
    },
    "DEEPSEEKV32": {
        "B": [1, 2, 4, 8, 16, 32, 64, 128, 256, 512],
        "S": [1024, 4096, 16384, 65536],
        "G": [0, 4096, 32768, 131072],
        "tp": [1, 2, 4, 8],
        "ep": [1, 2, 4, 8, 16],
    },
    "DEEPSEEKV4": {
        "B": [1, 2, 4, 8, 16, 32, 64, 128, 256, 512],
        "S": [1024, 8192, 65536, 262144],
        "G": [0, 8192, 65536, 262144],
        "tp": [1, 2, 4, 8],
        "ep": [1, 2, 4, 8, 16, 32],
    },
    # One server realizes one layout, so the default envelope keeps the single-instance
    # layout of Qwen3.8-Flash-Next: TP8 with the experts spread over the eight ranks.
    # Prefixes are multiples of the QSA compress ratio (4).
    "QWEN4EXP": {
        "B": [1, 2, 4, 8, 16, 32, 64],
        "S": [128, 1024, 4096],
        "G": [128, 1024, 4096],
        "tp": [8],
        "ep": [8],
    },
    # The works of the DSpark worker are correlated points, not a product of axes:
    # ``get_worker_scan_points``.
    "DEEPSEEKV41": {"tp": [2, 4, 8]},
    "GLM5NEXT": {
        "B": [1, 2, 4, 8, 16, 32, 64, 128, 256],
        "S": [1024, 4096, 16384, 65536],
        "G": [0, 4096, 32768, 131072],
        "tp": [1, 2, 4, 8],
        "ep": [1, 2, 4, 8],
    },
}


# Exact W2 collection envelope for DeepSeek-R1 prefix-aware MLA on gfx950. The
# regions remain separate so their Cartesian products produce the reviewed
# smoke, fit, and holdout sets without inventing cross-region combinations.
_DEEPSEEK_R1_PREFIX_EXTEND_TARGETS = frozenset(
    {
        ("mi350x", "sglang", "0.5.17"),
        ("mi355x", "sglang", "0.5.17"),
    }
)

_DEEPSEEK_R1_PREFIX_EXTEND_REGIONS = (
    {"B": (1, 2), "E": (1, 64), "P": (64, 65, 1024)},
    {
        "B": (1, 2, 4, 8),
        "E": (16, 64, 256, 1024),
        "P": (128, 512, 2048, 8192),
    },
    {"B": (1, 4), "E": (32, 128, 512), "P": (256, 1024, 4096)},
)


def get_prefix_extend_scan_points(
    family: str,
    *,
    model: str,
    gpu: str,
    backend: str,
    version: str,
) -> tuple[dict[str, int | str], ...]:
    """Return the frozen, correlated E/P points for a validated target scope."""
    if (
        family != "DEEPSEEK"
        or model != "deepseek-ai/DeepSeek-R1"
        or (gpu, backend, version) not in _DEEPSEEK_R1_PREFIX_EXTEND_TARGETS
    ):
        return ()

    points: list[dict[str, int | str]] = []
    for region in _DEEPSEEK_R1_PREFIX_EXTEND_REGIONS:
        for batch_size, extend_len, prefix_len in product(
            region["B"], region["E"], region["P"]
        ):
            points.append(
                {
                    "B": batch_size,
                    "E": extend_len,
                    "P": prefix_len,
                    "tp": 8,
                    "ep": 1,
                    "kv_cache_dtype": "fp8",
                }
            )
    if len(points) != 94 or len(
        {(point["B"], point["E"], point["P"]) for point in points}
    ) != len(points):
        raise RuntimeError(
            "DeepSeek-R1 prefix-extend scan must contain 94 unique points"
        )
    return tuple(points)


# The works of the DSpark worker of DeepSeek V4.1 Flash, at TP2, TP4 and TP8. A prefill
# forward holds the new tokens of one chunk; a decode step is named by the tokens of a
# request before it. A lookup interpolates between stored points that share their
# discrete facts, so each attention variant of the target graph has points over the
# prefixes it occurs at.
_V41_CHUNK_TOKENS = 16384
# The tokens the largest work of the plan holds, batch x (prefix + one chunk). This is
# what the plan asks for, not what a platform holds: an Engine with a smaller KV pool
# does not run the points it cannot hold.
_V41_PLAN_TOKENS = 17_500_000
# Batches up to the largest concurrency the benchmark serves at TP2 (32) and TP4 (16).
# The benchmark has no TP8 configuration; TP8 takes the batches of TP2.
_V41_BATCHES = {2: (1, 2, 4, 8, 16, 32), 4: (1, 2, 4, 8, 16), 8: (1, 2, 4, 8, 16, 32)}
_V41_BETWEEN = {
    2: (3, 5, 6, 10, 12, 20, 24),
    4: (3, 5, 6, 10, 12),
    8: (3, 5, 6, 10, 12, 20, 24),
}
_V41_STEPS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 20, 24, 32)
_V41_EXTENDS = (128, 256, 512, 1024, 2048, 4096, 8192, 16384)
_V41_PREFIXES = (0, 4096, 16384, 65536, 131072, 262144)
_V41_LONG_PREFIXES = (393216, 524288, 786432, 1015808)
# A decode step follows a prompt of a cached prefix and 256 new tokens.
_V41_PROMPT_TAIL = 256
# The longest prompt whose requests stay on the unfiltered graph through the decode
# rounds of a run point: the candidate span of 16384 tokens less the output budget of
# 1920 and two verify widths.
_V41_UNFILTERED_TOP = 14452
_V41_DECODE_PREFIXES = (0, 4096, 65536, 131072, 262144, 266240)


def _v41_prefill_points(tp: int) -> list[tuple[int, int, int]]:
    """Return ``(batch, prefix, new tokens of a request)`` of the prefill works."""
    batches = _V41_BATCHES[tp]
    points = [
        (batch, prefix, extend)
        for prefix in (*_V41_PREFIXES, *_V41_LONG_PREFIXES)
        for batch in batches
        for extend in _V41_EXTENDS
        if batch * extend <= _V41_CHUNK_TOKENS
        and batch * (prefix + _V41_CHUNK_TOKENS) <= _V41_PLAN_TOKENS
    ]
    # Batches between those of the grid, and the batches that replay a larger graph.
    points += [
        (batch, prefix, extend)
        for prefix in (0, 65536, 262144)
        for batch in _V41_BETWEEN[tp]
        for extend in (256, 1024)
        if extend == 256 or batch <= 12
    ]
    points += [(batch, prefix, 256) for prefix in (0, 65536) for batch in (7, 9)]
    # Points off the grid, which the interpolation is judged by.
    for i, batch in enumerate((1, 3, 6, 12)):
        for j, prefix in enumerate((2048, 40000, 100000, 200000)):
            extend = (384, 768, 1536, 3072)[(i + j) % 4]
            points.append(
                (batch, prefix, extend if batch * extend <= _V41_CHUNK_TOKENS else 384)
            )
    # Forwards of fewer new tokens than the grid has.
    points += [
        (batch, prefix, extend)
        for prefix in _V41_PREFIXES
        for batch in (1, 2, 4, 8)
        for extend in (16, 32, 64)
    ]
    return points


def _v41_decode_points(tp: int) -> list[tuple[int, int, str | None]]:
    """Return ``(batch, tokens before the step, attention variant)`` of the decode works.

    The variant is ``None`` where it is the one the family derives from the tokens.
    """
    steps = [batch for batch in _V41_STEPS if batch <= _V41_BATCHES[tp][-1]]
    tail = _V41_PROMPT_TAIL
    points: list[tuple[int, int, str | None]] = [
        (batch, prefix + tail, None)
        for prefix in _V41_DECODE_PREFIXES
        for batch in steps
    ]
    # A prompt shorter than the shortest.
    points += [(batch, 128, None) for batch in steps]
    # Where the variant changes: the filtered graph at its shortest prompts and, for
    # a batch that holds one long request, below the candidate span; the unfiltered
    # graph at the top of its range.
    points += [
        (batch, prefix + tail, None) for prefix in (16384, 32768) for batch in steps
    ]
    points += [
        (batch, prefix + tail, "candidate_filtered")
        for prefix in (0, 4096)
        for batch in steps
    ]
    points += [(batch, _V41_UNFILTERED_TOP, None) for batch in steps]
    points += [
        (batch, prefix + tail, None)
        for prefix in _V41_LONG_PREFIXES
        for batch in steps
        if batch * (prefix + _V41_CHUNK_TOKENS) <= _V41_PLAN_TOKENS
    ]
    return points


def get_worker_scan_points(family: str, phase: str) -> tuple[dict[str, int | str], ...]:
    """Return the points of a family whose works are no product of axes, else ``()``.

    Example:
        ``get_worker_scan_points("DEEPSEEKV41", "decode")[0]`` ->
        ``{"B": 1, "G": 256, "tp": 2}``
    """
    if family != "DEEPSEEKV41":
        return ()
    points: list[dict[str, int | str]] = []
    for tp in FAMILY_SCAN_GRID[family]["tp"]:
        if phase == "prefill":
            points += [
                {"B": batch, "E": extend, "P": prefix, "tp": tp}
                for batch, prefix, extend in _v41_prefill_points(tp)
            ]
            continue
        for batch, tokens, variant in _v41_decode_points(tp):
            point: dict[str, int | str] = {"B": batch, "G": tokens, "tp": tp}
            if variant is not None:
                point["target_attention_variant"] = variant
            points.append(point)
    return tuple(points)


def get_prompt_scan_points(family: str) -> tuple[dict[str, int], ...]:
    """Return the prompts whose handling by the server of a family is collected, else ``()``.

    A point is ``B`` prompts of ``S`` tokens in handling at once. The prompts of the
    DSpark family have 128 and 1024 tokens and the lengths of the cached prefixes of its
    prefill works, in the batches of TP2. A batch is left out where the prefill works
    leave it out: the plan does not hold ``B`` requests of ``S`` tokens and one chunk.

    Example:
        ``get_prompt_scan_points("DEEPSEEKV41")[0]`` -> ``{"B": 1, "S": 128}``
    """
    if family != "DEEPSEEKV41":
        return ()
    return tuple(
        {"B": batch, "S": tokens}
        for tokens in (128, 1024, *_V41_PREFIXES[1:], *_V41_LONG_PREFIXES)
        for batch in _V41_BATCHES[2]
        if batch * (tokens + _V41_CHUNK_TOKENS) <= _V41_PLAN_TOKENS
    )


def get_scan_grid(
    family: str, *, override: Mapping[str, Sequence[int | str]] | None = None
) -> dict[str, list[int | str]]:
    """Return the scan grid for ``family``, with per-model ``override`` merged on top."""
    if family not in FAMILY_SCAN_GRID:
        raise KeyError(
            f"no default scan grid for family {family!r}; known: {sorted(FAMILY_SCAN_GRID)}"
        )
    grid: dict[str, list[int | str]] = {
        var: list(values) for var, values in FAMILY_SCAN_GRID[family].items()
    }
    if override:
        for var, values in override.items():
            grid[var] = list(values)
    return grid
