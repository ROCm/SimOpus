"""Deterministic Dashboard prediction execution and immutable result bundles.

Benchmark Recipes are expanded by :mod:`simopus.sdk.estimator.recipes`.  This module maps each
expanded case to the existing UMD-only SDK path, packages compact Pareto points plus full
``PredictionResult`` evidence, and reads a release back without executing the estimator.
"""

from __future__ import annotations

import csv
import io
import json
import math
import shutil
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from simopus.utils.validation import (
    canonical_json_bytes,
    require_commit,
    require_id,
    require_list,
    require_mapping,
    require_number,
    require_optional_commit,
    require_utc_timestamp,
)
from simopus.schema import (
    DASHBOARD_PREDICTION_EVIDENCE_SCHEMA_VERSION,
    SchemaValidationError,
    require_exact_fields,
    require_schema_version,
)
from simopus.sdk.estimator.backend import (
    DisaggRuntimeConfig,
    SglangRocmBackend,
    StaticRuntimeConfig,
)
from simopus.sdk.estimator.backend.sglang_rocm import (
    _effective_latency_factors,
    estimate_static_prefill_timing_ms,
    static_prefill_schedule,
)
from simopus.sdk.contracts.benchmark import (
    METRICS_SCHEMA_VERSION,
    Artifact,
    PerformanceMetrics,
    PerformancePoint,
    PredictionRunManifest,
)
from simopus.sdk.estimator.recipes import (
    BenchmarkRecipe,
    ExpandedCase,
    ExpandedCaseSet,
    expand_recipe,
    load_benchmark_recipe,
)
from simopus.sdk.estimator.models.umd import build_umd_static_model
from simopus.sdk.estimator.models.model_config import bundled_model_config_dir
from simopus.sdk.estimator.inputs import perfdb_release_id
from simopus.sdk.perfdb import DatabaseMode, PerfDB, engine, open_runs, store
from simopus.sdk.perfdb.database import PerfDataNotAvailableError, run_matches_release
from simopus.sdk.perfdb.gate import PerfDBValidator, require_valid_perfdb
from simopus.sdk.perfdb.files import sqlite_database_path
from simopus.sdk.estimator.results.prediction import PredictionResult
from simopus.sdk.estimator.operations.execution import execution_mode_scope

PREDICTION_EVIDENCE_SCHEMA_VERSION = DASHBOARD_PREDICTION_EVIDENCE_SCHEMA_VERSION
DEFAULT_MAX_CASES = 256
_MANIFEST_NAME = "prediction-run-manifest.json"
_RECIPE_NAME = "benchmark-recipe.json"
_EXPANDED_NAME = "expanded-cases.json"
_POINTS_NAME = "prediction-points.jsonl"
_AUTHORED_RECIPE_NAME = "authored-recipe.json"
_INPUT_BINDING_NAME = "input-binding.json"
PREDICTION_SUMMARY_FILENAME = "summary.csv"
_SUMMARY_NAME = PREDICTION_SUMMARY_FILENAME


@dataclass(frozen=True, slots=True)
class PredictionPointEvidence:
    """Auditable evidence for one compact performance point."""

    case: ExpandedCase
    backend_summary: Mapping[str, Any]
    phase_results: tuple[PredictionResult, ...]

    def __post_init__(self) -> None:
        if tuple(result.operation for result in self.phase_results) != (
            "prefill",
            "decode_sequence",
        ):
            raise SchemaValidationError(
                "dashboard prediction evidence requires ordered prefill and decode_sequence results"
            )
        for result in self.phase_results:
            if result.model != self.case.model.model_id:
                raise SchemaValidationError(
                    "dashboard prediction evidence model does not match expanded case"
                )
        _validate_backend_summary(self.backend_summary, self.case)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": PREDICTION_EVIDENCE_SCHEMA_VERSION,
            "case": self.case.to_dict(),
            "backend_summary": dict(self.backend_summary),
            "phase_results": [result.to_dict() for result in self.phase_results],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PredictionPointEvidence":
        require_schema_version(
            data,
            contract="dashboard.prediction_evidence",
            expected=PREDICTION_EVIDENCE_SCHEMA_VERSION,
        )
        require_exact_fields(
            data,
            contract="dashboard.prediction_evidence",
            required={
                "schema_version",
                "case",
                "backend_summary",
                "phase_results",
            },
        )
        return cls(
            case=ExpandedCase.from_dict(
                require_mapping(data["case"], "dashboard.prediction_evidence.case")
            ),
            backend_summary=dict(
                require_mapping(
                    data["backend_summary"],
                    "dashboard.prediction_evidence.backend_summary",
                )
            ),
            phase_results=tuple(
                PredictionResult.from_dict(
                    require_mapping(
                        item,
                        "dashboard.prediction_evidence.phase_result",
                    )
                )
                for item in require_list(
                    data["phase_results"],
                    "dashboard.prediction_evidence.phase_results",
                )
            ),
        )


def pareto_frontier(points: Sequence[PerformancePoint]) -> tuple[str, ...]:
    """Return deterministic IDs of non-dominated points for two maximized throughput axes."""
    ordered = sorted(points, key=lambda point: point.case_id)
    frontier = []
    for point in ordered:
        x = point.metrics.tokens_per_second_per_gpu
        y = point.metrics.tokens_per_second_per_user
        dominated = any(
            other.case_id != point.case_id
            and other.metrics.tokens_per_second_per_gpu >= x
            and other.metrics.tokens_per_second_per_user >= y
            and (
                other.metrics.tokens_per_second_per_gpu > x
                or other.metrics.tokens_per_second_per_user > y
            )
            for other in ordered
        )
        if not dominated:
            frontier.append(point)
    return tuple(
        point.case_id
        for point in sorted(
            frontier,
            key=lambda item: (
                item.metrics.tokens_per_second_per_gpu,
                item.metrics.tokens_per_second_per_user,
                item.case_id,
            ),
        )
    )


def build_prediction_release(
    recipe_path: str | Path | BenchmarkRecipe,
    perfdb_dir: str | Path,
    output_root: str | Path,
    *,
    release_id: str,
    created_at: str,
    simopus_commit: str | None,
    perfdb_commit: str | None,
    max_cases: int = DEFAULT_MAX_CASES,
    case_ids: Sequence[str] = (),
    perfdb_validator: PerfDBValidator | None = None,
    authored_recipe: BenchmarkRecipe | None = None,
    input_binding: Mapping[str, Any] | None = None,
    summary_csv: bool = False,
    progress: Callable[[int, int, ExpandedCase], None] | None = None,
) -> Path:
    """Execute one reviewed Recipe and atomically publish a local release directory.

    ``simopus_commit`` is the commit of the SimOpus that makes the prediction, or ``None``
    when that SimOpus has no revision.

    ``perfdb_commit`` is the declared Git commit of the PerfDB, or ``None`` for local data.
    ``perfdb_dir`` is a PerfDB directory or its SQLite file.
    ``progress`` is called before each case with the number of the case, counted
    from 1, the number of cases and the case.
    """
    recipe = (
        recipe_path
        if isinstance(recipe_path, BenchmarkRecipe)
        else load_benchmark_recipe(recipe_path)
    )
    if recipe.perfdb_collected_at is None:
        raise SchemaValidationError("executing a recipe requires perfdb.collected_at")
    if (
        authored_recipe is not None
        and replace(authored_recipe, perfdb_release_id=recipe.perfdb_release_id)
        != recipe
    ):
        raise ValueError(
            "effective recipe may change only the authored PerfDB release binding"
        )
    release_id = require_id(release_id, "dashboard.prediction_run.release_id")
    created_at = require_utc_timestamp(
        created_at, "dashboard.prediction_run.created_at"
    )
    simopus_commit = require_optional_commit(
        simopus_commit, "dashboard.prediction_run.simopus_commit"
    )
    perfdb_commit = require_optional_commit(
        perfdb_commit, "dashboard.prediction_run.perfdb_commit"
    )
    if input_binding is not None:
        _validate_input_binding(
            input_binding, authored_recipe, simopus_commit, perfdb_commit
        )
    if max_cases < 1:
        raise ValueError("max_cases must be positive")
    if not recipe.enabled or not recipe.tasks.prediction:
        raise ValueError(f"recipe {recipe.recipe_id} does not enable prediction")
    # A compact range can name millions of cases. Check the full grid before expansion.
    count = (
        len(recipe.scenarios)
        * len(recipe.precisions)
        * sum(
            math.prod(map(len, space.to_dict().values()))
            for space in (recipe.search_space.static, recipe.search_space.disagg)
            if space is not None
        )
    )
    if count > max_cases:
        raise ValueError(
            f"recipe expands to {count} cases, exceeding max_cases={max_cases}"
        )
    expanded = expand_recipe(recipe)
    requested_ids = set(case_ids)
    expanded_by_id = {case.case_id: case for case in expanded.cases}
    unknown_ids = sorted(requested_ids - set(expanded_by_id))
    if unknown_ids:
        raise ValueError(f"unknown prediction case IDs: {unknown_ids}")
    selected_cases = tuple(
        case
        for case in expanded.cases
        if not requested_ids or case.case_id in requested_ids
    )
    if not selected_cases:
        raise ValueError("prediction case selection is empty")
    expected_perf_release = perfdb_release_id(perfdb_commit)
    if recipe.perfdb_release_id != expected_perf_release:
        raise ValueError(
            "recipe PerfDB release does not match the PerfDB revision: "
            f"{recipe.perfdb_release_id!r} != {expected_perf_release!r}"
        )

    root = Path(perfdb_dir)
    if not root.is_dir() and sqlite_database_path(root) is None:
        raise NotADirectoryError(
            f"{root} is neither a PerfDB directory nor a PerfDB SQLite export"
        )
    if perfdb_validator is not None:
        require_valid_perfdb(root, validator=perfdb_validator)

    output = Path(output_root)
    target = output / release_id
    if target.exists():
        raise FileExistsError(f"prediction release already exists: {target}")
    output.mkdir(parents=True, exist_ok=True)
    temporary = output / f".{release_id}.{uuid.uuid4().hex}.tmp"
    temporary.mkdir()
    try:
        _write_json(temporary / _RECIPE_NAME, recipe.to_dict())
        _write_json(temporary / _EXPANDED_NAME, expanded.to_dict())
        if authored_recipe is not None:
            _write_json(temporary / _AUTHORED_RECIPE_NAME, authored_recipe.to_dict())
        if input_binding is not None:
            _write_json(temporary / _INPUT_BINDING_NAME, input_binding)
        points, evidence = _execute_cases(
            recipe,
            selected_cases,
            root,
            release_id=release_id,
            progress=progress,
        )
        _write_points(temporary / _POINTS_NAME, points)
        if summary_csv:
            (temporary / _SUMMARY_NAME).write_text(
                _summary_csv(
                    recipe,
                    selected_cases,
                    points,
                    substitutions={
                        payload.case.case_id: _substitutions(
                            payload.phase_results, payload.backend_summary
                        )
                        for _, payload in evidence
                    },
                ),
                encoding="utf-8",
                newline="",
            )
        for relative, payload in evidence:
            _write_json(temporary / relative, payload.to_dict())

        artifacts = tuple(
            _artifact(temporary, path.relative_to(temporary))
            for path in sorted(temporary.rglob("*"))
            if path.is_file()
        )
        manifest = PredictionRunManifest(
            release_id=release_id,
            created_at=created_at,
            status=(
                "succeeded" if len(selected_cases) == len(expanded.cases) else "partial"
            ),
            visibility=recipe.policy.visibility,
            recipe_id=recipe.recipe_id,
            case_ids=tuple(case.case_id for case in selected_cases),
            simopus_commit=simopus_commit,
            perfdb_release_id=recipe.perfdb_release_id,
            metrics_schema_version=METRICS_SCHEMA_VERSION,
            artifacts=artifacts,
        )
        _write_json(temporary / _MANIFEST_NAME, manifest.to_dict())
        temporary.replace(target)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return target


def load_prediction_release(
    release_dir: str | Path,
) -> tuple[
    PredictionRunManifest,
    BenchmarkRecipe,
    ExpandedCaseSet,
    tuple[PerformancePoint, ...],
]:
    """Load the compact release inputs used by snapshot generation."""
    root = Path(release_dir)
    return (
        PredictionRunManifest.from_dict(_read_mapping(root / _MANIFEST_NAME)),
        BenchmarkRecipe.from_dict(_read_mapping(root / _RECIPE_NAME), published=True),
        ExpandedCaseSet.from_dict(_read_mapping(root / _EXPANDED_NAME)),
        _read_points(root / _POINTS_NAME),
    )


def _open_recipe_runs(recipe: BenchmarkRecipe, perfdb_dir: Path) -> PerfDB:
    """Open the runs of the collections a recipe names (``perfdb.collected_at``).

    Each minute selects its completed runs on the recipe's GPU and framework release.

    Raises:
        PerfDataNotAvailableError: no completed run of the PerfDB started in a named
            minute, or none of the completed runs in a named minute matches the recipe.
    """
    database = engine.configure(str(perfdb_dir))
    gpu = recipe.platform.gpu
    framework = recipe.framework
    run_ids: list[int] = []
    guidance = (
        " Check the recipe's perfdb.collected_at, platform.gpu and framework fields. "
        "Inspect the available runs with "
        "`simopus perfdb --list --detail --perfdb-dir <directory>`."
    )
    for minute in recipe.perfdb_collected_at:
        started = store.completed_runs(store.runs_started_in(minute))
        if not started:
            raise PerfDataNotAvailableError(
                f"recipe {recipe.recipe_id}: the PerfDB {database} has no completed "
                f"collection run that started at {minute}.{guidance}"
            )
        collected = [
            run["run_id"]
            for run in started
            if run_matches_release(run, gpu, framework.name, framework.version)
        ]
        if not collected:
            measured = sorted(
                {
                    f"{run['gpu']} {run['stack']['framework']} {run['stack']['framework_build']}"
                    for run in started
                }
            )
            raise PerfDataNotAvailableError(
                f"recipe {recipe.recipe_id} requires {gpu} {framework.name} "
                f"{framework.version}, but the completed runs that started at {minute} "
                f"measured {', '.join(measured)}.{guidance}"
            )
        run_ids.extend(collected)
    return open_runs(
        run_ids, perfdb_dir=str(perfdb_dir), database_mode=DatabaseMode.SILICON
    )


def _execute_cases(
    recipe: BenchmarkRecipe,
    cases: Sequence[ExpandedCase],
    perfdb_dir: Path,
    *,
    release_id: str,
    progress: Callable[[int, int, ExpandedCase], None] | None = None,
) -> tuple[
    tuple[PerformancePoint, ...],
    tuple[tuple[Path, PredictionPointEvidence], ...],
]:
    db = _open_recipe_runs(recipe, perfdb_dir)
    # Dashboard prediction is model-forward only. Real-run pdbench tables live in
    # predictor_calibration_serving_overlay.json and must stay unloaded.
    model = build_umd_static_model(
        db,
        recipe.model.model_id,
        revision=recipe.model.revision,
        serving_calibration_overlay=False,
        **(
            {"path": bundled_model_config_dir() / recipe.model_config}
            if recipe.model_config is not None
            else {}
        ),
    )
    backend = SglangRocmBackend(db)
    points: list[PerformancePoint] = []
    evidence_files: list[tuple[Path, PredictionPointEvidence]] = []
    for number, case in enumerate(cases, start=1):
        if progress is not None:
            progress(number, len(cases), case)
        summary, phase_results = _execute_case(backend, model, case)
        evidence = PredictionPointEvidence(
            case=case,
            backend_summary=summary,
            phase_results=phase_results,
        )
        source, resolutions = _classify_results(phase_results, summary)
        relative = Path("prediction-results") / f"{case.case_id}.json"
        points.append(
            PerformancePoint(
                run_release_id=release_id,
                case_id=case.case_id,
                measurement_type="model_forward",
                source=source,
                resolutions=resolutions,
                metrics=_metrics_from_summary(case, summary),
                evidence_path=relative.as_posix(),
            )
        )
        evidence_files.append((relative, evidence))
    return tuple(points), tuple(evidence_files)


def _prefill_runtime_kwargs(runtime: StaticRuntimeConfig) -> dict[str, Any]:
    return {
        "tp_size": runtime.tp_size,
        "pp_size": runtime.pp_size,
        "moe_tp_size": runtime.moe_tp_size,
        "moe_ep_size": runtime.moe_ep_size,
        "attention_dp_size": runtime.attention_dp_size,
        "exec_mode": runtime.resolved_prefill_exec_mode,
        "attn_dtype": runtime.attn_dtype,
        "kv_cache_dtype": runtime.kv_cache_dtype,
        "moe_distribution": runtime.moe_distribution,
    }


def _static_prefill_evidence(
    model: Any,
    runtime: StaticRuntimeConfig,
    *,
    prefill_batch: int,
    prefill_waves: float,
    prefill_factor: float,
    expected_ttft_ms: float,
) -> tuple[PredictionResult, float]:
    """Resolve representative prefill evidence, including split chunks.

    A cached prefix and an intra-request chunk both change the forward that
    produces TTFT. Split requests use the scheduler's actual chunk batch; the
    authoritative timing simulator supplies the request-level median.
    """
    extend_len = runtime.isl - runtime.prefix_len
    chunk_size = runtime.chunked_prefill_size
    kwargs = _prefill_runtime_kwargs(runtime)
    if chunk_size is not None and chunk_size < extend_len:
        processed = 0
        first: PredictionResult | None = None
        while processed < extend_len:
            chunk_extend = min(chunk_size, extend_len - processed)
            chunk = model.estimate_extend_forward_result(
                batch_size=prefill_batch,
                extend_len=chunk_extend,
                prefix_len=runtime.prefix_len + processed,
                **kwargs,
            )
            if first is None:
                first = chunk
            processed += chunk_extend
        if first is None:
            raise RuntimeError("chunked prefill produced no extend forward")
        return first, expected_ttft_ms
    prefill = model.estimate_extend_forward_result(
        batch_size=prefill_batch,
        extend_len=extend_len,
        prefix_len=runtime.prefix_len,
        **kwargs,
    )
    return prefill, prefill.latency_ms * prefill_factor * prefill_waves


def _execute_case(
    backend: SglangRocmBackend,
    model: Any,
    case: ExpandedCase,
) -> tuple[dict[str, Any], tuple[PredictionResult, PredictionResult]]:
    runtime = case.runtime
    strict_execution = not runtime._legacy_execution and runtime.exec_mode is None
    if isinstance(runtime, StaticRuntimeConfig):
        summary = backend.run_static(model, mode="static_e2e", runtime=runtime)
        prefill_batch, prefill_waves = static_prefill_schedule(runtime)
        prefill_runtime = replace(runtime, batch_size=prefill_batch)
        prefill_factor, _ = _effective_latency_factors(model, prefill_runtime)
        prefill_timing = estimate_static_prefill_timing_ms(model, runtime)
        with execution_mode_scope(phase="prefill", strict=strict_execution):
            prefill, expected_ttft = _static_prefill_evidence(
                model,
                runtime,
                prefill_batch=prefill_batch,
                prefill_waves=prefill_waves,
                prefill_factor=prefill_factor,
                expected_ttft_ms=prefill_timing.median_ttft_ms,
            )
        with execution_mode_scope(phase="decode", strict=strict_execution):
            decode = model.estimate_decode_sequence_result(
                batch_size=runtime.batch_size,
                isl=runtime.isl,
                osl=runtime.osl,
                tp_size=runtime.tp_size,
                pp_size=runtime.pp_size,
                moe_tp_size=runtime.moe_tp_size,
                moe_ep_size=runtime.moe_ep_size,
                attention_dp_size=runtime.attention_dp_size,
                exec_mode=runtime.resolved_decode_exec_mode,
                attn_dtype=runtime.attn_dtype,
                kv_cache_dtype=runtime.kv_cache_dtype,
                moe_distribution=runtime.moe_distribution,
            )
        _, decode_factor = _effective_latency_factors(model, runtime)
        _require_close(
            summary.ttft_ms,
            expected_ttft,
            f"{case.case_id} prefill evidence",
        )
        _require_close(
            summary.tpot_ms,
            0.0
            if summary.decode_tokens == 0
            else (
                decode.latency_ms * decode_factor
                + prefill_timing.median_decode_stall_ms
            )
            / summary.decode_tokens,
            f"{case.case_id} decode evidence",
        )
    elif isinstance(runtime, DisaggRuntimeConfig):
        summary = backend.run_static_disagg(model, model, runtime=runtime)
        with execution_mode_scope(phase="prefill", strict=strict_execution):
            prefill = model.estimate_prefill_result(
                batch_size=runtime.prefill_batch_size,
                isl=runtime.isl,
                tp_size=runtime.prefill_tp_size,
                pp_size=runtime.prefill_pp_size,
                moe_tp_size=runtime.resolved_prefill_moe_tp_size(),
                moe_ep_size=runtime.prefill_moe_ep_size,
                attention_dp_size=runtime.prefill_attention_dp_size,
                exec_mode=runtime.resolved_prefill_exec_mode,
                attn_dtype=runtime.attn_dtype,
                kv_cache_dtype=runtime.kv_cache_dtype,
                moe_distribution=runtime.moe_distribution,
            )
        with execution_mode_scope(phase="decode", strict=strict_execution):
            decode = model.estimate_decode_sequence_result(
                batch_size=runtime.decode_batch_size,
                isl=runtime.isl,
                osl=runtime.osl,
                tp_size=runtime.decode_tp_size,
                pp_size=runtime.decode_pp_size,
                moe_tp_size=runtime.resolved_decode_moe_tp_size(),
                moe_ep_size=runtime.decode_moe_ep_size,
                attention_dp_size=runtime.decode_attention_dp_size,
                exec_mode=runtime.resolved_decode_exec_mode,
                attn_dtype=runtime.attn_dtype,
                kv_cache_dtype=runtime.kv_cache_dtype,
                moe_distribution=runtime.moe_distribution,
            )
        _require_close(
            summary.prefill_compute_ms,
            prefill.latency_ms * runtime.prefill_latency_factor,
            f"{case.case_id} prefill evidence",
        )
        _require_close(
            summary.decode_total_ms,
            decode.latency_ms * runtime.decode_latency_factor,
            f"{case.case_id} decode evidence",
        )
    else:
        raise TypeError(f"unsupported runtime type: {type(runtime).__name__}")
    payload = summary.to_dict()
    payload["runtime"] = runtime.to_dict()
    return payload, (prefill, decode)


def _classify_results(
    results: Sequence[PredictionResult],
    summary: Mapping[str, Any] | None = None,
) -> tuple[str, tuple[str, ...]]:
    sources = {result.source for result in results}
    fit = summary.get("ttft_fit") if summary is not None else None
    if fit is not None:
        sources.add("empirical")
        sources.update(cost["source"] for cost in fit["batch_costs"])
    source = next(iter(sources)) if len(sources) == 1 else "mixed"
    resolutions = {
        query.resolution
        for result in results
        for node in result.nodes
        for query in node.queries
    }
    if fit is not None:
        resolutions.update(
            resolution
            for cost in fit["batch_costs"]
            for resolution in cost["resolutions"]
        )
    if not resolutions:
        raise SchemaValidationError(
            "prediction evidence contains no query resolution classification"
        )
    return source, tuple(sorted(resolutions))


def _metrics_from_summary(
    case: ExpandedCase, summary: Mapping[str, Any]
) -> PerformanceMetrics:
    if case.deployment == "static":
        decode_tokens = int(summary["decode_tokens"])
        if decode_tokens < 0:
            raise SchemaValidationError(
                "static prediction decode_tokens must be non-negative"
            )
        if decode_tokens == 0:
            from simopus.sdk.estimator.backend.summary import static_request_throughput

            runtime = case.runtime
            assert isinstance(runtime, StaticRuntimeConfig)
            request_throughput = static_request_throughput(
                batch_size=runtime.batch_size,
                pp_size=runtime.pp_size,
                request_ms=summary["ttft_ms"],
            )
        else:
            request_throughput = (
                require_number(
                    summary["tokens_per_s"],
                    "dashboard.prediction_summary.tokens_per_s",
                    minimum=0,
                )
                / decode_tokens
            )
        ttft = summary["ttft_ms"]
    else:
        request_throughput = summary["seq_per_s"]
        ttft = summary["ttft_merged_ms"]
    return PerformanceMetrics(
        ttft_ms=ttft,
        tpot_ms=summary["tpot_ms"],
        request_throughput_per_second=request_throughput,
        tokens_per_second_per_gpu=summary["tokens_per_s_per_gpu"],
        tokens_per_second_per_user=summary["tokens_per_s_per_user"],
    )


def _validate_backend_summary(summary: Mapping[str, Any], case: ExpandedCase) -> None:
    required = {
        "runtime",
        "mode",
        "tpot_ms",
        "decode_tokens",
        "tokens_per_s",
        "tokens_per_s_per_gpu",
        "tokens_per_s_per_user",
    }
    required.add("ttft_ms" if case.deployment == "static" else "ttft_merged_ms")
    missing = sorted(required - set(summary))
    if missing:
        raise SchemaValidationError(
            f"dashboard prediction backend summary is missing fields: {missing}"
        )
    expected_runtime = case.runtime.to_dict()
    actual_runtime = dict(
        require_mapping(summary["runtime"], "dashboard.prediction_summary.runtime")
    )
    if actual_runtime != expected_runtime:
        raise SchemaValidationError(
            "dashboard prediction backend summary runtime differs from expanded case"
        )
    _metrics_from_summary(case, summary)


def _require_close(actual: float, expected: float, label: str) -> None:
    if not math.isclose(float(actual), float(expected), rel_tol=1e-9, abs_tol=0.001):
        raise SchemaValidationError(
            f"{label} does not match backend summary: {actual} != {expected}"
        )


def _artifact(root: Path, relative: Path) -> Artifact:
    path = root / relative
    media_type = {
        ".jsonl": "application/x-ndjson",
        ".csv": "text/csv",
    }.get(path.suffix, "application/json")
    return Artifact(
        path=relative.as_posix(),
        size_bytes=path.stat().st_size,
        media_type=media_type,
    )


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json_bytes(payload))


def _write_points(path: Path, points: Sequence[PerformancePoint]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for point in sorted(points, key=lambda item: item.case_id):
            handle.write(
                json.dumps(
                    point.to_dict(),
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                )
                + "\n"
            )


def _substitutions(
    results: Sequence[PredictionResult],
    summary: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Summarize distinct substitutions in recorded queries, without counting sampled steps."""
    observed = {
        canonical_json_bytes(item.to_dict()): item.to_dict()
        for result in results
        for node in result.nodes
        for query in node.queries
        for item in query.substitutions
    }
    fit = summary.get("ttft_fit") if summary is not None else None
    if fit is not None:
        for cost in fit["batch_costs"]:
            for approximation in cost["approximations"]:
                for item in approximation["substitutions"]:
                    observed[canonical_json_bytes(item)] = dict(item)
    return [observed[key] for key in sorted(observed)]


def _summary_csv(
    recipe: BenchmarkRecipe,
    cases: Sequence[ExpandedCase],
    points: Sequence[PerformancePoint],
    *,
    substitutions: Mapping[str, Sequence[Mapping[str, Any]]],
) -> str:
    """Project stored case inputs and metrics, without another prediction or formula."""
    by_id = {case.case_id: case for case in cases}
    rows: list[dict[str, Any]] = []
    for point in sorted(points, key=lambda item: item.case_id):
        case = by_id[point.case_id]
        rows.append(
            {
                "case_id": case.case_id,
                "model": recipe.model.model_id,
                "gpu": recipe.platform.gpu,
                "framework": recipe.framework.name,
                "framework_version": recipe.framework.version,
                "deployment": case.deployment,
                "scenario": case.scenario_id,
                "precision": case.precision_id,
                "required_gpu_count": case.required_gpu_count,
                "source": point.source,
                "resolutions": ";".join(point.resolutions),
                "has_substitutions": bool(substitutions[case.case_id]),
                "substitutions": json.dumps(
                    substitutions[case.case_id],
                    sort_keys=True,
                    separators=(",", ":"),
                ),
                **case.runtime.to_dict()["payload"],
                **point.metrics.to_dict(),
            }
        )
    fields = list(dict.fromkeys(key for row in rows for key in row))
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def _validate_input_binding(
    binding: Mapping[str, Any],
    authored: BenchmarkRecipe | None,
    sdk_revision: str | None,
    perfdb_commit: str | None,
) -> None:
    contract = "prediction.input_binding"
    require_schema_version(binding, contract=contract, expected=1)
    require_exact_fields(
        binding,
        contract=contract,
        required={
            "schema_version",
            "authored_perfdb_release_id",
            "perfdb_revision",
            "simopus_revision",
        },
    )
    if authored is None:
        raise SchemaValidationError("input binding requires an authored recipe")
    if (
        require_id(binding["authored_perfdb_release_id"], contract)
        != authored.perfdb_release_id
    ):
        raise SchemaValidationError("input binding authored PerfDB release differs")
    for key, sources, expected in (
        (
            "perfdb_revision",
            {"git", "declared", "unknown"},
            perfdb_commit,
        ),
        ("simopus_revision", {"resolved", "declared", "unknown"}, sdk_revision),
    ):
        identity = require_mapping(binding[key], f"{contract}.{key}")
        require_exact_fields(
            identity, contract=f"{contract}.{key}", required={"revision", "source"}
        )
        if not isinstance(identity["source"], str) or identity["source"] not in sources:
            raise SchemaValidationError(f"input binding {key} source is invalid")
        if identity["source"] == "unknown":
            revision = identity["revision"]
            if revision is not None:
                raise SchemaValidationError(
                    f"{contract}.{key}.revision must be null for unknown"
                )
        else:
            revision = require_commit(
                identity["revision"], f"{contract}.{key}.revision"
            )
        if revision != expected:
            raise SchemaValidationError(
                f"input binding {key} differs from the release identity"
            )


def _read_mapping(path: Path) -> Mapping[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return require_mapping(json.load(handle), str(path))


def _read_points(path: Path) -> tuple[PerformancePoint, ...]:
    points: list[PerformancePoint] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise SchemaValidationError(
                    f"{path}:{line_number}: blank JSONL records are forbidden"
                )
            payload = json.loads(line)
            points.append(
                PerformancePoint.from_dict(
                    require_mapping(payload, f"{path}:{line_number}")
                )
            )
    return tuple(points)
