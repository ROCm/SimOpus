"""Benchmark Recipe loading and deterministic prediction case expansion.

Field and identity reference: ``docs/developer/reference/schemas.md``.
Maintained recipes: ``docs/examples/estimator/support-recipes/``.

This module owns the authored Recipe shape, canonical expansion, and case matching. It does not
select the recipes to run, schedule runners, execute predictions, or publish result bundles.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping, Sequence
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from simopus.utils.config_io import expand_ranges, grid_points, load_document
from simopus.utils.validation import (
    require_bool,
    require_enum,
    require_id,
    require_int,
    require_list,
    require_mapping,
    require_optional_string,
    require_unique,
)
from simopus.schema import (
    DASHBOARD_BENCHMARK_RECIPE_SCHEMA_VERSION,
    DASHBOARD_COMPARISON_CONTRACT_SCHEMA_VERSION,
    DASHBOARD_EXPANDED_CASES_SCHEMA_VERSION,
    DASHBOARD_METRICS_SCHEMA_VERSION,
    SchemaValidationError,
    require_exact_fields,
    require_schema_version,
    require_string,
)
from simopus.sdk.estimator.backend import DisaggRuntimeConfig, StaticRuntimeConfig
from simopus.sdk.contracts.benchmark import (
    AGGREGATIONS,
    VISIBILITIES,
    FrameworkIdentity,
    ModelIdentity,
    PlatformCapability,
)
from simopus.sdk.estimator.runtime import runtime_config_from_dict
from simopus.sdk.contracts.runtime.defaults import (
    DEFAULT_PREFILL_EXEC_MODE,
    DEFAULT_DECODE_EXEC_MODE,
)
from simopus.sdk.contracts.runtime.execution import (
    PHASE_EXEC_MODE_FIELDS,
    require_exec_mode,
)

DEPLOYMENTS = frozenset({"static", "disagg"})
_MINUTE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}Z")
_DimensionT = TypeVar("_DimensionT")


def _require_model_config(value: str | None) -> None:
    if value is not None:
        require_string(value, contract="recipe", field_name="model_config")
        if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.json", value) is None:
            raise SchemaValidationError(
                "recipe.model_config must name a bundled JSON file"
            )


def _require_collected_at(value: Any) -> tuple[str, ...]:
    """Return the collections a recipe reads, each named by the minute it started (UTC).

    Example:
        ``["2026-09-10T19:51Z", "2026-11-23T17:22Z"]``
    """
    contract = "dashboard.recipe.perfdb.collected_at"
    minutes = require_unique(require_list(value, contract), contract)
    for minute in minutes:
        try:
            # The text is compared with stored times, so its letters are upper case.
            if not isinstance(minute, str) or not _MINUTE.fullmatch(minute):
                raise ValueError(minute)
            datetime.strptime(minute, "%Y-%m-%dT%H:%MZ")
        except ValueError as exc:
            raise SchemaValidationError(
                f"{contract} names a collection by the UTC minute it started, "
                f"such as '2026-10-20T04:35Z'; got {minute!r}"
            ) from exc
    return minutes


def _sorted(values: Sequence[_DimensionT]) -> tuple[_DimensionT, ...]:
    return tuple(sorted(values, key=lambda value: (value is None, repr(value))))


def _int_dimension(
    value: Any,
    contract: str,
    *,
    allow_none: bool = False,
    minimum: int = 1,
) -> tuple[int | None, ...]:
    raw = require_list(value, contract)
    parsed: list[int | None] = []
    for item in raw:
        if item is None and allow_none:
            parsed.append(None)
        else:
            parsed.append(require_int(item, contract, minimum=minimum))
    return _sorted(require_unique(parsed, contract))


def _string_dimension(
    value: Any,
    contract: str,
    *,
    allow_none: bool = False,
) -> tuple[str | None, ...]:
    raw = require_list(value, contract)
    parsed: list[str | None] = []
    for item in raw:
        if item is None and allow_none:
            parsed.append(None)
        else:
            parsed.append(require_string(item, contract=contract, field_name="value"))
    return _sorted(require_unique(parsed, contract))


def _validate_search_execution(space: Any) -> None:
    if space.exec_mode is not None:
        if any(getattr(space, name) is not None for name in PHASE_EXEC_MODE_FIELDS):
            raise SchemaValidationError(
                "exec_mode cannot be combined with phase execution modes"
            )
        require_unique(space.exec_mode, "search_space.exec_mode")
        for value in space.exec_mode:
            if value is not None:
                require_exec_mode("exec_mode", value)
        return
    for name, default in zip(
        PHASE_EXEC_MODE_FIELDS,
        (DEFAULT_PREFILL_EXEC_MODE, DEFAULT_DECODE_EXEC_MODE),
    ):
        values = getattr(space, name)
        if values is None:
            values = (default,)
            object.__setattr__(space, name, values)
        require_unique(values, f"search_space.{name}")
        for value in values:
            require_exec_mode(name, value)


def _search_execution_payload(space: Any) -> dict[str, Any]:
    if space.exec_mode is not None:
        return {"exec_mode": list(_sorted(space.exec_mode))}
    return {
        name: list(_sorted(getattr(space, name))) for name in PHASE_EXEC_MODE_FIELDS
    }


def _read_search_execution(data: Mapping[str, Any], contract: str) -> dict[str, Any]:
    return {
        name: _string_dimension(
            data[name], f"{contract}.{name}", allow_none=name == "exec_mode"
        )
        if name in data
        else None
        for name in ("exec_mode", *PHASE_EXEC_MODE_FIELDS)
    }


@dataclass(frozen=True, slots=True)
class Scenario:
    scenario_id: str
    isl: int
    osl: int

    def __post_init__(self) -> None:
        require_id(self.scenario_id, "dashboard.scenario.id")
        require_int(self.isl, "dashboard.scenario.isl", minimum=1)
        require_int(self.osl, "dashboard.scenario.osl", minimum=1)

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.scenario_id, "isl": self.isl, "osl": self.osl}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Scenario":
        require_exact_fields(
            data,
            contract="dashboard.scenario",
            required={"id", "isl", "osl"},
        )
        return cls(
            scenario_id=require_id(data["id"], "dashboard.scenario.id"),
            isl=require_int(data["isl"], "dashboard.scenario.isl", minimum=1),
            osl=require_int(data["osl"], "dashboard.scenario.osl", minimum=1),
        )


@dataclass(frozen=True, slots=True)
class Precision:
    precision_id: str
    attn_dtype: str
    kv_cache_dtype: str

    def __post_init__(self) -> None:
        require_id(self.precision_id, "dashboard.precision.id")
        require_string(
            self.attn_dtype,
            contract="dashboard.precision",
            field_name="attn_dtype",
        )
        require_string(
            self.kv_cache_dtype,
            contract="dashboard.precision",
            field_name="kv_cache_dtype",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.precision_id,
            "attn_dtype": self.attn_dtype,
            "kv_cache_dtype": self.kv_cache_dtype,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Precision":
        require_exact_fields(
            data,
            contract="dashboard.precision",
            required={"id", "attn_dtype", "kv_cache_dtype"},
        )
        return cls(
            precision_id=require_id(data["id"], "dashboard.precision.id"),
            attn_dtype=require_string(
                data["attn_dtype"],
                contract="dashboard.precision",
                field_name="attn_dtype",
            ),
            kv_cache_dtype=require_string(
                data["kv_cache_dtype"],
                contract="dashboard.precision",
                field_name="kv_cache_dtype",
            ),
        )


@dataclass(frozen=True, slots=True)
class StaticSearchSpace:
    batch_size: tuple[int, ...]
    tp_size: tuple[int, ...]
    pp_size: tuple[int, ...]
    attention_dp_size: tuple[int, ...]
    moe_tp_size: tuple[int | None, ...]
    moe_ep_size: tuple[int, ...]
    moe_distribution: tuple[str | None, ...]
    chunked_prefill_size: tuple[int | None, ...]
    max_prefill_tokens: tuple[int | None, ...] = (None,)
    prefix_len: tuple[int, ...] = (0,)
    exec_mode: tuple[str | None, ...] | None = None
    prefill_exec_mode: tuple[str, ...] | None = None
    decode_exec_mode: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        _validate_search_execution(self)
        for name, values in (
            ("batch_size", self.batch_size),
            ("tp_size", self.tp_size),
            ("pp_size", self.pp_size),
            ("attention_dp_size", self.attention_dp_size),
            ("moe_ep_size", self.moe_ep_size),
        ):
            require_unique(values, f"dashboard.search_space.static.{name}")
            for value in values:
                require_int(
                    value,
                    f"dashboard.search_space.static.{name}",
                    minimum=1,
                )
        require_unique(self.moe_tp_size, "dashboard.search_space.static.moe_tp_size")
        for value in self.moe_tp_size:
            if value is not None:
                require_int(
                    value,
                    "dashboard.search_space.static.moe_tp_size",
                    minimum=1,
                )
        for name, values in (("moe_distribution", self.moe_distribution),):
            require_unique(values, f"dashboard.search_space.static.{name}")
            for value in values:
                require_optional_string(value, f"dashboard.search_space.static.{name}")
        require_unique(
            self.chunked_prefill_size,
            "dashboard.search_space.static.chunked_prefill_size",
        )
        for value in self.chunked_prefill_size:
            if value is not None:
                require_int(
                    value,
                    "dashboard.search_space.static.chunked_prefill_size",
                    minimum=1,
                )
        require_unique(
            self.max_prefill_tokens,
            "dashboard.search_space.static.max_prefill_tokens",
        )
        for value in self.max_prefill_tokens:
            if value is not None:
                require_int(
                    value,
                    "dashboard.search_space.static.max_prefill_tokens",
                    minimum=1,
                )
        require_unique(self.prefix_len, "dashboard.search_space.static.prefix_len")
        for value in self.prefix_len:
            require_int(
                value,
                "dashboard.search_space.static.prefix_len",
                minimum=0,
            )

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "batch_size": list(_sorted(self.batch_size)),
            "tp_size": list(_sorted(self.tp_size)),
            "pp_size": list(_sorted(self.pp_size)),
            "attention_dp_size": list(_sorted(self.attention_dp_size)),
            "moe_tp_size": list(_sorted(self.moe_tp_size)),
            "moe_ep_size": list(_sorted(self.moe_ep_size)),
            **_search_execution_payload(self),
            "moe_distribution": list(_sorted(self.moe_distribution)),
        }
        if self.chunked_prefill_size != (None,):
            payload["chunked_prefill_size"] = list(_sorted(self.chunked_prefill_size))
        if self.max_prefill_tokens != (None,):
            payload["max_prefill_tokens"] = list(_sorted(self.max_prefill_tokens))
        if self.prefix_len != (0,):
            payload["prefix_len"] = list(_sorted(self.prefix_len))
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "StaticSearchSpace":
        fields = {
            "batch_size",
            "tp_size",
            "pp_size",
            "attention_dp_size",
            "moe_tp_size",
            "moe_ep_size",
            "moe_distribution",
        }
        require_exact_fields(
            data,
            contract="dashboard.search_space.static",
            required=fields,
            optional={
                "exec_mode",
                *PHASE_EXEC_MODE_FIELDS,
                "chunked_prefill_size",
                "max_prefill_tokens",
                "prefix_len",
            },
        )
        data = expand_ranges(data)
        return cls(
            batch_size=tuple(
                value
                for value in _int_dimension(
                    data["batch_size"],
                    "dashboard.search_space.static.batch_size",
                )
                if value is not None
            ),
            tp_size=tuple(
                value
                for value in _int_dimension(
                    data["tp_size"], "dashboard.search_space.static.tp_size"
                )
                if value is not None
            ),
            pp_size=tuple(
                value
                for value in _int_dimension(
                    data["pp_size"], "dashboard.search_space.static.pp_size"
                )
                if value is not None
            ),
            attention_dp_size=tuple(
                value
                for value in _int_dimension(
                    data["attention_dp_size"],
                    "dashboard.search_space.static.attention_dp_size",
                )
                if value is not None
            ),
            moe_tp_size=_int_dimension(
                data["moe_tp_size"],
                "dashboard.search_space.static.moe_tp_size",
                allow_none=True,
            ),
            moe_ep_size=tuple(
                value
                for value in _int_dimension(
                    data["moe_ep_size"],
                    "dashboard.search_space.static.moe_ep_size",
                )
                if value is not None
            ),
            **_read_search_execution(data, "dashboard.search_space.static"),
            moe_distribution=_string_dimension(
                data["moe_distribution"],
                "dashboard.search_space.static.moe_distribution",
                allow_none=True,
            ),
            chunked_prefill_size=(
                _int_dimension(
                    data["chunked_prefill_size"],
                    "dashboard.search_space.static.chunked_prefill_size",
                    allow_none=True,
                )
                if "chunked_prefill_size" in data
                else (None,)
            ),
            max_prefill_tokens=(
                _int_dimension(
                    data["max_prefill_tokens"],
                    "dashboard.search_space.static.max_prefill_tokens",
                    allow_none=True,
                )
                if "max_prefill_tokens" in data
                else (None,)
            ),
            prefix_len=(
                tuple(
                    value
                    for value in _int_dimension(
                        data["prefix_len"],
                        "dashboard.search_space.static.prefix_len",
                        minimum=0,
                    )
                    if value is not None
                )
                if "prefix_len" in data
                else (0,)
            ),
        )


@dataclass(frozen=True, slots=True)
class DisaggSearchSpace:
    prefill_tp_size: tuple[int, ...]
    prefill_pp_size: tuple[int, ...]
    decode_tp_size: tuple[int, ...]
    decode_pp_size: tuple[int, ...]
    prefill_attention_dp_size: tuple[int, ...]
    decode_attention_dp_size: tuple[int, ...]
    prefill_moe_tp_size: tuple[int | None, ...]
    prefill_moe_ep_size: tuple[int, ...]
    decode_moe_tp_size: tuple[int | None, ...]
    decode_moe_ep_size: tuple[int, ...]
    prefill_batch_size: tuple[int, ...]
    decode_batch_size: tuple[int, ...]
    prefill_num_workers: tuple[int, ...]
    decode_num_workers: tuple[int, ...]
    moe_distribution: tuple[str | None, ...]
    kv_transfer_backend: tuple[str, ...]
    exec_mode: tuple[str | None, ...] | None = None
    prefill_exec_mode: tuple[str, ...] | None = None
    decode_exec_mode: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        _validate_search_execution(self)
        for name, values in (
            ("prefill_tp_size", self.prefill_tp_size),
            ("prefill_pp_size", self.prefill_pp_size),
            ("decode_tp_size", self.decode_tp_size),
            ("decode_pp_size", self.decode_pp_size),
            (
                "prefill_attention_dp_size",
                self.prefill_attention_dp_size,
            ),
            ("decode_attention_dp_size", self.decode_attention_dp_size),
            ("prefill_moe_ep_size", self.prefill_moe_ep_size),
            ("decode_moe_ep_size", self.decode_moe_ep_size),
            ("prefill_batch_size", self.prefill_batch_size),
            ("decode_batch_size", self.decode_batch_size),
            ("prefill_num_workers", self.prefill_num_workers),
            ("decode_num_workers", self.decode_num_workers),
        ):
            require_unique(values, f"dashboard.search_space.disagg.{name}")
            for value in values:
                require_int(
                    value,
                    f"dashboard.search_space.disagg.{name}",
                    minimum=1,
                )
        for name, values in (
            ("prefill_moe_tp_size", self.prefill_moe_tp_size),
            ("decode_moe_tp_size", self.decode_moe_tp_size),
        ):
            require_unique(values, f"dashboard.search_space.disagg.{name}")
            for value in values:
                if value is not None:
                    require_int(
                        value,
                        f"dashboard.search_space.disagg.{name}",
                        minimum=1,
                    )
        for name, values in (("moe_distribution", self.moe_distribution),):
            require_unique(values, f"dashboard.search_space.disagg.{name}")
            for value in values:
                require_optional_string(value, f"dashboard.search_space.disagg.{name}")
        require_unique(
            self.kv_transfer_backend,
            "dashboard.search_space.disagg.kv_transfer_backend",
        )
        for value in self.kv_transfer_backend:
            require_string(
                value,
                contract="dashboard.search_space.disagg",
                field_name="kv_transfer_backend",
            )

    def to_dict(self) -> dict[str, Any]:
        return _search_execution_payload(self) | {
            field: list(_sorted(getattr(self, field)))
            for field in self.__dataclass_fields__
            if field not in {"exec_mode", *PHASE_EXEC_MODE_FIELDS}
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DisaggSearchSpace":
        fields = set(cls.__dataclass_fields__) - {
            "exec_mode",
            *PHASE_EXEC_MODE_FIELDS,
        }
        require_exact_fields(
            data,
            contract="dashboard.search_space.disagg",
            required=fields,
            optional={"exec_mode", *PHASE_EXEC_MODE_FIELDS},
        )
        data = expand_ranges(data)
        optional_ints = {"prefill_moe_tp_size", "decode_moe_tp_size"}
        optional_strings = {"moe_distribution"}
        values: dict[str, Any] = {}
        for field in fields:
            contract = f"dashboard.search_space.disagg.{field}"
            if field in optional_ints:
                values[field] = _int_dimension(data[field], contract, allow_none=True)
            elif field in optional_strings:
                values[field] = _string_dimension(
                    data[field], contract, allow_none=True
                )
            elif field == "kv_transfer_backend":
                values[field] = tuple(
                    value
                    for value in _string_dimension(data[field], contract)
                    if value is not None
                )
            else:
                values[field] = tuple(
                    value
                    for value in _int_dimension(data[field], contract)
                    if value is not None
                )
        return cls(
            **values, **_read_search_execution(data, "dashboard.search_space.disagg")
        )


@dataclass(frozen=True, slots=True)
class SearchSpace:
    static: StaticSearchSpace | None
    disagg: DisaggSearchSpace | None

    def __post_init__(self) -> None:
        if self.static is None and self.disagg is None:
            raise SchemaValidationError(
                "dashboard.search_space requires static or disagg dimensions"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "static": None if self.static is None else self.static.to_dict(),
            "disagg": None if self.disagg is None else self.disagg.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SearchSpace":
        require_exact_fields(
            data,
            contract="dashboard.search_space",
            required={"static", "disagg"},
        )
        static = data["static"]
        disagg = data["disagg"]
        return cls(
            static=(
                None
                if static is None
                else StaticSearchSpace.from_dict(
                    require_mapping(static, "dashboard.search_space.static")
                )
            ),
            disagg=(
                None
                if disagg is None
                else DisaggSearchSpace.from_dict(
                    require_mapping(disagg, "dashboard.search_space.disagg")
                )
            ),
        )


@dataclass(frozen=True, slots=True)
class TaskSelection:
    prediction: bool
    real_run: bool

    def __post_init__(self) -> None:
        require_bool(self.prediction, "dashboard.tasks.prediction")
        require_bool(self.real_run, "dashboard.tasks.real_run")
        if not self.prediction and not self.real_run:
            raise SchemaValidationError(
                "dashboard recipe must enable prediction or real_run"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "prediction": self.prediction,
            "real_run": self.real_run,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TaskSelection":
        require_exact_fields(
            data,
            contract="dashboard.tasks",
            required={"prediction", "real_run"},
        )
        return cls(
            prediction=require_bool(data["prediction"], "dashboard.tasks.prediction"),
            real_run=require_bool(data["real_run"], "dashboard.tasks.real_run"),
        )


@dataclass(frozen=True, slots=True)
class TriggerSchedule:
    daily: bool
    manual: bool

    def __post_init__(self) -> None:
        require_bool(self.daily, "dashboard.schedule.daily")
        require_bool(self.manual, "dashboard.schedule.manual")
        if not self.daily and not self.manual:
            raise SchemaValidationError(
                "dashboard recipe must enable a daily or manual trigger"
            )

    def to_dict(self) -> dict[str, Any]:
        return {"daily": self.daily, "manual": self.manual}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TriggerSchedule":
        require_exact_fields(
            data,
            contract="dashboard.schedule",
            required={"daily", "manual"},
        )
        return cls(
            daily=require_bool(data["daily"], "dashboard.schedule.daily"),
            manual=require_bool(data["manual"], "dashboard.schedule.manual"),
        )


@dataclass(frozen=True, slots=True)
class ExecutionPolicy:
    timeout_seconds: int
    warmup_runs: int
    repetitions: int
    aggregation: str
    visibility: str

    def __post_init__(self) -> None:
        require_int(
            self.timeout_seconds,
            "dashboard.policy.timeout_seconds",
            minimum=1,
        )
        require_int(self.warmup_runs, "dashboard.policy.warmup_runs", minimum=0)
        require_int(self.repetitions, "dashboard.policy.repetitions", minimum=1)
        require_enum(self.aggregation, AGGREGATIONS, "dashboard.policy.aggregation")
        require_enum(self.visibility, VISIBILITIES, "dashboard.policy.visibility")

    def to_dict(self) -> dict[str, Any]:
        return {
            "timeout_seconds": self.timeout_seconds,
            "warmup_runs": self.warmup_runs,
            "repetitions": self.repetitions,
            "aggregation": self.aggregation,
            "visibility": self.visibility,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ExecutionPolicy":
        require_exact_fields(
            data,
            contract="dashboard.policy",
            required={
                "timeout_seconds",
                "warmup_runs",
                "repetitions",
                "aggregation",
                "visibility",
            },
        )
        return cls(
            timeout_seconds=require_int(
                data["timeout_seconds"],
                "dashboard.policy.timeout_seconds",
                minimum=1,
            ),
            warmup_runs=require_int(
                data["warmup_runs"],
                "dashboard.policy.warmup_runs",
                minimum=0,
            ),
            repetitions=require_int(
                data["repetitions"],
                "dashboard.policy.repetitions",
                minimum=1,
            ),
            aggregation=require_enum(
                data["aggregation"],
                AGGREGATIONS,
                "dashboard.policy.aggregation",
            ),
            visibility=require_enum(
                data["visibility"],
                VISIBILITIES,
                "dashboard.policy.visibility",
            ),
        )


@dataclass(frozen=True, slots=True)
class BenchmarkRecipe:
    recipe_id: str
    owner: str
    enabled: bool
    model: ModelIdentity
    platform: PlatformCapability
    framework: FrameworkIdentity
    perfdb_release_id: str
    # The collections the prediction reads, each named by the minute it started (UTC).
    perfdb_collected_at: tuple[str, ...] | None
    scenarios: tuple[Scenario, ...]
    precisions: tuple[Precision, ...]
    search_space: SearchSpace
    tasks: TaskSelection
    schedule: TriggerSchedule
    policy: ExecutionPolicy
    model_config: str | None = None
    # Only immutable releases from before run selection can carry a slice label.
    archived_slice_version: str | None = None

    def __post_init__(self) -> None:
        _require_model_config(self.model_config)
        require_id(self.recipe_id, "dashboard.recipe.id")
        require_string(self.owner, contract="dashboard.recipe", field_name="owner")
        require_bool(self.enabled, "dashboard.recipe.enabled")
        require_id(
            self.perfdb_release_id,
            "dashboard.recipe.perfdb_release_id",
        )
        if self.perfdb_collected_at is not None:
            _require_collected_at(list(self.perfdb_collected_at))
            if self.archived_slice_version is not None:
                raise SchemaValidationError("a run-based recipe cannot name a slice")
        elif self.archived_slice_version is not None:
            require_id(
                self.archived_slice_version, "dashboard.recipe.perfdb.slice_version"
            )
        require_unique(
            tuple(item.scenario_id for item in self.scenarios),
            "dashboard.recipe.scenario IDs",
        )
        require_unique(
            tuple(item.precision_id for item in self.precisions),
            "dashboard.recipe.precision IDs",
        )

    def comparison_contract_dict(self) -> dict[str, Any]:
        """Return the canonical recipe subset that permits result comparison."""
        return {
            "schema_version": DASHBOARD_COMPARISON_CONTRACT_SCHEMA_VERSION,
            "recipe_id": self.recipe_id,
            "model": self.model.to_dict(),
            **(
                {"model_config": self.model_config}
                if self.model_config is not None
                else {}
            ),
            "platform": self.platform.to_dict(),
            "framework": self.framework.to_dict(),
            "scenarios": [
                scenario.to_dict()
                for scenario in sorted(
                    self.scenarios, key=lambda value: value.scenario_id
                )
            ],
            "precisions": [
                precision.to_dict()
                for precision in sorted(
                    self.precisions, key=lambda value: value.precision_id
                )
            ],
            "search_space": self.search_space.to_dict(),
            "metrics": {
                "schema_version": DASHBOARD_METRICS_SCHEMA_VERSION,
                "aggregation": self.policy.aggregation,
            },
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": DASHBOARD_BENCHMARK_RECIPE_SCHEMA_VERSION,
            "id": self.recipe_id,
            "owner": self.owner,
            "enabled": self.enabled,
            "model": self.model.to_dict(),
            **(
                {"model_config": self.model_config}
                if self.model_config is not None
                else {}
            ),
            "platform": self.platform.to_dict(),
            "framework": self.framework.to_dict(),
            "perfdb": {
                "release_id": self.perfdb_release_id,
                **(
                    {"collected_at": list(self.perfdb_collected_at)}
                    if self.perfdb_collected_at is not None
                    else {}
                ),
                **(
                    {"slice_version": self.archived_slice_version}
                    if self.archived_slice_version is not None
                    else {}
                ),
            },
            "scenarios": [
                scenario.to_dict()
                for scenario in sorted(
                    self.scenarios, key=lambda value: value.scenario_id
                )
            ],
            "precisions": [
                precision.to_dict()
                for precision in sorted(
                    self.precisions, key=lambda value: value.precision_id
                )
            ],
            "search_space": self.search_space.to_dict(),
            "tasks": self.tasks.to_dict(),
            "schedule": self.schedule.to_dict(),
            "policy": self.policy.to_dict(),
        }

    @classmethod
    def from_dict(
        cls, data: Mapping[str, Any], *, published: bool = False
    ) -> "BenchmarkRecipe":
        """Read a recipe; only a published artifact may omit its collection minutes.

        A published artifact may also still record a container image, which is not read.
        """
        require_schema_version(
            data,
            contract="dashboard.benchmark_recipe",
            expected=DASHBOARD_BENCHMARK_RECIPE_SCHEMA_VERSION,
        )
        require_exact_fields(
            data,
            contract="dashboard.benchmark_recipe",
            required={
                "schema_version",
                "id",
                "owner",
                "enabled",
                "model",
                "platform",
                "framework",
                "perfdb",
                "scenarios",
                "precisions",
                "search_space",
                "tasks",
                "schedule",
                "policy",
            },
            optional={"model_config"},
        )
        perfdb = require_mapping(data["perfdb"], "dashboard.recipe.perfdb")
        archived = published and "collected_at" not in perfdb
        require_exact_fields(
            perfdb,
            contract="dashboard.recipe.perfdb",
            required={"release_id"} if archived else {"release_id", "collected_at"},
            optional={"slice_version"} if archived else set(),
        )
        return cls(
            recipe_id=require_id(data["id"], "dashboard.recipe.id"),
            owner=require_string(
                data["owner"],
                contract="dashboard.recipe",
                field_name="owner",
            ),
            enabled=require_bool(data["enabled"], "dashboard.recipe.enabled"),
            model=ModelIdentity.from_dict(
                require_mapping(data["model"], "dashboard.recipe.model")
            ),
            model_config=data.get("model_config"),
            platform=PlatformCapability.from_dict(
                require_mapping(data["platform"], "dashboard.recipe.platform")
            ),
            framework=FrameworkIdentity.from_dict(
                require_mapping(data["framework"], "dashboard.recipe.framework"),
                authored=not published,
            ),
            perfdb_release_id=require_id(
                perfdb["release_id"],
                "dashboard.recipe.perfdb.release_id",
            ),
            perfdb_collected_at=(
                None
                if archived
                else tuple(
                    require_list(
                        perfdb["collected_at"], "dashboard.recipe.perfdb.collected_at"
                    )
                )
            ),
            archived_slice_version=perfdb.get("slice_version"),
            scenarios=tuple(
                Scenario.from_dict(require_mapping(item, "dashboard.recipe.scenario"))
                for item in require_list(
                    data["scenarios"], "dashboard.recipe.scenarios"
                )
            ),
            precisions=tuple(
                Precision.from_dict(require_mapping(item, "dashboard.recipe.precision"))
                for item in require_list(
                    data["precisions"], "dashboard.recipe.precisions"
                )
            ),
            search_space=SearchSpace.from_dict(
                require_mapping(data["search_space"], "dashboard.recipe.search_space")
            ),
            tasks=TaskSelection.from_dict(
                require_mapping(data["tasks"], "dashboard.recipe.tasks")
            ),
            schedule=TriggerSchedule.from_dict(
                require_mapping(data["schedule"], "dashboard.recipe.schedule")
            ),
            policy=ExecutionPolicy.from_dict(
                require_mapping(data["policy"], "dashboard.recipe.policy")
            ),
        )


@dataclass(frozen=True, slots=True)
class ExpandedCase:
    case_id: str
    recipe_id: str
    scenario_id: str
    precision_id: str
    model: ModelIdentity
    platform: PlatformCapability
    framework: FrameworkIdentity
    perfdb_release_id: str
    deployment: str
    runtime: StaticRuntimeConfig | DisaggRuntimeConfig
    model_config: str | None = None

    def __post_init__(self) -> None:
        _require_model_config(self.model_config)
        require_id(self.case_id, "dashboard.case.id")
        require_id(self.recipe_id, "dashboard.case.recipe_id")
        require_id(self.scenario_id, "dashboard.case.scenario_id")
        require_id(self.precision_id, "dashboard.case.precision_id")
        require_id(self.perfdb_release_id, "dashboard.case.perfdb_release_id")
        require_enum(self.deployment, DEPLOYMENTS, "dashboard.case.deployment")
        expected_type = (
            StaticRuntimeConfig if self.deployment == "static" else DisaggRuntimeConfig
        )
        if not isinstance(self.runtime, expected_type):
            raise SchemaValidationError(
                f"dashboard case {self.deployment} runtime type is invalid"
            )
        if self.required_gpu_count > self.platform.gpu_count:
            raise SchemaValidationError(
                f"prediction case requires {self.required_gpu_count} GPUs but "
                f"platform.gpu_count is {self.platform.gpu_count}; "
                "keep platform.gpu_count and TP/PP placement consistent"
            )

    @property
    def required_gpu_count(self) -> int:
        if isinstance(self.runtime, StaticRuntimeConfig):
            return self.runtime.resolved_layout().gpu_count
        return (
            self.runtime.prefill_num_workers
            * self.runtime.resolved_prefill_layout().gpu_count
            + self.runtime.decode_num_workers
            * self.runtime.resolved_decode_layout().gpu_count
        )

    def identity_dict(self) -> dict[str, Any]:
        return {
            "recipe_id": self.recipe_id,
            "scenario_id": self.scenario_id,
            "precision_id": self.precision_id,
            "model": self.model.to_dict(),
            **(
                {"model_config": self.model_config}
                if self.model_config is not None
                else {}
            ),
            "platform": self.platform.to_dict(),
            "framework": self.framework.to_dict(),
            "perfdb_release_id": self.perfdb_release_id,
            "deployment": self.deployment,
            "runtime": self.runtime.to_dict(),
        }

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.case_id, **self.identity_dict()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ExpandedCase":
        require_exact_fields(
            data,
            contract="dashboard.case",
            required={
                "id",
                "recipe_id",
                "scenario_id",
                "precision_id",
                "model",
                "platform",
                "framework",
                "perfdb_release_id",
                "deployment",
                "runtime",
            },
            optional={"model_config"},
        )
        deployment = require_enum(
            data["deployment"], DEPLOYMENTS, "dashboard.case.deployment"
        )
        runtime = runtime_config_from_dict(
            require_mapping(data["runtime"], "dashboard.case.runtime")
        )
        if deployment == "static" and not isinstance(runtime, StaticRuntimeConfig):
            raise SchemaValidationError("static dashboard case requires static runtime")
        if deployment == "disagg" and not isinstance(runtime, DisaggRuntimeConfig):
            raise SchemaValidationError("disagg dashboard case requires disagg runtime")
        return cls(
            case_id=require_id(data["id"], "dashboard.case.id"),
            recipe_id=require_id(data["recipe_id"], "dashboard.case.recipe_id"),
            scenario_id=require_id(data["scenario_id"], "dashboard.case.scenario_id"),
            precision_id=require_id(
                data["precision_id"], "dashboard.case.precision_id"
            ),
            model=ModelIdentity.from_dict(
                require_mapping(data["model"], "dashboard.case.model")
            ),
            model_config=data.get("model_config"),
            platform=PlatformCapability.from_dict(
                require_mapping(data["platform"], "dashboard.case.platform")
            ),
            framework=FrameworkIdentity.from_dict(
                require_mapping(data["framework"], "dashboard.case.framework")
            ),
            perfdb_release_id=require_id(
                data["perfdb_release_id"],
                "dashboard.case.perfdb_release_id",
            ),
            deployment=deployment,
            runtime=runtime,
        )


@dataclass(frozen=True, slots=True)
class ExpandedCaseSet:
    recipe_id: str
    cases: tuple[ExpandedCase, ...]

    def __post_init__(self) -> None:
        require_id(self.recipe_id, "dashboard.expanded_cases.recipe_id")
        case_ids = tuple(item.case_id for item in self.cases)
        require_unique(case_ids, "dashboard.expanded_cases case IDs")
        if any(item.recipe_id != self.recipe_id for item in self.cases):
            raise SchemaValidationError(
                "expanded case recipe IDs do not match their case set"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": DASHBOARD_EXPANDED_CASES_SCHEMA_VERSION,
            "recipe_id": self.recipe_id,
            "cases": [
                item.to_dict()
                for item in sorted(self.cases, key=lambda value: value.case_id)
            ],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ExpandedCaseSet":
        require_schema_version(
            data,
            contract="dashboard.expanded_cases",
            expected=DASHBOARD_EXPANDED_CASES_SCHEMA_VERSION,
        )
        require_exact_fields(
            data,
            contract="dashboard.expanded_cases",
            required={
                "schema_version",
                "recipe_id",
                "cases",
            },
        )
        cases = tuple(
            ExpandedCase.from_dict(
                require_mapping(item, "dashboard.expanded_cases.case")
            )
            for item in require_list(data["cases"], "dashboard.expanded_cases.cases")
        )
        return cls(
            recipe_id=require_id(
                data["recipe_id"], "dashboard.expanded_cases.recipe_id"
            ),
            cases=cases,
        )


def _numbering_order(values: Sequence[Any]) -> list[Any]:
    """Order one search dimension for case numbering: numbers, then names, then ``None``.

    Example:
        ``_numbering_order([1, 16, 2, None])`` -> ``[1, 2, 16, None]``
    """
    return sorted(
        values,
        key=lambda value: (
            value is None,
            isinstance(value, str),
            0 if value is None else value,
        ),
    )


def _search_points(dimensions: Mapping[str, Sequence[Any]]) -> Iterator[dict[str, Any]]:
    return grid_points({k: _numbering_order(v) for k, v in dimensions.items()})


def _make_case(
    recipe: BenchmarkRecipe,
    index: int,
    scenario: Scenario,
    precision: Precision,
    deployment: str,
    runtime: StaticRuntimeConfig | DisaggRuntimeConfig,
) -> ExpandedCase:
    return ExpandedCase(
        case_id=f"case-{index:06d}",
        recipe_id=recipe.recipe_id,
        scenario_id=scenario.scenario_id,
        precision_id=precision.precision_id,
        model=recipe.model,
        model_config=recipe.model_config,
        platform=recipe.platform,
        framework=recipe.framework,
        perfdb_release_id=recipe.perfdb_release_id,
        deployment=deployment,
        runtime=runtime,
    )


def _expand_static(
    recipe: BenchmarkRecipe,
    scenario: Scenario,
    precision: Precision,
) -> list[StaticRuntimeConfig]:
    space = recipe.search_space.static
    if space is None:
        return []
    runtimes: list[StaticRuntimeConfig] = []
    for expanded in _search_points(space.to_dict()):
        prefix_len = expanded.get("prefix_len", 0)
        if prefix_len >= scenario.isl:
            raise SchemaValidationError(
                "dashboard.search_space.static.prefix_len must be less than "
                f"scenario isl ({scenario.scenario_id} isl={scenario.isl}, "
                f"prefix_len={prefix_len})"
            )
        runtimes.append(
            StaticRuntimeConfig(
                isl=scenario.isl,
                osl=scenario.osl,
                attn_dtype=precision.attn_dtype,
                kv_cache_dtype=precision.kv_cache_dtype,
                _legacy_execution="exec_mode" in expanded,
                **expanded,
            )
        )
    return runtimes


def _expand_disagg(
    recipe: BenchmarkRecipe,
    scenario: Scenario,
    precision: Precision,
) -> list[DisaggRuntimeConfig]:
    space = recipe.search_space.disagg
    if space is None:
        return []
    runtimes: list[DisaggRuntimeConfig] = []
    for expanded in _search_points(space.to_dict()):
        runtimes.append(
            DisaggRuntimeConfig(
                isl=scenario.isl,
                osl=scenario.osl,
                attn_dtype=precision.attn_dtype,
                kv_cache_dtype=precision.kv_cache_dtype,
                _legacy_execution="exec_mode" in expanded,
                **expanded,
            )
        )
    return runtimes


def expand_recipe(recipe: BenchmarkRecipe) -> ExpandedCaseSet:
    """Expand one recipe into a duplicate-free case set, numbered in expansion order.

    Scenarios and precisions are taken by ID, static points before disaggregated ones,
    and search dimensions vary from the last one first.

    Example:
        Scenarios ``1k-1k`` and ``2k-1k`` with static ``batch_size: [1, 2]``
        -> ``case-000000`` (1k-1k, batch 1), ``case-000001`` (1k-1k, batch 2),
        ``case-000002`` (2k-1k, batch 1), ``case-000003`` (2k-1k, batch 2)
    """
    cases: list[ExpandedCase] = []
    for scenario in sorted(recipe.scenarios, key=lambda value: value.scenario_id):
        for precision in sorted(
            recipe.precisions, key=lambda value: value.precision_id
        ):
            for deployment, runtimes in (
                ("static", _expand_static(recipe, scenario, precision)),
                ("disagg", _expand_disagg(recipe, scenario, precision)),
            ):
                for runtime in runtimes:
                    cases.append(
                        _make_case(
                            recipe, len(cases), scenario, precision, deployment, runtime
                        )
                    )
    if not cases:
        raise SchemaValidationError("dashboard recipe expanded to zero cases")
    require_unique(
        [json.dumps(item.identity_dict(), sort_keys=True) for item in cases],
        "dashboard.expanded_cases cases",
    )
    return ExpandedCaseSet(
        recipe_id=recipe.recipe_id,
        cases=tuple(cases),
    )


def load_benchmark_recipe(path: str | Path) -> BenchmarkRecipe:
    source = Path(path)
    payload = load_document(source)
    return BenchmarkRecipe.from_dict(
        require_mapping(payload, f"dashboard recipe {source}")
    )
