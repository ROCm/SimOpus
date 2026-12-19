"""Versioned public-contract helpers shared by the SDK, tools, and collector."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, get_args

UMD_MODEL_SCHEMA_VERSION = 2
UMD_EXPRESSION_SCHEMA_VERSION = 1
UMD_COMPOSITION_SCHEMA_VERSION = 1
RUNTIME_SCHEMA_VERSION = 1
COLLECT_PLAN_SCHEMA_VERSION = 2

ExecMode = Literal["eager", "cuda_graph"]
KvCacheDtype = Literal["bfloat16", "fp8"]
TargetAttentionVariant = Literal["candidate_filtered", "candidate_unfiltered"]
COLLECTION_GRID_CHOICES: Mapping[str, tuple[str, ...]] = {
    "exec_mode": get_args(ExecMode),
    "kv_cache_dtype": get_args(KvCacheDtype),
    "target_attention_variant": get_args(TargetAttentionVariant),
}
COLLECTION_GRID_AXES = frozenset(
    {
        "B",
        "S",
        "E",
        "P",
        "G",
        "tp",
        "attention_dp_size",
        "ep",
        *COLLECTION_GRID_CHOICES,
    }
)

ERROR_SCHEMA_VERSION = 1
TRACE_SCHEMA_VERSION = 4
PREDICTION_RESULT_SCHEMA_VERSION = 2
SUPPORT_MATRIX_SCHEMA_VERSION = 4
RUN_IDENTITY_SCHEMA_VERSION = 2
MEMORY_CALIBRATION_SCHEMA_VERSION = 1

# Dashboard exposes one current product contract, not a family of versioned APIs. These values are
# persisted-format discriminators used by the shared strict loader; changing one replaces the
# accepted shape and does not introduce a compatibility branch. See docs/developer/reference/schemas.md.
DASHBOARD_BENCHMARK_RECIPE_SCHEMA_VERSION = 1
DASHBOARD_COMPARISON_CONTRACT_SCHEMA_VERSION = 1
DASHBOARD_EXPANDED_CASES_SCHEMA_VERSION = 1
DASHBOARD_PREDICTION_RUN_SCHEMA_VERSION = 2
DASHBOARD_REAL_RUN_SCHEMA_VERSION = 2
DASHBOARD_METRICS_SCHEMA_VERSION = 1
DASHBOARD_PERFORMANCE_POINT_SCHEMA_VERSION = 1
DASHBOARD_PREDICTION_EVIDENCE_SCHEMA_VERSION = 1
DASHBOARD_REAL_RUN_EVIDENCE_SCHEMA_VERSION = 1
DASHBOARD_SNAPSHOT_SCHEMA_VERSION = 2
DASHBOARD_REAL_RUN_SNAPSHOT_SCHEMA_VERSION = 1
DASHBOARD_COMPARISON_SCHEMA_VERSION = 1
DASHBOARD_LATEST_POINTER_SCHEMA_VERSION = 1
DASHBOARD_WORKFLOW_PLAN_SCHEMA_VERSION = 1

PREDICTION_RESULT_SOURCES = frozenset({"silicon", "empirical", "sol", "mixed"})
PREDICTION_QUERY_RESOLUTIONS = frozenset(
    {
        "exact",
        "interpolated",
        "extrapolated",
        "nearest",
        "sol",
        "fallback",
        "delegated",
    }
)
PREDICTION_QUERY_ROLES = frozenset({"leaf", "aggregate"})

SCHEMA_REGISTRY: Mapping[str, int] = {
    "umd.model": UMD_MODEL_SCHEMA_VERSION,
    "umd.expression": UMD_EXPRESSION_SCHEMA_VERSION,
    "umd.composition": UMD_COMPOSITION_SCHEMA_VERSION,
    "runtime": RUNTIME_SCHEMA_VERSION,
    "collect_plan": COLLECT_PLAN_SCHEMA_VERSION,
    "error": ERROR_SCHEMA_VERSION,
    "trace": TRACE_SCHEMA_VERSION,
    "prediction_result": PREDICTION_RESULT_SCHEMA_VERSION,
    "support_matrix": SUPPORT_MATRIX_SCHEMA_VERSION,
    "run_identity": RUN_IDENTITY_SCHEMA_VERSION,
    "memory_calibration": MEMORY_CALIBRATION_SCHEMA_VERSION,
    "dashboard.benchmark_recipe": DASHBOARD_BENCHMARK_RECIPE_SCHEMA_VERSION,
    "dashboard.comparison_contract": DASHBOARD_COMPARISON_CONTRACT_SCHEMA_VERSION,
    "dashboard.expanded_cases": DASHBOARD_EXPANDED_CASES_SCHEMA_VERSION,
    "dashboard.prediction_run": DASHBOARD_PREDICTION_RUN_SCHEMA_VERSION,
    "dashboard.real_run": DASHBOARD_REAL_RUN_SCHEMA_VERSION,
    "dashboard.metrics": DASHBOARD_METRICS_SCHEMA_VERSION,
    "dashboard.performance_point": DASHBOARD_PERFORMANCE_POINT_SCHEMA_VERSION,
    "dashboard.prediction_evidence": DASHBOARD_PREDICTION_EVIDENCE_SCHEMA_VERSION,
    "dashboard.real_run_evidence": DASHBOARD_REAL_RUN_EVIDENCE_SCHEMA_VERSION,
    "dashboard.snapshot": DASHBOARD_SNAPSHOT_SCHEMA_VERSION,
    "dashboard.real_run_snapshot": DASHBOARD_REAL_RUN_SNAPSHOT_SCHEMA_VERSION,
    "dashboard.comparison": DASHBOARD_COMPARISON_SCHEMA_VERSION,
    "dashboard.latest_pointer": DASHBOARD_LATEST_POINTER_SCHEMA_VERSION,
    "dashboard.workflow_plan": DASHBOARD_WORKFLOW_PLAN_SCHEMA_VERSION,
}


@dataclass(frozen=True, slots=True)
class ErrorPayload:
    """Stable machine-readable representation of an SimOpus failure."""

    code: str
    message: str
    details: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": ERROR_SCHEMA_VERSION,
            "code": self.code,
            "message": self.message,
            "details": dict(self.details),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ErrorPayload:
        require_schema_version(
            data,
            contract="error",
            expected=ERROR_SCHEMA_VERSION,
        )
        require_exact_fields(
            data,
            contract="error",
            required={"schema_version", "code", "message", "details"},
        )
        details = data["details"]
        if not isinstance(details, Mapping):
            raise SchemaValidationError(
                "error details must be a mapping",
                details={"contract": "error", "field": "details"},
            )
        return cls(
            code=require_string(data["code"], contract="error", field_name="code"),
            message=require_string(
                data["message"], contract="error", field_name="message"
            ),
            details=dict(details),
        )


class SimOpusError(Exception):
    """Base class for failures with a stable code and structured details."""

    code = "simopus_error"

    def __init__(
        self,
        message: str,
        *,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.details = dict(details or {})

    def to_payload(self) -> ErrorPayload:
        return ErrorPayload(
            code=self.code,
            message=str(self),
            details=self.details,
        )


class SchemaValidationError(SimOpusError, ValueError):
    """Raised when a versioned payload violates its declared schema."""

    code = "schema_validation_failed"


class SchemaVersionError(SchemaValidationError):
    """Raised when a payload has a missing or unsupported schema version."""

    code = "schema_version_unsupported"


class RuntimeValidationError(SimOpusError, ValueError):
    """Raised when a versioned runtime payload is invalid."""

    code = "runtime_validation_failed"


def require_schema_version(
    data: Mapping[str, Any] | Any,
    *,
    contract: str,
    expected: int,
    source: str | None = None,
) -> None:
    """Require an exact schema version; version changes are never guessed."""
    prefix = f"{source}: " if source else ""
    if not isinstance(data, Mapping):
        raise SchemaValidationError(
            f"{prefix}{contract} payload must be a mapping",
            details={"contract": contract, "source": source},
        )
    actual = data.get("schema_version")
    if type(actual) is not int or actual != expected:
        raise SchemaVersionError(
            f"{prefix}unsupported {contract} schema_version {actual!r}; "
            f"expected {expected}",
            details={
                "contract": contract,
                "source": source,
                "actual": actual,
                "expected": expected,
            },
        )


def require_exact_fields(
    data: Mapping[str, Any],
    *,
    contract: str,
    required: set[str],
    optional: set[str] | None = None,
) -> None:
    optional = optional or set()
    keys = set(data)
    missing = required - keys
    unknown = keys - required - optional
    if missing or unknown:
        raise SchemaValidationError(
            f"{contract} fields do not match schema: "
            f"missing={sorted(missing)}, unknown={sorted(unknown)}",
            details={
                "contract": contract,
                "missing": sorted(missing),
                "unknown": sorted(unknown),
            },
        )


def require_string(value: Any, *, contract: str, field_name: str) -> str:
    if not isinstance(value, str) or not value:
        raise SchemaValidationError(
            f"{contract}.{field_name} must be a non-empty string",
            details={"contract": contract, "field": field_name, "value": value},
        )
    return value


class UnsupportedWorkPointError(SimOpusError, ValueError):
    """A well-formed scan coordinate describes no realizable work."""

    code = "unsupported_work_point"


class UnsupportedParallelLayoutError(UnsupportedWorkPointError):
    """A well-formed scan point cannot realize its requested parallel layout."""
