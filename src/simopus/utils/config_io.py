"""Shared JSON/YAML decoding and ordered recipe grids."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from itertools import product
from math import prod
import json
from pathlib import Path
from typing import Any

import yaml

from simopus.schema import SchemaValidationError
from simopus.utils.files import read_bounded_regular_file


class _StrictLoader(yaml.SafeLoader):
    def compose_node(self, parent: Any, index: Any) -> Any:
        if self.check_event(yaml.AliasEvent):
            raise ValueError("configuration must not contain YAML aliases")
        return super().compose_node(parent, index)


def unique_pairs(pairs: list[tuple[Any, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if not isinstance(key, str):
            raise ValueError("configuration mapping keys must be strings")
        if key in result:
            raise ValueError(f"configuration contains duplicate field {key!r}")
        result[key] = value
    return result


def _yaml_mapping(loader: _StrictLoader, node: yaml.MappingNode) -> dict[str, Any]:
    return unique_pairs(
        [
            (loader.construct_object(key), loader.construct_object(value))
            for key, value in node.value
        ]
    )


def reject_constant(value: str) -> None:
    raise ValueError(f"configuration contains non-finite JSON value {value}")


def load_document(path: Path, *, text: str | None = None, strict: bool = False) -> Any:
    """Decode a document. The SDK also accepts JSON without a file extension."""
    if text is None:
        text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        return yaml.load(text, Loader=_StrictLoader if strict else yaml.SafeLoader)
    if strict:
        return json.loads(
            text, object_pairs_hook=unique_pairs, parse_constant=reject_constant
        )
    return json.loads(text)


def read_config_mapping(
    path: Path, *, label: str, max_bytes: int
) -> tuple[dict[str, Any], str]:
    """Validate and retain the same bounded input for execution and provenance."""
    raw = read_bounded_regular_file(path, max_bytes, label=label)
    if path.suffix.lower() not in {".json", ".yaml", ".yml"}:
        raise ValueError(f"{label} must use .json, .yaml, or .yml")
    try:
        text = raw.decode("utf-8")
        parsed = load_document(path, text=text, strict=True)
    except (UnicodeError, yaml.YAMLError, RecursionError) as exc:
        # The class and the place only: PyYAML's own text quotes the file.
        mark = getattr(exc, "problem_mark", None)
        place = (
            "" if mark is None else f": line {mark.line + 1} column {mark.column + 1}"
        )
        raise ValueError(f"invalid {label}: {type(exc).__name__}{place}") from exc
    if not isinstance(parsed, dict) or any(not isinstance(key, str) for key in parsed):
        raise ValueError(f"{label} must be a mapping with string keys")
    return parsed, text


def load_config_mapping(
    path: str | Path, *, label: str = "configuration", max_bytes: int = 1024 * 1024
) -> dict[str, Any]:
    """Read a bounded strict JSON/YAML mapping."""
    return read_config_mapping(Path(path), label=label, max_bytes=max_bytes)[0]


_StrictLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _yaml_mapping
)


MAX_RANGE_VALUES = 10_000


def axis_values(name: str, spec: Any) -> Any:
    """Expand a compact integer range. Existing lists keep their original semantics."""
    if not isinstance(spec, dict):
        return spec
    if (
        {"start", "stop"} <= spec.keys() <= {"start", "stop", "step"}
        and all(type(v) is int for v in spec.values())
        and spec.get("step", 1)
    ):
        span = range(spec["start"], spec["stop"], spec.get("step", 1))
        if span:
            # Slicing also works when len(span) would overflow.
            if span[MAX_RANGE_VALUES:]:
                raise SchemaValidationError(
                    f"{name} exceeds maximum of {MAX_RANGE_VALUES} range values"
                )
            return list(span)
    raise SchemaValidationError(
        f"{name} needs a nonempty list or integer range (exclusive stop)"
    )


def expand_ranges(grid: Mapping[str, Any]) -> Mapping[str, Any]:
    """Bound compact Cartesian grids before materializing points. Keep legacy lists."""
    if not any(isinstance(v, dict) for v in grid.values()):
        return grid
    axes = {k: axis_values(k, v) for k, v in grid.items()}
    if prod(len(v) for v in axes.values() if isinstance(v, list)) > MAX_RANGE_VALUES:
        raise SchemaValidationError(
            f"grid with ranges exceeds maximum of {MAX_RANGE_VALUES} combinations"
        )
    return axes


def grid_points(
    grid: Mapping[str, Sequence[Any]] | Sequence[Sequence[dict[str, Any]]],
) -> Iterator[dict[str, Any]]:
    """Cross independent axes or groups of linked rows, varying the last one first."""
    axes = grid.values() if isinstance(grid, Mapping) else grid
    for values in product(*axes):
        if isinstance(grid, Mapping):
            yield dict(zip(grid, values))
        else:
            yield {k: v for row in values for k, v in row.items()}
