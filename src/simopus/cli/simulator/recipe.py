"""Expand a Simulator recipe into native server and workload inputs."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import json
from math import prod
from pathlib import Path

from simopus.cli.simulator.configuration import parse_server
from simopus.cli.simulator.runtime import fixed_length
from simopus.utils.config_io import load_config_mapping


@dataclass
class Case:
    case_id: str
    parameters: dict
    server: dict
    workload: dict
    settings: tuple[dict, dict, dict]
    is_fixed: bool


def _column(name: str, values: object) -> list | range:
    if isinstance(values, list) and values:
        return values
    if isinstance(values, dict) and {"start", "stop"} <= values.keys() <= {
        "start",
        "stop",
        "step",
    }:
        if all(type(value) is int for value in values.values()):
            start, stop, step = values["start"], values["stop"], values.get("step", 1)
            if step and (stop - start) * step > 0:
                return range(start, stop, step)
    raise ValueError(f"{name} needs a nonempty list or integer range (exclusive stop)")


def _bind(value, parameters: dict, used: set[str]):
    """Only an explicit parameter reference varies. Native sequences stay sequences."""
    if isinstance(value, list):
        return [_bind(item, parameters, used) for item in value]
    if not isinstance(value, dict):
        return value
    if set(value) == {"param"}:
        name = value["param"]
        if not isinstance(name, str) or name not in parameters:
            raise ValueError(f"unknown Simulator parameter {name!r}")
        used.add(name)
        return parameters[name]
    result = {}
    for key, item in value.items():
        bound = _bind(item, parameters, used)
        # A null choice omits an optional argument. Literal nulls pass through.
        if bound is None and isinstance(item, dict) and set(item) == {"param"}:
            continue
        result[key] = bound
    return result


def expand_recipe(path: Path) -> list[Case]:
    document = load_config_mapping(path, label="Simulator recipe")
    try:
        json.dumps(document, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Simulator recipes require finite JSON-compatible values"
        ) from error
    required = {"server", "workload", "grid"}
    if not required <= document.keys() <= required | {"per_case"}:
        raise ValueError(
            "a Simulator recipe needs server, workload, grid and optional per_case"
        )
    grid, per_case = document["grid"], document.get("per_case", {})
    if not isinstance(grid, list) or not grid or not isinstance(per_case, dict):
        raise ValueError(
            "grid must be a nonempty list of groups and per_case a mapping"
        )
    if not all(isinstance(document[key], dict) for key in ("server", "workload")):
        raise ValueError("server and workload must be mappings")
    groups = []
    names = set(per_case)
    for group in grid:
        if not isinstance(group, dict) or not group:
            raise ValueError("each grid group must be a nonempty mapping")
        if names.intersection(group):
            raise ValueError(
                "parameter names must be unique across grid groups and per_case"
            )
        names.update(group)
        columns = {name: _column(name, values) for name, values in group.items()}
        try:
            lengths = {len(values) for values in columns.values()}
        except OverflowError as error:
            raise ValueError("Simulator grid range is too large") from error
        if len(lengths) != 1:
            raise ValueError(
                f"columns in a grid group must have equal length: {list(group)}"
            )
        groups.append(columns)

    sizes = [len(next(iter(group.values()))) for group in groups]
    count = prod(sizes)
    if count > 10_000:
        raise ValueError(f"Simulator grid has {count} cases, maximum 10000")
    for name, values in per_case.items():
        if not isinstance(values, list) or len(values) != count:
            raise ValueError(f"per_case.{name} needs exactly {count} values")

    cases = []
    seen = set()
    for index, indices in enumerate(product(*(range(size) for size in sizes))):
        parameters = {
            name: column[row]
            for group, row in zip(groups, indices)
            for name, column in group.items()
        }
        key = json.dumps(parameters, sort_keys=True, allow_nan=False)
        if key in seen:
            raise ValueError(f"duplicate grid combination at case {index + 1}")
        seen.add(key)
        parameters.update({name: column[index] for name, column in per_case.items()})
        used: set[str] = set()
        server = _bind(document["server"], parameters, used)
        workload = _bind(document["workload"], parameters, used)
        if names - used:
            raise ValueError(f"unused Simulator parameters: {sorted(names - used)}")
        case_id = f"case-{index + 1:06d}"
        if (
            not isinstance(server, dict)
            or not isinstance(workload, dict)
            or not workload
        ):
            raise ValueError(
                f"{case_id}: server and workload must be nonempty mappings"
            )
        try:
            settings = parse_server(server, path.parent)
            is_fixed = fixed_length.parse(workload) is not None
            if is_fixed:
                platform = settings[1].get("platform")
                devices = (
                    platform.get("num_device_per_node")
                    if isinstance(platform, dict)
                    else None
                )
                if type(devices) is not int or devices < 1:
                    raise ValueError(
                        "fixed_length needs a positive integer simulation.platform.num_device_per_node"
                    )
        except ValueError as error:
            raise ValueError(f"{case_id}: {error}") from error
        cases.append(Case(case_id, parameters, server, workload, settings, is_fixed))
    return cases
