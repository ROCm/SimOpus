"""Resolve a single server or a grid of server and workload configurations."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from simopus.cli.simulator.runtime import fixed_length
from simopus.utils.config_io import axis_values, grid_points, load_config_mapping


MAX_CASES = 10_000


def server_configuration(path: Path) -> tuple[dict, dict, dict]:
    path = path.resolve(strict=True)
    return parse_server(
        load_config_mapping(path, label="server configuration"), path.parent
    )


def parse_server(document: dict, base: Path) -> tuple[dict, dict, dict]:
    """Keep native SGLang arguments and Simulator cost configuration separate.

    Return ``server_args``, ``simulation`` and ``env``, the environment variables the
    server process starts with. Topology is authored once in ``simulation.scheduler``.
    SGLang's CPU bootstrap uses one physical worker; the Simulator models this topology.
    """
    required = {"server_args", "simulation"}
    if not required <= set(document) <= required | {"env"}:
        raise ValueError(
            "server configuration requires server_args and simulation, and may add env"
        )
    env = document.get("env", {})
    if not isinstance(env, dict) or not all(
        isinstance(name, str) and isinstance(value, str) for name, value in env.items()
    ):
        raise ValueError("env must map variable names to strings")
    server, simulation = (
        deepcopy(document["server_args"]),
        deepcopy(document["simulation"]),
    )
    if not isinstance(server, dict) or not isinstance(simulation, dict):
        raise ValueError("server_args and simulation must be mappings")
    if not isinstance(server.get("model_path"), str) or not server["model_path"]:
        raise ValueError("server_args.model_path must be a nonempty string")
    topology = {"tp_size", "ep_size", "dp_size", "pp_size", "attn_cp_size", "dcp_size"}
    duplicate = sorted(server.keys() & topology)
    if duplicate:
        raise ValueError(
            "set modeled topology in simulation.scheduler: " + ", ".join(duplicate)
        )
    predictor = simulation.get("predictor", {})
    if not isinstance(predictor, dict) or predictor.get("name") != "simopus":
        raise ValueError("simulation.predictor.name must be simopus")
    if predictor.get("progress_kind") == "given_mean_acceptance":
        # The pinned SGLang Simulator requires DSpark draft Q5 and target Q6.
        # GivenMeanDSparkProgress accepts 1 through 6 tokens per step.
        mean = predictor.get("mean_acceptance")
        if type(mean) not in (int, float) or not 1 <= mean <= 6:
            raise ValueError("mean_acceptance must be a number from 1 to 6")
    # The file the Simulator reads, relative to this configuration.
    evidence = predictor.get("native_cost_evidence_path")
    if evidence is not None and not isinstance(evidence, str):
        raise ValueError(
            "simulation.predictor.native_cost_evidence_path must be a string"
        )
    if evidence:
        predictor["native_cost_evidence_path"] = str(_path(base, evidence))
    for key in ("model_path", "tokenizer_path", "chat_template"):
        value = server.get(key)
        if isinstance(value, str) and (base / value).exists():
            server[key] = str((base / value).resolve())
    # Parse finite, JSON-compatible native inputs before launching children.
    json.dumps(simulation, allow_nan=False)
    return server, simulation, dict(env)


def _path(base: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return (base / path).resolve() if not path.is_absolute() else path


@dataclass
class Case:
    case_id: str
    parameters: dict
    server: dict
    workload: dict
    settings: tuple[dict, dict, dict]
    is_fixed: bool


def _rows(group: dict) -> tuple[list[dict], bool]:
    """Return the linked rows and whether the group uses named variants."""
    if not isinstance(group, dict) or not group:
        raise ValueError("each grid group must be a nonempty mapping")
    # Named rows are mappings, even if their names are "start" and "stop".
    # Leave scalar range bounds on a column named "variants" to axis_values.
    variants = group.get("variants")
    if isinstance(variants, dict) and all(
        isinstance(row, dict) for row in variants.values()
    ):
        base, names = group.get("base", {}), group.get("select", list(variants))
        if group.keys() - {"base", "variants", "select"} or not isinstance(base, dict):
            raise ValueError("a variant group takes base, variants and optional select")
        if (
            not isinstance(names, list)
            or not names
            or not all(isinstance(n, str) and n in variants for n in names)
        ):
            raise ValueError("select needs a nonempty list of known variant names")
        if not all(variants):
            raise ValueError("variant names must be nonempty")
        if len(names) > MAX_CASES:
            raise ValueError(f"Simulator grid exceeds maximum of {MAX_CASES} cases")
        rows = {n: base | row for n, row in variants.items()}
        keys = rows[names[0]].keys()
        if not keys or any(row.keys() != keys for row in rows.values()):
            raise ValueError("variants have inconsistent parameters")
        return [rows[name] for name in names], True

    columns = [axis_values(k, v) for k, v in group.items()]
    if not all(isinstance(c, list) and c for c in columns):
        raise ValueError("grid columns need a nonempty list or integer range")
    lengths = {len(c) for c in columns}
    if len(lengths) != 1:
        raise ValueError("columns in a grid group must have equal length")
    if len(columns[0]) > MAX_CASES:
        raise ValueError(f"Simulator grid exceeds maximum of {MAX_CASES} cases")
    return [dict(zip(group, values)) for values in zip(*columns)], False


def _calibration(name: str, table: dict, axes: set[str]) -> Callable[[dict], Any]:
    """Resolve a measured value by its coordinates, independent of selection order."""
    fields = ("rows", "columns", "header", "data")
    if set(table) != set(fields) or not all(
        isinstance(v, list) and v for v in table.values()
    ):
        raise ValueError(f"{name} needs nonempty rows, columns, header and data")
    rows, cols, header, data = (table[k] for k in fields)
    keys = rows + cols
    if not all(isinstance(k, str) and k in axes for k in keys) or len(keys) != len(
        set(keys)
    ):
        raise ValueError(f"invalid calibration axes for {name}")
    if not all(isinstance(h, list) and len(h) == len(cols) for h in header):
        raise ValueError(f"invalid column coordinates for {name}")
    if len(data) * len(header) > MAX_CASES:
        raise ValueError(f"too many calibration cells for {name}")
    lookup = {}
    for row in data:
        if not isinstance(row, list) or len(row) != len(rows) + len(header):
            raise ValueError(f"invalid row width for {name}")
        for col, value in zip(header, row[len(rows) :]):
            key = json.dumps(row[: len(rows)] + col, sort_keys=True)
            if key in lookup:
                raise ValueError(f"duplicate {name} calibration for {key}")
            lookup[key] = value

    def resolve(params: dict) -> Any:
        key = json.dumps([params[k] for k in keys], sort_keys=True)
        if lookup.get(key) is None:
            raise ValueError(f"missing {name} calibration for {keys} = {key}")
        return lookup[key]

    return resolve


def _bind(value: Any, params: dict, used: set[str]) -> Any:
    if isinstance(value, list):
        return [_bind(item, params, used) for item in value]
    if not isinstance(value, dict):
        return value
    if value.keys() == {"param"}:
        name = value["param"]
        if not isinstance(name, str) or name not in params:
            raise ValueError(f"unknown Simulator parameter {name!r}")
        used.add(name)
        return params[name]
    result = {}
    for k, item in value.items():
        bound = _bind(item, params, used)
        # Only a null parameter omits a key. Literal nulls pass through.
        if bound is not None or item is None:
            result[k] = bound
    return result


def expand_recipe(path: Path) -> list[Case]:
    """Read a study once and validate every case before starting any process."""
    doc = load_config_mapping(path, label="Simulator recipe")
    try:
        json.dumps(doc, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Simulator recipes require finite JSON-compatible values"
        ) from error
    required = {"server", "workload", "grid"}
    if not required <= doc.keys() <= required | {"per_case"}:
        raise ValueError("expected server, workload, grid and optional per_case")
    grid, extra = doc["grid"], doc.get("per_case", {})
    if isinstance(grid, dict):
        grid = [{name: values} for name, values in grid.items()]
    if not isinstance(grid, list) or not grid or not isinstance(extra, dict):
        raise ValueError(
            "grid must be a nonempty mapping or list of groups and per_case a mapping"
        )
    if not all(isinstance(doc[k], dict) and doc[k] for k in ("server", "workload")):
        raise ValueError("server and workload must be nonempty mappings")
    axes: set[str] = set()
    groups = []
    count = 1
    named = False
    for group in grid:
        rows, is_named = _rows(group)
        named |= is_named
        if (axes | extra.keys()) & rows[0].keys():
            raise ValueError(
                "parameter names must be unique across grid groups and per_case"
            )
        axes.update(rows[0])
        count *= len(rows)
        if count > MAX_CASES:
            raise ValueError(f"Simulator grid exceeds maximum of {MAX_CASES} cases")
        groups.append(rows)

    tables = {}
    positional: dict[str, list] = {}
    for name, values in extra.items():
        if isinstance(values, dict):
            tables[name] = _calibration(name, values, axes)
        elif named:
            raise ValueError(
                f"named variants require a keyed table for per_case.{name}"
            )
        elif isinstance(values, list) and len(values) == count:
            positional[name] = values
        else:
            raise ValueError(f"per_case.{name} needs exactly {count} values")

    cases = []
    seen = set()
    for i, params in enumerate(grid_points(groups)):
        case_id = f"case-{i + 1:06d}"
        key = json.dumps(params, sort_keys=True)
        if key in seen:
            raise ValueError(f"duplicate grid combination at {case_id}")
        seen.add(key)
        used: set[str] = set()
        try:
            params.update({name: column[i] for name, column in positional.items()})
            params.update({name: resolve(params) for name, resolve in tables.items()})
            server = _bind(doc["server"], params, used)
            workload = _bind(doc["workload"], params, used)
            if params.keys() - used:
                raise ValueError(
                    f"unused Simulator parameters: {sorted(params.keys() - used)}"
                )
            if (
                not isinstance(server, dict)
                or not isinstance(workload, dict)
                or not workload
            ):
                raise ValueError("server and workload must be nonempty mappings")
            settings = parse_server(server, path.parent)
            fixed = fixed_length.parse(workload) is not None
            if fixed:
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
        cases.append(Case(case_id, params, server, workload, settings, fixed))
    return cases
