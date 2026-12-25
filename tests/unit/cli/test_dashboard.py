"""Keep the Dashboard case indexes in sync with the native prediction inputs."""

from collections import Counter
import csv
from pathlib import Path

import pytest
import yaml

from simopus import sdk
from simopus.sdk.estimator.batch import build_prediction_release
from simopus.cli.simulator.configuration import expand_recipe

DASHBOARD = Path(__file__).resolve().parents[3] / ".github/config"


def test_estimator_index_covers_every_expanded_case():
    cases = {
        (path.relative_to(DASHBOARD).as_posix(), case.case_id): case
        for path in (DASHBOARD / "estimator").glob("*.yaml")
        for case in sdk.expand_recipe(sdk.load_benchmark_recipe(path)).cases
    }
    assert len(cases) == 136
    with (DASHBOARD / "estimator/cases.csv").open(encoding="utf-8") as index:
        for row in csv.DictReader(index):
            case = cases.pop((row["recipe"], row["case_id"]))
            assert case.recipe_id == row["recipe_id"]
            assert case.framework.version == row["sglang"]
            assert case.model.model_id == row["model"]
            assert case.scenario_id == row["scenario"]
            for key in (
                "isl",
                "osl",
                "batch_size",
                "prefill_batch_size",
                "decode_batch_size",
            ):
                assert str(getattr(case.runtime, key, "")) == row[key]
    assert not cases


def test_estimator_ranges_keep_numbering_and_check_case_limit_before_expansion(
    tmp_path,
):
    source = DASHBOARD / "estimator/glm52-mxfp4-short.yaml"
    data = yaml.safe_load(source.read_bytes())
    grid = data["search_space"]["static"]
    grid["batch_size"] = [3, 1, 2]
    grid["prefix_len"] = [0, 1]
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(data))
    expected = sdk.expand_recipe(sdk.load_benchmark_recipe(path))
    grid["batch_size"] = {"start": 3, "stop": 0, "step": -1}
    grid["prefix_len"] = {"start": 0, "stop": 2}
    path.write_text(yaml.safe_dump(data))
    assert sdk.expand_recipe(sdk.load_benchmark_recipe(path)) == expected

    # A prefix outside the scenario would fail if cases were built first.
    grid["prefix_len"] = {"start": 0, "stop": 1024}
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="exceeding max_cases=1"):
        build_prediction_release(
            path,
            tmp_path,
            tmp_path,
            release_id="example",
            created_at="2026-12-01T00:00:00Z",
            simopus_commit=None,
            perfdb_commit=None,
            max_cases=1,
        )


def test_simulator_index_covers_every_expanded_case():
    cases = {
        (path.relative_to(DASHBOARD).as_posix(), case.case_id): case
        for path in (DASHBOARD / "simulator").glob("*.yaml")
        for case in expand_recipe(path)
    }
    with (DASHBOARD / "simulator/cases.csv").open(encoding="utf-8") as index:
        rows = list(csv.DictReader(index))
    assert Counter(r["suite"] for r in rows) == {"fixed": 162, "agentx": 9}
    assert len({r["case_id"] for r in rows}) == len(rows)
    for row in rows:
        case = cases.pop((row["recipe"], row["run_directory"]))
        args, simulation, _ = case.settings
        scheduler = simulation["scheduler"]
        predictor = simulation["predictor"]
        assert scheduler["tp_size"] == int(row["tp"])
        assert scheduler["backend_version"] == row["sglang"]
        if row["suite"] == "fixed":
            assert row["sglang"] == "0.5.22"
            fixed = case.workload["fixed_length"]
            for key in ("isl", "osl", "prefix_len", "concurrency"):
                assert fixed[key] == int(row[key])
            assert fixed["isl"] == fixed["prefix_len"] + int(row["extend_len"])
            assert args.get("disable_radix_cache", False) == (fixed["prefix_len"] == 0)
            assert predictor["mean_acceptance"] == float(row["mean_acceptance"])
        else:
            assert row["sglang"] == "0.5.21"
            assert predictor["progress_kind"] == "source_golden351"
            document = case.workload
            assert document["benchmark_id"] == row["benchmark_id"]
            [phase] = document["benchmark"]["phases"]
            assert row["case_id"] == f"tp{scheduler['tp_size']}_c{phase['concurrency']}"
            assert phase["concurrency"] == int(row["concurrency"])
            assert phase["duration"] == int(row["duration_seconds"]) == 3600
    assert not cases
