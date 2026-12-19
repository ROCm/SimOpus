"""Keep the Dashboard case indexes in sync with the native prediction inputs."""

from collections import Counter
import csv
from pathlib import Path

from simopus import sdk
from simopus.cli.simulator.configuration import server_configuration
from simopus.cli.simulator.runtime import fixed_length
from simopus.utils.config_io import load_config_mapping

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


def test_simulator_index_pairs_server_and_workload_for_each_case():
    with (DASHBOARD / "simulator/cases.csv").open(encoding="utf-8") as index:
        rows = list(csv.DictReader(index))
    assert Counter(r["suite"] for r in rows) == {"fixed": 162, "agentx": 9}
    assert len({r["case_id"] for r in rows}) == len(rows)
    for key, count in (("server_config", 145), ("workload_config", 117)):
        paths = {DASHBOARD / row[key] for row in rows}
        assert len(paths) == len({p.read_bytes() for p in paths}) == count
    assert {
        DASHBOARD / row[key]
        for row in rows
        for key in ("server_config", "workload_config")
    } == set((DASHBOARD / "simulator").rglob("*.yaml"))
    for row in rows:
        server = DASHBOARD / row["server_config"]
        workload = DASHBOARD / row["workload_config"]
        args, simulation, _ = server_configuration(server)
        scheduler = simulation["scheduler"]
        predictor = simulation["predictor"]
        assert scheduler["tp_size"] == int(row["tp"])
        assert scheduler["backend_version"] == row["sglang"]
        if row["suite"] == "fixed":
            assert row["sglang"] == "0.5.22"
            fixed = fixed_length.load(workload)
            for key in ("isl", "osl", "prefix_len", "concurrency"):
                assert fixed[key] == int(row[key])
            assert fixed["isl"] == fixed["prefix_len"] + int(row["extend_len"])
            assert args.get("disable_radix_cache", False) == (fixed["prefix_len"] == 0)
            assert predictor["mean_acceptance"] == float(row["mean_acceptance"])
        else:
            assert row["sglang"] == "0.5.21"
            assert predictor["progress_kind"] == "source_golden351"
            document = load_config_mapping(workload, label="AgentX workload")
            assert document["benchmark_id"] == row["benchmark_id"]
            [phase] = document["benchmark"]["phases"]
            assert phase["concurrency"] == int(row["concurrency"])
            assert phase["duration"] == int(row["duration_seconds"]) == 3600
