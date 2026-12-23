"""Public Simulator grid behavior without an SGLang or Harness installation."""

from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3

import pytest

from simopus.cli import main
from simopus.cli.simulator.configuration import expand_recipe
from simopus.cli.simulator.runtime import session
from simopus.utils.config_io import load_config_mapping


@pytest.fixture
def recipe(tmp_path):
    (tmp_path / "model").mkdir()
    with sqlite3.connect(tmp_path / "perfdb.sqlite") as connection:
        connection.execute("CREATE TABLE test (id INTEGER)")
    connection.close()
    path = tmp_path / "study.yaml"
    path.write_text(
        """\
server:
  server_args: {model_path: ./model}
  simulation:
    platform: {num_device_per_node: {param: tp}}
    scheduler: {tp_size: {param: tp}}
    predictor: {name: simopus, model_id: example}
workload:
  fixed_length: {isl: {param: isl}, osl: 32, concurrency: {param: concurrency}}
grid:
  - isl: {start: 512, stop: 1536, step: 512}
  - tp: [2, 4]
    concurrency: [1, 8]
""",
        encoding="utf-8",
    )
    return path


def test_recipe_combines_groups_and_links_columns(recipe, capsys):
    assert main(["simulator", "--run", "--recipe", str(recipe), "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["case_count"] == 4
    assert [row["parameters"] for row in plan["cases"]] == [
        {"isl": isl, "tp": tp, "concurrency": concurrency}
        for isl in (512, 1024)
        for tp, concurrency in ((2, 1), (4, 8))
    ]


def test_mapping_grid_crosses_each_axis_in_declaration_order(recipe):
    recipe.write_text(recipe.read_text().replace("  - ", "    "))
    assert [case.parameters for case in expand_recipe(recipe)] == [
        {"isl": isl, "tp": tp, "concurrency": c}
        for isl in (512, 1024)
        for tp in (2, 4)
        for c in (1, 8)
    ]


@pytest.mark.parametrize(
    "variants",
    [{"start": 1, "stop": 3}, {"start": {"variants": 1}, "stop": {"variants": 2}}],
)
def test_variants_column_and_named_rows_can_both_use_start_and_stop(recipe, variants):
    document = load_config_mapping(recipe)
    document["workload"]["fixed_length"]["isl"] = {"param": "variants"}
    document["grid"][0] = {"variants": variants}
    cases = expand_recipe(_recipe(recipe.parent, document))
    assert [case.parameters["variants"] for case in cases] == [1, 1, 2, 2]


@pytest.mark.parametrize(
    ("old", "new", "error"),
    [
        ("step: 512", "step: 0", "integer range"),
        ("step: 512", "step: true", "integer range"),
        (
            "isl: {start: 512, stop: 1536, step: 512}",
            'variants: {start: "1", stop: 5}',
            "variants needs a nonempty list or integer range",
        ),
        ("stop: 1536", "stop: 99999999999999999999999999", "maximum"),
        ("[1, 8]", "[1]", "equal length"),
        ("[1, 8]", "[]", "nonempty"),
        ("param: isl", "param: missing", "unknown Simulator parameter"),
        ("[1, 8]", "[1, 0]", "case-000002"),
        ("num_device_per_node:", "wrong_key:", "num_device_per_node"),
        ("model_id: example", "native_cost_evidence_path: 3", "must be a string"),
        ("stop: 1536", "stop: 9999999", "maximum"),
        ("step: 512", "step: -1", "integer range"),
        (
            "[2, 4]\n    concurrency: [1, 8]",
            "[2, 2]\n    concurrency: [1, 1]",
            "duplicate",
        ),
        ("[1, 8]", "[1, 8]\nper_case: {mean: [1.5]}", "exactly 4"),
        ("tp: [2, 4]", "tp: [2, 4]\n    extra: [1, 2]", "unused"),
    ],
)
def test_invalid_grid_fails_before_start(recipe, capsys, old, new, error):
    recipe.write_text(recipe.read_text().replace(old, new), encoding="utf-8")
    output = recipe.parent / "results"
    assert (
        main(["simulator", "--run", "--recipe", str(recipe), "--out", str(output)]) == 1
    )
    assert error in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("mode", ["fixed", "harness", "single"])
def test_each_case_gets_a_new_server_and_resolved_workload(recipe, monkeypatch, mode):
    root = recipe.parent
    output = root / "results"
    events = []
    args = ["simulator", "--run", "--perfdb-dir", str(root), "--out", str(output)]
    if mode == "single":
        first = expand_recipe(recipe)[0]
        for key in ("server", "workload"):
            path = root / f"{key}.json"
            path.write_text(json.dumps(getattr(first, key)), encoding="utf-8")
            args.extend([f"--{key}-config", str(path)])
    else:
        if mode == "harness":
            recipe = (
                Path(__file__).resolve().parents[3]
                / ".github/config/simulator/agentx.yaml"
            )
        args.extend(["--recipe", str(recipe)])

    @contextmanager
    def child(argv, *, cwd, log, **kwargs):
        assert cwd == recipe.parent
        if log.name == "server.log":
            events.append("start")
            endpoint = log.parent / "simulator/coordinator-endpoint"
            endpoint.parent.mkdir()
            endpoint.write_text("test", encoding="utf-8")
            yield
            events.append("stop")
        else:
            path = Path(argv[argv.index("--workload-config") + 1])
            workload = json.loads(path.read_text())
            if mode == "harness":
                assert Path(argv[2]).name == "harness.py"
                [phase] = workload["benchmark"]["phases"]
                events.append(phase["concurrency"])
            else:
                events.append(workload["fixed_length"]["isl"])
            yield

    monkeypatch.setattr(session, "child", child)
    monkeypatch.setattr(session, "wait_ready", lambda *a, **kw: None)
    monkeypatch.setattr(session, "profile", lambda *a, **kw: None)
    monkeypatch.setattr(session, "wait_client", lambda *a, **kw: None)
    assert main(args) == 0
    if mode == "single":
        assert events == ["start", 512, "stop"]
        assert "client_command" in json.loads((output / "run.json").read_text())
        return
    inputs = (
        [1, 4, 8, 16, 32, 1, 2, 8, 16] if mode == "harness" else [512, 512, 1024, 1024]
    )
    assert events == [event for value in inputs for event in ("start", value, "stop")]
    rows = json.loads((output / "run.json").read_text())["cases"]
    assert len(rows) == len(inputs)
    for row in rows:
        manifest = output / row["run_manifest"]
        assert manifest.is_file() and manifest.parent.name == row["case_id"]
        server = json.loads((manifest.parent / "server-args.json").read_text())
        if mode == "fixed":
            assert Path(server["model_path"]) == root / "model"
        simulation = json.loads((manifest.parent / "simulation.json").read_text())
        assert simulation["platform"]["num_device_per_node"] == row["parameters"]["tp"]
    assert main(args) == 1
    assert len(events) == 3 * len(inputs)


def test_failed_case_stops_the_grid_and_preserves_completed_runs(
    recipe, monkeypatch, capsys
):
    output = recipe.parent / "failed"
    started = []

    def run(args, case):
        started.append(case.case_id)
        if len(started) == 2:
            raise RuntimeError("client failed")
        manifest = output / case.case_id / "run.json"
        manifest.parent.mkdir()
        manifest.write_text("{}", encoding="utf-8")
        return manifest

    monkeypatch.setattr(session, "run", run)
    assert (
        main(["simulator", "--run", "--recipe", str(recipe), "--out", str(output)]) == 1
    )
    assert "case-000002: client failed" in capsys.readouterr().err
    assert started == ["case-000001", "case-000002"]
    assert (output / started[0] / "run.json").is_file()
    assert not (output / "run.json").exists()


CONFIG = Path(__file__).resolve().parents[3] / ".github/config/simulator"


def _recipe(tmp_path, document):
    path = tmp_path / "recipe.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


@pytest.mark.parametrize("suite", ["fixed", "agentx"])
def test_reverse_axes_and_keep_original_inputs(tmp_path, suite):
    source = CONFIG / f"{suite}.yaml"
    old = expand_recipe(source)
    doc = load_config_mapping(source)
    for group in doc["grid"]:
        group["select"] = list(reversed(group["variants"]))
    cases = expand_recipe(_recipe(tmp_path, doc))
    assert [(x.server, x.workload) for x in cases] == [
        (x.server, x.workload) for x in reversed(old)
    ]


def test_fixed_subset_in_another_order(tmp_path):
    doc = load_config_mapping(CONFIG / "fixed.yaml")
    shapes, deployments = doc["grid"]
    shapes["select"] = ["128k_1k_cold"]
    deployments["select"] = ["tp2_c4", "tp2_c1"]
    cases = expand_recipe(_recipe(tmp_path, doc))
    assert [
        (
            x.workload["fixed_length"]["concurrency"],
            x.settings[1]["predictor"]["mean_acceptance"],
        )
        for x in cases
    ] == [(4, 2.84), (1, 3.71)]


def test_agentx_subset_keeps_its_benchmark_and_list(tmp_path):
    doc = load_config_mapping(CONFIG / "agentx.yaml")
    doc["grid"][0]["select"] = ["tp2_c4"]
    (case,) = expand_recipe(_recipe(tmp_path, doc))
    assert case.workload["benchmark_id"] == "935668e5cc4f"
    assert case.workload["benchmark"]["phases"][0]["concurrency"] == 4
    assert case.parameters["graph_capture_batches"] == list(range(1, 9))


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("new-point", "missing mean_acceptance"),
        ("missing-cell", "missing mean_acceptance"),
        ("duplicate", "duplicate mean_acceptance"),
        ("incomplete", "invalid row width"),
        ("unknown", "known variant names"),
        ("positional", "keyed table"),
        ("repeat", "duplicate grid combination"),
        ("typo", "inconsistent parameters"),
    ],
)
def test_invalid_selection_fails_before_start(tmp_path, capsys, fault, reason):
    doc = load_config_mapping(CONFIG / "fixed.yaml")
    table = doc["per_case"]["mean_acceptance"]
    deployments = doc["grid"][1]
    if fault == "new-point":
        deployments["variants"]["tp2_c4"]["concurrency"] = 3
    elif fault == "missing-cell":
        table["data"][0][3] = None
    elif fault == "duplicate":
        table["header"][0] = table["header"][1]
    elif fault == "incomplete":
        table["data"][0].pop()
    elif fault == "unknown":
        deployments["select"] = ["invalid"]
    elif fault == "positional":
        doc["per_case"]["mean_acceptance"] = [3] * 162
    elif fault == "repeat":
        deployments["select"] = ["tp2_c1", "tp2_c1"]
    elif fault == "typo":
        deployments["variants"]["tp2_c4"]["concurency"] = 3
    path = _recipe(tmp_path, doc)
    output = tmp_path / "run"
    assert (
        main(["simulator", "--run", "--recipe", str(path), "--out", str(output)]) == 1
    )
    assert reason in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("value", [0, 7, True, "3.71"])
def test_invalid_acceptance_fails_before_start(tmp_path, value):
    doc = load_config_mapping(CONFIG / "fixed.yaml")
    doc["per_case"]["mean_acceptance"]["data"][0][3] = value
    with pytest.raises(ValueError, match="case-000001: mean_acceptance must"):
        expand_recipe(_recipe(tmp_path, doc))
