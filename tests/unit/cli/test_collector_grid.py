"""Check collect jobs and SDK grids against the same CPU planner."""

from itertools import product
from pathlib import Path

import pytest

from simopus import sdk
from simopus.cli.collector.jobs import workflow
from simopus.cli.collector.jobs.config import JobError, parse_command
from simopus.cli.collector.jobs.planning import Platform, complete_plan
from simopus.cli.collector.jobs.workflow import plan_units
from simopus.sdk.estimator.models.umd.scan_grids import get_worker_scan_points
from simopus.sdk.perfdb import engine, op_registry
from simopus.sdk.perfdb.schema import ddl

JOBS = Path(__file__).resolve().parents[3] / ".github/scripts/collection/jobs"
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
VARIANTS = ["candidate_unfiltered", "candidate_filtered"]


@pytest.fixture(scope="module")
def registry(tmp_path_factory):
    """Planning only needs the packaged operation and dispatch metadata."""
    path = tmp_path_factory.mktemp("registry") / "registry.sqlite"
    with engine.use_database_file(path):
        with engine.engine().begin() as connection:
            for statement in ddl.table_statements(ddl.METADATA_TABLES):
                connection.exec_driver_sql(statement)
            ddl.load_initial_data(connection)
        yield path.parent
        op_registry.clear_cache(path)


def test_job_retains_the_parsed_text_and_expands_ranges(tmp_path, monkeypatch):
    path = tmp_path / "job.yml"
    text = """\
collect:
  model:
    model: deepseek-ai/DeepSeek-V4.1-Flash
    grid: {batch_size: {start: 3, stop: 0, step: -1}, prefill_extend_len: [128]}
  op:
    op: gemm
    grid: {m: {start: 1, stop: 4}, n: [64], k: [32], quant: [bfloat16]}
"""
    path.write_bytes(text.encode())
    monkeypatch.setattr(Path, "read_text", lambda *a, **kw: pytest.fail("second read"))
    command, original = parse_command(["--config", str(path)])
    assert original == text
    assert command.collect["model"].grid["batch_size"] == [3, 2, 1]
    assert command.collect["op"].grid["m"] == [1, 2, 3]

    path.write_text(
        text.replace("stop: 4", "stop: 10001").replace("n: [64]", "n: [32, 64]")
    )
    with pytest.raises(JobError, match="maximum of 10000 combinations"):
        parse_command(["--config", str(path)])


def test_collect_job_routes_both_graphs_only_for_the_named_decode_points(
    registry, tmp_path
):
    path = tmp_path / "job.yaml"
    path.write_text(f"""\
schema_version: 3
collect:
  short:
    model: {MODEL}
    collections: [dspark_segments]
    grid:
      batch_size: [1, 3]
      tp_size: [2]
      prefill_extend_len: [128]
      decode_prefix_len: [256, 4352]
      target_attention_variant: [candidate_unfiltered, candidate_filtered]
  derived:
    model: {MODEL}
    collections: [dspark_segments]
    grid: {{batch_size: [1], tp_size: [2], decode_prefix_len: [128, 16640]}}
""")
    command, _ = parse_command(["--config", str(path)])
    plan = complete_plan(command.job(), Platform("mi355x", "0.5.22"), base=tmp_path)
    [(_, [unit])] = plan_units(plan, registry, command)
    assert unit.collection.name == "dspark_segments"
    inputs = [point.inputs for point in unit.points]
    assert len(inputs) == 12
    assert sorted(p["batch_size"] for p in inputs if p["phase"] == "prefill") == [1, 3]
    assert {
        (
            p["batch_size"],
            p["prefix_len"] + p["extend_len"],
            p["sampling_params"]["max_new_tokens"],
        )
        for p in inputs
        if p["phase"] == "decode"
    } == set(product([1, 3], [256, 4352], [1920, 16384])) | {
        (1, 128, 1920),
        (1, 16640, 1920),
    }


@pytest.mark.parametrize("tp, total", [(2, 671), (4, 598)])
def test_dashboard_keeps_decode_and_omits_only_interpolation_checks(
    registry, tp, total
):
    path = JOBS / f"deepseek-v4.1-flash-tp{tp}.yaml"
    command, _ = parse_command(["--config", str(path)])
    plan = complete_plan(command.job(), Platform("mi355x", "0.5.22"), base=JOBS)
    [(_, [unit])] = plan_units(plan, registry, command)
    inputs = [point.inputs for point in unit.points]
    assert len(inputs) == total
    assert {p["tp_size"] for p in inputs} == {tp}

    prefill = {
        (p["B"], p["P"], p["E"])
        for p in get_worker_scan_points("DEEPSEEKV41", "prefill")
        if p["tp"] == tp
    }
    checks = {p for p in prefill if p[1] in {2048, 40000, 100000, 200000}}
    assert len(checks) == 16
    assert {
        (p["batch_size"], p["prefix_len"], p["extend_len"])
        for p in inputs
        if p["phase"] == "prefill"
    } == prefill - checks

    decode = [p for p in inputs if p["phase"] == "decode"]
    assert {p["decode_rounds"] for p in decode} == {320}
    assert {
        (
            p["batch_size"],
            p["prefix_len"] + p["extend_len"],
            p["sampling_params"]["max_new_tokens"],
        )
        for p in decode
    } == {
        (
            p["B"],
            p["G"],
            16384
            if p.get("target_attention_variant") == "candidate_filtered"
            else 1920,
        )
        for p in get_worker_scan_points("DEEPSEEKV41", "decode")
        if p["tp"] == tp
    }


@pytest.mark.parametrize("scope", ["scan_grid", "model_scan_grids"])
@pytest.mark.parametrize("selected", [VARIANTS, ["candidate_filtered"]])
def test_sdk_decode_grid_selects_exactly_the_requested_graphs(
    registry, scope, selected
):
    grid = {"B": [1], "tp": [4], "E": [128], "G": [256, 4352]}
    variants = {"target_attention_variant": selected}
    options = (
        {"scan_grid": grid | variants}
        if scope == "scan_grid"
        else {"scan_grid": grid, "model_scan_grids": {MODEL: variants}}
    )
    plan = sdk.generate_collect_plan(
        "mi355x_sglang_framework", version="0.5.22", models=[MODEL], **options
    )
    shapes = [
        shape
        for task in plan.tasks
        if task.op == "dsv41_dspark_segment_module"
        for shape in task.shapes
    ]
    prefill = [s for s in shapes if s["phase"] == "prefill"]
    assert len(prefill) == 4
    assert all("target_attention_variant" not in s for s in prefill)
    decode = [s for s in shapes if s["phase"] == "decode"]
    assert len(decode) == 5 * 2 * len(selected)
    assert {(s["prefix_len"], s["target_attention_variant"]) for s in decode} == set(
        product([256, 4352], selected)
    )


@pytest.mark.parametrize(
    "axis, value",
    [
        ("decode_prefix_len", "[]"),
        ("decode_prefix_len", "[invalid]"),
        ("decode_prefix_len", "[candidate_filtered, candidate_filtered]"),
        ("decode_prefix_len", "candidate_filtered"),
        ("prefill_extend_len", "[candidate_filtered]"),
    ],
)
def test_job_rejects_invalid_target_variants(tmp_path, axis, value):
    path = tmp_path / "job.yaml"
    path.write_text(f"""\
collect:
  short:
    model: {MODEL}
    grid: {{batch_size: [1], {axis}: [256], target_attention_variant: {value}}}
""")
    with pytest.raises(JobError, match=r"collect\.short.*target_attention_variant"):
        parse_command(["--config", str(path)])


@pytest.mark.parametrize(
    "value", [[], [0], ["invalid"], VARIANTS * 2, "candidate_filtered"]
)
def test_sdk_rejects_invalid_target_variants(value):
    with pytest.raises(
        ValueError, match=r"model_scan_grids\[.*\]\.target_attention_variant"
    ):
        sdk.generate_collect_plan(
            "mi355x_sglang_framework",
            version="0.5.22",
            models=[MODEL],
            phases=("decode",),
            model_scan_grids={
                MODEL: {"B": [1], "G": [256], "target_attention_variant": value}
            },
        )


@pytest.mark.parametrize(
    "model, phase", [(MODEL, "prefill"), ("deepseek-ai/DeepSeek-R1", "decode")]
)
def test_sdk_rejects_unused_target_variants(registry, model, phase):
    with pytest.raises(ValueError, match="target_attention_variant"):
        sdk.generate_collect_plan(
            "mi355x_sglang_framework",
            version="0.5.22",
            models=[model],
            phases=(phase,),
            scan_grid={
                "B": [1],
                "E": [128],
                "G": [256],
                "target_attention_variant": VARIANTS,
            },
        )


def test_unreachable_unfiltered_graph_is_refused_before_collection(registry):
    plan = sdk.generate_collect_plan(
        "mi355x_sglang_framework",
        version="0.5.22",
        models=[MODEL],
        phases=("decode",),
        scan_grid={
            "B": [1],
            "tp": [2],
            "G": [14453],
            "target_attention_variant": ["candidate_unfiltered"],
        },
    )
    config = sdk.CollectConfig(
        gpu="mi355x", perfdb_dir=str(registry), collect_plan=plan
    )
    with pytest.raises(ValueError, match="14453.*cannot decode.*candidate_unfiltered"):
        sdk.plan_work(config)


@pytest.mark.parametrize(
    "job,weights",
    [
        ("deepseek-r1", None),
        ("deepseek-r1-0528-mxfp4", None),
        ("glm-5.2-mxfp4", None),
        ("qwen3.5-397b-a17b", None),
        ("kimi-k3", True),
        ("deepseek-v4.1-flash-tp2", True),
        ("deepseek-v4.1-flash-tp4", True),
        ("deepseek-v4.1-flash-server-prompt", False),
    ],
)
def test_dashboard_routes_only_the_required_checkpoints(registry, job, weights):
    command, _ = parse_command(["--config", str(JOBS / f"{job}.yaml")])
    plan = complete_plan(command.job(), Platform("mi355x", "0.5.22"), base=JOBS)
    parts = plan_units(plan, registry, command)
    readers = [v for part in parts for v in workflow.checkpoint_readers(*part).values()]
    assert (any(readers) if readers else None) is weights
    assert bool(plan.launch["checkpoint"]) == (weights is not None)


@pytest.mark.parametrize(
    "collection,engine,needs_weights",
    [
        ("server_prompt", {}, False),
        ("dspark_segments", {}, True),
        ("dspark_segments", {"load_format": "dummy"}, False),
        (
            "dspark_segments",
            {"load_format": "dummy", "speculative_draft_load_format": "auto"},
            True,
        ),
        (
            "dspark_segments",
            {
                "load_format": "dummy",
                "speculative_draft_load_format": "auto",
                "speculative_draft_model_path": "/draft",
            },
            False,
        ),
    ],
)
def test_execution_resolves_only_real_target_weights(
    registry, tmp_path, monkeypatch, collection, engine, needs_weights
):
    checkpoint = tmp_path / "target"
    checkpoint.mkdir()
    job = {
        "schema_version": 3,
        "engine_arguments": engine,
        "collect": {
            "a": {
                "model": MODEL,
                "collections": [collection],
                "checkpoint": str(checkpoint),
                "grid": {
                    "batch_size": [1],
                    "prefill_extend_len": [128],
                    "tp_size": [2],
                },
            }
        },
    }
    import json

    path = tmp_path / "job.json"
    path.write_text(json.dumps(job))
    command, _ = parse_command(["--config", str(path)])
    plan = complete_plan(command.job(), Platform("mi355x", "0.5.22"), base=tmp_path)
    parts = plan_units(plan, registry, command)
    calls = []

    def fetch(model, directory):
        calls.append((model, directory))
        return checkpoint

    monkeypatch.setattr(workflow, "ensure_weights", fetch)
    assert workflow.resolve_checkpoints(plan, parts, dry_run=True) is plan
    assert not calls
    assert workflow.resolve_checkpoints(plan, parts, dry_run=False) is plan
    assert calls == ([(MODEL, checkpoint)] if needs_weights else [])


def test_checkpoint_omitted_records_the_download_in_the_plan(
    registry, tmp_path, monkeypatch
):
    path = tmp_path / "job.yaml"
    path.write_text(f"""\
schema_version: 3
collect:
  target:
    model: {MODEL}
    collections: [dspark_segments]
    grid: {{batch_size: [1], tp_size: [2], decode_prefix_len: [128]}}
""")
    command, _ = parse_command(["--config", str(path)])
    plan = complete_plan(command.job(), Platform("mi355x", "0.5.22"), base=tmp_path)
    parts = plan_units(plan, registry, command)
    calls = []

    def fetch(model, directory):
        calls.append((model, directory))
        return tmp_path

    monkeypatch.setattr(workflow, "ensure_weights", fetch)
    with pytest.raises(JobError, match="checkpoint"):
        workflow.resolve_checkpoints(plan, parts, dry_run=True)
    assert not calls
    resolved = workflow.resolve_checkpoints(plan, parts, dry_run=False)
    assert calls == [(MODEL, None)]
    assert not plan.launch["checkpoint"]
    assert resolved.to_dict()["launch"]["checkpoint"] == {MODEL: str(tmp_path)}
    [(config, _)] = plan_units(resolved, registry, command)
    assert config.options["checkpoint"] == str(tmp_path)
