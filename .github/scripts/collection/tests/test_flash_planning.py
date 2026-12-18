"""Offline Flash planning and placement with the installed SimOpus wheel."""

import json
import os
from pathlib import Path

import pytest
from conftest import prepare
from perfctl.build import inspect_bundle
from perfctl.common import read
from perfctl.site import Site

source = os.getenv("SIMOPUS_COLLECTION_SOURCE")
pytestmark = pytest.mark.skipif(
    not source, reason="set SIMOPUS_COLLECTION_SOURCE to an isolated clean checkout"
)


@pytest.fixture
def checkpoint(tmp_path):
    folder = tmp_path / "checkpoint"
    folder.mkdir()
    (folder / "config.json").write_text("{}")
    return str(folder)


@pytest.mark.parametrize("framework", ["0.5.22", "0.5.21"])
def test_family_engine_settings_by_tp(tmp_path, checkpoint, framework):
    draft = tmp_path / "draft"
    draft.mkdir()
    (draft / "config.json").write_text("{}")
    root = tmp_path / "bundle"
    prepare(
        Path(source),
        root,
        family=True,
        framework=framework,
        checkpoint=checkpoint,
        draft=str(draft),
    )
    meta = inspect_bundle(root)
    assert meta["model_paths"]["draft"] == str(draft)
    assert bool(meta["runtime_env"]) == (framework == "0.5.21")
    for spec in meta["parts"].values():
        launch = read(root / spec["input"])["launch"]
        engine = launch["engine_arguments"]
        tp = spec["gpus"]
        if not tp:
            assert not engine and launch["timeout"] is None
            continue
        assert engine["tp_size"] == tp
        assert engine["speculative_draft_model_path"] == str(draft)
        assert launch["timeout"] == 43200
        assert engine["chunked_prefill_size"] == 16384
        if framework == "0.5.21":
            # The InferenceX release keeps the same server settings at both sizes.
            assert engine["cuda_graph_max_bs_decode"] == 64
            assert engine["watchdog_timeout"] == 3600
            expected = (64, 0.8, 2048)
        else:
            assert engine["kv_cache_dtype"] == "fp8_e4m3"
            expected = {2: (64, 0.8, 2048), 4: (32, 0.7, 1024)}[tp]
        assert (
            engine["max_running_requests"],
            engine["mem_fraction_static"],
            engine["swa_prefix_tails"],
        ) == expected


@pytest.mark.parametrize(
    "collections,gpus",
    [(["server_prompt"], 0), (["server_prompt", "dspark_segments"], 2)],
)
def test_config_routes_by_measured_work(tmp_path, checkpoint, collections, gpus):
    config = tmp_path / "flash.json"
    entry = {
        "model": "deepseek-ai/DeepSeek-V4.1-Flash",
        "collections": collections,
        "grid": {"batch_size": [1], "prefill_extend_len": [128], "tp_size": [2]},
        "checkpoint": checkpoint,
    }
    config.write_text(json.dumps({"schema_version": 3, "collect": {"sample": entry}}))
    root = tmp_path / "bundle"
    image = "fixture@sha256:" + "a" * 64
    prepare(Path(source), root, config=config, image=image)
    meta = inspect_bundle(root)
    assert meta["parts"]["flash"]["gpus"] == gpus
    settings = dict(
        backend="slurm",
        images=[image],
        root=str(tmp_path / "site"),
        worker="/opt/perfctl/worker",
        gpu="mi355x",
        model_mounts={checkpoint: checkpoint},
        host_measurement=True,
        host_cpus="2-5",
        host_numa=0,
        host_partition="host",
        host_gpu_visible=False,
    )
    if not gpus:
        with pytest.raises(ValueError, match="GPU visibility"):
            Site(settings).check_placement(meta, "flash")
        settings["host_gpu_visible"] = True
    Site(settings).check_placement(meta, "flash")


JOBS = Path(__file__).parents[1] / "jobs"
# The cached prefixes of the family grid at TP2, with the run points behind each.
PREFIXES = {
    0: 104,
    2048: 4,
    4096: 75,
    14196: 15,
    16384: 60,
    32768: 15,
    40000: 4,
    65536: 74,
    100000: 4,
    131072: 60,
    200000: 4,
    262144: 72,
    266240: 15,
    393216: 48,
    524288: 48,
    786432: 43,
    1015808: 42,
}


def test_family_plan_is_divided_by_cached_prefix_and_placed_by_its_path(tmp_path):
    """The plan of the repository names a snapshot that no build host holds."""
    plan = JOBS / "deepseek-v41-flash-tp2.json"
    platform = read(plan)["platform"]
    root = tmp_path / "bundle"
    image = "fixture@sha256:" + "a" * 64
    built = prepare(
        Path(source),
        root,
        plan=plan,
        image=image,
        gpu=platform["gpu"],
        framework=platform["framework_build"],
        split=True,
    )
    meta = inspect_bundle(root)
    label = "deepseek-v4-1-flash-dspark_segments"
    assert built["parts"] == [
        f"{position:02d}-prefix-{prefix}-{label}"
        for position, prefix in enumerate(PREFIXES)
    ]
    for key, points in zip(built["parts"], PREFIXES.values(), strict=True):
        spec = meta["parts"][key]
        assert (spec["gpus"], spec["points"], spec["kind"]) == (2, points, "plan")
        # A part is a complete plan of the same launch and checkpoint.
        part = read(root / spec["input"])
        assert part["launch"] == read(plan)["launch"]
        assert part["platform"] == platform and part["source"]["part"] == key
    (path,) = meta["model_paths"].values()
    assert path.startswith("/models/hub/models--") and not Path(path).exists()
    assert meta["models"] == {}
    settings = dict(
        backend="slurm",
        images=[image],
        root=str(tmp_path / "site"),
        worker="/opt/perfctl/worker",
        gpu="mi355x",
        gpu_count=8,
        model_mounts={"/models/hub": "/node-local/cache"},
    )
    for key in built["parts"]:
        Site(settings).check_placement(meta, key)
    with pytest.raises(ValueError, match="unapproved site model mount"):
        Site(settings | {"model_mounts": {}}).check_placement(meta, built["parts"][0])


def test_plans_of_the_repository_are_those_the_family_gives(tmp_path):
    """The committed plans are what SimOpus plans for the family on their platform."""
    from test_upstream import run_helper

    root = tmp_path / "bundle"
    prepare(Path(source), root, config=JOBS / "gemm.yaml")
    committed = sorted(JOBS.glob("deepseek-v41-flash-tp*.json"))
    assert [path.name[-8:-5] for path in committed] == ["tp2", "tp4"]
    document = read(committed[0])
    (checkpoint,) = document["launch"]["checkpoint"].values()
    out = tmp_path / "written"
    out.mkdir()
    result = run_helper(
        root,
        tmp_path,
        JOBS / "deepseek_v41_flash.py",
        document["platform"]["gpu"],
        document["platform"]["framework_build"],
        checkpoint,
        str(out),
        database=root,
    )
    assert result.returncode == 0, result.stderr
    for path in committed:
        assert (out / path.name).read_bytes() == path.read_bytes()


def test_job_of_two_prefixes_is_measured_on_two_engines(tmp_path, checkpoint):
    config = tmp_path / "flash.json"
    entry = {
        "model": "deepseek-ai/DeepSeek-V4.1-Flash",
        "collections": ["dspark_segments"],
        "grid": {
            "batch_size": [1, 2],
            "prefill_prefix_len": [0, 4096],
            "prefill_extend_len": [256],
            "decode_prefix_len": [4352],
            "tp_size": [2],
        },
        "checkpoint": checkpoint,
    }
    config.write_text(json.dumps({"schema_version": 3, "collect": {"flash": entry}}))
    root = tmp_path / "bundle"
    image = "fixture@sha256:" + "a" * 64
    built = prepare(Path(source), root, config=config, image=image, split=True)
    label = "deepseek-v4-1-flash-dspark_segments"
    assert built["parts"] == [f"00-prefix-0-{label}", f"01-prefix-4096-{label}"]
    parts = inspect_bundle(root)["parts"]
    # Two prefill forwards without a prefix. Two more and two decode steps behind 4096.
    assert [(spec["gpus"], spec["points"]) for spec in parts.values()] == [
        (2, 2),
        (2, 4),
    ]
    # Without a split the job is one part, as before.
    whole = tmp_path / "whole"
    assert prepare(Path(source), whole, config=config, image=image)["parts"] == [
        "flash"
    ]


def test_plan_whose_checkpoint_leaves_the_approved_directory_is_refused(tmp_path):
    """A refusal of the input, which no later build of the same request changes."""
    from perfctl.build import InputError

    plan = read(JOBS / "deepseek-v41-flash-tp2.json")
    (model,) = plan["launch"]["checkpoint"]
    plan["launch"]["checkpoint"][model] = "/models/hub/../outside"
    changed = tmp_path / "plan.json"
    changed.write_text(json.dumps(plan))
    with pytest.raises(InputError, match="undeclared model files"):
        prepare(
            Path(source),
            tmp_path / "bundle",
            plan=changed,
            image="fixture@sha256:" + "a" * 64,
            gpu=plan["platform"]["gpu"],
            framework=plan["platform"]["framework_build"],
            split=True,
            allowed_models={"/models/hub"},
        )
