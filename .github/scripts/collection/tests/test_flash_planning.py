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
FLASH = JOBS / "deepseek-v41-flash.yaml"
LABEL = "deepseek-v4-1-flash-dspark_segments"


def test_job_of_the_repository_is_one_task_for_each_engine_size(tmp_path):
    """One job of both Engine sizes, which names a snapshot no build host holds."""
    import yaml

    root = tmp_path / "bundle"
    image = "fixture@sha256:" + "a" * 64
    built = prepare(Path(source), root, config=FLASH, image=image, split=True)
    meta = inspect_bundle(root)
    # An Engine of two GPUs and one of four: each loads the model once and takes
    # every run point of its size, whatever prefix its requests have cached.
    expected = {f"00-tp2-{LABEL}": (2, 657), f"01-tp4-{LABEL}": (4, 590)}
    assert built["parts"] == list(expected)
    job = yaml.safe_load(FLASH.read_text())
    for key, (size, points) in expected.items():
        spec = meta["parts"][key]
        assert (spec["gpus"], spec["points"], spec["kind"]) == (size, points, "plan")
        # A part is a complete plan of the same launch, for an Engine of its size.
        part = read(root / spec["input"])
        launch = part["launch"]
        assert launch["engine_arguments"] == job["engine_arguments"] | {"tp_size": size}
        assert launch["timeout"] == job["timeout"] and part["source"]["part"] == key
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
    # The collect command takes one Engine size: the job is its parts or nothing.
    from perfctl.build import InputError

    with pytest.raises(InputError, match="work of tp_size 4"):
        prepare(Path(source), tmp_path / "whole", config=FLASH, image=image)


def test_job_of_the_repository_is_what_the_family_gives(tmp_path):
    """The committed job is what its script writes from the points of the family."""
    import yaml
    from test_upstream import run_helper

    root = tmp_path / "bundle"
    prepare(Path(source), root, config=JOBS / "gemm.yaml")
    entries = yaml.safe_load(FLASH.read_text())["collect"].values()
    (checkpoint,) = [entry["checkpoint"] for entry in entries if "checkpoint" in entry]
    result = run_helper(root, tmp_path, JOBS / "deepseek_v41_flash.py", checkpoint)
    assert result.returncode == 0, result.stderr
    assert result.stdout == FLASH.read_text()
    assert "left out: 54" in result.stderr


def flash_job(path, checkpoint, sizes, **job):
    """A job of prefill forwards behind two cached prefixes and of a decode step."""
    entry = {
        "model": "deepseek-ai/DeepSeek-V4.1-Flash",
        "collections": ["dspark_segments"],
        "grid": {
            "batch_size": [1, 2],
            "prefill_prefix_len": [0, 4096],
            "prefill_extend_len": [256],
            "decode_prefix_len": [4352],
            "tp_size": sizes,
        },
        "checkpoint": checkpoint,
    }
    path.write_text(
        json.dumps({"schema_version": 3, "collect": {"flash": entry}} | job)
    )
    return path


def test_run_points_of_one_engine_size_are_one_task(tmp_path, checkpoint):
    """What the requests ask of an Engine never starts another Engine."""
    config = flash_job(tmp_path / "flash.json", checkpoint, [2])
    root = tmp_path / "bundle"
    image = "fixture@sha256:" + "a" * 64
    built = prepare(Path(source), root, config=config, image=image, split=True)
    # Batches of one and of two requests, without a cached prefix and behind
    # 4096 tokens, in prefill and in decode: one Engine, one load of the model.
    assert built["parts"] == ["flash"]
    (spec,) = inspect_bundle(root)["parts"].values()
    assert (spec["gpus"], spec["kind"]) == (2, "config")
    # The same job with a second Engine size is one task more, not one per prefix.
    both = flash_job(tmp_path / "both.json", checkpoint, [2, 4])
    built = prepare(
        Path(source), tmp_path / "both", config=both, image=image, split=True
    )
    assert built["parts"] == [f"00-tp2-{LABEL}", f"01-tp4-{LABEL}"]
    parts = inspect_bundle(tmp_path / "both")["parts"].values()
    assert [(spec["gpus"], spec["points"]) for spec in parts] == [(2, 6), (4, 6)]


def test_job_of_one_size_the_engine_does_not_have_is_refused_as_the_command_does(
    tmp_path, checkpoint
):
    """A division names the size of an Engine only where a job has two."""
    from perfctl.build import InputError

    config = flash_job(tmp_path / "flash.json", checkpoint, [4])
    image = "fixture@sha256:" + "a" * 64
    with pytest.raises(InputError, match="name that size under engine_arguments"):
        prepare(
            Path(source), tmp_path / "bundle", config=config, image=image, split=True
        )
    # The same job with the size named is one Engine of that size.
    flash_job(config, checkpoint, [4], engine_arguments={"tp_size": 4})
    built = prepare(
        Path(source), tmp_path / "named", config=config, image=image, split=True
    )
    assert built["parts"] == ["flash"]
    (spec,) = inspect_bundle(tmp_path / "named")["parts"].values()
    assert spec["gpus"] == 4


def test_job_whose_checkpoint_leaves_the_approved_directory_is_refused(tmp_path):
    """A refusal of the input, which no later build of the same request changes."""
    import yaml
    from perfctl.build import InputError

    job = yaml.safe_load(FLASH.read_text())
    (entry,) = [e for e in job["collect"].values() if "checkpoint" in e]
    entry["checkpoint"] = "/models/hub/../outside"
    changed = tmp_path / "flash.json"
    changed.write_text(json.dumps(job))
    with pytest.raises(InputError, match="undeclared model files"):
        prepare(
            Path(source),
            tmp_path / "bundle",
            config=changed,
            image="fixture@sha256:" + "a" * 64,
            split=True,
            allowed_models={"/models/hub"},
        )
