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


def test_job_of_the_repository_is_two_tasks_of_four_gpus_and_four_of_two(tmp_path):
    """One job of both Engine sizes, which names a snapshot no build host holds."""
    import yaml

    root = tmp_path / "bundle"
    image = "fixture@sha256:" + "a" * 64
    built = prepare(Path(source), root, config=FLASH, image=image, split=True)
    meta = inspect_bundle(root)
    # Two Engines of four GPUs, then four of two: either fill a node of eight.
    # An Engine takes the run points that follow those of the Engine before, and
    # the longer the prefixes it prefills, the fewer of them.
    expected = {
        f"00-4gpu-1of2-{LABEL}": (4, 310),
        f"01-4gpu-2of2-{LABEL}": (4, 280),
        f"02-2gpu-1of4-{LABEL}": (2, 186),
        f"03-2gpu-2of4-{LABEL}": (2, 178),
        f"04-2gpu-3of4-{LABEL}": (2, 160),
        f"05-2gpu-4of4-{LABEL}": (2, 133),
    }
    assert built["parts"] == list(expected)
    # The tasks of a size are expected to take the same time, in minutes.
    minutes = [round(meta["parts"][key]["seconds"] / 60) for key in expected]
    assert minutes == [68, 68, 43, 43, 43, 43]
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


def test_work_of_a_few_minutes_is_one_task_for_each_engine_size(tmp_path, checkpoint):
    """Six run points behind one load of the model are no work to divide."""
    config = flash_job(tmp_path / "flash.json", checkpoint, [2])
    root = tmp_path / "bundle"
    image = "fixture@sha256:" + "a" * 64
    built = prepare(Path(source), root, config=config, image=image, split=True)
    # Batches of one and of two requests, without a cached prefix and behind
    # 4096 tokens, in prefill and in decode: one Engine, one load of the model.
    assert built["parts"] == ["flash"]
    (spec,) = inspect_bundle(root)["parts"].values()
    assert (spec["gpus"], spec["kind"]) == (2, "config")
    # The same job with a second Engine size is one task more: that of four
    # GPUs first.
    both = flash_job(tmp_path / "both.json", checkpoint, [2, 4])
    built = prepare(
        Path(source), tmp_path / "both", config=both, image=image, split=True
    )
    assert built["parts"] == [f"00-4gpu-{LABEL}", f"01-2gpu-{LABEL}"]
    parts = inspect_bundle(tmp_path / "both")["parts"].values()
    assert [(spec["gpus"], spec["points"]) for spec in parts] == [(4, 6), (2, 6)]
    # 330 seconds to load the model, 12 a run point and 8192 tokens to prefill.
    assert {spec["seconds"] for spec in parts} == {402}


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
