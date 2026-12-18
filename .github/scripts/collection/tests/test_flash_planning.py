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
# The run points of the job behind each cached prefix, at TP2 and at TP4.
PREFIXES = {
    0: (89, 78),
    2048: (4, 4),
    4096: (60, 54),
    14196: (15, 12),
    16384: (60, 54),
    32768: (15, 12),
    40000: (4, 4),
    65536: (74, 66),
    100000: (4, 4),
    131072: (60, 54),
    200000: (4, 4),
    262144: (72, 64),
    266240: (15, 12),
    393216: (48, 42),
    524288: (48, 42),
    786432: (43, 42),
    1015808: (42, 42),
}


def test_job_of_the_repository_is_divided_by_size_and_cached_prefix(tmp_path):
    """One job of both Engine sizes, which names a snapshot no build host holds."""
    import yaml

    root = tmp_path / "bundle"
    image = "fixture@sha256:" + "a" * 64
    built = prepare(Path(source), root, config=FLASH, image=image, split=True)
    meta = inspect_bundle(root)
    expected = [
        (f"tp{size}-prefix-{prefix}-{LABEL}", size, points[column])
        for column, size in enumerate((2, 4))
        for prefix, points in PREFIXES.items()
    ]
    assert built["parts"] == [
        f"{position:02d}-{key}" for position, (key, _, _) in enumerate(expected)
    ]
    assert sum(points for _, _, points in expected) == 1247
    job = yaml.safe_load(FLASH.read_text())
    for key, (_, size, points) in zip(built["parts"], expected, strict=True):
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
    assert built["parts"] == [f"00-prefix-0-{LABEL}", f"01-prefix-4096-{LABEL}"]
    meta = inspect_bundle(root)
    # Two prefill forwards without a prefix. Two more and two decode steps behind 4096.
    assert [(spec["gpus"], spec["points"]) for spec in meta["parts"].values()] == [
        (2, 2),
        (2, 4),
    ]
    # Engines of one size keep the launch of the job as it is.
    for spec in meta["parts"].values():
        assert read(root / spec["input"])["launch"]["engine_arguments"] == {}
    # Without a split the job is one part, as before.
    whole = tmp_path / "whole"
    assert prepare(Path(source), whole, config=config, image=image)["parts"] == [
        "flash"
    ]


def test_job_of_one_size_the_engine_does_not_have_is_refused_as_the_command_does(
    tmp_path, checkpoint
):
    """Dividing by cached prefix does not name an Engine size the job left out."""
    from perfctl.build import InputError

    config = tmp_path / "flash.json"
    entry = {
        "model": "deepseek-ai/DeepSeek-V4.1-Flash",
        "collections": ["dspark_segments"],
        "grid": {
            "batch_size": [1],
            "prefill_prefix_len": [0, 4096],
            "prefill_extend_len": [256],
            "tp_size": [4],
        },
        "checkpoint": checkpoint,
    }
    config.write_text(json.dumps({"schema_version": 3, "collect": {"flash": entry}}))
    image = "fixture@sha256:" + "a" * 64
    with pytest.raises(InputError, match="name that size under engine_arguments"):
        prepare(
            Path(source), tmp_path / "bundle", config=config, image=image, split=True
        )
    # The same job with the size named is two Engines of that size.
    named = json.loads(config.read_text()) | {"engine_arguments": {"tp_size": 4}}
    config.write_text(json.dumps(named))
    built = prepare(
        Path(source), tmp_path / "named", config=config, image=image, split=True
    )
    assert built["parts"] == [f"00-prefix-0-{LABEL}", f"01-prefix-4096-{LABEL}"]
    parts = inspect_bundle(tmp_path / "named")["parts"].values()
    assert [spec["gpus"] for spec in parts] == [4, 4]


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
