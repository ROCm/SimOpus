"""Opt-in CPU integration: the tasks of a job or plan, checked upstream."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from collection_agent import worker
from collection_daemon import build
from collection_daemon.build import InputError
from collection_shared.bundle import inspect_bundle
from collection_shared.common import digest, read
from conftest import local, prepare
from test_upstream import run_helper

source = os.getenv("SIMOPUS_COLLECTION_SOURCE")
pytestmark = pytest.mark.skipif(
    not source, reason="set SIMOPUS_COLLECTION_SOURCE to an isolated clean checkout"
)

FLASH = "deepseek-ai/DeepSeek-V4.1-Flash"
GEMM = {
    "op": "gemm",
    "grid": {"m": [1, 128], "n": [4096], "k": [4096], "quant": ["bfloat16"]},
}
BLOCK = {
    "op": "ffn_block",
    "grid": {
        "num_tokens": [16, 64],
        "hidden_size": [4096],
        "intermediate_size": [8192],
        "tp_size": [1],
        "quant": ["bfloat16"],
    },
}
# One rank group per tensor-parallel size: two starts of one Collection.
REDUCE = {
    "op": "allreduce",
    "grid": {
        "tensor_dtype": ["bfloat16"],
        "tp_size": [2, 4],
        "size_bytes": [1048576, 4194304],
    },
}
# Part key -> measuring devices and run points: a task for the work of each
# number of GPUs, most GPUs first. The two sweeps of one GPU are one task.
TASKS = {
    "00-4gpu-generic-allreduce": (4, 2),
    "01-2gpu-generic-allreduce": (2, 2),
    "02-1gpu-generic-ffn_block-and-1-more": (1, 10),
}
# Ask the pinned SimOpus itself what a job and each of its parts list and start.
STARTS = """
import json, sys
from pathlib import Path
from simopus.cli.collector.jobs.config import parse_command
from simopus.cli.collector.jobs.planning import CompletePlan, Platform, complete_plan
from simopus.cli.collector.jobs.workflow import plan_units
from simopus.sdk import resolve_perfdb_dir, use_database
from simopus.sdk.collector.adapters.catalog import plan_items

def text(value):
    return json.dumps(value, sort_keys=True)

def observed(plan):
    starts = [
        [work.model, unit.label, [[p.op, text(p.inputs)] for p in points]]
        for work, (_, units) in zip(plan.works, plan_units(plan, directory))
        for unit in units
        for points in unit.collection.task.starts(unit.points)
    ]
    items = [
        [work.model, item.op, item.kernel_source, text(item.shape)]
        for work in plan.works
        for item in plan_items(work.plan)
    ]
    return starts, items

gpu, framework, job, *parts = sys.argv[1:]
directory = resolve_perfdb_dir()
with use_database(directory):
    command, _ = parse_command(["--config", job])
    whole = complete_plan(command.job(), Platform(gpu, framework), base=Path(job).parent)
    split = [CompletePlan.from_dict(json.loads(Path(p).read_bytes())) for p in parts]
    print(json.dumps([observed(whole), [observed(part) for part in split]]))
"""
# Run the bundle's planner while one of its checks is given something to refuse.
SABOTAGE = """
import json, sys
from dataclasses import replace
fault, bundle, job = sys.argv[1:]
sys.path.insert(0, bundle)
import planner

route, assign = planner.plan_units, planner.assign

def short(plan, directory):
    # Upstream routes a part to less than its start of the whole job.
    routed = route(plan, directory)
    if "part" in plan.source:
        [(config, [unit])] = routed
        routed = [(config, [replace(unit, points=unit.points[:-1])])]
    return routed

def forgetful(*args):
    # One work item is lost whose run point other work items still give.
    chosen = assign(*args)
    shapes = chosen[0][0][1]
    shapes.remove(max(shapes))
    return chosen

if fault == "route":
    planner.plan_units = short
else:
    planner.assign = forgetful
platform = planner.Platform("mi355x", "0.5.22")
print(json.dumps(planner.inspect_input("split-config", platform, job)))
"""


def write_job(path, collect, **launch):
    path.write_text(json.dumps({"schema_version": 3, "collect": collect, **launch}))
    return path


def models(folder):
    paths = []
    for role in ("target", "draft"):
        (folder / role).mkdir()
        (folder / role / "config.json").write_text(json.dumps({"fixture": role}))
        paths.append(str(folder / role))
    return paths


def flash(target, collections=("server_prompt", "dspark_segments")):
    entry = {
        "model": FLASH,
        "grid": {"batch_size": [1], "prefill_extend_len": [128], "tp_size": [2]},
        "checkpoint": target,
    }
    if collections:
        entry["collections"] = list(collections)
    return entry


def cpu_launches(monkeypatch):
    """Like test_upstream.cpu_samples, with the stubs of split_fixture.py on top."""
    original = worker.collect
    here = Path(__file__).parent

    def fixture(cmd, env, work, dest, direct):
        bundle = Path(env["PYTHONPATH"]).parent
        shutil.copyfile(here / "cpu_fixture.py", work / "cpu_fixture.py")
        shutil.copyfile(here / "split_fixture.py", work / "sitecustomize.py")
        env["PYTHONPATH"] += os.pathsep + str(work)
        env["SIMOPUS_COLLECTION_TEST_SAMPLE_MS"] = "1"
        env["SIMOPUS_COLLECTION_TEST_FRAMEWORK"] = read(bundle / "bundle.json")[
            "framework"
        ]
        # Show exactly the devices the part asked for. The CLI refuses fewer.
        gpus = read(dest / "intent.json")["spec"]["gpus"]
        env["SIMOPUS_COLLECTION_TEST_DEVICES"] = str(max(1, gpus))
        return original(cmd, env, work, dest, direct)

    monkeypatch.setattr(worker, "collect", fixture)


def starts_of_parts(bundle, job, folder):
    """Check with upstream that the parts hold exactly the starts of the job.

    Return the starts of each part in key order: label and run points.
    """
    meta = inspect_bundle(bundle)
    shutil.copyfile(bundle / "perfdb.sqlite", folder / "perfdb.sqlite")
    plans = [bundle / spec["input"] for spec in meta["parts"].values()]
    asked = run_helper(
        bundle, folder, "-c", STARTS, meta["gpu"], meta["framework"], job, *plans
    )
    assert asked.returncode == 0, asked.stderr
    (starts, items), split = json.loads(asked.stdout)
    # Together the parts are the starts of the job: none missing, none twice.
    held = [json.dumps(start) for part, _ in split for start in part]
    assert sorted(held) == sorted(map(json.dumps, starts))
    listed = [json.dumps(item) for _, part in split for item in part]
    assert sorted(listed) == sorted(map(json.dumps, items))
    found = [[(label, len(points)) for _, label, points in part] for part, _ in split]
    assert [sum(points for _, points in part) for part in found] == [
        spec["points"] for spec in meta["parts"].values()
    ]
    return found


def collect(bundle, part, folder):
    """Collect one part with the real CLI. Return what its sealed PerfDB records."""
    marker = local(bundle, part, folder / "scratch", folder / "result")
    assert marker["state"] == "SEALED", [
        (p.name, p.read_text()[-1600:])
        for p in (folder / "result").iterdir()
        if p.name in ("stderr", "coverage.log", "failed.json")
    ]
    with worker.database(folder / "result/perfdb.sqlite") as db:
        workers = []
        for (spec,) in db.execute("select spec from run_worker order by position"):
            spec = json.loads(spec)
            # Only its place and the numbering of its points belong to one run.
            for field in ("perfdb_dir", "run_id", "position"):
                del spec[field]
            spec["points"] = [[p["op"], p["inputs"]] for p in spec["points"]]
            workers.append(spec)
        rows = {}
        for table in ("allreduce", "ffn_block", "gemm"):
            columns = [c[1] for c in db.execute(f"pragma table_info({table})")]
            columns.remove("run_id")
            query = f"select {', '.join(columns)} from {table}"
            rows[table] = sorted(db.execute(query).fetchall())
        command, plan = db.execute("select command, plan from invocation").fetchone()
        assert db.execute("select count(*) from run").fetchone() == (1,)
    return dict(
        workers=workers, rows=rows, command=json.loads(command), plan=json.loads(plan)
    )


@pytest.fixture(scope="module")
def job(tmp_path_factory):
    path = tmp_path_factory.mktemp("job") / "launches.json"
    return write_job(path, {"sweep": GEMM, "block": BLOCK, "reduce": REDUCE})


@pytest.fixture(scope="module")
def whole(job, tmp_path_factory):
    root = tmp_path_factory.mktemp("whole") / "bundle"
    prepare(Path(source), root, config=job)
    return root


@pytest.fixture(scope="module")
def parts(job, tmp_path_factory):
    root = tmp_path_factory.mktemp("parts") / "bundle"
    prepare(Path(source), root, config=job, split=True)
    return root


def test_single_launch_stays_the_same_single_part(tmp_path):
    job = Path(__file__).with_name("gemm.yaml")
    plain = prepare(Path(source), tmp_path / "plain", config=job)
    split = prepare(Path(source), tmp_path / "split", config=job, split=True)
    assert plain.keys() == split.keys() and split["parts"] == ["gemm"]
    one, other = inspect_bundle(tmp_path / "plain"), inspect_bundle(tmp_path / "split")
    assert one["files"].keys() == other["files"].keys()
    part = {"input": "job.yaml", "kind": "config", "gpus": 1, "digest": digest(job)}
    assert one["parts"] == other["parts"] == {"gemm": part}


def test_job_becomes_one_part_for_each_number_of_gpus(job, whole, parts, tmp_path):
    meta = inspect_bundle(parts)
    assert {k: (p["gpus"], p["points"]) for k, p in meta["parts"].items()} == TASKS
    for key, spec in meta["parts"].items():
        assert spec["kind"] == "plan" and spec["input"] == f"plans/{key}.json"
        assert read(parts / spec["input"])["source"] == {"part": key}
    # What each is expected to take: a start of 30 seconds and a second a point.
    assert [spec["seconds"] for spec in meta["parts"].values()] == [32, 32, 70]
    # The job stays in the bundle. Unsplit, it needs the largest rank group.
    assert meta["files"]["job.json"] == digest(job)
    assert inspect_bundle(whole)["parts"] == {
        "launches": {
            "input": "job.json",
            "kind": "config",
            "gpus": 4,
            "digest": digest(job),
        }
    }
    assert starts_of_parts(parts, job, tmp_path) == [
        [("generic/allreduce", 2)],
        [("generic/allreduce", 2)],
        [("generic/ffn_block", 2), ("generic/gemm", 8)],
    ]


def test_parts_measure_what_the_whole_job_measures(whole, parts, tmp_path, monkeypatch):
    cpu_launches(monkeypatch)
    expected = collect(whole, "launches", tmp_path / "whole")
    assert expected["command"][:4] == ["simopus", "collector", "--run", "--config"]
    assert [len(rows) for rows in expected["rows"].values()] == [4, 2, 8]
    assert len(expected["workers"]) == 5
    separate = []
    for key, spec in inspect_bundle(parts)["parts"].items():
        found = collect(parts, key, tmp_path / key)
        # The CLI recorded the part exactly as the bundle holds it.
        assert found["command"][:4] == ["simopus", "collector", "--run", "--plan"]
        assert found["plan"] == read(parts / spec["input"])
        assert sum(map(len, found["rows"].values())) == spec["points"]
        separate.append(found)
    # Every worker has the same Collection, run points, options and environment.
    workers = [json.dumps(w, sort_keys=True) for f in separate for w in f["workers"]]
    assert sorted(workers) == sorted(
        json.dumps(w, sort_keys=True) for w in expected["workers"]
    )
    for table, rows in expected["rows"].items():
        assert sorted(r for found in separate for r in found["rows"][table]) == rows


def test_exported_plan_splits_like_its_job(whole, parts, tmp_path, monkeypatch):
    cpu_launches(monkeypatch)
    exported = collect(whole, "launches", tmp_path / "whole")["plan"]
    path = tmp_path / "exported.json"
    path.write_text(json.dumps(exported))
    with pytest.raises(ValueError, match="supply --gpus"):
        prepare(Path(source), tmp_path / "unsplit", plan=path)
    with pytest.raises(ValueError, match="requested devices"):
        prepare(Path(source), tmp_path / "fewer", plan=path, split=True, gpus=2)
    root = tmp_path / "bundle"
    # The planner states the devices of every launch, so the caller names none.
    prepare(Path(source), root, plan=path, split=True)
    meta = inspect_bundle(root)
    assert meta["files"]["job.json"] == digest(path)
    assert {k: (p["gpus"], p["points"]) for k, p in meta["parts"].items()} == TASKS
    for key, spec in meta["parts"].items():
        ours, theirs = read(root / spec["input"]), read(parts / spec["input"])
        # A part keeps what the CLI exported about its job. Its work is the same.
        assert ours["source"] == {**exported["source"], "part": key}
        assert {**ours, "source": theirs["source"]} == theirs
    found = collect(root, "00-4gpu-generic-allreduce", tmp_path / "part")
    assert found["plan"] == read(root / "plans/00-4gpu-generic-allreduce.json")
    assert [w["points"][0][1]["tp_size"] for w in found["workers"]] == [4]


def test_launch_parameters_stay_with_the_collection_that_reads_them(tmp_path):
    target, _ = models(tmp_path)
    kimi, qwen = "moonshotai/Kimi-K3", "Qwen/Qwen3.8-Flash-Next"
    engine = {"tp_size": 2, "load_format": "dummy"}
    server = "--max-running-requests 8"
    # An Engine, two rank groups, a server and a kernel that is called directly.
    entries = {
        "flash": flash(target, ["dspark_segments"]),
        "kimi": {
            "model": kimi,
            "collections": ["trace_decode"],
            "checkpoint": target,
            "grid": {
                "batch_size": [1],
                "decode_prefix_len": [4096],
                "tp_size": [8],
                "moe_ep_size": [1, 8],
            },
        },
        "qwen": {
            "model": qwen,
            "collections": ["server_modules"],
            "checkpoint": target,
            "grid": {
                "batch_size": [1],
                "prefill_extend_len": [1024],
                "tp_size": [8],
                "moe_ep_size": [8],
            },
        },
        "sweep": GEMM,
    }
    config = write_job(
        tmp_path / "readers.json",
        entries,
        timeout=600,
        engine_arguments=engine,
        server_arguments=server,
    )
    root = tmp_path / "bundle"
    prepare(Path(source), root, config=config, split=True)
    meta = inspect_bundle(root)
    # Devices, then the three parameters as each part names them. Upstream
    # refuses a plan with a parameter that none of its Collections reads. The
    # task of eight GPUs holds two models: the Engines of one read the load
    # format, and the server of the other its arguments.
    expected = {
        "00-8gpu-kimi-k3-trace_decode-and-1-more": (
            8,
            None,
            server,
            {"load_format": "dummy"},
        ),
        "01-2gpu-deepseek-v4-1-flash-dspark_segments": (2, 600, "", engine),
        "02-1gpu-generic-gemm": (1, None, "", {}),
    }
    assert meta["parts"].keys() == expected.keys()
    assert [spec.get("checkpoints", {}) for spec in meta["parts"].values()] == [
        {kimi: False, qwen: True},
        {FLASH: False},
        {},
    ]
    for key, spec in meta["parts"].items():
        launch = read(root / spec["input"])["launch"]
        named = [launch.pop(name) for name in ("timeout", "server_arguments")]
        assert (spec["gpus"], *named, launch.pop("engine_arguments")) == expected[key]
        # Every part still names every checkpoint that the bundle binds.
        assert launch == {
            "checkpoint": dict.fromkeys([FLASH, kimi, qwen], target),
            "parallel_workers": 1,
            "acceptance_law": None,
        }
    assert [
        [label for label, _ in part] for part in starts_of_parts(root, config, tmp_path)
    ] == [
        [
            "kimi-k3/trace_decode",
            "kimi-k3/trace_decode",
            "qwen3.8-flash-next/server_modules",
        ],
        ["deepseek-v4.1-flash/dspark_segments"],
        ["generic/gemm"],
    ]


def test_part_without_gpus_seals_without_the_draft(tmp_path, monkeypatch):
    target, draft = models(tmp_path)
    engine = {"tp_size": 2, "speculative_draft_model_path": draft}
    config = write_job(
        tmp_path / "flash.json", {"sample": flash(target)}, engine_arguments=engine
    )
    root = tmp_path / "bundle"
    prepare(Path(source), root, config=config, split=True)
    meta = inspect_bundle(root)
    segments, prompts = meta["parts"]
    assert meta["parts"][segments]["checkpoints"] == {FLASH: True}
    assert meta["parts"][prompts]["checkpoints"] == {FLASH: False}
    assert [(p["gpus"], p["points"]) for p in meta["parts"].values()] == [
        (2, 1),
        (0, 2),
    ]
    assert meta["model_paths"] == {"target/" + FLASH: target, "draft": draft}
    launch = read(root / meta["parts"][segments]["input"])["launch"]
    assert launch["engine_arguments"] == engine
    # The prompt timer reads no engine argument, so its plan names no draft.
    assert read(root / meta["parts"][prompts]["input"])["launch"] == {
        **launch,
        "engine_arguments": {},
    }
    assert starts_of_parts(root, config, tmp_path) == [
        [("deepseek-v4.1-flash/dspark_segments", 1)],
        [("deepseek-v4.1-flash/server_prompt", 2)],
    ]
    # The worker accepts a missing draft from a part without GPUs, and only then.
    cpu_launches(monkeypatch)
    marker = local(root, prompts, tmp_path / "scratch", tmp_path / "result")
    assert marker["state"] == "SEALED" and marker["facts"]["models"] == meta["models"]
    with worker.database(tmp_path / "result/perfdb.sqlite") as db:
        assert db.execute("select count(*) from server_prompt").fetchone() == (2,)


@pytest.mark.parametrize(
    "case,gpus,reason",
    [
        (
            "companion",
            2,
            "no plan work item gives the run points of generic/calibration",
        ),
        ("draft", 2, "a launch on GPUs would lose the draft model"),
        ("environment", 8, "alone runs for another model or environment"),
        ("unread", 4, "engine_arguments: no Collection the job reaches reads it"),
    ],
)
def test_job_stays_whole_when_a_launch_cannot_stand_alone(tmp_path, case, gpus, reason):
    target, draft = models(tmp_path)
    engine = {"tp_size": 2, "speculative_draft_model_path": draft}
    if case == "companion":
        # Calibration takes its run points from the plan itself, and it reads
        # the all-reduce rows of its own run.
        entries, launch = {"sample": flash(target, None)}, {"engine_arguments": engine}
    elif case == "draft":
        # The GEMM launch reads no engine argument. It would measure on a GPU
        # without the draft that the bundle binds.
        entries = {"sample": flash(target, ["dspark_segments"]), "sweep": GEMM}
        launch = {"engine_arguments": engine}
    elif case == "environment":
        # Kimi-K3 declares a kernel path for every worker of a run that also
        # replays the full model. Alone, the fused MoE would measure another.
        entry = {
            "model": "moonshotai/Kimi-K3",
            "collections": ["trace_decode", "fused_moe"],
            "checkpoint": target,
            "grid": {
                "batch_size": [1],
                "decode_prefix_len": [4096],
                "tp_size": [8],
                "moe_ep_size": [1],
            },
        }
        entries, launch = {"model": entry}, {}
    else:
        # Upstream refuses the whole job. Its parts must not hide that.
        entries = {"sweep": GEMM, "reduce": REDUCE}
        launch = {"engine_arguments": {"tp_size": 2}}
    config = write_job(tmp_path / "job.json", entries, **launch)
    root = tmp_path / "bundle"
    result = prepare(Path(source), root, config=config, split=True)
    assert reason in result["split"] and result["parts"] == ["job"]
    model = {
        "companion": FLASH,
        "draft": FLASH,
        "environment": "moonshotai/Kimi-K3",
    }.get(case)
    assert inspect_bundle(root)["parts"] == {
        "job": {
            "input": "job.json",
            "kind": "config",
            "gpus": gpus,
            "digest": digest(config),
            **({"checkpoints": {model: True}} if model else {}),
        }
    }
    assert not (root / "plans").exists()


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("route", "does not route to exactly its start"),
        ("cover", "the parts omit or repeat work of the input"),
    ],
)
def test_failed_verification_leaves_the_input_whole(parts, tmp_path, fault, reason):
    target, _ = models(tmp_path)
    # Four work items of the speculative worker are one run point.
    config = write_job(tmp_path / "flash.json", {"sample": flash(target)})
    shutil.copyfile(parts / "perfdb.sqlite", tmp_path / "perfdb.sqlite")
    args = ("mi355x", "0.5.22", config)
    plain = run_helper(parts, tmp_path, parts / "planner.py", "config", *args)
    assert plain.returncode == 0, plain.stderr
    split = run_helper(parts, tmp_path, parts / "planner.py", "split-config", *args)
    assert split.returncode == 0, split.stderr
    assert len(json.loads(split.stdout)["parts"]) == 2
    shutil.rmtree(tmp_path / "plans")
    failed = run_helper(parts, tmp_path, "-c", SABOTAGE, fault, parts, config)
    assert failed.returncode == 0, failed.stderr
    planned = json.loads(failed.stdout)
    assert reason in planned.pop("split")
    assert planned == json.loads(plain.stdout)
    assert not (tmp_path / "plans").exists()


@pytest.mark.parametrize(
    "case,split,reason",
    [
        ("operation", True, "unknown collect-plan op 'nope'"),
        ("operation", False, "unknown collect-plan op 'nope'"),
        ("document", True, "not a complete plan of schema_version 4"),
        ("platform", True, "differs from its declared platform or format"),
    ],
)
def test_invalid_input_is_refused(parts, tmp_path, case, split, reason):
    options = {"split": True} if split else {}
    if case == "operation":
        nope = {"op": "nope", "grid": {"m": [1]}}
        options["config"] = write_job(tmp_path / "job.json", {"nope": nope})
    elif case == "document":
        options["plan"] = tmp_path / "job.json"
        options["plan"].write_text(json.dumps({"schema_version": 4}))
        options.setdefault("gpus", 1)
    else:
        # A complete plan is for the framework build that it names.
        plan = parts / "plans/02-1gpu-generic-ffn_block-and-1-more.json"
        options.update(plan=plan, framework="0.5.21")
    root = tmp_path / "bundles/bundle"
    with pytest.raises(InputError) as refused:
        prepare(Path(source), root, **options)
    assert reason in str(refused.value) and "\n" not in str(refused.value)
    assert isinstance(refused.value, ValueError)
    assert list(root.parent.iterdir()) == []


def test_planner_failure_is_not_an_invalid_input(tmp_path, monkeypatch):
    helpers = tmp_path / "helpers"
    helpers.mkdir()
    for filename in ("merge_release.py", "bridge.py", "seed.py", "LICENSE.Apache-2.0"):
        shutil.copyfile(build.HELPERS / filename, helpers / filename)
    (helpers / "planner.py").write_text("raise RuntimeError('planner unavailable')\n")
    monkeypatch.setattr(build, "HELPERS", helpers)
    with pytest.raises(subprocess.CalledProcessError) as failed:
        prepare(
            Path(source),
            tmp_path / "bundle",
            config=Path(__file__).with_name("gemm.yaml"),
            split=True,
        )
    assert failed.value.returncode == 1
    assert "planner unavailable" in failed.value.stderr
