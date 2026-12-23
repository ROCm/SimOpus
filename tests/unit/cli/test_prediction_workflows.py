"""Exercise the Dashboard handoff and the native recipes each prediction executes."""

import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
from types import SimpleNamespace

import pytest
import yaml

from simopus import sdk
from simopus.cli.simulator.configuration import expand_recipe

GITHUB = Path(__file__).resolve().parents[3] / ".github"
PREDICTION = GITHUB / "scripts/prediction"
PREPARE = runpy.run_path(str(PREDICTION / "dashboard_recipes.py"))["prepare"]


def workflow(name):
    path = GITHUB / f"workflows/{name}.yml"
    return yaml.load(path.read_text(), Loader=yaml.BaseLoader)


def test_dashboard_calls_three_independent_predictions_with_one_snapshot():
    jobs = workflow("predict-dashboard")["jobs"]
    assert set(jobs) == {"download", "estimator", "fixed", "agentx"}
    assert jobs["download"]["outputs"]["artifact_id"] == (
        "${{ steps.upload.outputs.artifact-id }}"
    )
    for key in ("estimator", "fixed", "agentx"):
        name = "predict-estimator" if key == "estimator" else f"predict-simulator-{key}"
        assert jobs[key] == {
            "needs": "download",
            "uses": f"./.github/workflows/{name}.yml",
            "with": {"perfdb_artifact_id": "${{ needs.download.outputs.artifact_id }}"},
        }
        child = workflow(name)
        assert set(child["on"]) == {"workflow_call", "workflow_dispatch"}
        assert child["permissions"] == {"contents": "read"}
        if key == "estimator":
            assert ".github/config/estimator/*.yaml" in str(child["jobs"])
            assert int(child["jobs"]["predict"]["timeout-minutes"]) > 0
        else:
            assert child["jobs"]["predict"]["with"]["suite"] == key
    simulate = workflow("predict-simulator")["jobs"]["simulate"]
    assert "'agentx' && 'prediction' || 'ubuntu-24.04'" in simulate["runs-on"]
    assert simulate["strategy"]["fail-fast"] == "false"


@pytest.mark.skipif(
    not all(shutil.which(tool) for tool in ("bash", "tar", "zstd", "jq")),
    reason="the CPU workflow unpacks a Zstandard archive on Ubuntu",
)
@pytest.mark.parametrize("failure", ["", "tp2_c4"])
def test_agentx_starts_all_replays_and_waits_for_every_exit(tmp_path, failure):
    job = workflow("predict-simulator")["jobs"]["simulate"]
    run = next(step["run"] for step in job["steps"] if "run" in step)
    archive = tmp_path / "archive"
    recipes = archive / "inputs/recipes"
    recipes.mkdir(parents=True)
    (archive / "runtime/work/scratch").mkdir(parents=True)
    (archive / "data").mkdir()
    (archive / "data/manifest.json").write_text("{}")
    source = GITHUB / "config/simulator/agentx.yaml"
    variants = yaml.safe_load(source.read_text())["grid"][0]["variants"]
    for name in variants:
        (recipes / f"{name}.yaml").touch()
    # No replay can finish until all its siblings have started. A serial loop
    # cannot pass the barrier. Check that each process gets its own scratch.
    runner = tmp_path / "python3"
    runner.write_text(
        """#!/bin/bash
set -eu
out=${!#}
name=${out##*/}
scratch="$ROOT/runtime/work/scratch/$name"
[[ "$6" == "SIMOPUS_SCRATCH_DIR=$scratch" && -d "$scratch" ]]
mkdir "$out"
for attempt in {1..250}; do
  started=("$RUNNER_TEMP"/predictions/*/)
  if (( ${#started[@]} == COUNT )); then
    mkdir "$out/case-000001"
    echo '{"wall_seconds": 60.7}' > "$out/case-000001/run.json"
    [[ "$name" != "$FAILURE" ]]
    exit
  fi
  sleep 0.02
done
exit 2
"""
    )
    runner.chmod(0o700)
    env = dict(
        os.environ,
        PATH=f"{tmp_path}:{os.environ['PATH']}",
        RUNNER_TEMP=str(tmp_path),
        GITHUB_STEP_SUMMARY=str(tmp_path / "summary"),
        ROOT=str(tmp_path / "root"),
        SUITE="agentx",
        VARIANT="all",
        COUNT=str(len(variants)),
        FAILURE=failure,
    )
    # A failed unpack must leave the same absolute path free for a re-run.
    (tmp_path / "simulator.tar.zst").write_bytes(b"truncated")
    result = subprocess.run(["bash", "-c", run], cwd=tmp_path, env=env, timeout=15)
    assert result.returncode != 0
    assert not Path(env["ROOT"]).exists()
    subprocess.run(
        ["tar", "--zstd", "-cf", "simulator.tar.zst", "-C", archive, "."],
        cwd=tmp_path,
        check=True,
    )
    result = subprocess.run(["bash", "-c", run], cwd=tmp_path, env=env, timeout=15)
    assert result.returncode == int(bool(failure))
    assert not Path(env["ROOT"]).exists()
    results = tmp_path / "predictions"
    assert {f.parts[-3] for f in results.glob("*/case-*/run.json")} == set(variants)
    if not failure:
        summary = (tmp_path / "summary").read_text()
        for name in variants:
            assert f"| {name} | 61 |" in summary


@pytest.mark.skipif(not shutil.which("bash"), reason="the workflow uses Bash")
def test_simulator_leaves_existing_directories_alone(tmp_path):
    job = workflow("predict-simulator")["jobs"]["simulate"]
    run = next(step["run"] for step in job["steps"] if "run" in step)
    root = tmp_path / "root"
    env = dict(os.environ, ROOT=str(root), RUNNER_TEMP=str(tmp_path))
    root.mkdir()
    marker = root / "other-job"
    marker.touch()
    result = subprocess.run(["bash", "-c", run], cwd=tmp_path, env=env)
    assert result.returncode != 0
    assert marker.exists()


@pytest.mark.skipif(
    not all(shutil.which(tool) for tool in ("bash", "jq", "sha256sum")),
    reason="the release jobs use Ubuntu tools",
)
def test_publish_and_read_the_same_release_then_reject_an_inconsistent_pair(tmp_path):
    gh = tmp_path / "gh"
    gh.write_text(
        """#!/bin/bash
set -eu
[[ $1 == release && $3 == dashboard-data-latest ]]
case "$2" in
  view) test -d release ;;
  create|upload)
    [[ "$4 $5" == "perfdb.sqlite manifest.json" ]]
    if [[ $2 == create ]]; then mkdir release; else test "$6" == --clobber; fi
    cp "$4" "$5" release/ ;;
  download)
    [[ "$4 $5 $6 $7 $8" == "--pattern perfdb.sqlite --pattern manifest.json --dir" ]]
    mkdir "$9"; cp release/* "$9" ;;
  *) exit 2 ;;
esac
"""
    )
    gh.chmod(0o700)
    env = dict(
        os.environ,
        PATH=f"{tmp_path}:{os.environ['PATH']}",
        GITHUB_SHA="a" * 40,
        GITHUB_REPOSITORY="owner/project",
        GITHUB_SERVER_URL="https://github.com",
        GITHUB_STEP_SUMMARY=str(tmp_path / "summary"),
        RUNNER_TEMP=str(tmp_path),
    )

    def execute(step, cwd=tmp_path):
        subprocess.run(["bash", "-c", step["run"]], cwd=cwd, env=env, check=True)

    publish = workflow("collect-dashboard")["jobs"]["publish"]["steps"][-1]
    action = yaml.safe_load((PREDICTION / "action.yml").read_text())
    fetch, snapshot, verify = action["runs"]["steps"]
    assert snapshot["with"]["digest-mismatch"] == "error"
    for contents in (b"first merge", b"second merge"):
        (tmp_path / "perfdb.sqlite").write_bytes(contents)
        record = {
            "file": "perfdb.sqlite",
            "digest": hashlib.sha256(contents).hexdigest(),
        }
        (tmp_path / "manifest.json").write_text(json.dumps({"database": record}))
        execute(publish)
    execute(fetch)
    data = tmp_path / "dashboard-data"
    execute(verify, data)
    assert (data / "perfdb.sqlite").read_bytes() == b"second merge"
    (data / "perfdb.sqlite").write_bytes(b"first merge")
    with pytest.raises(subprocess.CalledProcessError):
        execute(verify, data)
    (data / "perfdb.sqlite").unlink()
    with pytest.raises(subprocess.CalledProcessError):
        execute(verify, data)


@pytest.fixture
def collection(tmp_path, monkeypatch):
    runs = []

    def add(number, model):
        runs.append(
            dict(
                run_id=number,
                models=[model] if model else [],
                framework="sglang",
                framework_build="0.5.23.dev1+g123",
                started_at=f"2026-12-20T01:0{number}:25.123Z",
            )
        )

    def job(*numbers):
        return {"databases": [{"runs": {"1": number}} for number in numbers]}

    add(1, "Qwen/Qwen3.5-397B-A17B")
    add(2, None)  # The operation-only BF16 expert run.
    for number in (3, 4, 5):
        add(number, "deepseek-ai/DeepSeek-V4.1-Flash")
    manifest = {
        "origin": {"sha": "a" * 40},
        "inputs": [job(1, 2), job(3), job(4), job(5)],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    opened = []

    def open_runs(ids, *, perfdb_dir):
        assert perfdb_dir == tmp_path
        opened.append(ids)
        return SimpleNamespace(
            system="mi350x",
            framework_version="0.5.23",
            system_spec=SimpleNamespace(get=lambda group, key: 288 * 2**30),
        )

    monkeypatch.setattr(sdk, "list_runs", lambda data: runs)
    monkeypatch.setattr(sdk, "open_runs", open_runs)
    return runs, opened


def test_estimator_uses_its_collection_including_operation_only_runs(
    tmp_path, collection
):
    _, opened = collection
    source = GITHUB / "config/estimator/qwen35-bf16.yaml"
    output = tmp_path / "out"
    PREPARE(tmp_path, output, [source])
    bound = sdk.load_benchmark_recipe(output / "recipes" / source.name)
    assert opened == [[1, 2]]
    assert bound.perfdb_collected_at == ("2026-12-20T01:01Z", "2026-12-20T01:02Z")
    assert bound.platform.gpu == "mi350x"
    assert bound.framework.version == "0.5.23"
    assert bound.perfdb_release_id == "perfdb-" + "a" * 40
    assert len(sdk.expand_recipe(bound).cases) == 24
    assert (output / "manifest.json").read_bytes() == (
        tmp_path / "manifest.json"
    ).read_bytes()


@pytest.mark.parametrize(("suite", "count"), [("fixed", 18), ("agentx", 9)])
def test_shards_preserve_every_native_case_in_order(
    tmp_path, collection, capsys, suite, count
):
    _, opened = collection
    source = GITHUB / f"config/simulator/{suite}.yaml"
    output = tmp_path / "out"
    PREPARE(tmp_path, output, [source], tmp_path / "model")
    variants = json.loads(capsys.readouterr().out)
    assert len(variants) == count
    assert opened == [[3, 4, 5]]
    cases = [
        case
        for variant in variants
        for case in expand_recipe(output / f"recipes/{variant}.yaml")
    ]
    for before, after in zip(expand_recipe(source), cases, strict=True):
        assert (
            before.workload == after.workload and before.parameters == after.parameters
        )
        args, simulation, _ = after.settings
        assert args["model_path"] == str(tmp_path / "model")
        assert simulation["scheduler"]["backend_version"] == "0.5.23"
        assert simulation["platform"]["accelerator"]["name"] == "mi350x"
        assert simulation["predictor"] == before.settings[1]["predictor"]


def test_no_borrowing_a_different_model_or_mixing_releases(tmp_path, collection):
    runs, _ = collection
    with pytest.raises(ValueError, match="No Dashboard collection"):
        PREPARE(
            tmp_path, tmp_path / "missing", [GITHUB / "config/estimator/kimi-k3.yaml"]
        )
    runs[-1]["framework_build"] = "0.5.22"
    with pytest.raises(ValueError, match="one sglang release"):
        PREPARE(tmp_path, tmp_path / "mixed", [GITHUB / "config/simulator/agentx.yaml"])


def test_splitting_cannot_hide_duplicate_grid_selections(tmp_path, collection):
    source = GITHUB / "config/simulator/agentx.yaml"
    recipe = yaml.safe_load(source.read_text())
    recipe["grid"][0]["select"] = ["tp2_c1", "tp2_c1"]
    invalid = tmp_path / "duplicate.yaml"
    invalid.write_text(yaml.safe_dump(recipe))
    with pytest.raises(ValueError, match="duplicate grid combination"):
        PREPARE(tmp_path, tmp_path / "out", [invalid])
