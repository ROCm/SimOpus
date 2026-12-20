"""Opt-in CPU integration with a clean offline SimOpus checkout."""

import json
import os
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest
from collection_agent import worker
from collection_shared.bundle import environment, inspect_bundle
from collection_shared.common import digest, read
from conftest import git, local, prepare

source = os.getenv("SIMOPUS_COLLECTION_SOURCE")
pytestmark = pytest.mark.skipif(
    not source, reason="set SIMOPUS_COLLECTION_SOURCE to an isolated clean checkout"
)


def cpu_samples(monkeypatch, *timings):
    """Keep the production command and isolate hardware stubs to its subprocess."""
    original = worker.collect
    values = iter(timings)

    def fixture(cmd, env, work, dest, direct):
        # The command is validated before scratch exists. Install the fixture
        # only when the worker is ready to launch the actual Collector CLI.
        bundle = Path(env["PYTHONPATH"]).parent
        shutil.copyfile(
            Path(__file__).with_name("cpu_fixture.py"), work / "sitecustomize.py"
        )
        env["PYTHONPATH"] += os.pathsep + str(work)
        env["SIMOPUS_COLLECTION_TEST_SAMPLE_MS"] = str(next(values))
        env["SIMOPUS_COLLECTION_TEST_FRAMEWORK"] = read(bundle / "bundle.json")[
            "framework"
        ]
        return original(cmd, env, work, dest, direct)

    monkeypatch.setattr(worker, "collect", fixture)


@pytest.fixture(scope="module")
def gemm(tmp_path_factory):
    root = tmp_path_factory.mktemp("gemm") / "bundle"
    prepare(Path(source), root, config=Path(__file__).with_name("gemm.yaml"))
    return root


def test_seed_and_local_acceptance(gemm, tmp_path, monkeypatch):
    meta = inspect_bundle(gemm)
    seed = gemm / "perfdb.sqlite"
    before = digest(seed)
    assert meta["revision"] == git(Path(source), "rev-parse", "HEAD")
    assert not (gemm / "lib/tests").exists()
    assert {"planner.py", "bridge.py", "scripts/perfdb/merge_release.py"} <= meta[
        "files"
    ].keys()
    with worker.database(seed) as db:
        assert db.execute("select count(*) from op").fetchone()[0] > 0
        assert db.execute("select count(*) from run").fetchone() == (0,)
        assert db.execute("select count(*) from invocation").fetchone() == (0,)
    with pytest.raises(ValueError, match="already exists"):
        prepare(Path(source), gemm, config=Path(__file__).with_name("gemm.yaml"))

    cpu_samples(monkeypatch, 1, 2)
    output = tmp_path / "result"
    marker = local(gemm, "gemm", tmp_path / "scratch", output)
    assert marker["state"] == "SEALED" and marker["runs"] == [1]
    assert digest(seed) == before
    with worker.database(output / "perfdb.sqlite") as db:
        revision, command, plan = db.execute(
            "select source_revision, command, plan from invocation"
        ).fetchone()
        assert revision == meta["revision"]
        assert json.loads(command)[:4] == ["simopus", "collector", "--run", "--config"]
        assert db.execute("select count(*) from run_worker").fetchone() == (2,)
        assert db.execute("select count(*) from gemm").fetchone() == (8,)
        assert db.execute("select count(*) from run_gpu_check").fetchone() == (2,)

    # A plan exported by the real CLI must be accepted by the --plan path.
    path = tmp_path / "replay.json"
    path.write_text(plan)
    replay = tmp_path / "bundle"
    prepare(Path(source), replay, plan=path, gpus=1)
    assert (
        local(replay, "replay", tmp_path / "scratch", tmp_path / "other")["state"]
        == "SEALED"
    )
    assert digest(seed) == before


def test_completed_run_with_unsupported_points_is_sealed(gemm, tmp_path, monkeypatch):
    cpu_samples(monkeypatch, "partial")
    output = tmp_path / "partial"
    result = local(gemm, "gemm", tmp_path / "scratch", output)
    report = read(output / "collected.json")
    assert report["status"] == "collection_complete"
    assert report["runs"][0]["status"] == "completed"
    assert report["runs"][0]["rows"] == 4
    assert result["state"] == "SEALED" and not (output / "failed.json").exists()
    assert digest(output / "perfdb.sqlite") == result["digest"]
    with worker.database(output / "perfdb.sqlite") as db:
        assert db.execute("select count(*) from gemm").fetchone() == (4,)


LABEL = "deepseek-v4-1-flash-dspark_segments"
PARTS = [
    f"00-4gpu-1of2-{LABEL}",
    f"01-4gpu-2of2-{LABEL}",
    f"02-2gpu-1of4-{LABEL}",
    f"03-2gpu-2of4-{LABEL}",
    f"04-2gpu-3of4-{LABEL}",
    f"05-2gpu-4of4-{LABEL}",
]


def flash_job(path, checkpoint):
    """Write a DeepSeek V4.1 Flash job: one entry, both Engine sizes, 32 run points a size."""
    entry = {
        "model": "deepseek-ai/DeepSeek-V4.1-Flash",
        "collections": ["dspark_segments"],
        "grid": {
            "tp_size": [2, 4],
            "batch_size": [1, 2, 4, 8],
            "prefill_prefix_len": [0, 4096, 16384],
            "prefill_extend_len": [256, 1024],
            "decode_prefix_len": [4352, 16640],
        },
        "checkpoint": str(checkpoint),
    }
    job = {"schema_version": 3, "timeout": 7200, "collect": {"flash": entry}}
    path.write_text(json.dumps(job))
    return path


@pytest.fixture(scope="module")
def flash(tmp_path_factory):
    """A job that says what to collect, divided into two parts of four GPUs and four of two."""
    folder = tmp_path_factory.mktemp("flash")
    checkpoint = folder / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}")
    root = folder / "bundle"
    prepare(
        Path(source),
        root,
        config=flash_job(folder / "flash.json", checkpoint),
        split=True,
    )
    return root


def run_helper(bundle, work, script, *args, database=None):
    env = environment(bundle, work)
    env["SIMOPUS_PERFDB_DIR"] = str(database or work)
    return subprocess.run(
        [sys.executable, "-B", script, *args],
        env=env,
        cwd=work,
        text=True,
        capture_output=True,
        check=False,
    )


@pytest.mark.parametrize("change", ["shape", "source"])
def test_gemm_coverage_and_source_are_independent(gemm, tmp_path, monkeypatch, change):
    cpu_samples(monkeypatch, 1)
    original = tmp_path / "original"
    assert local(gemm, "gemm", tmp_path / "scratch", original)["state"] == "SEALED"
    copy = tmp_path / "perfdb.sqlite"
    shutil.copyfile(original / copy.name, copy)
    with closing(sqlite3.connect(copy)) as db, db:
        if change == "shape":
            assert db.execute("update gemm set m=129 where m=128").rowcount == 4
        else:
            assert db.execute(
                "select count(*) from gemm where kernel_source='aiter'"
            ).fetchone()[0]
            db.execute("delete from gemm where kernel_source <> 'aiter'")
            db.execute("update gemm set kernel_source='ck'")
        (tmp_path / "plan.json").write_text(
            db.execute("select plan from invocation").fetchone()[0]
        )
    result = run_helper(
        gemm,
        tmp_path,
        gemm / "bridge.py",
        inspect_bundle(gemm)["revision"],
        tmp_path,
        tmp_path / "plan.json",
        gemm / "job.yaml",
    )
    if change == "shape":
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode == 3
        assert "unplanned kernel source ck" in result.stderr


@pytest.fixture(scope="module")
def segments(flash, tmp_path_factory):
    """Check all DSpark work of the job before using the synthetic files in a merge."""
    base = tmp_path_factory.mktemp("segments")
    meta = inspect_bundle(flash)
    assert list(meta["parts"]) == PARTS
    sources = {}
    for part, spec in meta["parts"].items():
        folder = base / part
        folder.mkdir()
        plan = flash / spec["input"]
        made = run_helper(
            flash,
            folder,
            Path(__file__).with_name("segment_fixture.py"),
            flash / "perfdb.sqlite",
            plan,
        )
        assert made.returncode == 0, made.stderr
        verified = run_helper(
            flash, folder, flash / "bridge.py", meta["revision"], folder, plan
        )
        assert verified.returncode == 0, verified.stderr
        sources[part] = folder / "perfdb.sqlite"
        with worker.database(sources[part]) as db:
            assert db.execute("select count(*) from dspark_work").fetchone() == (
                spec["points"],
            )
    return sources


def test_parts_of_the_flash_job_merge(flash, segments, tmp_path):
    sources = list(segments.values())
    before = [digest(path) for path in sources]
    target = tmp_path / "merged/perfdb.sqlite"
    merged = run_helper(
        flash,
        tmp_path,
        flash / "scripts/perfdb/merge_release.py",
        target,
        *sources,
        database=flash,
    )
    assert merged.returncode == 0, merged.stderr
    assert [digest(path) for path in sources] == before
    with worker.database(target) as db:
        assert db.execute("pragma integrity_check").fetchall() == [("ok",)]
        assert db.execute("pragma foreign_key_check").fetchall() == []
        assert db.execute(
            "select count(*), count(distinct invocation_id), count(distinct stack_id) from run"
        ).fetchone() == (6, 6, 1)
        assert db.execute("select count(*) from dspark_work").fetchone() == (64,)
        assert db.execute("select count(*) from dspark_work_segment").fetchone() == (
            272,
        )


# A part of each Engine size that holds decode steps.
@pytest.mark.parametrize("part", [PARTS[0], PARTS[3]])
def test_partial_segment_coverage_and_zero_are_publishable(
    flash, segments, tmp_path, part
):
    plan = flash / "plans" / f"{part}.json"
    path = tmp_path / "perfdb.sqlite"
    revision = inspect_bundle(flash)["revision"]

    def verify():
        return run_helper(
            flash, tmp_path, flash / "bridge.py", revision, tmp_path, plan
        )

    original = segments[part].read_bytes()
    # Mutate only the disposable fixture, preserving row counts in two cases.
    for change in (
        "delete from dspark_work_segment where segment_kind='decode_proposal'",
        "update dspark_work_request set max_new_tokens=max_new_tokens+1 where position=1",
        "update dspark_work_segment set latency_ms=0",
    ):
        path.write_bytes(original)
        with closing(sqlite3.connect(path)) as db, db:
            assert db.execute(change).rowcount > 0
        before = digest(path)
        checked = verify()
        assert checked.returncode == 0, checked.stderr
        assert digest(path) == before


def test_empty_completed_run_is_preserved_in_merge(flash, segments, tmp_path):
    empty, full = list(segments.values())[:2]
    source = tmp_path / "empty.sqlite"
    shutil.copyfile(empty, source)
    with closing(sqlite3.connect(source)) as db, db:
        db.execute("pragma foreign_keys=on")
        for table in (
            "dspark_work_segment",
            "dspark_work_request",
            "dspark_work_decode",
            "dspark_work",
        ):
            db.execute(f"delete from {table}")
    before = digest(source), digest(full)
    target = tmp_path / "merged.sqlite"
    result = run_helper(
        flash,
        tmp_path,
        flash / "scripts/perfdb/merge_release.py",
        target,
        source,
        full,
        database=flash,
    )
    assert result.returncode == 0, result.stderr
    assert (digest(source), digest(full)) == before
    with worker.database(target) as db:
        assert db.execute("select status from run order by run_id").fetchall() == [
            ("completed",),
            ("completed",),
        ]
        assert db.execute("select distinct run_id from dspark_work").fetchall() == [
            (2,)
        ]
