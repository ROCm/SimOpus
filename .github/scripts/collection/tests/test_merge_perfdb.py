"""Merge standalone files and workflow deliveries with overlapping local IDs."""

import json
import os
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest
from daemon.client import input_name
from shared.common import digest, read
from shared.perfdb import database

pytest.importorskip("simopus.sdk")
from merge_perfdb import merge_perfdb, workflow_configs  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[1] / "merge_perfdb.py"
WORKFLOW = SCRIPT.parents[2] / "workflows/collect-dashboard.yml"
CONFIGS = workflow_configs(WORKFLOW)
CURRENT = dict(repository="owner/repo", sha="a" * 40, run_id="123", run_attempt="2")


def identity(path):
    return dict(size=path.stat().st_size, digest=digest(path))


def sample(seed, path, index):
    """Write only synthetic test rows, one empty run and one observed zero."""
    path.parent.mkdir(exist_ok=True)
    shutil.copyfile(seed, path)
    stamp = f"2026-01-01T00:00:{index:02}.000000Z"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(
            "INSERT INTO invocation VALUES (1, ?, '[]', '{}', 'fixture', ?)",
            (stamp, CURRENT["sha"]),
        )
        db.execute(
            "INSERT INTO stack VALUES (1, 'test', ?, 'a', NULL, 'b', 'c', 'd', 'e', NULL)",
            (str(index % 2),),
        )
        db.execute(
            "INSERT INTO run (run_id, gpu, status, started_at, ended_at, stack_id, "
            "invocation_id, stderr) VALUES (1, 'mi355x', 'completed', ?, ?, 1, 1, ?)",
            (stamp, stamp, f"log {index}"),
        )
        db.execute("INSERT INTO run_worker VALUES (1, 0, ?)", (json.dumps([index]),))
        db.execute(
            "INSERT INTO calibration VALUES ('layer_overhead/1/test/model', ?)",
            (json.dumps({"test": index}),),
        )
        if index:
            db.execute(
                "INSERT INTO allreduce VALUES (1, 'test', 2, 42, ?)", (index - 1.0,)
            )


@pytest.fixture
def dashboard(tmp_path):
    seed = tmp_path / "seed/perfdb.sqlite"
    subprocess.run(
        [
            sys.executable,
            Path(__file__).parents[1] / "daemon/helpers/seed.py",
            seed,
        ],
        check=True,
    )
    for index, config in enumerate(sorted(CONFIGS)):
        artifact = tmp_path / f"inputs/result-{index}"
        artifact.mkdir(parents=True)
        files = ["perfdb.sqlite"] if index < 7 else ["tasks/a.sqlite", "tasks/b.sqlite"]
        databases, tasks = [], []
        for offset, filename in enumerate(files):
            path = artifact / filename
            sample(seed, path, index + offset)
            task = path.stem
            tasks.append(dict(task=task))
            databases.append(dict(file=filename, tasks=[task], **identity(path)))
        receipt = dict(
            origin=CURRENT | {"run_attempt": "1"},
            source=CURRENT["repository"],
            revision=CURRENT["sha"],
            request=f"r{index}",
            input=dict(
                kind="config", name=input_name(config, "config"), **identity(config)
            ),
            tasks=tasks,
            databases=databases,
        )
        (artifact / "manifest.json").write_text(json.dumps(receipt))
    return tmp_path


def test_dashboard_preserves_each_input_and_maps_every_run(dashboard):
    inputs = dashboard / "inputs"
    before = {p: digest(p) for p in inputs.rglob("*") if p.is_file()}
    merge_perfdb(
        dashboard / "result",
        sorted((dashboard / "inputs").iterdir()),
        configs=CONFIGS,
        current=CURRENT,
    )
    assert all(digest(path) == value for path, value in before.items())
    folder = dashboard / "result"
    receipt = read(folder / "manifest.json")
    output = folder / "perfdb.sqlite"
    assert receipt["database"] == dict(file=output.name, **identity(output))
    assert receipt["origin"] == CURRENT
    assert len(receipt["inputs"]) == 8
    assert "gemm.yaml" not in {item["config"] for item in receipt["inputs"]}
    assert [
        entry["runs"] for item in receipt["inputs"] for entry in item["databases"]
    ] == [{"1": i} for i in range(1, 10)]
    for item in receipt["inputs"]:
        assert item["manifest_digest"] == digest(
            inputs / item["artifact"] / "manifest.json"
        )
    with database(output) as db:
        assert db.execute("pragma foreign_key_check").fetchall() == []
        assert db.execute(
            "SELECT run_id, stderr, spec, framework_build, latency_ms FROM run "
            "JOIN stack USING (stack_id) JOIN run_worker USING (run_id) "
            "LEFT JOIN allreduce USING (run_id) ORDER BY run_id"
        ).fetchall() == [
            (i + 1, f"log {i}", json.dumps([i]), str(i % 2), i - 1.0 if i else None)
            for i in range(9)
        ]
        assert dict(db.execute("SELECT * FROM calibration")) == {
            f"layer_overhead/{i + 1}/test/model": json.dumps({"test": i})
            for i in range(9)
        }


@pytest.mark.parametrize(
    "change,reason",
    [
        ("missing", "missing workflow"),
        ("repeat", "repeated configuration"),
        ("gemm", "unexpected, changed or repeated configuration"),
        ("config", "changed or repeated"),
        ("run", "foreign workflow"),
        ("revision", "foreign workflow"),
        ("source", "foreign collection revision"),
        ("damage", "damaged PerfDB"),
        ("missing_task", "one database for each task"),
        ("escape", "one database for each task"),
    ],
)
def test_dashboard_does_not_publish_a_misidentified_or_incomplete_set(
    dashboard, change, reason
):
    folder = dashboard / "inputs/result-7"
    path = folder / "manifest.json"
    obj = read(path)
    if change == "missing":
        folder.rename(dashboard / "removed")
    elif change == "repeat":
        obj["input"] = read(folder.parent / "result-0/manifest.json")["input"]
    elif change == "gemm":
        gemm = CONFIGS[0].with_name("gemm.yaml")
        obj["input"] = dict(
            kind="config", name=input_name(gemm, "config"), **identity(gemm)
        )
    elif change == "config":
        obj["input"]["digest"] = "0" * 64
    elif change == "run":
        obj["origin"]["run_id"] = "456"
    elif change == "revision":
        obj["revision"] = "b" * 40
    elif change == "source":
        dbfile = folder / "tasks/a.sqlite"
        with closing(sqlite3.connect(dbfile)) as db, db:
            db.execute("UPDATE invocation SET source_revision = 'foreign'")
        obj["databases"][0].update(identity(dbfile))
    elif change == "damage":
        obj["databases"][0]["digest"] = "0" * 64
    elif change == "missing_task":
        obj["databases"].pop()
    elif change == "escape":
        obj["databases"][0]["file"] = "../result-1/perfdb.sqlite"
    if path.exists():
        path.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match=reason):
        merge_perfdb(
            dashboard / "result",
            sorted((dashboard / "inputs").iterdir()),
            configs=CONFIGS,
            current=CURRENT,
        )
    assert not (dashboard / "result").exists()


def test_generic_cli_keeps_zero_values_failed_runs_and_same_start_times(dashboard):
    first = dashboard / "inputs/result-1/perfdb.sqlite"
    other = dashboard / "independent.sqlite"
    sample(dashboard / "seed/perfdb.sqlite", other, 2)
    with closing(sqlite3.connect(other)) as db, db:
        db.execute(
            "UPDATE run SET status='failed', started_at='2026-01-01T00:00:01.000000Z'"
        )
        db.execute("UPDATE invocation SET source_revision='older', plan=NULL")
    before = [digest(p) for p in (first, other)]
    result = dashboard / "new result"
    env = {k: v for k, v in os.environ.items() if not k.startswith("GITHUB_")}
    env["SIMOPUS_PERFDB_DIR"] = str(dashboard / "absent")
    subprocess.run(
        [sys.executable, SCRIPT, "--output", result, first, other],
        env=env,
        cwd=dashboard,
        check=True,
    )
    receipt = read(result / "manifest.json")
    assert receipt["origin"] is None
    entries = [item["databases"][0] for item in receipt["inputs"]]
    assert (
        [entry["digest"] for entry in entries]
        == before
        == [digest(p) for p in (first, other)]
    )
    assert [entry["runs"] for entry in entries] == [{"1": 1}, {"1": 2}]
    with database(result / "perfdb.sqlite") as db:
        assert db.execute(
            "SELECT run_id,status,stderr,latency_ms FROM run JOIN allreduce USING(run_id) ORDER BY run_id"
        ).fetchall() == [(1, "completed", "log 1", 0.0), (2, "failed", "log 2", 1.0)]
    assert not (dashboard / "absent").exists()


def test_generic_accepts_mixed_sources_and_split_artifacts(dashboard):
    output = dashboard / "output"
    folders = dashboard / "inputs"
    merge_perfdb(output, [folders / "result-7", folders / "result-0/perfdb.sqlite"])
    receipt = read(output / "manifest.json")
    split, standalone = receipt["inputs"]
    assert split["artifact"] == "result-7" and split["request"] == "r7"
    assert [entry["runs"] for entry in split["databases"]] == [{"1": 1}, {"1": 2}]
    assert standalone["databases"][0]["runs"] == {"1": 3}


def test_workflow_cli_derives_the_expected_set_from_its_caller(dashboard):
    inputs = dashboard / "inputs"
    branch = sorted(CONFIGS)[:2]
    workflow = dashboard / "collect-pair.yml"
    workflow.write_text(
        json.dumps(
            {
                "jobs": {
                    "left": {"name": branch[0].stem},
                    "right": {"name": branch[1].stem},
                    "merge": {"needs": ["left", "right"]},
                }
            }
        )
    )
    env = dict(
        os.environ,
        GITHUB_ACTIONS="true",
        **{"GITHUB_" + k.upper(): v for k, v in CURRENT.items()},
    )
    output = dashboard / "pair"
    subprocess.run(
        [
            sys.executable,
            SCRIPT,
            "--workflow",
            workflow,
            "--output",
            output,
            inputs / "result-0",
            inputs / "result-1",
        ],
        cwd=dashboard,
        env=env,
        check=True,
    )
    receipt = read(output / "manifest.json")
    assert [item["config"] for item in receipt["inputs"]] == [p.name for p in branch]
    assert receipt["origin"]["run_id"] == CURRENT["run_id"]


@pytest.mark.parametrize(
    "fault",
    [
        "repeat",
        "bad-schema",
        "foreign-key",
        "wal",
        "existing",
        "unverified",
        "no-origin",
    ],
)
def test_merge_does_not_publish_partial_output_or_replace_a_file(dashboard, fault):
    first = dashboard / "inputs/result-0/perfdb.sqlite"
    second = dashboard / "inputs/result-1/perfdb.sqlite"
    out = dashboard / "result"
    options = {}
    if fault == "repeat":
        second = first
    elif fault == "bad-schema":
        with closing(sqlite3.connect(second)) as db, db:
            db.execute("CREATE TABLE other(value)")
    elif fault == "foreign-key":
        with closing(sqlite3.connect(second)) as db, db:
            db.execute("PRAGMA foreign_keys=OFF")
            db.execute("UPDATE run SET invocation_id=999")
    elif fault == "wal":
        Path(str(second) + "-wal").touch()
    elif fault == "existing":
        out.mkdir()
        (out / "perfdb.sqlite").write_bytes(b"original")
    elif fault in ("unverified", "no-origin"):
        options = dict(
            configs=CONFIGS, current=CURRENT if fault == "unverified" else None
        )
    before = [digest(first), digest(second)]
    with pytest.raises(ValueError):
        merge_perfdb(out, [first, second], **options)
    assert before == [digest(first), digest(second)]
    if fault == "existing":
        assert (out / "perfdb.sqlite").read_bytes() == b"original"
    else:
        assert not out.exists()
