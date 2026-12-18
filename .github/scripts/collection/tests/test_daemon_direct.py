"""Direct config and plan inputs through the Daemon, with a real SimOpus wheel.

The isolated builder and merger run as separate processes, exactly as in a
deployment. Only the hardware is simulated, inside the collector's subprocess.
"""

import io
import json
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest
from conftest import git, prepare
from perfctl.common import digest
from perfctl.site import Site
from test_upstream import cpu_samples

source = os.getenv("SIMOPUS_COLLECTION_SOURCE")
pytestmark = pytest.mark.skipif(
    not source, reason="set SIMOPUS_COLLECTION_SOURCE to an isolated clean checkout"
)
GEMM = Path(__file__).with_name("gemm.yaml")


@pytest.fixture
def direct(lab, tmp_path, monkeypatch):
    """A Daemon that builds direct inputs in a child process and merges there too."""
    from simopus_collection_daemon import config
    from simopus_collection_daemon.daemon import Daemon

    # Child processes run with a clean environment, including no PYTHONPATH.
    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    _, site, *_ = lab
    # Serve the isolated commit through a test-only local ref.
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    git(upstream, "init", "--bare", "-q")
    git(upstream, "fetch", "-q", "--update-shallow", source, "HEAD:refs/heads/main")
    settings = tmp_path / "builder.json"
    settings.write_text(
        json.dumps(dict(root=str(tmp_path / "builder"), inputs={"models": []}))
    )
    entry = [sys.executable, "-B", "-m", "perfctl"]
    path = tmp_path / "daemon.json"
    path.write_text(
        json.dumps(
            dict(
                data=str(tmp_path / "daemon"),
                socket=str(tmp_path / "daemon.sock"),
                source=str(upstream),
                source_id="authorized",
                default_site="test",
                sites={"test": dict(site, direct_inputs=True, features=["direct"])},
                defaults=dict(gpu="mi355x", framework="0.5.22"),
                isolation=dict(
                    builder=[*entry, "builder", str(settings)],
                    merger=[*entry, "merger", str(settings)],
                ),
                interval=1,
            )
        )
    )
    return Daemon(config.load(path)), site


def submitted(kind, path):
    return dict(
        input=dict(kind=kind, name=path.name, text=path.read_text()),
        simopus_revision="main",
    )


def rows(path, query):
    with closing(sqlite3.connect(path)) as db:
        return db.execute(query).fetchall()


def test_config_is_built_installed_measured_and_delivered(direct, monkeypatch):
    daemon, site = direct
    daemon.handler.submit(submitted("config", GEMM) | {"request": "d1"})
    daemon.round()
    status = daemon.handler.status("d1")
    assert status["status"] == "ACTIVE", status
    [task] = status["tasks"]
    # One launch stays one task, named after the job file like a local collection.
    assert (task["task"], task["status"], task["gpus"]) == ("gemm", "QUEUED", 1)
    request = daemon.store.get_request("d1")
    bundle = request["resolved"]["bundle"]
    # The archive is kept by content, and the site stores the bundle the same way.
    assert daemon.paths.bundle(bundle).is_file()
    folder = Site(site).bundle(
        dict(revision=request["resolved"]["revision"], bundle=bundle)
    )
    assert folder.name == bundle and (folder / "bundle.json").is_file()
    cpu_samples(monkeypatch, 3)
    assert Site(site).work(task["attempt"])["state"] == "SEALED"
    daemon.round()
    assert daemon.handler.status("d1")["status"] == "READY"
    result, entry = daemon.handler.result("d1", "perfdb.sqlite")
    assert digest(result) == entry["digest"]
    assert rows(result, "select count(*), min(latency_ms) from gemm") == [(8, 3.0)]
    manifest = json.loads(daemon.handler.result("d1", "manifest.json")[0].read_bytes())
    assert manifest["input"]["name"] == "gemm.yaml" and manifest["bundle"] == bundle
    # A second request for the same input reuses the build instead of repeating it.
    daemon.handler.submit(submitted("config", GEMM) | {"request": "d2"})
    daemon.round()
    assert daemon.store.get_request("d2")["resolved"]["bundle"] == bundle


def test_invalid_config_needs_attention_and_never_reaches_a_site(direct, tmp_path):
    daemon, site = direct
    broken = tmp_path / "broken.yaml"
    broken.write_text(GEMM.read_text().replace("op: gemm", "op: no_such_operation"))
    daemon.handler.submit(submitted("config", broken) | {"request": "bad"})
    daemon.round()
    status = daemon.handler.status("bad")
    assert status["status"] == "NEEDS_ATTENTION" and not status["tasks"]
    assert "no_such_operation" in status["detail"]
    [failure] = daemon.handler.failures("bad")["failures"]
    assert failure["task"] is None and "no_such_operation" in failure["reason"]
    assert not Site(site).root.joinpath("attempts").exists()
    # Sending the same request again returns the same verdict without a rebuild.
    daemon.round()
    assert daemon.handler.status("bad")["status"] == "NEEDS_ATTENTION"


def test_site_without_opt_in_refuses_before_any_claim(direct):
    daemon, site = direct
    daemon.cfg["sites"]["test"].pop("direct_inputs")
    daemon.handler.submit(submitted("config", GEMM) | {"request": "d1"})
    daemon.round()
    status = daemon.handler.status("d1")
    [task] = status["tasks"]
    assert status["status"] == "NEEDS_ATTENTION" and task["status"] == "NEEDS_ATTENTION"
    assert "direct inputs" in task["reason"] and task["remaining"] == 1
    folder = Site(site).folder(task["attempt"])
    assert (folder / "rejected.json").is_file() and not (folder / "claimed").exists()


def test_flash_family_becomes_twelve_tasks_and_one_merged_delivery(
    direct, lab, tmp_path, monkeypatch
):
    """The full Flash plan through both queues, two sites and the isolated merger."""
    import shutil

    from perfctl import worker
    from perfctl.build import inspect_bundle
    from perfctl.common import publish
    from perfctl.delivery import pack_bundle
    from test_upstream import run_helper

    daemon, gpu = direct
    src = Path(source).resolve()
    rev = git(src, "rev-parse", "HEAD")
    # Both sites hold the two models where the profile names them.
    gpu["model_mounts"] = {
        str(tmp_path / role): str(tmp_path / role) for role in ("target", "draft")
    }
    daemon.cfg["sites"]["test"]["model_mounts"] = gpu["model_mounts"]
    host = dict(
        gpu, root=str(tmp_path / "host"), scratch=str(tmp_path / "host-scratch")
    )
    daemon.cfg["sites"]["host"] = host
    daemon.cfg["profiles"] = {
        "flash": {"sites": ["test", "host"], "routes": {"prompts": "host"}}
    }
    for role in ("target", "draft"):
        folder = tmp_path / role
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps({"fixture": role}))
    request = dict(
        request="flash", input=dict(kind="profile", name="flash"), simopus_revision=rev
    )
    daemon.handler.submit(request)
    daemon.round()
    # Nothing is staged yet. The request waits and says what it waits for.
    waiting = daemon.handler.status("flash")
    assert waiting["status"] == "PLANNING" and "staged" in waiting["detail"]
    bundle = Path(gpu["root"]) / "builds" / rev / "flash"
    prepare(
        src,
        bundle,
        family=True,
        framework="0.5.21",
        checkpoint=str(tmp_path / "target"),
        draft=str(tmp_path / "draft"),
    )
    models = inspect_bundle(bundle)["models"]
    shutil.copytree(bundle, Path(host["root"]) / "builds" / rev / "flash")
    daemon.planning.clear()
    daemon.round()
    status = daemon.handler.status("flash")
    tasks = {task["task"]: task for task in status["tasks"]}
    assert status["status"] == "ACTIVE" and len(tasks) == 12
    assert all(task["status"] == "QUEUED" for task in tasks.values())
    assert sorted(task["gpus"] for task in tasks.values()) == [0] + [2] * 7 + [4] * 4
    assert {task["site"] for key, task in tasks.items() if key != "prompts"} == {"test"}
    assert tasks["prompts"]["site"] == "host"

    def sdk_samples(cmd, env, work, dest, direct):
        plan = Path(cmd[cmd.index("--plan") + 1])
        sample = tmp_path / plan.stem
        sample.mkdir()
        made = run_helper(
            bundle,
            sample,
            Path(__file__).with_name("segment_fixture.py"),
            bundle / "perfdb.sqlite",
            plan,
        )
        assert made.returncode == 0, made.stderr
        with (
            worker.database(sample / "perfdb.sqlite") as db,
            closing(sqlite3.connect(work / "perfdb.sqlite")) as scratch,
        ):
            [(invocation, run, state)] = db.execute(
                "select invocation_id,run_id,status from run"
            )
            db.backup(scratch)
        publish(
            work / "stdout",
            dict(
                status="collection_complete",
                invocation_id=invocation,
                runs=[dict(run_id=run, status=state)],
            ),
        )
        return 0

    for key, task in tasks.items():
        with monkeypatch.context() as patch:
            if key == "prompts":
                cpu_samples(patch, 1)
            else:
                patch.setattr(worker, "collect", sdk_samples)
            sealed = Site(daemon.cfg["sites"][task["site"]]).work(task["attempt"])
            assert sealed["state"] == "SEALED" and sealed["facts"]["models"] == models
    daemon.round()
    # Every task is accepted, but the merger's bundle is not in bundles/ yet.
    stuck = daemon.handler.status("flash")
    assert stuck["status"] == "AGGREGATING" and "bundles/" in stuck["detail"]
    assert all(task["status"] == "ACCEPTED" for task in stuck["tasks"])
    # An administrator copies the staged bundle beside the Daemon, as an archive.
    pack_bundle(
        bundle,
        daemon.paths.bundle(daemon.store.get_request("flash")["resolved"]["bundle"]),
    )
    daemon.aggregator.after.clear()
    daemon.round()
    merged = daemon.handler.status("flash")
    assert merged["status"] == "READY"
    assert {entry["name"] for entry in merged["files"]} == {
        "manifest.json",
        "perfdb.sqlite",
    }
    path, entry = daemon.handler.result("flash", "perfdb.sqlite")
    assert digest(path) == entry["digest"]
    assert rows(path, "pragma integrity_check") == [("ok",)]
    assert rows(path, "pragma foreign_key_check") == []
    assert rows(path, "select count(*), count(distinct stack_id) from run") == [(12, 1)]
    assert rows(path, "select count(*) from dspark_work") == [(1301,)]
    assert rows(path, "select count(*) from server_prompt") == [(128,)]
    manifest = json.loads(
        daemon.handler.result("flash", "manifest.json")[0].read_bytes()
    )
    assert manifest["databases"][0]["merged"] and len(manifest["tasks"]) == 12
    assert len(manifest["merge"]["inputs"]) == 12
    assert {source["site"] for source in manifest["tasks"]} == {"test", "host"}


def test_job_with_several_launches_runs_as_tasks_and_merges(direct, monkeypatch):
    """One task per launch, each its own site job, merged back into one PerfDB."""
    from test_split_planning import cpu_launches

    daemon, site = direct
    job = Path(__file__).with_name("operators.yaml")
    daemon.handler.submit(submitted("config", job) | {"request": "ops"})
    daemon.round()
    status = daemon.handler.status("ops")
    tasks = {task["task"]: task for task in status["tasks"]}
    assert status["status"] == "ACTIVE"
    assert {key: task["gpus"] for key, task in tasks.items()} == {
        "00-generic-allreduce": 2,
        "01-generic-ffn_block": 1,
        "02-generic-gemm": 1,
    }
    # Every task was submitted on its own. Nothing waits for another task.
    assert all(task["status"] == "QUEUED" for task in tasks.values())
    assert len({task["attempt"] for task in tasks.values()}) == 3
    cpu_launches(monkeypatch)
    for task in tasks.values():
        assert Site(site).work(task["attempt"])["state"] == "SEALED"
    daemon.round()
    status = daemon.handler.status("ops")
    assert status["status"] == "READY", status["detail"]
    assert {entry["name"] for entry in status["files"]} == {
        "manifest.json",
        "perfdb.sqlite",
    }
    path, entry = daemon.handler.result("ops", "perfdb.sqlite")
    assert digest(path) == entry["digest"]
    assert rows(path, "pragma foreign_key_check") == []
    assert rows(path, "select count(*), count(distinct invocation_id) from run") == [
        (3, 3)
    ]
    for table, count in (("gemm", 8), ("ffn_block", 2), ("allreduce", 2)):
        assert rows(path, f"select count(*) from {table}") == [(count,)]
    manifest = json.loads(daemon.handler.result("ops", "manifest.json")[0].read_bytes())
    assert manifest["databases"] == [
        dict(
            file="perfdb.sqlite",
            merged=True,
            tasks=sorted(tasks),
            digest=entry["digest"],
            size=entry["size"],
        )
    ]
    assert [source["task"] for source in manifest["tasks"]] == sorted(tasks)
    assert len(manifest["merge"]["inputs"]) == 3
    # The accepted task databases are still there, untouched by the merge.
    for source in manifest["tasks"]:
        kept = daemon.paths.task("ops", source["task"])
        assert digest(kept) == source["digest"]


def test_job_of_two_engine_sizes_goes_to_the_site_whose_gpu_plans_it(direct, tmp_path):
    """One job and no site named: the Daemon divides it and finds its site."""
    daemon, site = direct
    models = tmp_path / "models"
    checkpoint = models / "flash"
    checkpoint.mkdir(parents=True)
    (checkpoint / "config.json").write_text("{}")
    # The builder may read the model, and the second site shows it to a collector.
    builder = dict(root=str(tmp_path / "builder"), inputs={"models": [str(models)]})
    (tmp_path / "builder.json").write_text(json.dumps(builder))
    daemon.cfg["sites"]["other"] = dict(
        daemon.cfg["sites"]["test"],
        root=str(tmp_path / "other"),
        scratch=str(tmp_path / "other-scratch"),
        model_mounts={str(models): str(models)},
    )
    # The default site measures a GPU model on which SimOpus supports no model.
    daemon.cfg["sites"]["test"]["gpu"] = "mi325x"
    entry = {
        "model": "deepseek-ai/DeepSeek-V4.1-Flash",
        "collections": ["dspark_segments"],
        "grid": {
            "batch_size": [1],
            "prefill_prefix_len": [0, 4096],
            "prefill_extend_len": [256],
            "tp_size": [2, 4],
        },
        "checkpoint": str(checkpoint),
    }
    job = tmp_path / "flash.json"
    job.write_text(json.dumps({"schema_version": 3, "collect": {"flash": entry}}))
    daemon.handler.submit(submitted("config", job) | {"request": "sizes"})
    daemon.round()
    status = daemon.handler.status("sizes")
    assert (status["status"], status["site"]) == ("ACTIVE", "other"), status
    label = "deepseek-v4-1-flash-dspark_segments"
    # An Engine for each size and cached prefix, each a site job of its own.
    assert {task["task"]: task["gpus"] for task in status["tasks"]} == {
        f"00-tp2-prefix-0-{label}": 2,
        f"01-tp2-prefix-4096-{label}": 2,
        f"02-tp4-prefix-0-{label}": 4,
        f"03-tp4-prefix-4096-{label}": 4,
    }
    assert {(task["site"], task["status"]) for task in status["tasks"]} == {
        ("other", "QUEUED")
    }
    fixed = daemon.store.get_request("sizes")["resolved"]
    assert (fixed["gpu"], fixed["conditions"]["gpu"]) == ("mi355x", "mi355x")
    (refused,) = fixed["refused"]
    assert refused.startswith("test: ") and "mi325x" in refused
    assert not Path(daemon.cfg["sites"]["test"]["root"]).joinpath("attempts").exists()


def test_profile_build_survives_source_loss_and_refuses_changed_inputs(
    direct, tmp_path
):
    """Admission keeps the selected tree. The builder still checks the approved recipe."""
    import shutil

    from perfctl.common import read
    from perfctl.delivery import recipe_id
    from simopus_collection_daemon.daemon import Daemon

    daemon, site = direct
    job = tmp_path / "gemm.yaml"
    shutil.copyfile(GEMM, job)
    settings = tmp_path / "builder.json"
    builder = read(settings)
    builder["profiles"] = {"auto": {"config": str(job)}}
    settings.write_text(json.dumps(builder))
    recipe = recipe_id(builder, "auto")
    daemon.cfg["profiles"] = {"auto": {"sites": ["test"], "recipe": recipe}}
    daemon.handler.submit(
        dict(
            request="auto",
            input=dict(kind="profile", name="auto"),
            simopus_revision="main",
        )
    )
    fixed = daemon.store.get_request("auto")["resolved"]
    pack = fixed["source_pack"]
    upstream = Path(daemon.cfg["source"])
    assert pack["tree"] == git(upstream, "rev-parse", "main^{tree}")
    assert digest(daemon.paths.pack(pack["digest"])) == pack["digest"]
    assert "package" not in fixed
    assert not (Path(site["root"]) / "attempts").exists()
    shutil.rmtree(upstream)
    daemon.store.close()
    restarted = Daemon(daemon.cfg)
    job.write_text("changed")
    restarted.round()
    assert restarted.handler.status("auto")["status"] == "PLANNING"
    assert "changed approved build inputs" in restarted.handler.status("auto")["detail"]
    assert not (Path(site["root"]) / "attempts").exists()
    shutil.copyfile(GEMM, job)
    restarted.planning.clear()
    restarted.round()
    status = restarted.handler.status("auto")
    assert status["status"] == "ACTIVE", status
    bundle = Path(site["root"]) / "builds" / fixed["revision"] / "auto"
    assert read(bundle / "bundle.json")["revision"] == fixed["revision"]
    assert not (bundle / ".git").exists()


def test_collector_command_is_collected_and_fills_its_perfdb(
    direct, sock, tmp_path, monkeypatch
):
    from simopus.cli import main as simopus
    from simopus_collection_daemon import client
    from test_daemon_delivery import operating

    daemon, site = direct
    daemon.cfg["socket"] = sock
    cpu_samples(monkeypatch, 3)
    out = tmp_path / "result" / "perfdb"
    # The new PerfDB of a workflow job, made by the code that asks for the collection.
    assert simopus(["perfdb", "--init", "--perfdb-dir", str(out)]) == 0
    assert rows(out / "perfdb.sqlite", "select count(*) from run") == [(0,)]
    command = ["--config", str(GEMM), "--perfdb-dir", str(out)]
    log = io.StringIO()
    with operating(daemon, {"test": site}):
        code = client.collector_run(
            sock,
            command,
            git(source, "rev-parse", "HEAD"),
            grace=0,
            interval=0.01,
            environ={},
            log=log,
        )
    assert code == 0, log.getvalue()
    # The directory now holds what a collection on this machine would have left.
    assert rows(
        out / "perfdb.sqlite", "select count(*), min(latency_ms) from gemm"
    ) == [(8, 3.0)]
    assert rows(out / "perfdb.sqlite", "select status from run") == [("completed",)]
    assert simopus(["perfdb", "--list", "--perfdb-dir", str(out)]) == 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["input"]["name"] == "gemm.yaml"
    assert manifest["revision"] == git(source, "rev-parse", "HEAD")
    [request] = daemon.handler.status()["requests"]
    assert request["status"] == "DELIVERED"
