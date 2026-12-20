"""Combine the Dashboard workflow's own collection artifacts into one PerfDB."""

import sys
from pathlib import Path

import yaml
from collection_daemon.client import input_name, origin
from collection_daemon.helpers.merge_release import merge
from collection_daemon.state import matches
from collection_shared.common import digest, has_receipt, name, publish, read, require
from collection_shared.perfdb import database


def dashboard_configs():
    """Only the jobs required by the Dashboard merge contribute a PerfDB."""
    collection = Path(__file__).resolve().parent
    workflow = collection.parents[1] / "workflows/collect-dashboard.yml"
    jobs = yaml.safe_load(workflow.read_text())["jobs"]
    return [
        collection / "jobs" / f"{name(jobs[key]['name'])}.yaml"
        for key in jobs["merge"]["needs"]
    ]


def runs(path, revision):
    """A run keeps its start time when its database-local keys change."""
    with database(path) as db:
        rows = db.execute(
            "SELECT started_at, run_id FROM run ORDER BY run_id"
        ).fetchall()
        require(
            not db.execute(
                "SELECT 1 FROM invocation WHERE source_revision IS NOT ?", (revision,)
            ).fetchone(),
            f"foreign collection revision in {path}",
        )
    require(len(dict(rows)) == len(rows), f"ambiguous run start in {path}")
    return dict(rows)


def sources(folder, manifest):
    """A daemon delivers either one PerfDB or its individual task databases."""
    tasks = {name(task["task"]) for task in manifest["tasks"]}
    require(tasks and len(tasks) == len(manifest["tasks"]), "missing or repeated task")
    entries = manifest["databases"]
    if len(entries) == 1 and entries[0]["file"] == "perfdb.sqlite":
        require(sorted(entries[0]["tasks"]) == sorted(tasks), "incomplete task list")
    else:
        require(
            has_receipt(folder / "tasks", directory=True)
            and sorted((item["file"], item["tasks"]) for item in entries)
            == sorted((f"tasks/{task}.sqlite", [task]) for task in tasks),
            "expected one database for each task",
        )
    for entry in entries:
        path = folder / entry["file"]
        require(matches(path, entry), f"missing or damaged PerfDB in {folder.name}")
        yield path


def merge_dashboard(work, configs, current):
    expected = {input_name(path, "config"): path for path in configs}
    require(len(expected) == 8, "expected eight distinct Dashboard configurations")
    inputs = []
    paths = []
    for folder in sorted((work / "inputs").iterdir()):
        require(has_receipt(folder, directory=True), "expected an artifact directory")
        manifest = read(folder / "manifest.json")
        source = manifest["origin"]
        require(
            source["run_id"] == current["run_id"]
            and source["repository"] == manifest["source"] == current["repository"]
            and source["sha"] == manifest["revision"] == current["sha"],
            f"foreign workflow result in {folder.name}",
        )
        job = manifest["input"]
        config = expected.pop(job["name"], None)
        require(
            config and job["kind"] == "config" and matches(config, job),
            f"unexpected, changed or repeated configuration in {folder.name}",
        )
        files = []
        for path in sources(folder, manifest):
            paths.append(path)
            files.append(
                dict(
                    file=str(path.relative_to(folder)),
                    runs=runs(path, current["sha"]),
                )
            )
        inputs.append(
            dict(
                config=config.name,
                artifact=folder.name,
                request=manifest["request"],
                manifest_digest=digest(folder / "manifest.json"),
                databases=files,
            )
        )
    require(not expected, f"missing Dashboard results for {sorted(expected)}")

    output = work / "result" / "perfdb.sqlite"
    merge(output, paths)
    merged = runs(output, current["sha"])
    for item in inputs:
        for entry in item["databases"]:
            entry["runs"] = {
                local: merged.pop(start) for start, local in entry["runs"].items()
            }
    require(not merged, "unexpected runs in merged PerfDB")
    publish(
        output.with_name("manifest.json"),
        dict(
            origin=current,
            inputs=inputs,
            database=dict(
                file=output.name, size=output.stat().st_size, digest=digest(output)
            ),
        ),
    )


if __name__ == "__main__":
    merge_dashboard(Path(sys.argv[1]), dashboard_configs(), origin())
