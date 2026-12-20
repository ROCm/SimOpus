"""Merge PerfDB files or unpacked collection artifacts into a new directory."""

import argparse
import sqlite3
import tempfile
from pathlib import Path

import yaml
from daemon.client import input_name, origin
from daemon.helpers.merge_release import merge
from daemon.helpers.seed import create_seed
from daemon.state import matches
from shared.common import digest, has_receipt, name, publish, read, require
from shared.perfdb import database


def workflow_configs(workflow):
    """A parent workflow names each required job after its collection config."""
    jobs = yaml.safe_load(workflow.read_text())["jobs"]
    needs = jobs["merge"]["needs"]
    if isinstance(needs, str):
        needs = [needs]
    folder = Path(__file__).resolve().parent / "jobs"
    return [folder / f"{name(jobs[key]['name'])}.yaml" for key in needs]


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
        with database(path) as db:
            require(
                not db.execute(
                    "SELECT 1 FROM invocation WHERE source_revision IS NOT ?",
                    (manifest["revision"],),
                ).fetchone(),
                f"foreign collection revision in {path}",
            )
        yield {key: entry[key] for key in ("file", "size", "digest")}


def artifact(folder, expected, current):
    require(has_receipt(folder, directory=True), "expected an artifact directory")
    receipt = folder / "manifest.json"
    stamp = digest(receipt)
    manifest = read(receipt)
    item = dict(
        artifact=folder.name,
        request=manifest["request"],
        manifest_digest=stamp,
        revision=manifest["revision"],
    )
    if expected is not None:
        source = manifest.get("origin") or {}
        require(
            source.get("run_id") == current["run_id"]
            and source.get("repository") == manifest["source"] == current["repository"]
            and source.get("sha") == manifest["revision"] == current["sha"],
            f"foreign workflow result in {folder.name}",
        )
        job = manifest["input"]
        config = expected.pop(job["name"], None) if isinstance(job, dict) else None
        require(
            config and job["kind"] == "config" and matches(config, job),
            f"unexpected, changed or repeated configuration in {folder.name}",
        )
        item["config"] = config.name
    item["databases"] = list(sources(folder, manifest))
    require(digest(receipt) == stamp, "artifact manifest changed")
    return item


def merge_perfdb(output, inputs, *, configs=None, current=None):
    """Preserve input order and publish the database and provenance together."""
    require(inputs, "provide at least one PerfDB or collection artifact")
    require(not output.exists() and not output.is_symlink(), "output already exists")
    expected = None
    if configs is not None:
        expected = {input_name(path, "config"): path for path in configs}
        require(
            expected and len(expected) == len(configs),
            "expected distinct configurations",
        )
        require(
            current
            and all(current.get(key) for key in ("run_id", "sha", "repository")),
            "workflow verification needs the current GitHub Actions run",
        )

    items, paths, entries = [], [], []
    for path in inputs:
        if path.is_dir():
            item = artifact(path, expected, current)
            paths.extend(path / entry["file"] for entry in item["databases"])
        else:
            require(
                expected is None, "workflow verification requires artifact directories"
            )
            entry = dict(file=path.name, size=path.stat().st_size, digest=digest(path))
            item = dict(databases=[entry])
            paths.append(path)
        items.append(item)
        entries.extend(item["databases"])
    require(not expected, f"missing workflow results for {sorted(expected or {})}")
    require(
        len({entry["digest"] for entry in entries}) == len(paths),
        "repeated PerfDB input",
    )
    for path in paths:
        require(
            not any(
                Path(str(path) + suffix).exists() for suffix in ("-wal", "-journal")
            ),
            f"expected a closed, self-contained PerfDB: {path}",
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        seed = Path(tmp) / "seed.sqlite"
        create_seed(seed)
        result = Path(tmp) / "result"
        target = result / "perfdb.sqlite"
        mappings = merge(target, paths, seed=seed, release=expected is not None)
        for path, entry, mapping in zip(paths, entries, mappings, strict=True):
            require(matches(path, entry), f"input changed during merge: {path}")
            entry["runs"] = mapping
        publish(
            result / "manifest.json",
            dict(
                origin=current,
                inputs=items,
                database=dict(
                    file=target.name, size=target.stat().st_size, digest=digest(target)
                ),
            ),
        )
        result.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="new result directory"
    )
    parser.add_argument(
        "--workflow",
        type=Path,
        help="check this Actions run against the parent workflow's merge.needs",
    )
    parser.add_argument(
        "inputs",
        type=Path,
        nargs="+",
        help="closed SQLite files or unpacked daemon artifacts",
    )
    args = parser.parse_args()
    try:
        configs = workflow_configs(args.workflow) if args.workflow else None
        merge_perfdb(args.output, args.inputs, configs=configs, current=origin())
    except (OSError, KeyError, ValueError, sqlite3.Error, yaml.YAMLError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
