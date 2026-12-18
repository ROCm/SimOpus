# SPDX-License-Identifier: Apache-2.0
# Adapted from SimOpus scripts/perfdb/merge_release.py to use the bundle's empty seed.
"""Combine completed, independently collected PerfDB files into a new file.

Run through the isolated merger with the pinned wheel and SIMOPUS_PERFDB_DIR of the bundle.

Each artifact starts from the same generated seed. Copy every physical row, translating
database-local keys together so that even worker logs, calibration entries and the
requests of a measured segment remain attached to their collection.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from simopus.sdk import require_perfdb
from simopus.sdk.perfdb.calibration import calibration_name
from simopus.sdk.perfdb.inspection import check_perfdb
from simopus.sdk.perfdb.schema import ROW_CLASSES
from simopus.sdk.perfdb.schema.registry import REGISTRY_TABLES
from simopus.sdk.perfdb.schema.types import TableBase
from simopus.sdk.perfdb.store import STACK_FIELDS

CATALOGS = ("gpu", *REGISTRY_TABLES)


def check_source(db: sqlite3.Connection) -> None:
    for pragma in ("application_id", "user_version"):
        if (
            db.execute(f"PRAGMA shard.{pragma}").fetchone()
            != db.execute(f"PRAGMA main.{pragma}").fetchone()
        ):
            raise ValueError(f"Different PerfDB {pragma}")
    schema = (
        "SELECT type, name, sql FROM {}.sqlite_schema WHERE name NOT GLOB 'sqlite_*'"
    )
    for query in (schema, *(f'SELECT * FROM {{}}."{table}"' for table in CATALOGS)):
        if set(db.execute(query.format("shard"))) != set(
            db.execute(query.format("main"))
        ):
            raise ValueError(f"PerfDB schema or seed metadata differs for {query}")
    if db.execute("PRAGMA shard.integrity_check").fetchall() != [("ok",)]:
        raise ValueError("Source failed SQLite integrity check")
    if db.execute("PRAGMA shard.foreign_key_check").fetchone():
        raise ValueError("Source contains a foreign-key violation")
    if db.execute(
        "SELECT 1 FROM shard.run JOIN main.run USING (started_at)"
    ).fetchone():
        raise ValueError("A collection start time occurs in more than one input")


def runs_to_merge(db: sqlite3.Connection) -> set[int]:
    runs = db.execute(
        'SELECT run_id, status, "plan" IS NOT NULL FROM shard.run '
        "LEFT JOIN shard.invocation USING (invocation_id)"
    ).fetchall()
    if not runs or any(status != "completed" or not plan for _, status, plan in runs):
        raise ValueError(
            "A release input needs completed runs with their collection plans"
        )
    return {run for run, _, _ in runs}


def copy_stacks(db: sqlite3.Connection) -> None:
    # Runs which measured the same software stack share its row across artifacts.
    fields = ", ".join(STACK_FIELDS)
    db.execute(
        f"INSERT INTO main.stack ({fields}) SELECT {fields} FROM shard.stack "
        f"EXCEPT SELECT {fields} FROM main.stack"
    )
    same = " AND ".join(f"s.{field} IS d.{field}" for field in STACK_FIELDS)
    db.execute(
        "CREATE TEMP VIEW stack_map AS SELECT s.stack_id AS old, d.stack_id AS new "
        f"FROM shard.stack s JOIN main.stack d ON {same}"
    )


def copy_rows(db: sqlite3.Connection) -> int:
    tables = [
        table
        for table in TableBase.metadata.tables.values()
        if table.name not in (*CATALOGS, "calibration", "stack")
    ]
    # run, invocation and the starts of a trace or server each have a local id.
    # Apply its offset to every reference, including the keys of measured rows.
    replace = {"stack_id": "(SELECT new FROM stack_map WHERE old = s.stack_id)"}
    offsets = {}
    for table in tables:
        key = f"{table.name}_id"
        if key in table.primary_key:
            [(offset,)] = db.execute(
                f'SELECT coalesce(max("{key}"), 0) FROM main."{table.name}"'
            )
            offsets[key] = offset
            replace[key] = f's."{key}" + {offset}'
    for table in tables:
        columns = ", ".join(f'"{c.name}"' for c in table.columns)
        values = ", ".join(replace.get(c.name, f's."{c.name}"') for c in table.columns)
        db.execute(
            f'INSERT INTO main."{table.name}" ({columns}) '
            f'SELECT {values} FROM shard."{table.name}" s'
        )
    return offsets["run_id"]


def add_shard(target: Path, source: Path) -> None:
    with closing(sqlite3.connect(target, uri=True)) as db, db:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute(
            "ATTACH DATABASE ? AS shard",
            (source.resolve(strict=True).as_uri() + "?mode=ro",),
        )
        db.execute("BEGIN")
        db.execute("PRAGMA defer_foreign_keys=ON")
        check_source(db)
        runs = runs_to_merge(db)
        copy_stacks(db)
        offset = copy_rows(db)
        measured = {
            run
            for row in ROW_CLASSES.values()
            for (run,) in db.execute(
                f'SELECT DISTINCT run_id FROM shard."{row.view_name()}"'
            )
        }
        for name, value in db.execute("SELECT name, value FROM shard.calibration"):
            kind, run, *model = name.split("/", 2)
            if int(run) not in runs:
                raise ValueError(f"Calibration {name} belongs to no source run")
            measured.add(int(run))
            key = calibration_name(
                kind, int(run) + offset, model=model[0] if model else None
            )
            db.execute("INSERT INTO main.calibration VALUES (?, ?)", (key, value))
        if missing := runs - measured:
            raise ValueError(
                f"Runs {sorted(missing)} contain no measurements or calibration"
            )


def merge(output: Path, sources: list[Path]) -> None:
    """Publish a verified new database only after every source has been imported."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        target = Path(directory) / "perfdb.sqlite"
        shutil.copyfile(require_perfdb(os.environ["SIMOPUS_PERFDB_DIR"]), target)
        with closing(sqlite3.connect(target)) as db:
            if db.execute(
                "SELECT 1 FROM run UNION ALL SELECT 1 FROM invocation"
            ).fetchone():
                raise ValueError("Expected an empty bundle seed")
        for source in sources:
            try:
                add_shard(target, source)
            except (sqlite3.Error, ValueError) as error:
                raise ValueError(f"{source}: {error}") from error
        check_perfdb(target)
        os.link(target, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", nargs="+", type=Path)
    args = parser.parse_args()
    merge(args.output, args.inputs)
