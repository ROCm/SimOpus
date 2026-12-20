"""Build an empty seed in a fresh workflow or bundle directory. Never replace a file."""

import sqlite3
import sys
from contextlib import closing
from pathlib import Path

from simopus.sdk.perfdb.schema.ddl import initial_data_sql, schema_sql


def create_seed(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(exist_ok=False)
    with closing(sqlite3.connect(path)) as db:
        db.executescript(schema_sql())
        db.executescript("BEGIN;\n" + initial_data_sql() + "\nCOMMIT;")
        if db.execute("pragma foreign_key_check").fetchone():
            raise ValueError("invalid seed")


if __name__ == "__main__":
    create_seed(Path(sys.argv[1]))
