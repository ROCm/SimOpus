"""Open a bounded, read-only PerfDB connection for verification and delivery."""

import sqlite3
import time
from contextlib import closing, contextmanager

from .common import InvalidReceipt, has_receipt, require

SQL_SECONDS = 300


class DatabaseTimeout(TimeoutError):
    """Keep the original bytes for a later verification pass."""


def sql_deadline(size):
    # Allow a slow scan on shared storage, with extra time per full 8 MiB.
    return time.monotonic() + SQL_SECONDS + size // (8 << 20)


@contextmanager
def database(path, *, sealed=True):
    """Only the host's disposable copy may need to replay a WAL."""
    require(has_receipt(path), "missing SQLite database")
    uri = path.resolve().as_uri() + "?mode=ro" + ("&immutable=1" if sealed else "")
    with closing(sqlite3.connect(uri, uri=True)) as con:
        deadline = sql_deadline(path.stat().st_size)
        con.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 64 << 20)
        con.set_progress_handler(lambda: time.monotonic() >= deadline, 10000)
        try:
            con.execute("PRAGMA trusted_schema=OFF")
            con.execute("PRAGMA query_only=ON")
            tables = {
                name
                for _, name, kind, *_ in con.execute("PRAGMA main.table_list")
                if kind == "table"
            }
            if not {"run", "invocation", "stack"} <= tables:
                raise InvalidReceipt(
                    "expected ordinary tables for run, invocation and stack"
                )
            for table in ("run", "invocation", "stack"):
                if any(
                    row[-1] for row in con.execute(f"PRAGMA main.table_xinfo({table})")
                ):
                    raise InvalidReceipt(f"hidden or generated column in {table}")
            yield con
        except sqlite3.Error as exc:
            if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_INTERRUPT:
                raise DatabaseTimeout("SQLite query limit exceeded") from exc
            raise
