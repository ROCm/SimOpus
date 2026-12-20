"""Only real tables on isolated, bounded read connections can supply evidence."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from collection_agent import worker
from collection_shared import perfdb
from collection_shared.common import InvalidReceipt


@pytest.fixture
def seed(lab):
    return Path(lab[1]["root"]) / "builds" / lab[2] / "tiny/perfdb.sqlite"


@pytest.mark.parametrize("key", ["run", "stack", "invocation"])
def test_view_is_rejected_before_its_query_is_evaluated(seed, key):
    with closing(sqlite3.connect(seed)) as db:
        db.executescript(f"""
            DROP TABLE {key};
            CREATE VIEW {key} AS WITH RECURSIVE nums(i) AS
                (VALUES(0) UNION ALL SELECT i+1 FROM nums)
                SELECT i FROM nums;
        """)
    with pytest.raises(InvalidReceipt, match="ordinary tables"), perfdb.database(seed):
        pass


def test_sealed_connection_is_immutable_and_query_only(seed, monkeypatch):
    connect = sqlite3.connect
    urls = []

    def record(path, **kwargs):
        urls.append(path)
        return connect(path, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", record)
    with perfdb.database(seed) as db:
        assert db.execute("pragma query_only").fetchone() == (1,)
        assert db.execute("pragma trusted_schema").fetchone() == (0,)
    assert "immutable=1" in urls[0]


def test_progress_limit_interrupts_excessive_work(seed, monkeypatch):
    monkeypatch.setattr(perfdb, "SQL_SECONDS", 0)
    with (
        pytest.raises(TimeoutError, match="query limit"),
        perfdb.database(seed) as db,
    ):
        db.execute("""WITH RECURSIVE nums(i) AS
            (VALUES(0) UNION ALL SELECT i+1 FROM nums WHERE i<100000)
            SELECT sum(i) FROM nums""").fetchall()


def test_private_backup_includes_uncheckpointed_wal(seed, tmp_path):
    with closing(sqlite3.connect(seed)) as db:
        db.execute("pragma journal_mode=wal")
        db.execute("insert into gemm values(1,2)")
        db.commit()
        assert Path(str(seed) + "-wal").stat().st_size
        host = tmp_path / "host"
        host.mkdir()
        snapshot = worker.private_snapshot(seed.parent, host)
        with perfdb.database(snapshot) as copy:
            assert copy.execute("select * from gemm").fetchall() == [(1, 2)]


@pytest.mark.parametrize("table", ["run", "invocation", "stack"])
def test_generated_columns_are_rejected_before_queries(seed, table):
    with closing(sqlite3.connect(seed)) as db:
        db.execute(f"ALTER TABLE {table} ADD COLUMN hidden AS (zeroblob(99999999))")
    with pytest.raises(InvalidReceipt, match="hidden"), perfdb.database(seed):
        pass


def test_sealed_connection_bounds_values_and_allows_a_slow_scan(seed, monkeypatch):
    from types import SimpleNamespace

    now = 0
    monkeypatch.setattr(perfdb, "time", SimpleNamespace(monotonic=lambda: now))
    with perfdb.database(seed) as db:
        now = 61
        assert db.execute("""WITH RECURSIVE t(i) AS
            (VALUES(0) UNION ALL SELECT i+1 FROM t WHERE i<10000)
            SELECT max(i) FROM t""").fetchone() == (10000,)
        assert db.getlimit(sqlite3.SQLITE_LIMIT_LENGTH) <= 64 << 20


def test_expired_backup_is_recovered_without_spending_a_retry(station, monkeypatch):
    from collection_agent.site import Site
    from test_daemon_faults import TINY, task

    start, site, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    aid = task(daemon)["attempt"]
    with monkeypatch.context() as patch:
        patch.setattr(perfdb, "SQL_SECONDS", 0)
        assert Site(site).work(aid)["state"] == "STAGED"
        daemon.round()
        daemon.round()
        assert task(daemon)["status"] == "STAGED"
    monkeypatch.setattr(worker, "collect", lambda *args: pytest.fail("second launch"))
    daemon.round()
    assert daemon.handler.status("r1")["status"] == "READY"
    assert task(daemon)["attempts"] == task(daemon)["remaining"] == 1


def test_delayed_snapshot_directory_removal_keeps_verification_in_the_allocation(
    station, monkeypatch
):
    import errno
    import os

    from collection_agent.site import Site
    from test_daemon_faults import TINY, task

    start, settings, *_ = station
    daemon = start()
    daemon.handler.submit(TINY | {"request": "r1"})
    daemon.round()
    gate = Site(settings)
    aid = task(daemon)["attempt"]
    folder = gate.folder(aid)
    rmdir = os.rmdir
    removals = []

    def delayed(path, *args, **kwargs):
        if Path(path).parent == folder:
            removals.append(Path(path))
            if len(removals) == 1:
                assert (folder / "perfdb.sqlite").is_file()
                raise OSError(errno.ENOTEMPTY, "directory not empty", os.fspath(path))
        return rmdir(path, *args, **kwargs)

    monkeypatch.setattr(os, "rmdir", delayed)
    assert gate.work(aid)["state"] == "SEALED"
    assert len(removals) == 2 and removals[0] == removals[1]
    assert not removals[0].exists()
    daemon.round()
    assert daemon.handler.status("r1")["status"] == "READY"
    assert task(daemon)["attempts"] == task(daemon)["remaining"] == 1


def test_snapshot_cleanup_never_recursively_deletes_late_entries(tmp_path, monkeypatch):
    import errno
    import os
    from types import SimpleNamespace

    rmdir = os.rmdir
    delays = []
    monkeypatch.setattr(worker, "time", SimpleNamespace(sleep=delays.append))

    def late_file(path, *args, **kwargs):
        (Path(path) / "late").touch()
        return rmdir(path, *args, **kwargs)

    monkeypatch.setattr(os, "rmdir", late_file)
    with (
        pytest.raises(OSError) as caught,
        worker.snapshot_directory(tmp_path) as folder,
    ):
        (folder / "snapshot.sqlite").touch()
    assert caught.value.errno == errno.ENOTEMPTY
    assert (folder / "late").exists()
    assert 0 < sum(delays) < 2
