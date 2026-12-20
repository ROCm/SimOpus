import http.client
import json
import sqlite3
import threading
from pathlib import Path

import pytest
from daemon import __main__ as cli
from daemon import dashboard, store
from daemon.dashboard import (
    DashboardServer,
    read_snapshot,
    resolve_database,
)
from daemon.dispatcher import new_intent
from daemon.store import SchedulerStore, read_only


def _seed_store(tmp_path: Path) -> tuple[Path, Path]:
    db_path = tmp_path / "scheduler.sqlite"
    store = SchedulerStore(db_path)

    cfg_path = tmp_path / "daemon.json"
    cfg_path.write_text(
        json.dumps(
            {
                "data": str(tmp_path),
                "socket": str(tmp_path / "daemon.sock"),
                "source": "https://example.invalid/repo.git",
                "source_id": "example/project",
                "default_site": "local",
                "sites": {
                    "local": {
                        "backend": "direct",
                        "gpu": "mi325x",
                        "gpu_count": 8,
                        "isolated": False,
                        "nodes": ["local"],
                        "features": ["direct"],
                        "max_in_flight": 1,
                    },
                    "cluster": {
                        "ssh": "collection-site",
                        "gpu": "mi355x",
                        "nodes": ["node1", "node2"],
                        "features": ["direct", "resources", "placement"],
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    resolved_cluster = {
        "source": "example/project",
        "site": "cluster",
        "node": "",
        "routes": {},
        "retries": 1,
        "resources": {},
        "revision": "a" * 40,
        "ref": "refs/heads/main",
        "bundle": "a" * 64,
        "gpu": "mi355x",
        "framework": "0.5.22",
        "input": {
            "kind": "config",
            "name": "deepseek-v4-1-flash-tp2.yaml",
            "digest": "b" * 64,
            "size": 100,
        },
        "origin": {
            "repository": "example/project",
            "run_id": "12345",
            "run_attempt": "1",
            "actor": "tester",
            "workflow": "Collect Dashboard",
            "sha": "a" * 40,
        },
    }
    req1, _ = store.submit_request(
        "r12345-aaa",
        {
            "input": {
                "kind": "config",
                "name": "deepseek-v4-1-flash-tp2.yaml",
                "text": "x",
            }
        },
        resolved_cluster,
    )
    req1 = store.add_tasks(
        dict(req1, status="ACTIVE"),
        [
            {
                "id": f"t{i}",
                "name": f"{i - 1:02d}-2gpu-{i}of3-flash",
                "spec": {
                    "kind": "config",
                    "input": str(i),
                    "digest": str(i) * 64,
                    "gpus": 2,
                    "points": 20,
                    "seconds": 570,
                },
                "gpus": 2,
                "site": None,
                "node": "",
                "remaining": 1,
            }
            for i in range(1, 4)
        ],
    )

    t1 = store.get_task("t1")
    att1 = store.create_attempt(t1, new_intent(req1, t1, "cluster", "node1"))
    store.update_attempt(
        dict(
            att1,
            status="RUNNING",
            job="1230",
            flags={
                "claimed": True,
                "host": "node1",
                "sent": "2026-12-19T12:00:00.000000Z",
            },
        ),
        dict(store.get_task("t1"), status="RUNNING"),
    )

    t2 = store.get_task("t2")
    att2 = store.create_attempt(t2, new_intent(req1, t2, "cluster", "node2"))
    store.update_attempt(
        dict(
            att2,
            status="QUEUED",
            job="1231",
            flags={"claimed": True, "sent": "2026-12-19T12:01:00.000000Z"},
        ),
        dict(store.get_task("t2"), status="QUEUED"),
    )

    # t3 remains PENDING in Queue B, waiting for Slurm placement capacity.
    store.set_excluded("cluster", ["node2"], True)

    # Second request on local direct site (paused)
    resolved_local = dict(
        resolved_cluster,
        site="local",
        gpu="mi325x",
        input={"kind": "config", "name": "gemm.yaml", "digest": "f" * 64, "size": 50},
    )
    req2, _ = store.submit_request(
        "r12345-bbb",
        {"input": {"kind": "config", "name": "gemm.yaml", "text": "y"}},
        resolved_local,
    )
    store.add_tasks(
        dict(req2, status="ACTIVE"),
        [
            {
                "id": "t4",
                "name": "gemm",
                "spec": {"kind": "config", "input": "g", "digest": "1" * 64, "gpus": 1},
                "gpus": 1,
                "site": None,
                "node": "",
                "remaining": 1,
            }
        ],
    )
    store.pause_site("local")
    store.close()
    return db_path, cfg_path


def test_readonly_connection_rejects_writes(tmp_path):
    db_path, _ = _seed_store(tmp_path)
    with read_only(db_path) as conn:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM paused_sites")


def test_snapshot_is_consistent_while_daemon_writes(tmp_path):
    db_path, _ = _seed_store(tmp_path)
    writer = SchedulerStore(db_path)
    try:
        with read_only(db_path) as conn:
            query = "SELECT count(*) FROM paused_sites"
            assert conn.execute(query).fetchone()[0] == 1
            writer.pause_site("cluster")
            assert conn.execute(query).fetchone()[0] == 1
        with read_only(db_path) as conn:
            assert conn.execute(query).fetchone()[0] == 2
    finally:
        writer.close()


def test_cli_reads_local_database_without_daemon(tmp_path, monkeypatch):
    db_path, cfg_path = _seed_store(tmp_path)
    assert resolve_database(None, cfg_path) == db_path
    assert resolve_database(tmp_path / "backup", cfg_path) == tmp_path / "backup"
    calls = []

    def serve(**kwargs):
        calls.append(kwargs)
        return 0

    monkeypatch.setattr(dashboard, "serve", serve)
    assert cli.main(["dashboard", "--config", str(cfg_path)]) == 0
    assert calls == [
        dict(db_path=None, config_path=cfg_path, host="127.0.0.1", port=8765)
    ]


def test_read_snapshot_queue_a_queue_b_and_wait_reasons(tmp_path):
    db_path, cfg_path = _seed_store(tmp_path)
    snap = read_snapshot(db_path, cfg_path)

    assert snap["database"]["mode"] == "read-only"
    assert snap["summary"]["queue_a_total"] == 2
    assert snap["summary"]["queue_a_active"] == 2
    assert snap["summary"]["running_gpus"] == 2
    assert snap["summary"]["queued_gpus"] == 5  # t2(2) + t3(2) + t4(1)

    reqs = {r["id"]: r for r in snap["requests"]}
    flash = reqs["r12345-aaa"]
    assert flash["input_name"] == "deepseek-v4-1-flash-tp2.yaml"
    assert (
        flash["origin"]["run_url"]
        == "https://github.com/example/project/actions/runs/12345"
    )
    assert len(flash["tasks"]) == 3

    by_name = {t["name"]: t for t in flash["tasks"]}
    assert by_name["00-2gpu-1of3-flash"]["submitted_to_site"] is True
    assert by_name["00-2gpu-1of3-flash"]["node"] == "node1"
    assert by_name["00-2gpu-1of3-flash"]["job_id"] == "1230"
    assert by_name["00-2gpu-1of3-flash"]["target_transport"] == "ssh"
    assert by_name["00-2gpu-1of3-flash"]["target_backend"] == "slurm"

    assert by_name["01-2gpu-2of3-flash"]["submission_stage"] == "SLURM_QUEUED"
    assert "1231" in by_name["01-2gpu-2of3-flash"]["wait_reason"]

    assert by_name["02-2gpu-3of3-flash"]["submitted_to_site"] is False
    assert by_name["02-2gpu-3of3-flash"]["submission_stage"] == "NOT_SUBMITTED"
    assert "2 GPU" in by_name["02-2gpu-3of3-flash"]["wait_reason"]

    gemm_task = reqs["r12345-bbb"]["tasks"][0]
    assert gemm_task["target_transport"] == "local"
    assert gemm_task["target_backend"] == "direct"
    assert "已暂停" in gemm_task["wait_reason"]

    sites = {s["alias"]: s for s in snap["sites"]}
    assert sites["local"]["paused"] is True
    cluster_nodes = {n["name"]: n for n in sites["cluster"]["nodes"]}
    assert cluster_nodes["node1"]["running_gpus"] == 2
    assert cluster_nodes["node2"]["excluded"] is True


def test_snapshot_reads_only_the_latest_100_requests_and_their_descendants(
    tmp_path, monkeypatch
):
    db_path, cfg_path = _seed_store(tmp_path)
    writer = SchedulerStore(db_path)
    try:
        template = writer.get_request("r12345-bbb")
        for n in range(99):
            writer.submit_request(f"new-{n}", {}, template["resolved"])
        # A later update must not move the oldest request into the window.
        writer.save_request(dict(writer.get_request("r12345-aaa"), detail="changed"))
    finally:
        writer.close()

    decoded = []
    original = store.record

    def track(table, row):
        item = original(table, row)
        decoded.append((table, item["id"]))
        return item

    monkeypatch.setattr(store, "record", track)
    snap = read_snapshot(db_path, cfg_path)
    ids = [f"new-{n}" for n in reversed(range(99))] + ["r12345-bbb"]
    assert [r["id"] for r in snap["requests"]] == ids
    assert decoded == [("requests", rid) for rid in ids] + [("tasks", "t4")]
    assert [t["id"] for t in snap["queue_b"]] == ["t4"]
    assert snap["summary"]["queue_a_total"] == 100
    assert snap["summary"]["running_gpus"] == 0
    assert snap["summary"]["queued_gpus"] == 1
    sites = {s["alias"]: s for s in snap["sites"]}
    assert sites["cluster"]["in_flight"] == 0
    assert sites["local"]["paused"]


def test_pool_assignment_and_reroute_keep_previous_attempt_in_history(tmp_path):
    db_path, cfg_path = _seed_store(tmp_path)
    store = SchedulerStore(db_path)

    def current():
        return next(
            t for t in read_snapshot(db_path, cfg_path)["queue_b"] if t["id"] == "t3"
        )

    try:
        store.set_excluded("cluster", ["node2"], False)
        task = store.get_task("t3")
        intent = new_intent(store.get_request(task["request"]), task, "cluster", "")
        intent["queue_nodes"] = ["node1", "node2"]
        attempt = store.create_attempt(task, intent)
        attempt = store.update_attempt(
            dict(attempt, status="QUEUED", job="1232"),
            dict(store.get_task("t3"), status="QUEUED"),
        )
        queued = current()
        assert queued["node"] == ""
        assert queued["queue_nodes"] == ["node1", "node2"]
        assert "候选节点 node1, node2" in queued["wait_reason"]
        site = next(
            s
            for s in read_snapshot(db_path, cfg_path)["sites"]
            if s["alias"] == "cluster"
        )
        assert sum(n["queued_tasks"] for n in site["nodes"]) == 1  # Only t2 is pinned.
        attempt = store.update_attempt(
            dict(attempt, status="RUNNING", flags={"host": "node2"}),
            dict(store.get_task("t3"), status="RUNNING"),
        )
        assert current()["node"] == "node2"
        store.update_attempt(
            dict(attempt, status="FAILED", error="worker exited"),
            dict(store.get_task("t3"), status="PENDING", reroute="local"),
        )
        pending = current()
        assert pending["target_site"] == "local"
        assert not pending["node"] and not pending["queue_nodes"]
        assert pending["job_id"] is None and pending["error"] is None
        assert pending["attempts"][0]["job_id"] == "1232"
        assert pending["attempts"][0]["host"] == "node2"
    finally:
        store.close()


def test_cancellation_keeps_running_work_visible_until_site_confirmation(tmp_path):
    db_path, cfg_path = _seed_store(tmp_path)
    store = SchedulerStore(db_path)
    try:
        store.cancel_request("r12345-aaa")
    finally:
        store.close()
    snap = read_snapshot(db_path, cfg_path)
    request = next(r for r in snap["requests"] if r["id"] == "r12345-aaa")
    assert request["status"] == "CANCELLED"
    assert request["is_active"] and "等待站点确认" in request["wait_reason"]
    assert snap["summary"]["running_gpus"] == 2
    assert snap["summary"]["queued_gpus"] == 3  # t2 still queued, t4 still pending.


def test_dashboard_is_local_only(tmp_path):
    with pytest.raises(ValueError, match="localhost"):
        DashboardServer(("0.0.0.0", 0), tmp_path / "scheduler.sqlite")


def test_http_server_endpoints(tmp_path):
    db_path, cfg_path = _seed_store(tmp_path)
    server = DashboardServer(("127.0.0.1", 0), db_path, cfg_path)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/healthz")
        resp = conn.getresponse()
        assert resp.status == 200
        assert json.loads(resp.read()) == {"ok": True}

        conn.request("GET", "/")
        resp = conn.getresponse()
        assert resp.status == 200
        html = resp.read().decode("utf-8")
        assert "SimOpus Collection Queue Status" in html
        assert "READ-ONLY SQLITE" in html
        assert "自动刷新 (1 分钟)" in html
        assert "setInterval(refresh, 60000)" in html
        assert "最新 ${s.queue_a_limit} 个请求" in html and "全部历史记录" not in html
        assert "expanded: new Set()" in html
        assert "Asia/Shanghai" in html
        assert html.count("更新 (北京时间)") == 2
        assert "(UTC)" not in html

        conn.request("GET", "/api/status")
        resp = conn.getresponse()
        assert resp.status == 200
        payload = json.loads(resp.read())
        assert payload["summary"]["queue_a_limit"] == 100
        assert payload["summary"]["queue_a_total"] == 2
        assert len(payload["queue_b"]) == 4

        conn.request("GET", "/does-not-exist")
        resp = conn.getresponse()
        assert resp.status == 404
        resp.read()
        conn.request("GET", "/api/status", headers={"Host": "untrusted.invalid"})
        resp = conn.getresponse()
        assert resp.status == 403
        resp.read()

        server.db_path = tmp_path / "missing.sqlite"
        for endpoint in ("/healthz", "/api/status"):
            conn.request("GET", endpoint)
            resp = conn.getresponse()
            assert resp.status == 503
            assert json.loads(resp.read()) == {"ok": False}
        assert not server.db_path.exists()
        server.db_path.touch()
        conn.request("GET", "/healthz")
        resp = conn.getresponse()
        assert resp.status == 503
        resp.read()
        conn.close()
    finally:
        server.shutdown()
        server.server_close()
