"""Read-only web dashboard for inspecting Queue A and Queue B from scheduler.sqlite.

The page reads a local scheduler snapshot and optional site metadata. It never
contacts the Daemon socket or a site. Waiting reasons are inferred from the
recorded state and do not require a live scheduler query.
"""

from __future__ import annotations

import json
import logging
import re
import signal
import sqlite3
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from . import config
from .store import (
    ALL_SITES,
    DASHBOARD_REQUEST_LIMIT,
    IN_FLIGHT,
    alerting,
    paused_since,
    read_only,
    read_queues,
)

log = logging.getLogger("daemon.dashboard")

BEIJING_TZ = timezone(timedelta(hours=8))
ACTIVE_REQUEST_STATES = frozenset(
    {"SUBMITTED", "PLANNING", "ACTIVE", "AGGREGATING", "NEEDS_ATTENTION"}
)
STAGE_ORDER = {
    "RUNNING": 0,
    "SLURM_QUEUED": 1,
    "ABORTING": 1,
    "ABORTED": 6,
    "SITE_WAITING": 2,
    "DISPATCHING": 3,
    "NOT_SUBMITTED": 4,
    "FINALIZING": 5,
    "ATTENTION": 6,
    "COMPLETED": 7,
    "CANCELLED": 8,
}


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_stamp(stamp: str | None) -> datetime | None:
    if not stamp:
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%S.%fZ", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(stamp, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def _age_seconds(stamp: str | None, now_dt: datetime) -> int | None:
    parsed = _parse_stamp(stamp)
    if parsed is None:
        return None
    return max(0, int((now_dt - parsed).total_seconds()))


def _format_bjt(stamp: str | None) -> str:
    parsed = _parse_stamp(stamp)
    if parsed is None:
        return stamp or "-"
    return parsed.astimezone(BEIJING_TZ).strftime("%Y-%m-%d %H:%M:%S")


def _load_site_config(config_path: Path | None) -> dict:
    if config_path is None:
        return {}
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        log.warning("Could not read daemon config %s: %s", config_path, exc)
        return {}
    return raw if isinstance(raw, dict) else {}


def _site_meta(alias: str | None, sites_cfg: dict) -> tuple[str, str]:
    """Return (transport, backend) for a site alias based on daemon.json."""
    if not alias:
        return "unknown", "unknown"
    entry = sites_cfg.get(alias)
    if not isinstance(entry, dict):
        return "unknown", "unknown"
    transport = "ssh" if "ssh" in entry else "local"
    if "backend" in entry:
        backend = str(entry["backend"])
    elif "placement" in entry.get("features", []):
        backend = "slurm"
    elif transport == "ssh":
        backend = "unknown"
    else:
        backend = "direct"
    return transport, backend


def _format_gpu_demand(gpus: int, resources: dict | None = None) -> str:
    parts = [f"{gpus} GPU" if gpus > 0 else "0 GPU (Host CPU)"]
    if isinstance(resources, dict):
        if resources.get("cpus_per_task"):
            parts.append(f"{resources['cpus_per_task']} CPU")
        if resources.get("mem"):
            parts.append(f"MEM {resources['mem']}")
        if resources.get("partition"):
            parts.append(f"partition={resources['partition']}")
        if resources.get("reservation"):
            parts.append(f"res={resources['reservation']}")
    return ", ".join(parts)


def _classify_task(
    task: dict,
    request: dict,
    attempts: list[dict],
    sites_cfg: dict,
    paused_sites: dict[str, str],
    excluded_nodes: dict[tuple[str, str], str],
    in_flight_by_site: Counter[str],
) -> dict:
    resolved = request["resolved"] or {}
    status = task["status"]
    # A retry keeps its old attempts in history, but has no current Slurm job.
    last = attempts[-1] if attempts and status != "PENDING" else None
    ahead_site = task["reroute"] or task["site"] or resolved.get("site")
    target_site = last["site"] if last else ahead_site
    transport, backend = _site_meta(target_site, sites_cfg)
    site_entry = sites_cfg.get(target_site, {})

    requested_node = "" if task["reroute"] else task["node"]
    if not requested_node and target_site == resolved.get("site"):
        requested_node = resolved.get("node", "")
    flags = last["flags"] if last else {}
    host = flags.get("host") or ""
    effective_node = host or (last["node"] if last else "") or requested_node
    queue_nodes = last["intent"].get("queue_nodes", []) if last else []
    job_id = last["job"] if last else None
    gpus = int(task["gpus"])
    resources = resolved.get("resources") or {}
    demand_text = _format_gpu_demand(gpus, resources)

    submitted_to_site = False
    submission_stage = "NOT_SUBMITTED"
    wait_reason = ""

    if status == "PENDING":
        submission_stage = "NOT_SUBMITTED"
        if ALL_SITES in paused_sites:
            wait_reason = "队列 B 已全局暂停派发，等待恢复"
        elif target_site in paused_sites:
            wait_reason = f"站点 {target_site} 已暂停 (自 {_format_bjt(paused_sites[target_site])} 北京时间)"
        elif (
            isinstance(site_entry.get("max_in_flight"), int)
            and in_flight_by_site[target_site] >= site_entry["max_in_flight"]
        ):
            wait_reason = (
                f"站点 {target_site} 并发已满 "
                f"({in_flight_by_site[target_site]}/{site_entry['max_in_flight']} in-flight)，需 {demand_text}"
            )
        elif requested_node and (target_site, requested_node) in excluded_nodes:
            wait_reason = f"指定节点 {requested_node} 已被排除 (excluded)"
        elif (
            isinstance(site_entry.get("nodes"), list)
            and site_entry["nodes"]
            and all((target_site, n) in excluded_nodes for n in site_entry["nodes"])
        ):
            wait_reason = f"站点 {target_site} 所有配置节点均已被排除"
        elif "placement" in site_entry.get("features", []):
            wait_reason = (
                f"未提交：等待 Slurm 节点空闲资源 ({demand_text}，"
                f"当前 {target_site} 在途 {in_flight_by_site[target_site]} 个)"
            )
        else:
            wait_reason = f"未提交：在队列 B 等待 Daemon 调度 ({demand_text})"
    elif status == "INTENT":
        submission_stage = "DISPATCHING"
        submitted_to_site = bool(flags.get("sent") or flags.get("claimed") or job_id)
        if submitted_to_site:
            wait_reason = f"已发往 {target_site} ({transport}/{backend})，等待站点回执 ({demand_text})"
        else:
            wait_reason = (
                f"Daemon 已选定落点 {target_site}"
                + (f" / {effective_node}" if effective_node else "")
                + f"，待发送 ({demand_text})"
            )
    elif status == "WAITING_FOR_SLOT":
        submitted_to_site = True
        submission_stage = "SITE_WAITING"
        if site_entry.get("isolated") is False:
            wait_reason = f"已到达 {target_site} (Direct 共享节点)，等待空闲 GPU / 槽位锁 ({demand_text})"
        else:
            wait_reason = (
                f"已到达 {target_site} ({backend})，等待执行槽位 ({demand_text})"
            )
    elif status == "QUEUED":
        submitted_to_site = True
        submission_stage = "SLURM_QUEUED"
        node_hint = f"，目标节点 {effective_node}" if effective_node else ""
        if not effective_node and queue_nodes:
            node_hint = f"，候选节点 {', '.join(queue_nodes)}"
        job_hint = f"Job #{job_id}" if job_id else "无 Job ID"
        wait_reason = (
            f"已提交 Slurm ({job_hint})，等待集群分配资源 ({demand_text}{node_hint})"
        )
    elif status == "RUNNING":
        submitted_to_site = True
        submission_stage = "RUNNING"
        loc = effective_node or target_site or "-"
        job_hint = f" · Job #{job_id}" if job_id else ""
        wait_reason = f"运行中 · 占用 {demand_text} @ {loc}{job_hint}"
    elif status in ("STAGED", "SEALED"):
        submitted_to_site = True
        submission_stage = "FINALIZING"
        if status == "STAGED":
            wait_reason = "测量完成，等待站点校验与封存"
        else:
            wait_reason = "结果已封存，等待 Daemon 回传验收"
    elif status == "ACCEPTED":
        submitted_to_site = True
        submission_stage = "COMPLETED"
        wait_reason = "已验收完成"
    elif status in ("NEEDS_ATTENTION", "UNKNOWN", "FAILED"):
        submitted_to_site = bool(
            last and (flags.get("sent") or flags.get("claimed") or job_id)
        )
        submission_stage = "ATTENTION"
        wait_reason = (last["error"] if last and last.get("error") else "") or (
            request.get("detail") or f"状态 {status}，需要人工排查"
        )
    elif status in ("ABORTING", "ABORTED"):
        submitted_to_site = bool(
            last and (flags.get("sent") or flags.get("claimed") or job_id)
        )
        submission_stage = status
        wait_reason = (
            "正在中止，等待站点确认任务已停止"
            if status == "ABORTING"
            else "非正常中止，恢复派发后自动重新排队"
        )
    elif status == "CANCELLED":
        submitted_to_site = bool(
            last and (flags.get("sent") or flags.get("claimed") or job_id)
        )
        submission_stage = "CANCELLED"
        wait_reason = (last["error"] if last and last.get("error") else "") or "已取消"
    else:
        wait_reason = status

    spec = task["spec"] or {}
    attempt_rows = []
    for att in attempts:
        aflags = att["flags"] if isinstance(att["flags"], dict) else {}
        attempt_rows.append(
            {
                "id": att["id"],
                "site": att["site"],
                "node": att["node"],
                "host": aflags.get("host") or "",
                "job_id": att["job"],
                "status": att["status"],
                "error": att["error"],
                "claimed": bool(aflags.get("claimed")),
                "sent": aflags.get("sent"),
                "cancel_requested": bool(aflags.get("cancel_requested")),
                "retryable": aflags.get("retryable"),
                "created": att["created"],
                "updated": att["updated"],
            }
        )

    origin = resolved.get("origin") or {}
    input_meta = resolved.get("input") or {}
    request_input = resolved.get("profile") or input_meta.get("name") or request["id"]

    return {
        "id": task["id"],
        "request_id": request["id"],
        "request_input": request_input,
        "request_status": request["status"],
        "is_active": request["status"] in ACTIVE_REQUEST_STATES
        or status in IN_FLIGHT
        or status == "ABORTING",
        "allocation_status": last["status"]
        if last and status == "ABORTING"
        else status,
        "request_workflow": origin.get("workflow"),
        "name": task["name"],
        "position": task["position"],
        "status": status,
        "gpus": gpus,
        "points": spec.get("points"),
        "seconds": spec.get("seconds"),
        "target_site": target_site,
        "target_transport": transport,
        "target_backend": backend,
        "submitted_to_site": submitted_to_site,
        "submission_stage": submission_stage,
        "node": effective_node,
        "requested_node": requested_node,
        "queue_nodes": queue_nodes,
        "host": host,
        "job_id": job_id,
        "attempt_id": last["id"] if last else None,
        "attempts_count": len(attempts),
        "retry_remaining": task["remaining"],
        "reroute": task["reroute"],
        "alert": bool(last and alerting(last)),
        "error": last["error"] if last else None,
        "wait_reason": wait_reason,
        "created": task["created"],
        "updated": task["updated"],
        "attempts": attempt_rows,
    }


def _request_wait_reason(request: dict, task_rows: list[dict]) -> str:
    status = request["status"]
    if status == "SUBMITTED":
        return request["detail"] or "已入队列 A，等待 Planner 构建采集 bundle"
    if status == "PLANNING":
        return request["detail"] or "正在隔离构建 bundle 并拆分队列 B 任务"
    if status == "AGGREGATING":
        return request["detail"] or "所有队列 B 任务已验收，等待 Merger 合并 PerfDB"
    if status == "READY":
        return "采集结果已就绪，等待工作流拉取交付"
    if status == "DELIVERED":
        return "已交付"
    if status == "CANCELLED":
        withdrawing = sum(
            t["status"] in IN_FLIGHT or t["status"] == "ABORTING" for t in task_rows
        )
        if withdrawing:
            return f"已请求取消，等待站点确认 {withdrawing} 个任务已停止"
        return request["detail"] or "已取消"
    if status == "NEEDS_ATTENTION":
        if request["detail"]:
            return request["detail"]
        bad = [
            t
            for t in task_rows
            if t["status"] in ("NEEDS_ATTENTION", "UNKNOWN", "FAILED", "ABORTED")
        ]
        if bad:
            return (
                f"{len(bad)} 个任务需要关注：{bad[0]['name']} — {bad[0]['wait_reason']}"
            )
        return "需要人工介入"
    # ACTIVE
    counts = Counter(t["status"] for t in task_rows)
    parts = []
    if counts["ABORTING"]:
        parts.append(f"{counts['ABORTING']} 等待站点确认中止")
    if counts["ABORTED"]:
        parts.append(f"{counts['ABORTED']} 非正常中止，等待恢复派发")
    if counts["RUNNING"]:
        parts.append(f"{counts['RUNNING']} 运行中")
    if counts["QUEUED"]:
        parts.append(f"{counts['QUEUED']} Slurm 排队")
    if counts["WAITING_FOR_SLOT"]:
        parts.append(f"{counts['WAITING_FOR_SLOT']} 等槽位")
    if counts["PENDING"] + counts["INTENT"]:
        parts.append(f"{counts['PENDING'] + counts['INTENT']} 队列 B 待调度")
    if counts["ACCEPTED"]:
        parts.append(f"{counts['ACCEPTED']}/{len(task_rows)} 已完成")
    return " · ".join(parts) if parts else "活跃中"


def read_snapshot(db_path: Path, config_path: Path | None = None) -> dict:
    """Summarize the latest Queue A requests and their Queue B work."""
    now_dt = _utc_now()
    cfg = _load_site_config(config_path)
    sites_cfg = cfg.get("sites", {}) if isinstance(cfg.get("sites"), dict) else {}

    req_rows, task_rows_raw, attempt_rows_raw, paused_sites, excluded_nodes = (
        read_queues(db_path)
    )

    tasks_by_request: dict[str, list[dict]] = defaultdict(list)
    for task in task_rows_raw:
        tasks_by_request[task["request"]].append(task)

    attempts_by_task: dict[str, list[dict]] = defaultdict(list)
    in_flight_by_site: Counter[str] = Counter()
    for att in attempt_rows_raw:
        attempts_by_task[att["task"]].append(att)
        if att["status"] in IN_FLIGHT:
            in_flight_by_site[att["site"]] += 1

    requests_out = []
    queue_b_all = []
    node_usage: dict[tuple[str, str], dict[str, int]] = defaultdict(
        lambda: {
            "running_tasks": 0,
            "running_gpus": 0,
            "queued_tasks": 0,
            "queued_gpus": 0,
        }
    )
    queued_by_site: Counter[str] = Counter()
    observed_sites = (
        set(sites_cfg)
        | (set(paused_sites) - {ALL_SITES})
        | {s for s, _ in excluded_nodes}
    )

    req_admission_order = {r["id"]: idx for idx, r in enumerate(reversed(req_rows))}

    for req in req_rows:
        resolved = req["resolved"] or {}
        origin = resolved.get("origin") or {}
        input_meta = resolved.get("input") or {}
        input_name = resolved.get("profile") or input_meta.get("name") or req["id"]
        input_kind = (
            "profile" if "profile" in resolved else input_meta.get("kind", "config")
        )
        if resolved.get("site"):
            observed_sites.add(resolved["site"])

        task_items = []
        for task in tasks_by_request.get(req["id"], []):
            t_item = _classify_task(
                task,
                req,
                attempts_by_task.get(task["id"], []),
                sites_cfg,
                paused_sites,
                excluded_nodes,
                in_flight_by_site,
            )
            task_items.append(t_item)
            if t_item["target_site"]:
                observed_sites.add(t_item["target_site"])
                if t_item["status"] == "PENDING" and req["status"] in (
                    "ACTIVE",
                    "NEEDS_ATTENTION",
                ):
                    queued_by_site[t_item["target_site"]] += 1
                if t_item["node"]:
                    key = (t_item["target_site"], t_item["node"])
                    if t_item["allocation_status"] == "RUNNING":
                        node_usage[key]["running_tasks"] += 1
                        node_usage[key]["running_gpus"] += t_item["gpus"]
                    elif t_item["allocation_status"] in (
                        "QUEUED",
                        "WAITING_FOR_SLOT",
                        "INTENT",
                    ):
                        node_usage[key]["queued_tasks"] += 1
                        node_usage[key]["queued_gpus"] += t_item["gpus"]
            queue_b_all.append(t_item)

        repo = origin.get("repository")
        run_id = origin.get("run_id")
        run_url = None
        if re.fullmatch(
            r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo or ""
        ) and re.fullmatch(r"[0-9]+", run_id or ""):
            run_url = f"https://github.com/{repo}/actions/runs/{run_id}"

        counts = dict(Counter(t["status"] for t in task_items))
        requests_out.append(
            {
                "id": req["id"],
                "input_name": input_name,
                "input_kind": input_kind,
                "status": req["status"],
                "is_active": req["status"] in ACTIVE_REQUEST_STATES
                or any(t["is_active"] for t in task_items),
                "detail": req["detail"],
                "wait_reason": _request_wait_reason(req, task_items),
                "site": resolved.get("site"),
                "node": resolved.get("node") or "",
                "gpu": resolved.get("gpu")
                or (resolved.get("conditions") or {}).get("gpu"),
                "framework": resolved.get("framework")
                or (resolved.get("conditions") or {}).get("framework"),
                "revision": resolved.get("revision"),
                "ref": resolved.get("ref"),
                "origin": {
                    "workflow": origin.get("workflow"),
                    "run_id": run_id,
                    "run_attempt": origin.get("run_attempt"),
                    "actor": origin.get("actor"),
                    "repository": repo,
                    "sha": origin.get("sha"),
                    "run_url": run_url,
                },
                "created": req["created"],
                "updated": req["updated"],
                "age_seconds": _age_seconds(req["created"], now_dt),
                "updated_seconds": _age_seconds(req["updated"], now_dt),
                "task_count": len(task_items),
                "total_gpus": sum(t["gpus"] for t in task_items),
                "counts": counts,
                "tasks": task_items,
            }
        )

    queue_b_all.sort(
        key=lambda t: (
            STAGE_ORDER.get(t["submission_stage"], 99),
            -t["gpus"],
            req_admission_order.get(t["request_id"], 0),
            t["position"],
        )
    )

    sites_out = []
    for alias in sorted(observed_sites):
        entry = sites_cfg.get(alias, {}) if isinstance(sites_cfg, dict) else {}
        transport, backend = _site_meta(alias, sites_cfg)
        configured_nodes = (
            list(entry.get("nodes", [])) if isinstance(entry.get("nodes"), list) else []
        )
        seen_nodes = {n for (s, n) in node_usage if s == alias} | {
            n for (s, n) in excluded_nodes if s == alias
        }
        all_nodes = list(dict.fromkeys([*configured_nodes, *sorted(seen_nodes)]))
        nodes_out = []
        for node_name in all_nodes:
            usage = node_usage.get(
                (alias, node_name),
                {
                    "running_tasks": 0,
                    "running_gpus": 0,
                    "queued_tasks": 0,
                    "queued_gpus": 0,
                },
            )
            nodes_out.append(
                {
                    "name": node_name,
                    "excluded": (alias, node_name) in excluded_nodes,
                    "excluded_since": excluded_nodes.get((alias, node_name)),
                    **usage,
                }
            )
        sites_out.append(
            {
                "alias": alias,
                "transport": transport,
                "backend": backend,
                "gpu": entry.get("gpu"),
                "gpu_count": entry.get("gpu_count"),
                "isolated": entry.get("isolated"),
                "features": entry.get("features", []),
                "paused": paused_since(paused_sites, alias) is not None,
                "paused_since": paused_since(paused_sites, alias),
                "in_flight": in_flight_by_site[alias],
                "max_in_flight": entry.get("max_in_flight"),
                "queued": queued_by_site[alias],
                "nodes": nodes_out,
            }
        )

    req_counts = Counter(r["status"] for r in requests_out)
    active_tasks = [t for t in queue_b_all if t["is_active"]]
    task_counts = Counter(t["status"] for t in active_tasks)

    wal_path = db_path.with_name(db_path.name + "-wal")
    try:
        wal_bytes = wal_path.stat().st_size
    except FileNotFoundError:
        wal_bytes = 0
    return {
        "generated_at": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "database": {
            "size_bytes": db_path.stat().st_size,
            "wal_bytes": wal_bytes,
            "mode": "read-only",
        },
        "summary": {
            "dispatch_paused": ALL_SITES in paused_sites,
            "queue_a_limit": DASHBOARD_REQUEST_LIMIT,
            "queue_a_total": len(requests_out),
            "queue_a_active": sum(1 for r in requests_out if r["is_active"]),
            "queue_a_by_status": dict(req_counts),
            "queue_b_active_total": len(active_tasks),
            "queue_b_by_status": dict(task_counts),
            "running_gpus": sum(
                t["gpus"] for t in active_tasks if t["allocation_status"] == "RUNNING"
            ),
            "queued_gpus": sum(
                t["gpus"]
                for t in active_tasks
                if t["allocation_status"]
                in ("PENDING", "INTENT", "WAITING_FOR_SLOT", "QUEUED")
            ),
        },
        "sites": sites_out,
        "requests": requests_out,
        "queue_b": queue_b_all,
    }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SimOpus Collection Queue Status</title>
<style>
:root {
  --bg: #0d1117;
  --panel: #161b22;
  --panel-2: #1c222b;
  --border: #30363d;
  --text: #e6edf3;
  --muted: #8b949e;
  --accent: #58a6ff;
  --green: #3fb950;
  --yellow: #d29922;
  --orange: #db6d28;
  --red: #f85149;
  --purple: #a371f7;
  --cyan: #39c5cf;
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans SC", sans-serif;
  background: var(--bg);
  color: var(--text);
  font-size: 13px;
  line-height: 1.45;
}
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
.wrap { max-width: 1520px; margin: 0 auto; padding: 16px 20px 48px; }
header {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding-bottom: 14px;
  border-bottom: 1px solid var(--border);
  margin-bottom: 16px;
}
.title-group { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
h1 { margin: 0; font-size: 18px; font-weight: 600; }
.pill {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
  border: 1px solid var(--border);
  background: var(--panel-2);
  color: var(--muted);
}
.pill.ro { color: var(--cyan); border-color: rgba(57,197,207,0.4); background: rgba(57,197,207,0.08); }
.controls { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
button, select, input {
  background: var(--panel);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 5px 10px;
  font-size: 12px;
}
button { cursor: pointer; }
button:hover { border-color: var(--accent); }
button.active { background: rgba(88,166,255,0.16); border-color: var(--accent); color: var(--accent); }
.mono { font-family: var(--mono); }
.muted { color: var(--muted); }
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
  gap: 10px;
  margin-bottom: 16px;
}
.kpi {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 10px 12px;
}
.kpi .label { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
.kpi .value { font-size: 22px; font-weight: 700; margin-top: 2px; }
.kpi .sub { font-size: 11px; color: var(--muted); margin-top: 2px; }
.sites-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
  gap: 10px;
  margin-bottom: 16px;
}
.site-card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 12px;
}
.site-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 8px; }
.site-name { font-size: 14px; font-weight: 600; }
.node-list { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
.node-chip {
  background: var(--panel-2);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 4px 8px;
  font-size: 11px;
  font-family: var(--mono);
}
.node-chip.busy { border-color: rgba(63,185,80,0.5); }
.node-chip.excluded { border-color: rgba(248,81,73,0.6); color: var(--red); text-decoration: line-through; }
.toolbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-bottom: 12px;
}
.tabs { display: flex; gap: 6px; }
.filters { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
.badge {
  display: inline-block;
  padding: 2px 7px;
  border-radius: 5px;
  font-size: 11px;
  font-weight: 600;
  font-family: var(--mono);
  white-space: nowrap;
}
.st-RUNNING { background: rgba(63,185,80,0.16); color: var(--green); border: 1px solid rgba(63,185,80,0.4); }
.st-PAUSED, .st-QUEUED, .st-WAITING_FOR_SLOT { background: rgba(210,153,34,0.16); color: var(--yellow); border: 1px solid rgba(210,153,34,0.4); }
.st-PENDING, .st-INTENT, .st-SUBMITTED, .st-PLANNING { background: rgba(88,166,255,0.14); color: var(--accent); border: 1px solid rgba(88,166,255,0.35); }
.st-ACTIVE { background: rgba(57,197,207,0.14); color: var(--cyan); border: 1px solid rgba(57,197,207,0.35); }
.st-AGGREGATING, .st-STAGED, .st-SEALED { background: rgba(163,113,247,0.16); color: var(--purple); border: 1px solid rgba(163,113,247,0.4); }
.st-ACCEPTED, .st-READY, .st-DELIVERED { background: rgba(63,185,80,0.10); color: #7ee787; border: 1px solid rgba(63,185,80,0.25); }
.st-NEEDS_ATTENTION, .st-FAILED, .st-UNKNOWN, .st-ABORTED, .st-ABORTING { background: rgba(248,81,73,0.16); color: var(--red); border: 1px solid rgba(248,81,73,0.45); }
.st-CANCELLED { background: rgba(139,148,158,0.14); color: var(--muted); border: 1px solid rgba(139,148,158,0.3); }
.gpu-badge {
  display: inline-block;
  padding: 1px 6px;
  border-radius: 4px;
  font-family: var(--mono);
  font-size: 11px;
  font-weight: 600;
  background: rgba(163,113,247,0.14);
  color: #d2a8ff;
  border: 1px solid rgba(163,113,247,0.35);
}
.gpu-badge.cpu { background: rgba(139,148,158,0.14); color: var(--muted); border-color: var(--border); }
.req-card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 8px;
  margin-bottom: 10px;
  overflow: hidden;
}
.req-head {
  padding: 10px 14px;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  cursor: pointer;
  user-select: none;
}
.req-head:hover { background: var(--panel-2); }
.req-left { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
.req-title { font-weight: 600; font-size: 14px; }
.req-meta { display: flex; flex-wrap: wrap; gap: 10px; font-size: 12px; color: var(--muted); padding: 0 14px 10px; }
.req-body { border-top: 1px solid var(--border); overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 12px; }
th, td { padding: 7px 10px; text-align: left; border-bottom: 1px solid rgba(48,54,61,0.7); vertical-align: top; }
th { background: var(--panel-2); color: var(--muted); font-weight: 600; font-size: 11px; text-transform: uppercase; letter-spacing: 0.03em; white-space: nowrap; }
tr:last-child td { border-bottom: none; }
tr:hover td { background: rgba(88,166,255,0.04); }
.wait-cell { max-width: 420px; word-break: break-word; }
.err-text { color: var(--red); font-size: 11px; margin-top: 3px; font-family: var(--mono); }
.attempt-details { margin-top: 4px; font-size: 11px; color: var(--muted); }
.attempt-details summary { cursor: pointer; color: var(--accent); }
.empty { padding: 28px; text-align: center; color: var(--muted); background: var(--panel); border: 1px solid var(--border); border-radius: 8px; }
.error-banner { padding: 10px 14px; background: rgba(248,81,73,0.14); border: 1px solid var(--red); border-radius: 8px; color: var(--red); margin-bottom: 12px; display: none; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="title-group">
      <h1>SimOpus Collection Queue Status</h1>
      <span class="pill ro">READ-ONLY SQLITE · NO DAEMON RPC</span>
      <span class="pill mono" id="db-info">loading...</span>
    </div>
    <div class="controls">
      <span class="muted mono" id="last-updated">-</span>
      <label class="muted"><input type="checkbox" id="auto-refresh" checked> 自动刷新 (1 分钟)</label>
      <button id="refresh-btn">立即刷新</button>
    </div>
  </header>

  <div class="error-banner" id="error-banner"></div>
  <p class="muted" id="scope"></p>
  <div class="kpi-grid" id="kpi-grid"></div>
  <div class="sites-grid" id="sites-grid"></div>

  <div class="toolbar">
    <div class="tabs">
      <button class="active" data-tab="tree">队列 A → 队列 B 树形视图</button>
      <button data-tab="flat">队列 B 调度视图</button>
    </div>
    <div class="filters">
      <select id="status-filter">
        <option value="active">仅看活跃 / 异常</option>
        <option value="all">窗口内全部记录</option>
        <option value="NEEDS_ATTENTION">仅看 NEEDS_ATTENTION</option>
        <option value="DELIVERED">仅看 DELIVERED / READY</option>
        <option value="ABORTED">中止中 / 非正常中止</option>
        <option value="CANCELLED">仅看 CANCELLED</option>
      </select>
      <select id="site-filter"><option value="all">全部站点</option></select>
      <input id="search-input" type="search" placeholder="搜索 request / config / task / node / job_id..." style="min-width:260px;">
    </div>
  </div>

  <div id="content"></div>
</div>

<script>
const state = {
  data: null,
  tab: 'tree',
  expanded: new Set(),
  timer: null,
};

function esc(v) {
  return String(v ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function fmtDur(sec) {
  if (sec == null) return '-';
  if (sec < 60) return `${sec}s`;
  if (sec < 3600) return `${Math.floor(sec/60)}m ${sec%60}s`;
  const h = Math.floor(sec/3600);
  const m = Math.floor((sec%3600)/60);
  return `${h}h ${m}m`;
}

function fmtBytes(b) {
  if (b < 1024) return `${b} B`;
  if (b < 1048576) return `${(b/1024).toFixed(1)} KB`;
  return `${(b/1048576).toFixed(1)} MB`;
}

const bjtFullFmt = new Intl.DateTimeFormat('zh-CN', {
  timeZone: 'Asia/Shanghai',
  year: 'numeric',
  month: '2-digit',
  day: '2-digit',
  hour: '2-digit',
  minute: '2-digit',
  second: '2-digit',
  hour12: false,
});

function fmtBJT(iso, short = false) {
  if (!iso) return '-';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  const parts = Object.fromEntries(bjtFullFmt.formatToParts(d).map(p => [p.type, p.value]));
  if (short) return `${parts.month}-${parts.day} ${parts.hour}:${parts.minute}:${parts.second}`;
  return `${parts.year}-${parts.month}-${parts.day} ${parts.hour}:${parts.minute}:${parts.second}`;
}

function badge(status) {
  return `<span class="badge st-${esc(status)}">${esc(status)}</span>`;
}

function gpuBadge(gpus) {
  if (gpus > 0) return `<span class="gpu-badge">${gpus} GPU</span>`;
  return `<span class="gpu-badge cpu">0 GPU (CPU)</span>`;
}

function submitLabel(t) {
  const via = `${t.target_site || '-'} (${t.target_transport}/${t.target_backend})`;
  if (!t.submitted_to_site) {
    return `<span class="muted">未提交</span><div class="muted" style="font-size:11px;">目标: ${esc(via)}</div>`;
  }
  const job = t.job_id ? ` · Job <span class="mono">#${esc(t.job_id)}</span>` : '';
  return `<span>已提交</span>${job}<div class="muted" style="font-size:11px;">${esc(via)}</div>`;
}

function renderKPIs(data) {
  const s = data.summary;
  document.getElementById('scope').textContent =
    `仅显示队列 A 最新 ${s.queue_a_limit} 个请求及其任务和执行记录。站点、节点和 GPU 用量仅统计这些请求。`;
  const qb = s.queue_b_by_status || {};
  const kpis = [
    { label: 'Queue A 活跃工作流', value: s.queue_a_active, sub: `总计 ${s.queue_a_total} 条提交` },
    { label: 'Queue B 运行中', value: qb.RUNNING || 0, sub: `占用 ${s.running_gpus} GPUs` },
    { label: 'Slurm 排队中', value: qb.QUEUED || 0, sub: `等槽位: ${qb.WAITING_FOR_SLOT || 0}` },
    { label: s.dispatch_paused ? 'Queue B 已暂停派发' : 'Queue B 未提交待调度', value: (qb.PENDING || 0) + (qb.INTENT || 0), sub: `排队总需求 ${s.queued_gpus} GPUs` },
    { label: '异常 / 需关注', value: (qb.NEEDS_ATTENTION || 0) + (qb.ABORTED || 0) + (qb.UNKNOWN || 0) + (s.queue_a_by_status.NEEDS_ATTENTION || 0), sub: `活跃 Queue B 共 ${s.queue_b_active_total} 任务` },
  ];
  document.getElementById('kpi-grid').innerHTML = kpis.map(k => `
    <div class="kpi">
      <div class="label">${esc(k.label)}</div>
      <div class="value">${esc(k.value)}</div>
      <div class="sub">${esc(k.sub)}</div>
    </div>
  `).join('');
}

function renderSites(data) {
  const siteFilter = document.getElementById('site-filter');
  const prev = siteFilter.value;
  siteFilter.innerHTML = '<option value="all">全部站点</option>' +
    data.sites.map(s => `<option value="${esc(s.alias)}">${esc(s.alias)} (${esc(s.gpu || s.backend)})</option>`).join('');
  if ([...siteFilter.options].some(o => o.value === prev)) siteFilter.value = prev;

  document.getElementById('sites-grid').innerHTML = data.sites.map(s => {
    const limit = s.max_in_flight == null ? '∞' : s.max_in_flight;
    const stateBadge = badge(s.paused ? 'PAUSED' : 'ACTIVE');
    const nodes = (s.nodes || []).map(n => {
      const cls = n.excluded ? 'excluded' : (n.running_tasks > 0 ? 'busy' : '');
      const stats = n.excluded ? 'excluded' : `run:${n.running_tasks}(${n.running_gpus}G) q:${n.queued_tasks}(${n.queued_gpus}G)`;
      return `<span class="node-chip ${cls}" title="${esc(n.excluded_since ? 'excluded 自 ' + fmtBJT(n.excluded_since) + ' 北京时间' : '')}">${esc(n.name)} · ${stats}</span>`;
    }).join('');
    return `
      <div class="site-card">
        <div class="site-head">
          <div>
            <span class="site-name mono">${esc(s.alias)}</span>
            <span class="pill">${esc(s.transport)} → ${esc(s.backend)}</span>
            ${s.gpu ? `<span class="pill">${esc(s.gpu)}${s.gpu_count ? ' ×' + esc(s.gpu_count) : ''}</span>` : ''}
          </div>
          ${stateBadge}
        </div>
        <div class="muted" style="font-size:12px;">
          In-flight: <strong style="color:var(--text)">${s.in_flight}</strong> / ${esc(limit)}
          &nbsp;·&nbsp; Queue B 待发: <strong style="color:var(--text)">${s.queued}</strong>
          ${s.features && s.features.length ? `&nbsp;·&nbsp; features: <span class="mono">${esc(s.features.join(', '))}</span>` : ''}
        </div>
        <div class="node-list">${nodes || '<span class="muted">无配置节点列表</span>'}</div>
      </div>
    `;
  }).join('');
}

function matchesSearch(objText, q) {
  return !q || objText.toLowerCase().includes(q);
}

function renderTaskRow(t, includeRequestCol) {
  const attemptsHtml = t.attempts.length && (t.attempts.length > 1 || !t.attempt_id) ? `
    <details class="attempt-details">
      <summary>${t.attempts.length} 次尝试 (剩余重试 ${t.retry_remaining})</summary>
      ${t.attempts.map(a => `<div class="mono">${esc(a.id.slice(0,10))} · ${esc(a.status)} · ${esc(a.site)}/${esc(a.host || a.node || '-')} ${a.job_id ? '#'+esc(a.job_id) : ''} · ${esc(fmtBJT(a.updated, true))} ${a.error ? '· '+esc(a.error) : ''}</div>`).join('')}
    </details>
  ` : `<div class="muted" style="font-size:11px;">尝试 ${t.attempts_count} 次 · 余重试 ${t.retry_remaining}</div>`;

  const reqCol = includeRequestCol ? `
    <td>
      <div style="font-weight:600;">${esc(t.request_input)}</div>
      <div class="mono muted" style="font-size:11px;">${esc(t.request_id)}</div>
    </td>` : '';

  const workHint = [
    t.points != null ? `${t.points} pts` : null,
    t.seconds != null ? `~${fmtDur(Math.round(t.seconds))}` : null,
  ].filter(Boolean).join(' · ');

  return `
    <tr>
      ${reqCol}
      <td>
        <div class="mono" style="font-weight:600;">${esc(t.name)}</div>
        ${workHint ? `<div class="muted" style="font-size:11px;">${esc(workHint)}</div>` : ''}
      </td>
      <td>${gpuBadge(t.gpus)}</td>
      <td>${submitLabel(t)}</td>
      <td class="mono">${esc(t.node || (t.queue_nodes.length ? '候选 ' + t.queue_nodes.join(', ') : '-'))}</td>
      <td>${badge(t.status)}${t.alert ? ' <span class="badge st-NEEDS_ATTENTION">ALERT</span>' : ''}</td>
      <td class="wait-cell">
        <div>${esc(t.wait_reason)}</div>
        ${t.error && t.error !== t.wait_reason ? `<div class="err-text">${esc(t.error)}</div>` : ''}
        ${attemptsHtml}
      </td>
      <td class="mono muted" style="white-space:nowrap;" title="${esc(fmtBJT(t.updated))} 北京时间">${esc(fmtBJT(t.updated, true))}</td>
    </tr>
  `;
}

function renderTree(data, statusFilter, siteFilter, q) {
  const reqs = data.requests.filter(r => {
    if (statusFilter === 'active' && !r.is_active) return false;
    if (statusFilter === 'NEEDS_ATTENTION' && r.status !== 'NEEDS_ATTENTION') return false;
    if (statusFilter === 'DELIVERED' && !['DELIVERED', 'READY'].includes(r.status)) return false;
    if (statusFilter === 'ABORTED' && !r.tasks.some(t => ['ABORTING','ABORTED'].includes(t.status))) return false;
    if (statusFilter === 'CANCELLED' && r.status !== 'CANCELLED') return false;
    if (siteFilter !== 'all' && r.site !== siteFilter && !r.tasks.some(t => t.target_site === siteFilter)) return false;
    const hay = [
      r.id, r.input_name, r.status, r.site, r.gpu, r.origin?.workflow, r.origin?.actor, r.origin?.run_id,
      ...r.tasks.flatMap(t => [t.name, t.node, ...t.queue_nodes, t.job_id, t.status, t.wait_reason, t.error])
    ].join(' ');
    return matchesSearch(hay, q);
  });

  if (!reqs.length) {
    return '<div class="empty">当前筛选条件下没有队列 A 采集工作流。</div>';
  }

  return reqs.map(r => {
    const open = state.expanded.has(r.id);
    const runLink = r.origin?.run_url
      ? `<a href="${esc(r.origin.run_url)}" target="_blank" rel="noopener">Run #${esc(r.origin.run_id)}</a>`
      : '';
    const originText = [
      esc(r.origin?.workflow),
      runLink,
      r.origin?.actor ? `@${esc(r.origin.actor)}` : '',
      r.ref ? `<span class="mono">${esc(r.ref.replace('refs/heads/', ''))}</span>` : '',
      r.revision ? `<span class="mono">${esc(r.revision.slice(0, 8))}</span>` : '',
    ].filter(Boolean).join(' · ');

    const body = open ? (
      r.tasks.length ? `
        <div class="req-body">
          <table>
            <thead>
              <tr>
                <th>队列 B 任务</th>
                <th>GPU 需求</th>
                <th>提交去向 / Job</th>
                <th>节点</th>
                <th>运行状态</th>
                <th>等待原因（推断）/ 详情</th>
                <th>更新 (北京时间)</th>
              </tr>
            </thead>
            <tbody>${r.tasks.map(t => renderTaskRow(t, false)).join('')}</tbody>
          </table>
        </div>
      ` : `<div class="req-body muted" style="padding:10px 14px;">尚未拆分为队列 B 任务：${esc(r.wait_reason)}</div>`
    ) : '';

    return `
      <div class="req-card">
        <div class="req-head" data-request-id="${esc(r.id)}">
          <div class="req-left">
            <span class="mono muted">${open ? '▼' : '▶'}</span>
            ${badge(r.status)}
            <span class="req-title">${esc(r.input_name)}</span>
            <span class="pill mono">${esc(r.id)}</span>
            <span class="pill">${esc(r.site || '-')} · ${esc(r.gpu || '-')}</span>
            <span class="pill">拆分 ${r.task_count} 任务 · 累计 ${r.total_gpus} GPU</span>
          </div>
          <div class="muted mono" style="font-size:11px;" title="创建: ${esc(fmtBJT(r.created))} / 更新: ${esc(fmtBJT(r.updated))} (北京时间)">
            创建 ${esc(fmtBJT(r.created, true))} · 更新 ${esc(fmtBJT(r.updated, true))} (${fmtDur(r.updated_seconds)} 前)
          </div>
        </div>
        <div class="req-meta">
          <span><strong>进度：</strong>${esc(r.wait_reason)}</span>
          ${originText ? `<span><strong>来源：</strong>${originText}</span>` : ''}
        </div>
        ${body}
      </div>
    `;
  }).join('');
}

function renderFlat(data, statusFilter, siteFilter, q) {
  const tasks = data.queue_b.filter(t => {
    if (statusFilter === 'active' && !t.is_active) return false;
    if (statusFilter === 'NEEDS_ATTENTION' && !['NEEDS_ATTENTION','UNKNOWN','FAILED','ABORTED'].includes(t.status)) return false;
    if (statusFilter === 'DELIVERED' && !['DELIVERED', 'READY'].includes(t.request_status)) return false;
    if (statusFilter === 'ABORTED' && !['ABORTING','ABORTED'].includes(t.status)) return false;
    if (statusFilter === 'CANCELLED' && t.status !== 'CANCELLED') return false;
    if (siteFilter !== 'all' && t.target_site !== siteFilter) return false;
    const hay = [t.request_id, t.request_input, t.name, t.target_site, t.node, ...t.queue_nodes, t.job_id, t.status, t.wait_reason, t.error].join(' ');
    return matchesSearch(hay, q);
  });

  if (!tasks.length) {
    return '<div class="empty">当前筛选条件下没有队列 B 任务。</div>';
  }

  return `
    <div class="req-card">
      <div class="req-body" style="border-top:none;">
        <table>
          <thead>
            <tr>
              <th>所属队列 A 工作流</th>
              <th>队列 B 任务</th>
              <th>GPU 需求</th>
              <th>提交去向 / Job</th>
              <th>节点</th>
              <th>运行状态</th>
              <th>等待原因（推断）/ 详情</th>
              <th>更新 (北京时间)</th>
            </tr>
          </thead>
          <tbody>${tasks.map(t => renderTaskRow(t, true)).join('')}</tbody>
        </table>
      </div>
    </div>
  `;
}

document.getElementById('content').addEventListener('click', event => {
  const header = event.target.closest('[data-request-id]');
  if (!header) return;
  const id = header.dataset.requestId;
  if (state.expanded.has(id)) state.expanded.delete(id);
  else state.expanded.add(id);
  render();
});

function render() {
  if (!state.data) return;
  renderKPIs(state.data);
  renderSites(state.data);
  const statusFilter = document.getElementById('status-filter').value;
  const siteFilter = document.getElementById('site-filter').value;
  const q = document.getElementById('search-input').value.trim().toLowerCase();
  const el = document.getElementById('content');
  el.innerHTML = state.tab === 'tree'
    ? renderTree(state.data, statusFilter, siteFilter, q)
    : renderFlat(state.data, statusFilter, siteFilter, q);
}

async function refresh() {
  const banner = document.getElementById('error-banner');
  try {
    const resp = await fetch('/api/status', { cache: 'no-store' });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    state.data = data;
    banner.style.display = 'none';
    document.getElementById('last-updated').textContent = `快照: ${fmtBJT(data.generated_at)} (北京时间)`;
    document.getElementById('db-info').textContent =
      `DB ${fmtBytes(data.database.size_bytes)} + WAL ${fmtBytes(data.database.wal_bytes)}`;
    render();
  } catch (err) {
    banner.textContent = `读取状态失败: ${err.message}`;
    banner.style.display = 'block';
  }
}

function schedule() {
  if (state.timer) clearInterval(state.timer);
  if (document.getElementById('auto-refresh').checked) {
    state.timer = setInterval(refresh, 60000);
  }
}

document.querySelectorAll('.tabs button').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tabs button').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    state.tab = btn.dataset.tab;
    render();
  });
});
document.getElementById('status-filter').addEventListener('change', render);
document.getElementById('site-filter').addEventListener('change', render);
document.getElementById('search-input').addEventListener('input', render);
document.getElementById('refresh-btn').addEventListener('click', refresh);
document.getElementById('auto-refresh').addEventListener('change', schedule);

refresh();
schedule();
</script>
</body>
</html>
"""


class DashboardServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        db_path: Path,
        config_path: Path | None = None,
    ):
        if server_address[0] not in ("127.0.0.1", "localhost"):
            raise ValueError("The queue dashboard only listens on localhost")
        self.db_path = Path(db_path)
        self.config_path = Path(config_path) if config_path is not None else None
        super().__init__(("127.0.0.1", server_address[1]), DashboardHandler)


class DashboardHandler(BaseHTTPRequestHandler):
    server: DashboardServer

    def log_message(self, format: str, *args) -> None:
        log.info("%s - %s", self.address_string(), format % args)

    def _send(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if not re.fullmatch(
            r"(?:127\.0\.0\.1|localhost)(?::[0-9]+)?",
            self.headers.get("Host", "").lower(),
        ):
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._send(
                HTTPStatus.OK, "text/html; charset=utf-8", HTML_PAGE.encode("utf-8")
            )
            return
        if path in ("/api/status", "/healthz"):
            try:
                if path == "/healthz":
                    with read_only(self.server.db_path):
                        payload = {"ok": True}
                else:
                    payload = read_snapshot(
                        self.server.db_path, self.server.config_path
                    )
            except (OSError, sqlite3.Error, ValueError) as exc:
                log.warning("Cannot read scheduler snapshot: %s", exc)
                self._send(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    "application/json; charset=utf-8",
                    b'{"ok":false}',
                )
                return
            body = json.dumps(
                payload, ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8")
            self._send(HTTPStatus.OK, "application/json; charset=utf-8", body)
            return
        self._send(HTTPStatus.NOT_FOUND, "text/plain; charset=utf-8", b"Not Found")


def resolve_database(db_path: Path | None, config_path: Path | None) -> Path:
    if db_path is not None:
        return db_path
    cfg = _load_site_config(config_path)
    data_dir = cfg.get("data", config.DATA)
    return config.Paths(data_dir).database


def serve(
    *,
    db_path: Path | None = None,
    config_path: Path | None = None,
    host: str,
    port: int,
) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    database = resolve_database(db_path, config_path)
    httpd = DashboardServer((host, port), database, config_path)

    def _stop(*_args):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    log.info(
        "serving read-only dashboard on http://%s:%d (db=%s, config=%s)",
        host,
        httpd.server_address[1],
        database,
        config_path,
    )
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    from .__main__ import main

    sys.exit(main(["dashboard", *sys.argv[1:]]))
