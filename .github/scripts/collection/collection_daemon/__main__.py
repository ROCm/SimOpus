"""`collection-daemon`: the service entry and the Client in one program."""

import argparse
import json
import logging
import os
import signal
import sys
from pathlib import Path

from collection_shared.common import read, require, terminate_command

from . import client, config

SUBMISSION = (
    ("--gpu", "gpu", str),
    ("--framework", "framework", str),
    ("--image", "image", str),
    ("--site", "site", str),
    ("--node", "node", str),
    ("--simopus-ref", "simopus_ref", str),
)
RESOURCES = (
    ("--partition", "partition", str),
    ("--reservation", "reservation", str),
    ("--cpus", "cpus_per_task", int),
    ("--mem", "mem", str),
    ("--minutes", "minutes", int),
)


def submission_arguments(parser):
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--config", type=Path, help="SimOpus job configuration file")
    inputs.add_argument("--plan", type=Path, help="complete plan as a JSON file")
    inputs.add_argument("--profile", help="name of a prepared collection")
    parser.add_argument("--simopus-revision", required=True)
    for flag, key, kind in (*SUBMISSION, *RESOURCES):
        parser.add_argument(flag, type=kind, dest=key)
    parser.add_argument("--routes", type=json.loads, help="JSON object, task to site")
    parser.add_argument("--retries", type=int)


def parameters(args):
    """Only what was given is sent. Everything else is the Daemon's decision."""
    if args["profile"]:
        source = dict(kind="profile", name=args["profile"])
    else:
        kind = "config" if args["config"] else "plan"
        path = args[kind]
        source = dict(kind=kind, name=path.name, text=path.read_text(encoding="utf-8"))
    params = dict(input=source, simopus_revision=args["simopus_revision"])
    for _, key, _ in SUBMISSION:
        if args[key] is not None:
            params[key] = args[key]
    chosen = {key: args[key] for _, key, _ in RESOURCES if args[key] is not None}
    if chosen:
        params["resources"] = chosen
    for key in ("routes", "retries"):
        if args[key] is not None:
            params[key] = args[key]
    return params


def parser():
    top = argparse.ArgumentParser(
        prog="collection-daemon",
        allow_abbrev=False,
        description="Manage collection queues and isolated builds on the runner host.",
    )
    top.add_argument(
        "--socket",
        default=os.environ.get("SIMOPUS_COLLECTION_SOCKET"),
        help="Unix socket of the Daemon",
    )
    sub = top.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="run the Daemon")
    serve.add_argument("--config", type=Path, default=Path(config.CONFIG))
    submit = sub.add_parser("submit", help="admit a request, or recognise one")
    submit.add_argument("--request", required=True)
    submission_arguments(submit)
    collect = sub.add_parser("collect", help="submit, wait and fetch in one command")
    collect.add_argument("--request")
    collect.add_argument("--output", type=Path, required=True)
    collect.add_argument("--interval", type=float, default=30)
    submission_arguments(collect)
    status = sub.add_parser("status", help="progress of one request or of all")
    status.add_argument("request", nargs="?")
    status.add_argument("--json", action="store_true")
    wait = sub.add_parser("wait", help="wait until ready, failed or cancelled")
    wait.add_argument("request")
    wait.add_argument("--timeout", type=float)
    wait.add_argument("--interval", type=float, default=30)
    failures = sub.add_parser("failures", help="what needs a person, and where")
    failures.add_argument("request", nargs="?")
    failures.add_argument("--json", action="store_true")
    fetch = sub.add_parser("fetch", help="copy and verify the deliverables")
    fetch.add_argument("request")
    fetch.add_argument("--output", type=Path, required=True)
    confirm = sub.add_parser("confirm", help="record where the result was saved")
    confirm.add_argument("request")
    confirm.add_argument("--artifact", required=True)
    confirm.add_argument("--artifact-id")
    confirm.add_argument("--artifact-url")
    retry = sub.add_parser("retry", help="directed retry of a task that needs a person")
    retry.add_argument("request")
    retry.add_argument("task")
    retry.add_argument("previous", help="ID of the task's latest, failed attempt")
    retry.add_argument("--node", default="")
    retry.add_argument("--site", default="")
    reroute = sub.add_parser("reroute", help="move tasks that have not started")
    reroute.add_argument("request")
    reroute.add_argument("--site", required=True)
    reroute.add_argument("--task", action="append")
    backup = sub.add_parser(
        "backup", help="write a consistent copy of the scheduler database"
    )
    backup.add_argument("output", type=Path)
    backup.add_argument("--config", type=Path, default=Path(config.CONFIG))
    dashboard = sub.add_parser(
        "dashboard",
        help="serve a read-only HTTP status page directly from scheduler.sqlite",
    )
    dashboard.add_argument(
        "--config",
        type=Path,
        default=Path(config.CONFIG),
        help="daemon.json for the data directory and site metadata",
    )
    dashboard.add_argument("--db", type=Path, help="override the scheduler.sqlite path")
    dashboard.add_argument(
        "--host", default="127.0.0.1", help="loopback only (127.0.0.1 or localhost)"
    )
    dashboard.add_argument(
        "--port", type=int, default=8765, help="HTTP port (default 8765)"
    )
    cancel = sub.add_parser("cancel", help="cancel a request or one active attempt")
    cancel.add_argument("request")
    cancel.add_argument("--task")
    cancel.add_argument("--attempt")
    sites = sub.add_parser("sites", help="the sites and whether they take new work")
    sites.add_argument("--json", action="store_true")
    for action, help_text in (
        ("nodes", "show Slurm capacity and node exclusions"),
        ("exclude", "stop dispatching new work to these nodes"),
        ("include", "allow new work on these nodes again"),
    ):
        control = sub.add_parser(action, help=help_text)
        control.add_argument("site")
        if action != "nodes":
            control.add_argument("nodes", nargs="+")
        control.add_argument("--json", action="store_true")
    for action, help_text in (
        ("pause", "pause Queue B dispatch and finish submitted work"),
        ("resume", "resume dispatch and requeue aborted tasks"),
        ("abort", "pause dispatch and stop queued and running site jobs"),
    ):
        control = sub.add_parser(action, help=help_text)
        control.add_argument(
            "site",
            nargs="?",
            help="limit the operation to one site (default: all sites)",
        )
        if action == "abort":
            control.add_argument(
                "--timeout",
                type=int,
                default=480,
                help="seconds to wait for confirmation (default: 480)",
            )
    handed = sub.add_parser(
        "collector-run",
        help="collect what a `simopus collector --run` command asks for",
    )
    handed.add_argument("--revision", help="full commit of the SimOpus code that asks")
    handed.add_argument("--grace", type=float, default=30)
    handed.add_argument("--interval", type=float, default=30)
    handed.add_argument("options", nargs="*", help="after `--`, the command's options")
    for cmd in ("builder", "merger"):
        tool = sub.add_parser(cmd, help=f"handle one isolated {cmd} request")
        tool.add_argument("settings", type=Path)
    sandbox = sub.add_parser(
        "sandbox", help="run an isolated builder or merger in Docker"
    )
    sandbox.add_argument("settings", type=Path)
    sandbox.add_argument("role", choices=("builder", "merger"))
    recipe = sub.add_parser("recipe", help="identify a configured build recipe")
    recipe.add_argument("settings", type=Path)
    recipe.add_argument("profile")
    return top


def serve(path):
    from .daemon import Daemon

    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    os.umask(0o077)
    daemon = Daemon(config.load(path))

    def terminate(*_):
        # Any point is a safe point. The next start continues from the database.
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    daemon.run()


def backup(path, output):
    """Copy the database through SQLite itself, running Daemon or not.

    Committed transactions can still sit in the write-ahead log next to
    scheduler.sqlite. Copying that one file by hand would lose them.
    """
    from .store import copy

    database = config.Paths(config.load(path)["data"]).database
    require(database.is_file(), "there is no scheduler database to copy")
    require(not output.exists(), "choose a new file for the copy")
    print(copy(database, output))
    return 0


def show(value):
    print(json.dumps(value, indent=2, sort_keys=True))


def run(args):
    command = args.pop("command")
    if command == "serve":
        return serve(args["config"])
    if command == "sandbox":
        from .isolated import sandbox

        signal.signal(signal.SIGTERM, terminate_command)
        return sandbox(read(args["settings"]), args["role"])
    if command in ("builder", "merger", "recipe"):
        from . import delivery

        settings = read(args["settings"])
        if command == "recipe":
            show({"recipe": delivery.recipe_id(settings, args["profile"])})
            return 0
        tool = delivery.builder if command == "builder" else delivery.merger
        return tool(settings, sys.stdin.buffer, sys.stdout.buffer)
    if command == "backup":
        return backup(args["config"], args["output"])
    if command == "dashboard":
        from . import dashboard

        return dashboard.serve(
            db_path=args["db"],
            config_path=args["config"],
            host=args["host"],
            port=args["port"],
        )
    sock = args.pop("socket") or config.SOCKET
    request = args.get("request")

    def ask(op, **fields):
        return client.call(sock, dict(op=op, request=request, **fields))

    if command == "submit":
        params = parameters(args) | {"request": request}
        if origin := client.origin():
            params["origin"] = origin
        answer = ask("submit", params=params)
        show({k: answer[k] for k in ("request", "status", "created", "detail")})
        # A request that can never be planned must not look like a success.
        return 1 if answer["status"] == "NEEDS_ATTENTION" and not answer["tasks"] else 0
    if command == "collect":
        params = parameters(args)
        request = request or client.derived_request(params, args["output"])
        answer = ask("submit", params=params | {"request": request})
        print(f"Request {request} is {answer['status']}", flush=True)
        code = client.wait(sock, request, interval=args["interval"])
        if code == client.READY:
            show(client.fetch(sock, request, args["output"]))
        return code
    if command == "collector-run":
        return client.collector_run(
            sock,
            args["options"],
            args["revision"],
            grace=args["grace"],
            interval=args["interval"],
        )
    if command == "sites":
        answer = ask("sites")
        show(answer) if args["json"] else print(client.site_table(answer))
        return 0
    if command in ("nodes", "include", "exclude"):
        answer = ask(command, site=args["site"], nodes=args.get("nodes"))
        show(answer) if args["json"] else print(client.node_table(answer))
        return 0
    if command in ("pause", "resume"):
        print(client.site_table(ask(command, site=args["site"])))
        return 0
    if command == "abort":
        return client.abort(sock, args["site"], args["timeout"])
    if command == "status":
        answer = ask("status")
        if args["json"] or request is None:
            show(answer)
        else:
            print(client.summary(answer))
        return 0
    if command == "wait":
        return client.wait(
            sock, request, timeout=args["timeout"], interval=args["interval"]
        )
    if command == "failures":
        found = ask("failures")["failures"]
        show(found) if args["json"] else print(
            client.describe(found) or "Nothing failed."
        )
        return 0
    if command == "fetch":
        show(client.fetch(sock, request, args["output"]))
        return 0
    if command == "confirm":
        entry = dict(artifact=args["artifact"])
        for key, value in (
            ("artifact_id", args["artifact_id"]),
            ("url", args["artifact_url"]),
            ("repository", os.environ.get("GITHUB_REPOSITORY")),
            ("run_id", os.environ.get("GITHUB_RUN_ID")),
            ("run_attempt", os.environ.get("GITHUB_RUN_ATTEMPT")),
        ):
            if value:
                entry[key] = value
        show(ask("confirm", entry=entry))
        return 0
    if command == "retry":
        answer = ask(
            "retry",
            task=args["task"],
            previous=args["previous"],
            node=args["node"],
            site=args["site"],
        )
        print(client.summary(answer))
        return 0
    if command == "reroute":
        show(ask("reroute", site=args["site"], tasks=args["task"]))
        return 0
    require(command == "cancel", "unknown command")
    require(
        (args["task"] is None) == (args["attempt"] is None),
        "name both the task and its attempt, or neither to cancel the request",
    )
    answer = ask("cancel", task=args["task"], attempt=args["attempt"])
    show({k: answer[k] for k in ("request", "status")})
    return 0


def main(argv=None):
    args = vars(parser().parse_args(argv))
    try:
        return run(args)
    except client.Unreachable as error:
        # Not an answer about the request. The service itself is not there.
        print(f"collection-daemon: {error}", file=sys.stderr)
        return 69
    except (client.Refused, ValueError, OSError) as error:
        message = client.plain(error)
        if client.in_actions() and isinstance(error, OSError):
            message = "Could not read or write a collection file."
        print(f"collection-daemon: {message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
