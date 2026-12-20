"""Run the gateway, workers and operator commands at a collection site."""

import argparse
import json
import signal
import sys
from pathlib import Path

from collection_shared.common import read, terminate_command

from .site import Site, serve


def parser():
    top = argparse.ArgumentParser(prog="collection-agent", description=__doc__)
    sub = top.add_subparsers(dest="command", required=True)
    for cmd, help_text in (
        ("serve", "handle one site request from the daemon"),
        ("work", "run the assigned attempt on a compute node"),
        ("prime-models", "hash reviewed model replicas at this site"),
    ):
        p = sub.add_parser(cmd, help=help_text)
        p.add_argument("settings", type=Path)
        if cmd == "work":
            p.add_argument("attempt")
    attest = sub.add_parser("attest", help="record evidence of a missing job")
    attest.add_argument("settings", type=Path)
    attest.add_argument("attempt")
    attest.add_argument("decision", choices=["not-submitted", "lost"])
    attest.add_argument("evidence")
    return top


def main():
    args = vars(parser().parse_args())
    cmd = args.pop("command")
    if cmd in ("work", "serve"):
        signal.signal(signal.SIGTERM, terminate_command)
    settings = args.pop("settings")
    cfg = read(settings)
    release = settings.resolve().parent
    cfg.setdefault("worker", str(release / "collection-worker.sh"))
    if cfg.get("backend") == "direct" and cfg.get("isolated") is False:
        cfg.setdefault("idle_check", str(release / "allocated-devices"))
    if cmd == "serve":
        return serve(cfg)
    if cmd == "prime-models":
        return {"models": Site(cfg).prime()}
    if cmd == "work":
        return Site(cfg).work(args["attempt"])
    if cmd == "attest":
        return Site(cfg).attest(args["attempt"], args["decision"], args["evidence"])


if __name__ == "__main__":
    output = main()
    if output is not None:
        print(json.dumps(output, indent=2))
        if output.get("state") == "FAILED":
            sys.exit(1)
