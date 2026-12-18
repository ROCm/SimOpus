"""Restricted site gateway, worker, operator actions and isolated bundle tools."""

import argparse
import json
import signal
import sys
from pathlib import Path

from . import containers, delivery
from .common import read
from .site import Site, serve


def terminate(signum, _frame):
    # Unwind the active container and lock contexts before exiting.
    signal.signal(signum, signal.SIG_IGN)
    raise SystemExit(128 + signum)


def main():
    parser = argparse.ArgumentParser(prog="python -m perfctl")
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd in ("builder", "merger"):
        sub.add_parser(cmd).add_argument("settings", type=Path)
    sandbox = sub.add_parser("sandbox")
    sandbox.add_argument("settings", type=Path)
    sandbox.add_argument("role", choices=("builder", "merger"))
    recipe = sub.add_parser("recipe")
    recipe.add_argument("settings", type=Path)
    recipe.add_argument("profile")
    for cmd in ("serve", "work", "prime-models"):
        p = sub.add_parser(cmd)
        p.add_argument("settings", type=Path)
        if cmd == "work":
            p.add_argument("attempt")
    attest = sub.add_parser("attest")
    attest.add_argument("settings", type=Path)
    attest.add_argument("attempt")
    attest.add_argument("decision", choices=["not-submitted", "lost"])
    attest.add_argument("evidence")
    args = vars(parser.parse_args())
    cmd = args.pop("command")
    if cmd in ("work", "sandbox", "serve"):
        signal.signal(signal.SIGTERM, terminate)
    cfg = read(args.pop("settings"))
    if cmd == "sandbox":
        return containers.sandbox(cfg, args["role"])
    if cmd == "recipe":
        return {"recipe": delivery.recipe_id(cfg, args["profile"])}
    if cmd == "builder":
        return delivery.builder(cfg, sys.stdin.buffer, sys.stdout.buffer)
    if cmd == "merger":
        return delivery.merger(cfg, sys.stdin.buffer, sys.stdout.buffer)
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
