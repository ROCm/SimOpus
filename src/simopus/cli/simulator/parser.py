"""Serving simulation inputs, above SDK and workload implementations."""

from __future__ import annotations

from pathlib import Path
import sys

from simopus.cli.common import Command
from simopus.utils.directories import work_dir


def configure(parser: Command) -> None:
    parser.description = "Run a simulated SGLang server with a workload."
    run = parser.add_action(
        "run",
        "Run a server and workload pair or a grid of simulations.",
        "simopus.cli.simulator.runtime.session",
        "command",
    )
    source = run.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--recipe",
        type=Path,
        help="YAML or JSON with server, workload and a parameter grid.",
    )
    source.add_argument(
        "--server-config",
        type=Path,
        help="Server configuration, a YAML or JSON file: SGLang server arguments "
        "(server_args), SGLang Simulator settings (simulation) and, optionally, "
        "environment variables of the server (env).",
    )
    run.add_argument(
        "--workload-config",
        type=Path,
        help="Workload configuration, a YAML or JSON file: a fixed_length workload or "
        "a native AgentX Harness configuration.",
    )
    destination = run.add_mutually_exclusive_group(required=True)
    destination.add_argument(
        "--out",
        type=Path,
        help="Output directory, which the command creates; it must not exist.",
    )
    destination.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate a recipe and print its cases without starting a server.",
    )
    run.add_argument(
        "--perfdb-dir",
        type=Path,
        help="Directory that holds perfdb.sqlite (default: SIMOPUS_PERFDB_DIR).",
    )
    client = work_dir() / "agentx/venv/bin/python"
    run.add_argument(
        "--client-python",
        type=Path,
        default=client if client.exists() else Path(sys.executable),
        help="Python interpreter of the AgentX Harness, for a Harness workload: "
        "agentx/venv/bin/python in the work directory (SIMOPUS_WORK_DIR), when that file "
        "exists; otherwise the one running simopus (default: %(default)s).",
    )
