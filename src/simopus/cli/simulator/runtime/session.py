"""``simopus simulator --run``: one simulated SGLang server per workload.

The server configuration holds the SGLang server arguments (``server_args``), the
SGLang Simulator settings (``simulation``) and, optionally, environment variables of the
server process (``env``). The workload configuration is a
``fixed_length`` workload, which SimOpus sends itself (``runtime/fixed_length.py``), or a
native AgentX Harness configuration, which the Harness runs (``runtime/harness.py``).

The run starts the server, waits until it answers ``/model_info``,
calls ``/start_profile``, runs the workload, calls ``/stop_profile`` and stops the server.
The output directory holds the two configurations as given, the files the server read
(``server-args.json``, ``simulation.json``), ``server.log``, the simulator's own files
(``simulator/``), what the workload wrote (``result/``) and its console (``client.log``),
and ``run.json``: the two commands, the SimOpus revision, the PerfDB file and the wall time.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

from simopus.cli.common import UsageError
from simopus.cli.simulator.configuration import server_configuration
from simopus.cli.simulator.recipe import Case, expand_recipe
from simopus.cli.simulator.runtime import fixed_length
from simopus.cli.simulator.runtime.processes import (
    child,
    interruptible,
    profile,
    simulation_environment,
    wait_client,
    wait_ready,
)
from simopus.utils.files import atomic_write_json

# Real seconds the server may take to start, and a profile request to answer.
READY_TIMEOUT = 600


def run(args, case: Case | None = None) -> Path:
    with socket.socket() as http_socket:
        http_socket.bind(("127.0.0.1", 0))
        return _run(args, http_socket, case)


def _run(args, http_socket: socket.socket, case: Case | None) -> Path:
    from simopus import __revision__
    from simopus.sdk import perfdb_storage, resolve_perfdb_dir

    output = args.out.expanduser().absolute()
    if case is None:
        server_path = args.server_config.resolve(strict=True)
        workload_path = args.workload_config.resolve(strict=True)
        server_dir, client_dir = server_path.parent, workload_path.parent
        server, simulation, env = server_configuration(server_path)
        is_fixed = fixed_length.load(workload_path) is not None
    else:
        output = output / case.case_id
        server_dir = client_dir = args.recipe.parent
        workload_path = output / "workload-config.json"
        server, simulation, env = case.settings
        is_fixed = case.is_fixed
    perfdb_dir = resolve_perfdb_dir(args.perfdb_dir)
    perfdb = perfdb_storage(perfdb_dir)
    output.mkdir(parents=True)
    if case is None:
        shutil.copyfile(server_path, output / f"server-config{server_path.suffix}")
        shutil.copyfile(
            workload_path, output / f"workload-config{workload_path.suffix}"
        )
    else:
        atomic_write_json(output / "server-config.json", case.server)
        atomic_write_json(workload_path, case.workload)
    port = http_socket.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    server.setdefault("served_model_name", simulation["predictor"].get("model_id"))
    server.update(
        host="127.0.0.1", port=port, skip_server_warmup=True, enable_cache_report=True
    )
    config_path = output / "simulation.json"
    atomic_write_json(config_path, simulation)
    arguments = output / "server-args.json"
    atomic_write_json(arguments, server)
    server_argv = [
        sys.executable,
        "-B",
        "-m",
        "simopus.cli.simulator.runtime.server",
        "--server-args",
        str(arguments),
        "--sim-config-path",
        str(config_path),
    ]
    # The variables of the configuration, and those of the run, which take precedence.
    server_env = simulation_environment(
        output,
        **env
        | dict(
            # The simulator's CPU bootstrap, which its launcher installs in the server
            # and its children, and tvm-ffi without its optional torch extension, which
            # every new server process would otherwise build.
            SGLANG_SIMULATOR_BOOTSTRAP="1",
            SGLANG_USE_CPU_ENGINE="1",
            TVM_FFI_DISABLE_TORCH_C_DLPACK="1",
            SGLANG_HTTP_LISTEN_FD=str(http_socket.fileno()),
            SGLANG_SIMULATOR_COORDINATOR="tcp://127.0.0.1:0",
            SGLANG_SIMULATOR_OUTPUT_DIR=str(output / "simulator"),
            SIMOPUS_PERFDB_DIR=str(perfdb_dir),
        ),
    )
    started = time.monotonic()
    with (
        interruptible(),
        child(
            server_argv,
            env=server_env,
            cwd=server_dir,
            log=output / "server.log",
            pass_fds=(http_socket.fileno(),),
        ) as server_process,
    ):
        http_socket.close()
        wait_ready(server_process, url, READY_TIMEOUT, server_log=output / "server.log")
        # The scheduler publishes its bound address before SGLang serves /model_info.
        endpoint_file = output / "simulator/coordinator-endpoint"
        coordinator = endpoint_file.read_text(encoding="utf-8").strip()
        if not is_fixed:
            client_argv = [
                str(args.client_python),
                "-B",
                str(Path(__file__).with_name("harness.py")),
                "--workload-config",
                str(workload_path),
                "--url",
                url,
                "--model",
                str(server["served_model_name"]),
                "--output",
                str(output / "result"),
            ]
            client_env = simulation_environment(
                output, AIPERF_TIMING_SIMULATOR_COORDINATOR=coordinator
            )
        else:
            client_argv = [
                sys.executable,
                "-B",
                "-m",
                "simopus.cli.simulator.runtime.fixed_length",
                "--workload-config",
                str(workload_path),
                "--url",
                url,
                "--coordinator",
                coordinator,
                "--tokenizer",
                str(server.get("tokenizer_path") or server["model_path"]),
                *(["--trust-remote-code"] if server.get("trust_remote_code") else []),
                "--gpu-count",
                str(simulation["platform"]["num_device_per_node"]),
                "--output",
                str(output / "result"),
            ]
            client_env = simulation_environment(output)
        profile(url, start=True, timeout=READY_TIMEOUT)
        with child(
            client_argv,
            env=client_env,
            cwd=client_dir,
            log=output / "client.log",
        ) as client_process:
            wait_client(
                client_process,
                server_process,
                server_log=output / "server.log",
                client_log=output / "client.log",
            )
        profile(url, start=False, timeout=READY_TIMEOUT)
    manifest = output / "run.json"
    atomic_write_json(
        manifest,
        dict(
            server_command=server_argv,
            client_command=client_argv,
            sdk_revision=__revision__,
            perfdb=perfdb,
            wall_seconds=time.monotonic() - started,
        ),
    )
    return manifest


def _run_recipe(args) -> Path | None:
    args.recipe = args.recipe.resolve(strict=True)
    cases = expand_recipe(args.recipe)
    rows = [dict(case_id=case.case_id, parameters=case.parameters) for case in cases]
    if args.dry_run:
        print(json.dumps(dict(case_count=len(rows), cases=rows), indent=2))
        return None

    root = args.out.expanduser().absolute()
    root.mkdir(parents=True)
    shutil.copyfile(args.recipe, root / f"recipe{args.recipe.suffix}")
    for case, row in zip(cases, rows):
        try:
            result = run(args, case)
        except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as error:
            raise RuntimeError(f"{case.case_id}: {error}") from error
        row["run_manifest"] = result.relative_to(root).as_posix()
    manifest = root / "run.json"
    atomic_write_json(manifest, dict(cases=rows))
    return manifest


def command(args) -> int:
    """``simopus simulator --run``: print the run manifest, or the failure and its logs."""
    if (args.server_config is None) != (args.workload_config is None):
        raise UsageError(
            "supply --server-config and --workload-config together, or --recipe"
        )
    if args.dry_run and args.recipe is None:
        raise UsageError("--dry-run requires --recipe")
    try:
        manifest = _run_recipe(args) if args.recipe else run(args)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"simopus simulator: {error}", file=sys.stderr)
        if args.out is not None:
            print(f"Output: {args.out}", file=sys.stderr)
        return 1
    if manifest is not None:
        print(json.dumps(dict(run_manifest=str(manifest)), indent=2))
    return 0
