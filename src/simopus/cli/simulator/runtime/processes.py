"""Own a server/client process pair and preserve its logs on failure."""

from __future__ import annotations

from simopus.utils.directories import cache_dir, scratch_dir
from simopus.utils.environment import getenv
from simopus.utils.processes import stop

from contextlib import contextmanager, nullcontext
from http.client import RemoteDisconnected
import os
from pathlib import Path
import signal
import subprocess
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4

_HTTP = build_opener(ProxyHandler({}))
# The name of the directory of this simulation in the scratch directory.
_SIMULATION = f"simulation-{uuid4().hex[:12]}"


@contextmanager
def interruptible():
    """Let CLI termination unwind and retire its own child process groups."""

    def interrupt(number, frame):
        raise InterruptedError(f"Simulator run interrupted by signal {number}")

    previous = {
        number: signal.signal(number, interrupt)
        for number in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        yield
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


def simulation_environment(output: Path, /, **values: str) -> dict[str, str]:
    """Return the environment of a process that ``simopus simulator`` starts.

    ``output`` is the output directory of the run. Explicit process settings take
    precedence over the variables of this process, and those over the defaults below,
    which follow the directories this process names: a setting of ``values`` does not
    move them.

    - Where ``SIMOPUS_WORK_DIR`` or ``SIMOPUS_CACHE_DIR`` names a directory, what a
      simulation downloads is kept in the cache directory: the Hugging Face files and
      the dataset files of the AgentX client that a later run uses again. The code of
      a model with remote code is not kept there: Transformers copies it in place, so
      every simulation has its own copy, in a directory of its own in the scratch
      directory.
    - The image declares its layout with ``SIMOPUS_WORK_DIR``. Only its simulation
      processes need the other defaults: the CPU bootstrap, offline Hugging Face access
      and the files of one run of the AgentX client in ``output``, apart from every
      other run. Native workloads inherit their host settings.
    """
    work = getenv("SIMOPUS_WORK_DIR")
    defaults: dict[str, str] = {}
    if work or getenv("SIMOPUS_CACHE_DIR"):
        cache = cache_dir()
        defaults |= {
            "HF_HOME": f"{cache}/huggingface",
            "HF_HUB_CACHE": f"{cache}/huggingface/hub",
            "HF_DATASETS_CACHE": f"{cache}/huggingface/datasets",
            "HF_MODULES_CACHE": f"{scratch_dir()}/{_SIMULATION}/{output.name}/hf_modules",
            "AIPERF_DATASET_MMAP_CACHE_DIR": f"{cache}/aiperf/dataset_mmap",
        }
    if work:
        defaults |= {
            # The CPU bootstrap of the SGLang Simulator, which acts where both are set:
            # it runs SGLang on CPU and hides AITER, whose import looks for a GPU.
            "SGLANG_SIMULATOR_BOOTSTRAP": "1",
            "SGLANG_USE_CPU_ENGINE": "1",
            # Each new server process would otherwise start building tvm-ffi's optional
            # torch DLPack addon.
            "TVM_FFI_DISABLE_TORCH_C_DLPACK": "1",
            "PYTHONUNBUFFERED": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "0",
            # A simulation runs offline, from the Hugging Face caches of the cache
            # directory.
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            # The AgentX client removes these files when the run ends. Two runs of one
            # benchmark would share them in a directory of the cache.
            "AIPERF_DATASET_MMAP_BASE_PATH": f"{output}/mmap",
        }
    return {**defaults, **os.environ, **values}


@contextmanager
def child(
    argv: list[str],
    *,
    env: dict[str, str],
    cwd: Path,
    log: Path | None,
    pass_fds: tuple[int, ...] = (),
):
    """Retire only the process group created by this invocation."""
    with log.open("xb") if log is not None else nullcontext(None) as stream:
        process = subprocess.Popen(
            argv,
            env=env,
            cwd=cwd,
            stdout=stream,
            stderr=subprocess.STDOUT if log is not None else None,
            start_new_session=True,
            pass_fds=pass_fds,
        )
        try:
            yield process
        finally:
            stop(process, grace=20)


def tail(path: Path | str, lines: int = 30) -> str:
    """Read a bounded log excerpt without hiding the original process error."""
    try:
        with Path(path).open("rb") as stream:
            stream.seek(0, os.SEEK_END)
            stream.seek(max(0, stream.tell() - 16384))
            text = stream.read(16384).decode("utf-8", errors="replace")
    except OSError as error:
        return f"--- log unavailable: {path}: {error} ---"
    return f"--- last lines of {path} ---\n" + "\n".join(text.splitlines()[-lines:])


def _failure(message: str, *logs: Path | None) -> RuntimeError:
    return RuntimeError("\n".join([message, *(tail(p) for p in logs if p is not None)]))


def wait_ready(
    server: subprocess.Popen,
    url: str,
    timeout: float,
    *,
    server_log: Path | None = None,
) -> float:
    """Wait until the server answers ``/model_info``; return the seconds it took."""
    started = time.monotonic()
    while time.monotonic() - started < timeout:
        if server.poll() is not None:
            raise _failure(
                f"server exited with code {server.returncode} before it was ready; see server.log",
                server_log,
            )
        try:
            with _HTTP.open(url + "/model_info", timeout=1) as response:
                if response.status == 200:
                    return time.monotonic() - started
        except (URLError, TimeoutError, RemoteDisconnected):
            pass
        time.sleep(0.1)
    raise _failure(f"server not ready after {timeout} s; see server.log", server_log)


def profile(url: str, *, start: bool, timeout: float) -> bytes:
    """Keep native profiling outside traffic, at bootstrap and drained FINISHED."""
    endpoint = "/start_profile" if start else "/stop_profile"
    request = Request(
        url + endpoint,
        data=b"{}",
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with _HTTP.open(request, timeout=timeout) as response:
        return response.read()


def wait_client(
    client: subprocess.Popen,
    server: subprocess.Popen,
    *,
    server_log: Path | None = None,
    client_log: Path | None = None,
) -> None:
    """Wait for the workload; fail when it fails or when the server exits first."""
    while client.poll() is None:
        if server.poll() is not None:
            raise _failure(
                f"the server exited with code {server.returncode} during the workload",
                server_log,
            )
        time.sleep(0.1)
    if client.returncode:
        raise _failure(
            f"the workload failed with code {client.returncode}; see client.log",
            client_log,
        )
