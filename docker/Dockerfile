# syntax=docker/dockerfile:1
# The SimOpus image: the upstream SGLang ROCm runtime with SimOpus and a PerfDB without runs.
# Every model is collected in it on MI350X and MI355X, and `simopus estimator` and
# `simopus simulator` predict in it on a CPU host: it also holds the SGLang Simulator, the
# AgentX Harness and the model tokenizer. Its inputs are this repository plus public sources
# fetched during the build (Docker Hub, PyPI, GitHub, Hugging Face, and for the Rust extensions
# of the runtime static.rust-lang.org and crates.io). See docker/README.md.
#
# Build from the repository root with BuildKit, which reads docker/Dockerfile.dockerignore.
# `python docker/build_image.py --tag simopus` runs
#   docker build -f docker/Dockerfile -t simopus \
#     --build-arg SIMOPUS_IMAGE_SOURCE_COMMIT=$(git rev-parse HEAD) .
# Installing numactl also requires access to the APT repositories configured in the base image.
#
# The PerfDB is the one at /perfdb, which SIMOPUS_PERFDB_DIR names; a PerfDB directory mounted
# there takes its place. Collect into a PerfDB directory of the host, or run a simulation of a
# server configuration and a workload configuration (docs/examples/simulator):
#   docker run --rm --device /dev/kfd --device /dev/dri -v <perfdb-dir>:/perfdb simopus \
#     simopus collector --run --config <job>
#   docker run --rm -it --network none --user "$(id -u):$(id -g)" -v <inputs>:/inputs:ro \
#     -v <runs>:/runs simopus simopus simulator --run --server-config /inputs/<server> \
#     --workload-config /inputs/<workload> --out /runs/<run>
# Create <runs> as the host user before mounting it. An AgentX workload also needs its
# dataset in the cache directory, /perfdb/cache.
#
# The directories of the image (docker/README.md, "Directories"):
#   /work           SIMOPUS_WORK_DIR, where commands start; it holds the AgentX client and
#                   the model files
#   /work/scratch   SIMOPUS_SCRATCH_DIR: what a collection writes while it executes, the
#                   caches that only one run uses included
#   /work/cache     the caches of a process that is no worker of a collection
#   /perfdb         SIMOPUS_PERFDB_DIR
#   /perfdb/cache   SIMOPUS_CACHE_DIR: what a later collection or prediction uses again
#                   and collections can share

# The upstream SGLang ROCm runtime, lmsysorg/sglang-rocm:v0.5.22-rocm724-mi35x-20261029:
# SGLang 0.5.22 for MI350X and MI355X.
ARG SGLANG_IMAGE=docker.io/lmsysorg/sglang-rocm@sha256:45607cdf504132c5c3529092ffbdbd65478013a97ae8fbef99dde6cf4cddd3a0

# ---- the simopus wheel, built from this repository ----
FROM docker.io/library/python:3.12.13-slim-bookworm AS wheel
WORKDIR /repo
COPY pyproject.toml README.md LICENSE ./
COPY scripts/packaging/hatch_build.py scripts/packaging/
COPY src/ src/
# A collection run and a simulation record the SimOpus revision. There is no .git here, so
# declare it; the build hook takes the commit from this file. A build without the argument packages no
# revision, and none is recorded.
ARG SIMOPUS_IMAGE_SOURCE_COMMIT
RUN if [ -n "$SIMOPUS_IMAGE_SOURCE_COMMIT" ]; then \
      printf '{"source_revision": "%s"}\n' "$SIMOPUS_IMAGE_SOURCE_COMMIT" > src/simopus/_build_metadata.json; \
    fi \
    && PIP_RETRIES=10 PIP_DEFAULT_TIMEOUT=120 pip wheel --no-cache-dir --no-deps --wheel-dir /dist .

# ---- the image ----
# SGLang is the editable checkout /sgl-workspace/sglang, installed in the Python environment
# /opt/venv, which is first on PATH.
FROM ${SGLANG_IMAGE}
ARG SGLANG_IMAGE

# The work directory. What `simopus simulator` needs outside the installed package, the
# AgentX client and the model files, is in it.
ENV SIMOPUS_WORK_DIR=/work

# numactl starts a collection with an explicit memory policy, which an Engine needs on a host
# with automatic NUMA balancing. The runtime holds the library without the command.
RUN apt-get update \
    && apt-get install -y --no-install-recommends numactl \
    && rm -rf /var/lib/apt/lists/*

# Package indexes and Hugging Face sometimes time out or refuse a request:
# `retry <command>` repeats a command up to five times, and uv waits longer per request.
RUN printf '%s\n' '#!/bin/sh' 'n=0' 'until "$@"; do n=$((n + 1)); [ "$n" -lt 5 ] || exit 1; sleep 30; done' \
      > /usr/local/bin/retry && chmod +x /usr/local/bin/retry \
    && retry python -m pip install --no-cache-dir --retries 10 --timeout 120 uv==0.13.6
ARG UV_HTTP_TIMEOUT=300

# ---- what SimOpus adds to the runtime: docker/environment.py add ----
# A host environment that docker/environment.py installs gets the same from the same step, which
# downloads the sources that docker/environment.py names:
# - the two Rust extensions of the runtime, which the runtime's own loader compiles with the
#   Rust toolchain the runtime pins, where the runtime looks for the extensions bundled in its
#   package, with the notices for the crates and Rust standard library they link. The toolchain,
#   the crates and the build files are in a directory that the step removes;
# - the AgentX client: the AgentX Harness, a fork of AIPerf, at a commit of the fork with
#   docker/agentx-harness-benchmark-id.patch and docker/agentx-harness-dependencies.patch,
#   in an environment of its own with the packages
#   docker/agentx-harness-requirements.txt pins;
# - the model files that are not in the repository, the tokenizer from Hugging Face, and the
#   model configuration the SDK ships;
# - the SGLang Simulator: tools/sglang-simulator of a commit of SGLang takes the place of that
#   directory of the base image, and SGLang's HTTP server learns to serve on a bound socket
#   (docker/sglang-http-listen-fd.patch). A .pth file puts the simulator on the path of the
#   server interpreter (the AgentX environment does not see it); it imports nothing;
# - the line that PyTorch 2.11 lacks to log the metrics of a compilation in a process that
#   runs AITER (docker/torch-dynamo-config-logging.patch), which PyTorch 2.12 has;
# - the directories any --user may write: the work directory, where commands start, and
#   its scratch and cache directories.
# Every user can read the installed files.
RUN --mount=type=bind,source=docker/environment.py,target=/simopus/docker/environment.py \
    --mount=type=bind,source=docker/model_revisions.json,target=/simopus/docker/model_revisions.json \
    --mount=type=bind,source=docker/sglang-http-listen-fd.patch,target=/simopus/docker/sglang-http-listen-fd.patch \
    --mount=type=bind,source=docker/torch-dynamo-config-logging.patch,target=/simopus/docker/torch-dynamo-config-logging.patch \
    --mount=type=bind,source=docker/agentx-harness-benchmark-id.patch,target=/simopus/docker/agentx-harness-benchmark-id.patch \
    --mount=type=bind,source=docker/agentx-harness-dependencies.patch,target=/simopus/docker/agentx-harness-dependencies.patch \
    --mount=type=bind,source=docker/agentx-harness-requirements.txt,target=/simopus/docker/agentx-harness-requirements.txt \
    --mount=type=bind,source=src/simopus/sdk/estimator/models/configs/deepseek-ai--DeepSeek-V4.1-Flash_config.json,target=/simopus/src/simopus/sdk/estimator/models/configs/deepseek-ai--DeepSeek-V4.1-Flash_config.json \
    UV_NO_CACHE=1 python /simopus/docker/environment.py add --sglang /sgl-workspace/sglang \
      --python /opt/venv/bin/python --work $SIMOPUS_WORK_DIR
# SGLANG_RUST_BUILD_MODE=never makes the runtime load the compiled Rust extensions and compile
# none: every user of the image has them without the Rust toolchain, which is root's.
ENV SGLANG_RUST_BUILD_MODE=never

# The base image lacks three of the simulator's dependencies.
RUN retry python -m pip install --no-cache-dir --no-deps \
      "scikit-learn==1.7.2" "joblib==1.5.2" "threadpoolctl==3.8.0"

# ---- SimOpus: install the wheel (the SDK and the `simopus` command) ----
# The runtime already provides packaging, pyyaml, and pydantic and python-dotenv, which
# pydantic-settings requires. SQLAlchemy, through which the PerfDB is read and written, is
# added with greenlet, which it requires; its other dependency, typing-extensions, is in the
# runtime. It stays on the 2.0 series, which also installs on Python 3.10, the oldest Python
# SimOpus supports; 2.1 needs Python 3.11.
RUN --mount=type=bind,from=wheel,source=/dist,target=/dist \
    retry python -m pip install --no-cache-dir --no-deps \
      "sqlalchemy==2.0.58" "greenlet==3.5.6" "pydantic-settings==2.16.3" \
      /dist/simopus-*.whl \
    && simopus collector --run --help > /dev/null
# The PerfDB is found at /perfdb: SIMOPUS_PERFDB_DIR names the directory, and its perfdb.sqlite
# is a new PerfDB, which holds no runs. A PerfDB directory mounted at /perfdb takes its place;
# a collection without one writes to the PerfDB of the container.
# The scratch directory is in the work directory, so it is gone with the container. The cache
# directory is in the PerfDB directory, so the compiled code that collections can share
# stays with a mounted PerfDB directory; any --user may write the one of the image.
ENV SIMOPUS_PERFDB_DIR=/perfdb \
    SIMOPUS_SCRATCH_DIR=${SIMOPUS_WORK_DIR}/scratch \
    SIMOPUS_CACHE_DIR=/perfdb/cache
RUN mkdir /perfdb \
    && mkdir -m 1777 /perfdb/cache \
    && simopus perfdb --init --perfdb-dir /perfdb \
    && simopus perfdb --list --tail 1 > /dev/null

# All container processes, including GPU collection workers, inherit the defaults below.
# `simopus simulator` applies its CPU bootstrap, Hugging Face offline settings and thread
# limits only to its own processes (src/simopus/cli/simulator/runtime/processes.py).
# - The settings every collection worker starts with, as the collect jobs set them before a
#   job named no environment: the AITER paths SGLang serves with on ROCm, and a bound on the
#   parallel jobs of native compilation. A kernel source replaces the AITER settings in the
#   workers that measure it (table kernel_source); `docker run -e` replaces any of them.
# - What the simulated server records: SGLANG_SIMULATOR_EVIDENCE_LEVEL=metrics and
#   SGLANG_SIMULATOR_METRICS_CPU_DETAIL=off keep the simulator from writing its per-iteration
#   evidence spool, several GB per run, under /tmp.
# - The settings of the AgentX client that its scenario sets too.
# - Caches that any --user may write, in the work directory, for a process that is no
#   worker of a collection: PyTorch creates its cache directory when it is imported, and
#   SGLang and tvm-ffi would name directories under a home directory that a --user without
#   one cannot write. A collection worker names the cache directories of the processes it
#   starts itself, in its run directory and in SIMOPUS_CACHE_DIR
#   (src/simopus/sdk/collector/execution/parallel.py), and `simopus simulator` those of
#   what a simulation downloads.
ENV SGLANG_USE_AITER=1 \
    SGLANG_USE_AITER_FP8_PER_TOKEN=1 \
    MAX_JOBS=8 \
    USER=sim \
    XDG_CACHE_HOME=${SIMOPUS_WORK_DIR}/cache \
    TVM_FFI_CACHE_DIR=${SIMOPUS_WORK_DIR}/cache/tvm-ffi \
    TORCHINDUCTOR_CACHE_DIR=${SIMOPUS_WORK_DIR}/cache/torchinductor \
    PYTHONDONTWRITEBYTECODE=1 \
    SGLANG_SIMULATOR_EVIDENCE_LEVEL=metrics \
    SGLANG_SIMULATOR_METRICS_CPU_DETAIL=off \
    AIPERF_HTTP_TCP_USER_TIMEOUT=900000 \
    AIPERF_DATASET_CONFIGURATION_TIMEOUT=1800 \
    AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT=1800 \
    AIPERF_UI_REALTIME_METRICS_ENABLED=True

# Commands start in the work directory. In the runtime's own working directory,
# /sgl-workspace, Python resolves ``sglang.benchmark`` to the SGLang checkout's top-level
# ``benchmark/`` directory instead of the installed package, and the Kimi-K3 full-model bench
# cannot import it.
WORKDIR ${SIMOPUS_WORK_DIR}
# Stored with every collect command as its image: the runtime the image is built on.
RUN mkdir -p /etc/simopus && printf '%s\n' "$SGLANG_IMAGE" > /etc/simopus/collector-image
LABEL org.simopus.collector.base="${SGLANG_IMAGE}"
CMD ["/bin/bash"]
