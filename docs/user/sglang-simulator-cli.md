# SGLang Simulator image and commands

`simopus simulator --run` runs a server configuration with a workload configuration
inside the SimOpus image, which holds the SimOpus wheel, SGLang with the SGLang Simulator
and the AgentX Harness. It needs no GPU.

The command is experimental and performs no source, revision or checksum
verification of its own. Its supported workloads and accuracy limits are described
in the [support matrix](sglang-simulator-support.md). The
[first fixed-length example](../examples/simulator/first-simulation/README.md) walks through a
complete run and explains its results. The [CLI reference](reference/cli.md#simulator---run)
says what the server and workload configurations hold.

## Build the image

Build from the repository root with BuildKit. The image is built on the SGLang ROCm
image `lmsysorg/sglang-rocm:v0.5.22-rocm724-mi35x-20261029`, pinned by its digest,
and takes about 75 GB of disk, about 100 GB while it is built. The build installs
the SGLang Simulator into the SGLang of that image, the AgentX Harness, and the SimOpus
wheel built from this checkout, and creates a new PerfDB, which holds no runs, at
`/perfdb`. The build pulls images from Docker Hub, installs Python packages from PyPI,
fetches the SGLang Simulator and the AgentX Harness from GitHub at the commits the
checkout names, downloads the model tokenizer from Hugging Face, and compiles the Rust
extensions of SGLang with a Rust toolchain from `static.rust-lang.org` and crates from
crates.io. Installing `numactl` also
requires access to the APT repositories configured in the base image. See the
[image page](../../docker/README.md#build) for the build arguments.

```bash
docker build -f docker/Dockerfile -t simopus \
  --build-arg SIMOPUS_IMAGE_SOURCE_COMMIT=$(git rev-parse HEAD) .
```

## Run a fixed-length workload

Mount your prepared PerfDB directory at `/perfdb`, the value of
`SIMOPUS_PERFDB_DIR` in the image. Replace `<path of perfDB>` below with the absolute
host directory containing `perfdb.sqlite`. A simulation keeps its
[cache directory](../../docker/README.md#directories), `cache/`, there. A workload that
stores a dataset needs a writable cache; the fixed-length workload writes nothing there.

A DeepSeek-V4.1-Flash server configuration names no run: it reads the completed runs of
its GPU and of the SGLang release that `simulation.scheduler.backend_version` names. It
needs their `dspark_segments` rows of its TP size under the acceptance law of the benchmark
([native runs](../developer/architecture/perfdb.md#deepseek-v41-native-runs)),
and their `server_prompt` rows of DeepSeek-V4.1-Flash (`sglang_generate` for a
fixed-length workload, `sglang_chat` for AgentX), by which the simulated server holds a
request before its scheduler sees it.

The DeepSeek-V4.1-Flash server examples name 0.5.21 and read the runs of that release
in the released PerfDB: `perfdb.sqlite`, published with a SimOpus release and not part of
the checkout. A configuration that names another SGLang release reads none of them. The
simulated server itself is the SGLang 0.5.22 of the image.

Run the TP2 server and fixed-length workload of the
[first simulation](../examples/simulator/first-simulation/README.md) from the repository root.

```bash
PERFDB_DIR="<path of perfDB>"
RUNS=$(mktemp -d "${TMPDIR:-/tmp}/simopus-run.XXXXXX")
docker run --rm --network none --user "$(id -u):$(id -g)" \
  --volume "$PERFDB_DIR:/perfdb" \
  --volume "$PWD/docs/examples/simulator/first-simulation:/inputs:ro" \
  --volume "$RUNS:/runs" \
  simopus simopus simulator --run --server-config /inputs/server-tp2.json \
    --workload-config /inputs/fixed-length.yaml --out /runs/fixed-length
```

## Run a range of workloads

Mount a directory of [Simulator recipes](reference/cli.md#simulator-recipe-grids)
at `/inputs`. In the image, preview a recipe and run its cases in sequence.

```bash
simopus simulator --run --recipe /inputs/study.yaml --dry-run
simopus simulator --run --recipe /inputs/study.yaml --out /runs/study
```

Each case gets a fresh server and a separate results directory. See the
[Dashboard examples](../examples/dashboard/README.md#run-a-deepseek-v41-flash-simulation)
for complete Fixed and AgentX recipes.

## Run an AgentX workload

The [AgentX example](../examples/simulator/agentx-replay/README.md) holds `agentx.json`,
a native AgentX Harness configuration that replays the benchmark's trace dataset for 3600 virtual seconds at client
concurrency 1. `agentx-server-tp2.json` is the server of the benchmark's configuration
C01, at TP2, and `agentx-server-tp4.json` that of C07, at TP4.

The simulated server of an AgentX workload reads the PerfDB directory mounted at `/perfdb`,
as that of a fixed-length workload does.
AgentX also needs a Hugging Face cache that holds the trace dataset
`semianalysisai/cc-traces-weka-062126` and the tokenizer snapshot of
`deepseek-ai/DeepSeek-V4.1-Flash`, and a writable client cache. Both are in the cache
directory of the image, `/perfdb/cache`, as `huggingface/` and `aiperf/`. Before replaying
offline, create one host directory for them as your host user and let the client fill it
on the
[first AgentX run](../examples/simulator/agentx-replay/README.md#first-run-download-and-keep-the-caches).
Mounted at `/perfdb/cache`, it keeps the cache directory apart from the PerfDB directory
([directories](../../docker/README.md#directories)).

```bash
PERFDB_DIR="<path of perfDB>"
CACHE_ROOT="${XDG_CACHE_HOME:-$HOME/.cache}/simopus/agentx"
RUNS=$(mktemp -d "${TMPDIR:-/tmp}/simopus-run.XXXXXX")
docker run --rm --network none --user "$(id -u):$(id -g)" \
  --volume "$PERFDB_DIR:/perfdb" \
  --volume "$PWD/docs/examples/simulator/agentx-replay:/inputs:ro" \
  --volume "$CACHE_ROOT:/perfdb/cache" \
  --volume "$RUNS:/runs" \
  simopus simopus simulator --run --server-config /inputs/agentx-server-tp2.json \
    --workload-config /inputs/agentx.json --out /runs/agentx
```

Containers can share one cache directory and run at the same time: the client keeps
the files of one run in `mmap/` of its output directory and removes them when the run ends.

## What `--run` does

1. Creates the output directory, which must not exist yet, copies the two configurations
   into it, and writes the server arguments and the simulator settings the server reads
   (`server-args.json`, `simulation.json`).
2. Starts the simulated SGLang server on a free port, with the environment variables of
   the server configuration's `env`, and waits until `/model_info` answers.
3. Calls `/start_profile`, runs the workload to completion and calls `/stop_profile`:
   SimOpus sends a `fixed_length` workload itself, and the AgentX Harness runs a native
   Harness configuration.
4. Stops the server and every process it started, and writes `run.json`.

| Path in the output directory | Contents |
| --- | --- |
| `server-config.*`, `workload-config.*` | The two configurations as given |
| `server-args.json`, `simulation.json` | What the server read |
| `server.log`, `client.log` | Console output of the server and of the workload |
| `simulator/` | The simulator's own request and metric files |
| `result/` | What the workload wrote: `request-timings.jsonl` and `result.json` of a fixed-length workload, the Harness exports of a native one, such as `profile_export_aiperf.json` |
| `mmap/` | A Harness workload in the image: the dataset files of the run while it executes; the client removes them when the run ends |
| `run.json` | The two commands, the SimOpus revision as `sdk_revision`, the PerfDB file and the wall time |

The `formal` section of `result/result.json` holds the virtual-clock metrics of a
fixed-length workload.

The image sets `SIMOPUS_WORK_DIR` to `/work`, its work directory, for the model files
and the AgentX Harness, and `SIMOPUS_CACHE_DIR` to `/perfdb/cache` for caches. The
[image page](../../docker/README.md#directories) describes its directories.

| Path in the image | Contents |
| --- | --- |
| `/sgl-workspace/sglang` | SGLang source with the simulator in `tools/sglang-simulator` |
| `/work/model` | Model `config.json` and tokenizer files |
| `/perfdb` | Mount point for your separately prepared PerfDB directory |
| `/perfdb/cache` | The cache directory; mount point for the AgentX dataset and client cache |

Reported latency and throughput are virtual serving metrics on the simulated
clock, not CPU wall time. The [metric reference](../developer/reference/simulation-metrics.md)
defines them.
