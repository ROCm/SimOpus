# The SimOpus image

[`Dockerfile`](Dockerfile) builds the one SimOpus image: the upstream SGLang 0.5.22 ROCm image
`lmsysorg/sglang-rocm:v0.5.22-rocm724-mi35x-20261029`, with SimOpus installed from this
checkout and a new PerfDB, which holds no runs. Every supported model is collected in it on
MI350X and MI355X, and `simopus estimator` and `simopus simulator` predict in it on a CPU
host: it also holds the [SGLang Simulator](#the-sglang-simulator-source), the
[AgentX Harness](#the-agentx-harness-source) and the model tokenizer. Its inputs are this
repository and public sources fetched during the build.

[`Dockerfile.inferencex`](Dockerfile.inferencex) builds a second image,
[the InferenceX image](#the-inferencex-image): the SGLang 0.5.21 runtime that served the
InferenceX measurements of DeepSeek-V4.1-Flash, with SimOpus, an initialized PerfDB, the
SGLang Simulator, the AgentX Harness and the model tokenizer. Use it when measuring the
matching SGLang 0.5.21 runtime, or to simulate a server of SGLang 0.5.21. The standard
collection workflow uses the unified SimOpus image.
The other sections of this page describe the SimOpus image.

Every Collection of a collect command executes in a worker process inside the container; the
targets it starts (rank groups, an SGLang server, an SGLang Engine) are children of that
worker. A simulation runs the native SGLang server on CPU, with SimOpus costs.

## Build

From the repository root, with BuildKit:

```bash
docker build -f docker/Dockerfile -t simopus \
  --build-arg SIMOPUS_IMAGE_SOURCE_COMMIT=$(git rev-parse HEAD) .
```

[`build_image.py`](build_image.py) runs this command with BuildKit from the root of its
checkout: `python docker/build_image.py --tag simopus`. With `--runtime inferencex` it
builds [the InferenceX image](#the-inferencex-image) instead.
With `--engine podman`, either image is built with
`podman build --layers --network=host --http-proxy=false`, without the proxy variables
of the caller. That host needs direct access to the base-image registry, the package
indexes, GitHub and Hugging Face.

| Build argument | Meaning |
| --- | --- |
| `SIMOPUS_IMAGE_SOURCE_COMMIT` | The SimOpus commit packaged as the SDK's source revision. Every collect command stores it in `invocation.source_revision` of the PerfDB, and the results of a simulation record it (`sdk_revision`). The build context has no `.git`, so the revision is declared here and is not compared with the checkout: it does not show uncommitted changes. A build without the argument packages no revision, and none is recorded (`source_revision` is NULL, `sdk_revision` is null). |
| `SGLANG_IMAGE` | The SGLang ROCm base image. The Dockerfile pins the default by digest. The build records this identifier in `/etc/simopus/collector-image`. In the image, collect commands use it for `invocation.image` by default. Pass `--image IMAGE` to record another runtime identifier. When the base changes, [name a commit of the SGLang Simulator that works with its SGLang checkout](../docs/developer/runbooks/simulator-maintenance.md#update-the-sglang-simulator) and [record the environment of the new image](#the-same-environment-on-a-host); the build compiles the [Rust extensions](#the-rust-extensions-of-the-runtime) of that base for its PyTorch. |
| `UV_HTTP_TIMEOUT` | Seconds `uv` waits per request (default `300`). |

The image holds the SimOpus wheel built from the checkout at build time: rebuild it to
collect or predict with changed SimOpus code. It takes about 75 GB of disk, nearly all of it
the base image, and the build about 100 GB while it downloads the base image. The build
checks `simopus collector --run --help` and reads the PerfDB it creates at `/perfdb` with
`simopus perfdb --list --tail 1`.

### What the build does

1. Builds the SimOpus wheel from the checkout in a separate stage.
2. Starts from the SGLang ROCm image, pinned by its digest. Its SGLang is the checkout
   `/sgl-workspace/sglang`, installed in the Python environment `/opt/venv` together with
   ROCm Torch. The step also sets `SIMOPUS_WORK_DIR=/work`, the work directory.
3. Updates the base image's APT indexes (including Ubuntu and `repo.radeon.com` for the
   pinned image) and installs `numactl`.
4. Runs `docker/environment.py add`, which downloads the sources that `environment.py`
   names. The step also gives a [host environment](#the-same-environment-on-a-host)
   what follows:
   - the [Rust extensions of the runtime](#the-rust-extensions-of-the-runtime), which it
     compiles with a Rust toolchain that it downloads and removes again;
   - the [AgentX Harness](#the-agentx-harness-source) in its own environment,
     `/work/agentx/venv`, with the packages that `docker/agentx-harness-requirements.txt`
     pins. The step installs the Harness and keeps no copy of its source: the environment
     holds the installed Harness with its `LICENSE` and `ATTRIBUTIONS.md`, in `licenses/`
     of its `aiperf-<version>.dist-info` directory. Its Python namespace and distribution
     are `aiperf`, and `aiperf.__commit_sha__` names the commit its source was taken from.
     Every Harness workload, AgentX included, runs in this environment;
   - the DeepSeek tokenizer, chat template and their MIT license, from the same pinned
     Hugging Face revision, with the model configuration that the SDK ships, in the model
     directory, `/work/model`, which the Fixed and AgentX server configurations of the
     examples name;
   - the [SGLang Simulator](#the-sglang-simulator-source) of the image in
     `tools/sglang-simulator` of the SGLang checkout, in place of that directory of the
     base image. It puts the simulator's `src` directory on the Python path of `/opt/venv`
     and applies `docker/sglang-http-listen-fd.patch` to SGLang's HTTP server;
   - the line of `docker/torch-dynamo-config-logging.patch` in PyTorch, with which it logs
     the [metrics of a compilation](#what-the-image-changes-in-the-runtime) in a process
     that runs AITER;
   - the directories of the work directory that any user may write: `/work` itself, where
     commands start, the scratch directory `/work/scratch` and `/work/cache`.
5. Installs the SimOpus wheel, creates the PerfDB directory `/perfdb` with
   [a new PerfDB](#the-perfdb-at-perfdb) and the cache directory `/perfdb/cache`, which any
   user may write, and sets the environment, including the other variables of the
   [directories](#directories): `SIMOPUS_SCRATCH_DIR=/work/scratch`,
   `SIMOPUS_PERFDB_DIR=/perfdb` and `SIMOPUS_CACHE_DIR=/perfdb/cache`. For a process that
   is no worker of a collection it names three caches of other software in `/work/cache`;
   a collection worker and `simopus simulator` name the directories of the processes they
   start themselves. SQLAlchemy,
   through which the PerfDB is read and written, is pinned in this step together with its
   dependency greenlet.

## Directories

The image sets the four directory variables of SimOpus
([directories](../docs/developer/reference/environment-variables.md#directories),
[PerfDB](../docs/developer/reference/environment-variables.md#perfdb)):

| Directory | Variable | Holds | A `--user` may write it |
| --- | --- | --- | --- |
| `/work` | `SIMOPUS_WORK_DIR` | The work directory, where commands start: the AgentX client in `agentx/venv`, the model files in `model` and the scratch directory, `scratch` | Yes, except `agentx` and `model` |
| `/work/scratch` | `SIMOPUS_SCRATCH_DIR` | The scratch directory: what a collection and the programs it starts write while it executes, such as temporary files, records, trace files and the caches that only one run uses | Yes |
| `/work/cache` | `XDG_CACHE_HOME`, `TORCHINDUCTOR_CACHE_DIR`, `TVM_FFI_CACHE_DIR` | The caches of a process that is no worker of a collection. PyTorch creates its cache directory when it is imported, and SGLang and tvm-ffi name directories under the home directory, which a `--user` without one cannot write | Yes |
| `/perfdb` | `SIMOPUS_PERFDB_DIR` | Mount point for your PerfDB directory, containing `perfdb.sqlite` and optionally `cache/`; the unmounted image has only an initialized database with no runs | As the mounted directory's owner allows |
| `/perfdb/cache` | `SIMOPUS_CACHE_DIR` | The cache directory: what a later collection or prediction uses again and collections can share, the device code and the SGLang kernels a collection compiles and the AgentX dataset, every component in a subdirectory of its own name | Yes, in the image. In a mounted directory, as its owner allows |

Without a mount all of them are in the container: what a command writes there, results
under its working directory `/work` included, is gone when the container is removed, as
`--rm` does. A mounted host directory keeps what is written in it:

- **At `/perfdb`**, a PerfDB directory of the host takes the place of the one of the
  image. It keeps the runs of a collection in its `perfdb.sqlite` and the cache directory
  as its `cache/`, so a later container that mounts the same directory uses again the
  device code and the SGLang kernels an earlier one compiled. The files belong to the
  user of the container that wrote them, root for a collection: a container of another
  user cannot write that `cache/`, and mounts a directory of its own at `/perfdb/cache`.
- **At `/perfdb/cache`**, a host directory keeps the cache directory alone, apart from
  the PerfDB at `/perfdb`: [an AgentX workload](#run-a-prediction-or-a-simulation) can
  keep its dataset there. Create it as the user of the container (`--user`) before
  mounting it.
- **At `/work/scratch`**, a host directory keeps the files of a run, which nothing reads
  once the collection has ended. Take a directory on a local disk of the GPU host.
- **As the working directory** (`-v "$PWD":/workspace -w /workspace`), a host directory
  keeps the results a command writes under its working directory. Mount it elsewhere
  than at `/work`: a directory mounted there takes the place of the whole work directory
  and hides the AgentX client and the model files, which a simulation needs.

[Scratch and cache directories](../docs/developer/runbooks/standard-collection.md#scratch-and-cache-directories)
describes what a collection writes in the scratch and cache directories.

### Cache variables of the container and of a collection worker

Three cache variables of other software have one value in the environment of the
container, which the image sets, and another in a collection worker, which sets its own:

| Variable | In the container | In a collection worker of run 7 |
| --- | --- | --- |
| `XDG_CACHE_HOME` | `/work/cache` | `/work/scratch/run-7/cache` |
| `TORCHINDUCTOR_CACHE_DIR` | `/work/cache/torchinductor` | `/work/scratch/run-7/cache/torchinductor` |
| `TVM_FFI_CACHE_DIR` | `/work/cache/tvm-ffi` | `/work/scratch/run-7/cache/tvm-ffi` |

- **The value of the container** is for a process that is no worker of a collection:
  a Python started by hand, the processes of `simopus simulator`, and a
  collect command itself with the processes it starts to observe the GPUs of the node,
  which keep its environment. Such a process needs a directory that any user can write
  whatever is mounted: PyTorch creates its cache directory when it is imported, and
  without these
  variables SGLang and tvm-ffi name directories under the home directory, which a
  container started with `--user` does not have. `/perfdb/cache` cannot be that
  directory: a mounted PerfDB directory that the user of the container cannot write
  cannot hold it, and every import of PyTorch would fail there. `/work/cache` is
  in the container, so what these processes cache is gone with it.
- **The value of a collection worker** keeps the caches of one run apart from those of
  every other run, in `cache/` of its run directory. None of the three is fit to be
  shared by collections that run at the same time or kept for a collection of another
  image: `torch.compile` keeps what its autotuning measured, tvm-ffi names its extension
  by the minor version of PyTorch and publishes it by a copy, and `XDG_CACHE_HOME`
  holds whatever other software puts there. A worker replaces the three variables, and
  sets those of the other components, before it imports a GPU library. Only the two
  caches that collections can share are in `SIMOPUS_CACHE_DIR`, which the mounted
  PerfDB directory keeps:
  [the caches of a run](../docs/developer/runbooks/standard-collection.md#scratch-and-cache-directories)
  lists every cache and its place.

## The PerfDB at /perfdb

`SIMOPUS_PERFDB_DIR` is set to `/perfdb`, so every `simopus` command in a container works
with the PerfDB there. `/perfdb/perfdb.sqlite` is a new PerfDB, which the build creates: it
holds no runs, so `simopus estimator` and `simopus simulator` have no collection run to
predict from in it. A host directory mounted at `/perfdb` takes its place. A collection
writes the PerfDB of that directory, and a prediction reads the runs its recipe names in
it. The
[cache directory](#directories) is `cache/` of the same directory, beside `perfdb.sqlite`.
Without a mount the runs of a collection go to the PerfDB of the image, inside the
container, and are gone when the container is removed, as `--rm` does.

## Initialize the PerfDB

A collection writes an existing PerfDB and never creates one. Create the PerfDB of a new
host directory once, before the first collection into it:

```bash
docker run --rm -v /data/perfdb:/perfdb simopus \
  simopus perfdb --init --perfdb-dir /perfdb
```

The command prints `/perfdb/perfdb.sqlite`, the path of the new file in the container;
on the host it is `/data/perfdb/perfdb.sqlite`. The file holds the initialization data of
SimOpus, the MI325X, MI350X and MI355X hardware descriptions and the operation registry with its
dispatch rows, and no run. Docker creates `/data/perfdb` when it does not exist.

Run the command as shown, without `--force`: it refuses a directory that already holds
`perfdb.sqlite` and changes nothing. With `--force` it replaces that file and destroys
every run in it, so never use `--force` on a production PerfDB or on one that holds
performance data. [`perfdb --init`](../docs/user/reference/cli.md#perfdb---init)
describes the operation.

## Run a collection

Start the container with the GPUs, mount the host directory of your PerfDB at `/perfdb`
and the directory of a job file at `/jobs`, and run the job in it. A job can also be given
on the command line, without a file. This command collects a small grid of DeepSeek-R1 on
one GPU in that way:

```bash
docker run --rm --device /dev/kfd --device /dev/dri --shm-size 16g \
  -e HIP_VISIBLE_DEVICES=0 \
  -v /data/perfdb:/perfdb \
  simopus \
  simopus collector --run \
    --collect '{"model": {"model": "deepseek-ai/DeepSeek-R1", "grid": {"batch_size": [1], "prefill_extend_len": [128], "decode_prefix_len": [128], "tp_size": [1]}}}'
```

- `--collect` gives the job its one entry, `model`: one request of 128
  tokens of DeepSeek-R1 at TP1, 27 run points, no weights loaded.

- `HIP_VISIBLE_DEVICES` selects the GPUs the job may use; a TP8 job needs eight. A job
  names no GPU: the command observes the GPU model of the visible devices, so the same
  job file is collected on MI350X and on MI355X. The runtime does not always number
  the GPUs as `rocm-smi` does: [pair the
  numbers](../docs/developer/runbooks/standard-collection.md#gpu-numbers) before
  selecting GPUs beside another tenant.
- On a host with automatic NUMA balancing, start a collection that runs an Engine
  with a memory policy (`--cap-add SYS_NICE`, and `numactl --membind` before
  `simopus collector --run`) on CPUs of its own that run at full frequency. Without
  them it can lose run points to their checks:
  [a host with automatic NUMA balancing](../docs/developer/runbooks/standard-collection.md#a-host-with-automatic-numa-balancing).
- `--config` takes the path of a job file in the container: the image holds no job, so
  mount the directory of the job, as `/jobs` below.
- Collection writes the PerfDB of the directory mounted at `/perfdb` and never creates
  one. A mounted directory without `perfdb.sqlite` stops the collection, because it hides
  the PerfDB of the image: [initialize it](#initialize-the-perfdb) first.
- The Collections of a model share one run, which stores the rows they reduce their
  samples to; prediction reads them once the run is `completed`.
- Add `--dry-run` to assess the job in the container without collecting: it lists the
  Collections of the job and what would stop it, registers no run and writes nothing in
  the PerfDB, scratch or cache directories.
- The collector writes the PerfDB directory, its cache directory included, as the
  container's user (root). Give the directory back to the host user afterwards when needed
  (`docker run --rm -v /data/perfdb:/perfdb simopus chown -R $(id -u):$(id -g) /perfdb`).
- A job that loads trained weights takes their directory from the `checkpoint` of its
  model entry, and is refused without it; give it with `--collect`. Mount the directory read-only at the same path as
  on the host. Prefer weights on a local disk of the GPU host: from a network file
  system, a target that loads a large checkpoint can take several times longer to start.
  A Hugging Face cache snapshot links into its sibling `blobs/` directory, so mount the
  model's whole cache directory. This command, from the root of the checkout, collects
  the job of the [Kimi-K3 TP8 example](../docs/examples/collector/kimi-k3-tp8/README.md)
  on eight GPUs:

```bash
MODEL_ROOT=/data/hub/models--moonshotai--Kimi-K3
docker run --rm --device /dev/kfd --device /dev/dri --shm-size 16g \
  -e HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -v $MODEL_ROOT:$MODEL_ROOT:ro \
  -v /data/perfdb:/perfdb -v "$PWD/docs/examples/collector/kimi-k3-tp8":/jobs:ro \
  simopus \
  simopus collector --run --config /jobs/kimi-k3-tp8.yaml \
    --collect "{\"model\": {\"checkpoint\": \"$MODEL_ROOT/snapshots/<revision>\"}}"
```

`model` is the name of the entry in the job file. The Collections that load trained
weights are `dspark_segments` of DeepSeek V4.1 Flash, `trace_decode` of Kimi-K3 and
`server_modules` of DeepSeek V4 Pro and of Qwen3.8-Flash-Next; `server_prompt` of
DeepSeek V4.1 Flash reads the tokenizer of the same directory. The
[collect job reference](../docs/user/reference/collect-jobs.md#entries) describes the
`checkpoint` of an entry. For a [download](../docs/user/reference/collect-jobs.md#checkpoint-resolution),
the Hub client needs network access and a writable destination. The
[collection guide](../docs/user/collector-guide.md) describes the workflow and what a
run stores.

A collection assesses its work and the current resources before registering a run.
Add `--dry-run` to the same Docker command to print that report and end there.
Unknown requirements remain visible; they are not a guarantee that the
job fits. See the [dry run](../docs/user/reference/cli.md#dry-run).

A collection writes its working files in the scratch directory, `/work/scratch`, where
every worker has a directory of its own for its tuning tables and temporary files. The
scratch directory is in the container and gone with it, and with it most of what the
software of a collection compiles: a cache that is unfit to be shared by collections is
among the files of its run, and every run builds it again. The device code and the SGLang
kernels are in the cache directory, `/perfdb/cache`, which the mounted PerfDB directory
keeps, as `/data/perfdb/cache` on the host: a new container that mounts the same PerfDB
directory uses them again.
[Scratch and cache directories](../docs/developer/runbooks/standard-collection.md#scratch-and-cache-directories)
lists what both hold and why, and [directories](#directories) what a mount keeps.

AITER keeps the modules it compiles in neither directory but in its own installation,
`/sgl-workspace/aiter/aiter/jit`, in the container, where the image holds its modules
compiled. A module the image does not hold is compiled when first used; later workers and
runs in the same container use it again, and a new container compiles it again. An
`AITER_JIT_DIR` that the container is given is respected: AITER then looks for modules
in that directory alone and compiles there those the image holds compiled as well. Keep
such a directory tied to the same image, compiler/ABI and build flags; do not reuse a
host-mounted JIT directory across runtime changes.

A worker sets the cache variables of the software it runs itself, whatever the container
is given: `SIMOPUS_CACHE_DIR` and `SIMOPUS_SCRATCH_DIR` place these caches. `MAX_JOBS` and architecture settings
are respected. The image sets `SGLANG_USE_AITER=1`,
`SGLANG_USE_AITER_FP8_PER_TOKEN=1` and `MAX_JOBS=8` for every collection worker; a
kernel source replaces the AITER settings in the workers that measure it, and
`docker run -e` replaces any of them.

## Run a prediction or a simulation

Predictions use the PerfDB at `/perfdb` and need no GPU. The PerfDB of the image holds no
runs: mount at `/perfdb` a PerfDB directory that holds the collection runs the command
reads, as `/data/perfdb` below. For the
fixed-length example, also create a fresh directory as your host user so the container
can write its results under `$RUNS/fixed-length` on the host.

```bash
PERFDB_DIR="<path of perfDB>"
RUNS=$(mktemp -d "${TMPDIR:-/tmp}/simopus-run.XXXXXX")
docker run --rm -it --network none --user "$(id -u):$(id -g)" \
  -v "$PERFDB_DIR":/perfdb \
  -v "$PWD/docs/examples/simulator/first-simulation:/inputs:ro" -v "$RUNS:/runs" \
  simopus simopus simulator --run --server-config /inputs/server-tp2.json \
    --workload-config /inputs/fixed-length.yaml --out /runs/fixed-length
```

`<path of perfDB>` is the absolute host directory containing `perfdb.sqlite`. A
simulation keeps its [cache directory](#directories) there. The fixed-length example
writes nothing there; a workload that stores its dataset needs a writable cache. A
simulation that keeps something there, as an AgentX workload does with its dataset,
must be able to write `cache/` of that directory: where a collection wrote it as root,
mount a directory of the user of the container at `/perfdb/cache`, or give the PerfDB
directory to that user first.
`simopus estimator` reads the runs its recipe names in whichever PerfDB is there; a
DeepSeek-V4.1-Flash simulation names no run and needs the rows that
[run a fixed-length workload](../docs/user/sglang-simulator-cli.md#run-a-fixed-length-workload)
lists.

`simopus estimator --run` writes its results under the working directory by default.
The working directory of the image, `/work`, is in the container: a container started
with `--user` may write it, and what it writes there is gone with the container. To keep
the results, give the container a mounted host directory as its working
directory (`-v "$PWD":/workspace -w /workspace`), as
[Built-in Estimator setup](../docs/user/built-in-estimator-setup.md#4-enter-the-image-and-check-simopus)
does.

The workload of the [AgentX example](../docs/examples/simulator/agentx-replay/README.md),
`agentx.json`, runs with `agentx-server-tp2.json`
or `agentx-server-tp4.json` and also needs its dataset and client cache in the
[cache directory](#directories): mount the host directory that holds them at
`/perfdb/cache`. See the [Simulator guide](../docs/user/sglang-simulator-guide.md)
and the [installed command reference](../docs/user/sglang-simulator-cli.md#run-an-agentx-workload).

### The environment of a simulation

Every process in the container, including GPU collection workers, inherits the image
defaults. `SGLANG_SIMULATOR_EVIDENCE_LEVEL=metrics` and `SGLANG_SIMULATOR_METRICS_CPU_DETAIL=off`
control what the simulator records. The `AIPERF_*` variables set the AgentX client's
timeouts and live metrics. `XDG_CACHE_HOME`, `TORCHINDUCTOR_CACHE_DIR` and
`TVM_FFI_CACHE_DIR` name caches in [`/work/cache`](#directories), which any user may
write.

In the image, `simopus simulator` supplies the following defaults only to the server
and client it starts.

- The CPU bootstrap of the SGLang Simulator (`SGLANG_SIMULATOR_BOOTSTRAP=1`,
  `SGLANG_USE_CPU_ENGINE=1`), which runs SGLang on CPU and hides AITER from it.
- One thread for OpenMP, MKL and OpenBLAS, unbuffered Python output, no generation behind
  the health endpoint, and no build of tvm-ffi's optional torch DLPack addon.
- Offline Hugging Face access to the caches under `/perfdb/cache/huggingface`
  (`HF_HOME`, `HF_HUB_CACHE`, `HF_DATASETS_CACHE`).
- Transformers copies model code in place. Each command gets a random scratch directory
  and each run gets its own `HF_MODULES_CACHE` at
  `/work/scratch/simulation-<random>/<output-name>/hf_modules`. Two recipes can both
  start with `case-000001` without sharing model code.
- The dataset files that the AgentX client uses again under `/perfdb/cache/aiperf`
  (`AIPERF_DATASET_MMAP_CACHE_DIR`), and the files of one run of the client, which it
  removes when the run ends, in `mmap/` of the output directory of that run
  (`AIPERF_DATASET_MMAP_BASE_PATH`): runs at the same time do not share them. The
  client names an entry of its dataset cache by the name and revision of the tokenizer,
  not by its files: delete `aiperf/` of the cache directory when the tokenizer of a
  model changed under the same name.

The `env` of a server configuration adds variables to the environment of its server. The
AgentX server examples set `SGLANG_DEFAULT_THINKING=1` and
`SGLANG_DSV41_REASONING_EFFORT=high` there: the server of the AgentX benchmark renders a
chat message with thinking on.

A native authored workload inherits the host environment when `SIMOPUS_WORK_DIR`
is unset. Where `SIMOPUS_CACHE_DIR` alone is set, a simulation keeps what it downloads in
that cache directory (the Hugging Face caches and the dataset files of the AgentX client)
and keeps the network settings of the host. The directories are those the environment of
the command names: the `env` of a server configuration does not move them.
In the image, a variable set with `docker run -e` takes precedence over these
settings, the `env` of the server configuration over `docker run -e`, and the variables
of the run itself, such as the CPU bootstrap of the server, the address of its
coordinator, its output directory and `SIMOPUS_PERFDB_DIR`, over both. With
`-e HF_HUB_OFFLINE= -e HF_DATASETS_OFFLINE= -e TRANSFORMERS_OFFLINE=` the AgentX client
downloads its dataset.

## The same environment on a host

`simopus simulator` and `simopus estimator` run no GPU code, so a Linux x86-64 host without
Docker can have the environment the image gives them, without the 27 GB of compressed
layers of the base image. [`environment.py`](environment.py) installs it in a new
directory and runs commands in it, from [`environment.json`](environment.json) and the
checkout; it needs `uv` 0.13.6 in the Python that runs it, Git, a C and a C++ compiler,
network access and about 5 GB, with about 2 GB more in the temporary directory of the
host (`TMPDIR`, else `/tmp`), which has to let programs run, while it compiles the
[Rust extensions of the runtime](#the-rust-extensions-of-the-runtime):

```bash
python -m pip install uv==0.13.6
python docker/environment.py install --prefix /data/simopus-environment
python docker/environment.py run --prefix /data/simopus-environment -- \
  simopus simulator --run --server-config <server> --workload-config <workload> --out <run> \
    --perfdb-dir <perfdb-dir>
```

For a prediction that supplies its own `--perfdb-dir`, add `--no-perfdb` to
`install` to skip creation of an empty database in the new environment. The
Dashboard workflows use this option and read only the downloaded collection.

`environment.json` records what the image holds: its Python version, every distribution of
`/opt/venv` with its version, other than SimOpus, and the environment
variables of the image. The host environment has the same Python, from `uv`, and every one
of these distributions at the same version, with these differences:

- SGLang is the checkout that the image has, at the commit `environment.json` names,
  installed for editing from its `pyproject_other.toml` as the image installs it, with the
  version the image gives it. `sglang-kernel` is the Python of that checkout: the SGLang
  Simulator never loads its compiled operations.
- PyTorch, TorchVision, TorchAudio and Triton are the CPU builds of the releases the image
  holds as ROCm builds. The CPU bootstrap of the simulator hides the HIP build of PyTorch
  in the image as well.
- The distributions the image builds for the GPU from local sources, which no index holds,
  are missing (`NOT_INSTALLED` of `environment.py`): AITER, which the CPU bootstrap hides,
  and others that a simulation does not import or only probes with an import that may fail.
- A distribution that the image installed from a Git commit is built from that commit.

`environment.py add`, which the Dockerfile runs as well, puts the same AgentX client,
model files and SGLang Simulator in both, and the same line in PyTorch, and compiles the
[Rust extensions of the runtime](#the-rust-extensions-of-the-runtime) in each for its
PyTorch. The
work directory of the image, `/work`, is `work/` of the directory, with the cache directory
in it as `work/cache`, and its PerfDB directory, `/perfdb`, is `perfdb/` of the directory,
with a new PerfDB as the image has: `run` gives a command the
variables of the image with these paths, before those of the host and after its own
`--env NAME=VALUE` options; `PATH`, `LD_LIBRARY_PATH` and `PIP_CONSTRAINT` stay those of
the host, with `venv/bin` of the directory first on `PATH`. The new PerfDB holds no runs:
`--perfdb-dir` of a prediction command names the PerfDB directory that holds the collection
runs it reads, as in the command above. `run` changes no path inside a server
configuration: one that names the model directory of the image, `/work/model`, as those of
the Fixed and AgentX examples do, has to name `work/model` of the directory instead,
`/data/simopus-environment/work/model` for the command above.

A change to the image changes `environment.json` too. When the base image, a version the
Dockerfile pins or a variable of the image changes, build the image and record it:

```bash
docker build -f docker/Dockerfile -t simopus .
python docker/environment.py lock --image simopus
```

`python docker/environment.py lock --image simopus --check` compares the image with
`environment.json`: it prints how they differ and exits with status 1 while they do.

## What the image changes in the runtime

- **Rust extensions shipped compiled** ([below](#the-rust-extensions-of-the-runtime)).
  SGLang 0.5.22 has two Rust extensions that its processes load: `sglang-radix-tree`, the
  TreeCore of its prefix cache, which every server and Engine and the runners of an
  attention module Collection (such as `mla_decode` or `kda_decode`) build, and `sglang-mm`,
  the image preprocessing that every DeepSeek V4.1 server and Engine loads when it starts.
  The runtime holds their sources and compiles them when a process first needs them, into a
  cache that every new container starts without, with the Rust toolchain under `/root`,
  which it ships incomplete. A process that cannot run that toolchain, as in every container
  started with `--user`, does without them: SGLang then uses its Python TreeCore and PIL.
  The image holds both compiled, where the runtime looks for extensions bundled in its
  package, and sets `SGLANG_RUST_BUILD_MODE=never`: every process of every user loads them,
  and none compiles them or needs the toolchain or network access for them. The other Rust
  extensions of SGLang, those of its gRPC server, Rust HTTP server and Rust benchmark
  client, which no SimOpus command uses, are not available in the image.
- **Working directory `/work`.** Commands start in the work directory. In the runtime's
  own working directory, `/sgl-workspace`, Python resolves `sglang.benchmark` to the
  SGLang checkout's top-level `benchmark/` directory instead of the installed package.
  Start collection from `/work` or any directory without an `sglang/` subdirectory.
- **`numactl`.** The runtime holds the NUMA library without the command. The image adds
  it, to start a collection with an explicit memory policy.
- **The SGLang Simulator.** The simulator of the image takes the place of
  `tools/sglang-simulator` of the SGLang checkout, and `/opt/venv` finds its `src` directory,
  which no process imports by itself: Python does not import the simulator's
  `usercustomize` module in a virtual environment such as `/opt/venv`, and the
  simulator's launcher installs its CPU bootstrap in every server process. The SGLang
  package itself is the runtime's except for the compiled Rust extensions above and its
  HTTP server, which [`sglang-http-listen-fd.patch`](sglang-http-listen-fd.patch) changes
  ([below](#the-sglang-simulator-source)).
- **The metrics of a compilation.** When AITER is imported, it names the logging functions
  that PyTorch's Dynamo ignores while it compiles (`torch._dynamo.config.ignore_logger_methods`).
  PyTorch 2.11 cannot write that setting as JSON: after every compilation in such a
  process it logs `Unexpected exception logging compilation metrics` with a traceback and
  records no metrics. SGLang compiles functions of its own with `torch.compile`, such as
  the head gate of its pooled sparse-attention index (`_get_logits_head_gate`), which the
  eager run points of GLM-5.3-Flash's `mla_decode` reach. The compiled function runs all
  the same. [`torch-dynamo-config-logging.patch`](torch-dynamo-config-logging.patch) adds
  to `torch/_dynamo/utils.py` the line with which PyTorch 2.12 leaves that setting out of
  the configuration it logs, and nothing that a collection measures changes. The patch
  does not apply to a PyTorch that has the line: remove it with the base image that brings
  one.

A collection run records the SGLang, PyTorch, ROCm and library versions it finds. A job
declares none of them: the command plans the job for the installed SGLang release, and
no version is compared with an expected value. A [complete
plan](../docs/user/reference/collect-jobs.md#complete-plan) names its platform and is
refused where the GPU or the SGLang release is another.

## The SGLang Simulator source

The SGLang Simulator of the image is `tools/sglang-simulator` of a commit of
[SGLang pull request 49245](https://github.com/sgl-project/sglang/pull/49245), the version
that works with the SGLang of the base image. `SIMULATOR_COMMIT` of
[`environment.py`](environment.py) names the commit. The build fetches it from
`sgl-project/sglang` on GitHub and puts the directory, as the commit has it, in place of
that of the base image: SimOpus changes no file of it, and SGLang's Apache-2.0 `LICENSE`
at the top of the SGLang checkout is its license. No process of the image uses its tests
and examples. The SimOpus checkout names the commit, so the SimOpus revision an image is
built from also names its simulator source, and Docker runs the step, and every later
step, again when the commit changes.
[Simulator maintenance](../docs/developer/runbooks/simulator-maintenance.md#update-the-sglang-simulator)
describes how to change it. The same build step applies `docker/sglang-http-listen-fd.patch`
to SGLang's HTTP server so it can serve on the socket bound by `simopus simulator --run`.

## The Rust extensions of the runtime

The build compiles the two Rust extensions of the SGLang runtime of the base image through
the runtime's own loader, with the sources, build settings and Rust toolchain the runtime
pins: `mem_cache.cpython-312-x86_64-linux-gnu.so`, the module of `sglang-radix-tree`, and
`_multimodal.cpython-312-x86_64-linux-gnu.so`, the module of `sglang-mm`. It puts each in
the directory of its package, where the runtime looks for an extension bundled with it.
They belong to the environment they are compiled in: the radix tree links its PyTorch, so
`environment.py install` compiles both on the host, for the PyTorch of the host
environment, and loads both in the environment it installs: without them SGLang uses
Python in their place and does not fail.

The step downloads what it compiles with into a temporary directory, which it removes with
the build files: `rustup-init` at the version `environment.py` names and the toolchain
that `rust/rust-toolchain.toml` of the SGLang checkout pins (Rust 1.92.0), both from
`static.rust-lang.org`, and the crates that the two extensions depend on, at the versions
that the lock files of that checkout name, from crates.io. The modules record
`/root/.cargo`, where the base image keeps the sources of crates, as the place of these
sources, so their bytes do not depend on the name of the temporary directory. On a host
the step needs a C and a C++ compiler.

Both link crates from crates.io, some of which bundle C libraries such as zstd and bzip2.
`THIRD_PARTY_NOTICES` lists these crates with their licenses and holds the license files
they ship, including those of the bundled libraries. Both extensions also link the Rust
standard library. `COPYRIGHT-library.html` covers that library and its dependencies; the
step copies it from the toolchain. It writes both notices next to `_multimodal`.

## The AgentX Harness source

The AgentX Harness, the client of a simulation, is `src`, `pyproject.toml`, `README.md`,
`LICENSE` and `ATTRIBUTIONS.md` of a commit of the fork
[`Jeff010101/agentx-harness`](https://github.com/Jeff010101/agentx-harness), which
`HARNESS_COMMIT` of [`environment.py`](environment.py) names. The build fetches these
files from GitHub, applies
[`agentx-harness-benchmark-id.patch`](agentx-harness-benchmark-id.patch) for
reproducible replay IDs and
[`agentx-harness-dependencies.patch`](agentx-harness-dependencies.patch) to
match the pinned aiohttp and Pillow releases, and writes `src/aiperf/_build_info.py`, which names the commit. The fork stays as
it is. The Harness is distributed under Apache-2.0.
[`agentx-harness-requirements.txt`](agentx-harness-requirements.txt) pins the packages it
runs with; the build installs them without resolving dependencies and checks them with
`uv pip check`.
[Simulator maintenance](../docs/developer/runbooks/simulator-maintenance.md#update-the-agentx-harness)
says what SimOpus changes in the Harness and the rules of a change to it.

## Package versions

The server environment is the one of the base image. The image adds three
dependencies of the SGLang Simulator that it lacks, scikit-learn, joblib and
threadpoolctl, and SimOpus with SQLAlchemy, greenlet and pydantic-settings. The build
also installs `uv` 0.13.6 in that environment, with which it installs the AgentX client.
The AgentX client keeps its own environment, which
`docker/agentx-harness-requirements.txt` pins.

## The InferenceX image

[`Dockerfile.inferencex`](Dockerfile.inferencex) builds the InferenceX image: the
upstream runtime `lmsysorg/sglang-rocm:v0.5.21-rocm720-mi35x-20261013`, SGLang 0.5.21 on
ROCm 7.2.0 with Python 3.10 and PyTorch 2.9.1, which served the InferenceX measurements of
DeepSeek-V4.1-Flash on MI355X, with SimOpus installed from this checkout and a fresh
PerfDB containing initialization metadata only. It is the SimOpus image on that earlier
runtime: a collection, `simopus estimator` and `simopus simulator` run in it as in the
SimOpus image, and the server of a simulation is SGLang 0.5.21. Use this optional image
when collecting for that runtime, or to simulate a server of that release with the runs
collected in it (`simulation.scheduler.backend_version` 0.5.21); use the unified SimOpus
image for the standard collection workflow.

From the repository root:

```bash
python docker/build_image.py --tag simopus-inferencex --runtime inferencex
```

`build_image.py` runs two builds and exits with the status of the first that fails:

1. The stage `wheel` of `docker/Dockerfile`, under the name `<tag>-wheel` and with the
   `SIMOPUS_IMAGE_SOURCE_COMMIT` of the checkout. Both images of a commit install the same
   `simopus` wheel.
2. `docker/Dockerfile.inferencex`, with `--build-arg SIMOPUS_IMAGE_WHEELS=<tag>-wheel` and
   without the build cache (`--no-cache`). Podman keys the layer that installs the wheels
   by the text of its step, which does not change with the wheels, and would take that
   layer from the build of another commit.
   [`Dockerfile.inferencex.dockerignore`](Dockerfile.inferencex.dockerignore) keeps the
   build context to what this build mounts: the files of `docker/` and the model
   configuration that the SDK ships.

The second build takes `<tag>-wheel` from the local image store, where the first build
put it, so it needs a builder that reads that store: the default builder of Docker, or
Podman. A Buildx builder with the `docker-container` driver does not read that store. With
`--engine podman`, both builds run [as a Podman build of the SimOpus image does](#build).

`build_image.py` then removes `<tag>-wheel`, also after a build that failed or was
interrupted, and forces the removal (`image rm -f`): an interrupt kills the build, and
under Podman the working container of a build that was killed still uses the image. Any
other working container of such a build stays on the host, where
`podman ps --all --external` lists it, as after a killed build of the SimOpus image. The
image stays when the process that runs `build_image.py` is itself killed before the
removal; inspect the local image store and remove that temporary image after the build
has stopped.

| Build argument | Meaning |
| --- | --- |
| `SGLANG_IMAGE` | The upstream runtime. The Dockerfile pins the default by digest. The build records this identifier in `/etc/simopus/collector-image`, and collect commands use it for `invocation.image` by default, as in the SimOpus image. |
| `SIMOPUS_IMAGE_WHEELS` | The image of the stage `wheel` of `docker/Dockerfile`, which holds the SimOpus wheel in `/dist`. It has no default: `build_image.py` passes `<tag>-wheel`. |

The image adds to the runtime what the SimOpus image adds to its runtime, through the same
steps ([what the build does](#what-the-build-does)):

- The SimOpus wheel, with the three distributions SimOpus requires that the runtime lacks:
  SQLAlchemy 2.0.58 and greenlet 3.5.6, the versions of the SimOpus image, and
  pydantic-settings 2.15.0, the last release that installs on Python 3.10. The SimOpus
  image pins 2.16.3, which needs Python 3.11.
- The four [directory variables](#directories), with the values of the SimOpus image, and
  the directories they name. Any `--user` may write `/work`, where commands start,
  `/work/scratch`, `/work/cache` and `/perfdb/cache`.
- `/perfdb/perfdb.sqlite`, initialized metadata without measurement runs. A host
  PerfDB directory mounted at `/perfdb` takes its place, as
  [in the SimOpus image](#the-perfdb-at-perfdb).
- `/etc/simopus/collector-image`, which names the runtime.
- What `docker/environment.py add --runtime inferencex` puts in the runtime: the
  [AgentX Harness](#the-agentx-harness-source) in `/work/agentx/venv`, the model files in
  `/work/model` and the [SGLang Simulator](#the-sglang-simulator-source) in
  `tools/sglang-simulator` of the SGLang checkout, each from the source and at the commit
  of the SimOpus image, and scikit-learn, joblib and threadpoolctl, which the simulator
  needs.

The Simulator and the Harness of those commits are written for SGLang 0.5.22. The build
adapts them and SGLang 0.5.21 to each other with four patches, each of which gives the
files it changes a modification notice:

| Patch | What it changes | Why |
| --- | --- | --- |
| [`inferencex-sglang-http-listen-fd.patch`](inferencex-sglang-http-listen-fd.patch) | SGLang's HTTP server | The change of `sglang-http-listen-fd.patch`, the bound socket of `simopus simulator --run`, on the lines of SGLang 0.5.21 |
| [`inferencex-sglang-cpu-overlap.patch`](inferencex-sglang-cpu-overlap.patch) | SGLang's overlap schedule | SGLang 0.5.21 records a stream for a CPU tensor in a speculative decode step, which PyTorch refuses: a simulated server would stop at its first decode step. The patch is the guard SGLang 0.5.22 has on that line; a server on a GPU runs the line as before |
| [`inferencex-sglang-simulator.patch`](inferencex-sglang-simulator.patch) | Two files of the SGLang Simulator | The scheduler of SGLang 0.5.21 decides the deferral of a prefill without the running batch, and its sampling parameters have no watermark: the simulator expects both as 0.5.21 has them |
| [`inferencex-agentx-harness.patch`](inferencex-agentx-harness.patch) | One file of the AgentX Harness | SGLang 0.5.21 reports the details of a prompt only when the prompt reused cached tokens: the Harness takes their absence as no cached token |

The build checks `simopus collector --run --help` and reads the installed PerfDB with
`simopus perfdb --list --tail 1`, as the build of the SimOpus image does.

It differs from the SimOpus image in what the earlier runtime cannot use or does not need:

- **The AgentX client runs on a Python of its own.** The runtime has Python 3.10, and the
  Harness needs 3.11 or newer: `uv` installs Python 3.12.3, the Python of the SimOpus
  image, in `/work/agentx/python`, and the client's environment is made from it.
- **No Rust extension is compiled.** The runtime holds `sglang-mm` compiled for its Python,
  and its PyTorch is older than the Rust TreeCore of `sglang-radix-tree` supports: its
  prefix cache runs the Python TreeCore, as in the InferenceX run. The image sets
  `SGLANG_RUST_BUILD_MODE=never`, so that no process compiles.
- **PyTorch stays as the runtime has it**: `torch-dynamo-config-logging.patch` is for
  PyTorch 2.11.
- **No `numactl`**, with which a collection in the SimOpus image starts under a memory
  policy.
- **No setting of a collection worker.** The image adds none of `SGLANG_USE_AITER=1`,
  `SGLANG_USE_AITER_FP8_PER_TOKEN=1` and `MAX_JOBS=8`, which the SimOpus image gives every
  collection worker: a collection that follows the InferenceX server names the variables
  of that launch itself. It adds the other variables of the SimOpus image: those of the
  simulated server and the AgentX client, `USER`, `PYTHONDONTWRITEBYTECODE` and the cache
  variables of `/work/cache`.
- **No host environment.** `environment.json`, and with it `environment.py lock`,
  `install` and `run`, describe the SimOpus image alone.

A simulation runs in it as [in the SimOpus image](#run-a-prediction-or-a-simulation), from
a server configuration whose `simulation.scheduler.backend_version` names 0.5.21 and a
PerfDB that holds the runs of that release.

## Directory layout

```text
docker/
  Dockerfile                          # The SimOpus image
  Dockerfile.dockerignore             # Its build-context allowlist
  Dockerfile.inferencex               # The InferenceX image
  Dockerfile.inferencex.dockerignore  # Its build-context allowlist
  README.md
  agentx-harness-benchmark-id.patch  # Sets the benchmark ID of a single replay
  agentx-harness-dependencies.patch  # Matches the client dependency pins
  agentx-harness-requirements.txt    # The packages the AgentX Harness runs with
  build_image.py                     # Builds the image from the checkout
  environment.json                   # The Python version, distributions and variables of the image
  environment.py                     # The environment of the image, also on a host without Docker
  inferencex-agentx-harness.patch         # The AgentX Harness for SGLang 0.5.21
  inferencex-sglang-cpu-overlap.patch     # Lets SGLang 0.5.21 run a speculative decode step on CPU
  inferencex-sglang-http-listen-fd.patch  # The bound socket for the HTTP server of SGLang 0.5.21
  inferencex-sglang-simulator.patch       # The SGLang Simulator for SGLang 0.5.21
  sglang-http-listen-fd.patch        # Lets SGLang's HTTP server serve on a bound socket
  torch-dynamo-config-logging.patch  # Lets PyTorch 2.11 log the metrics of a compilation
```

Patches and the requirements file use lowercase names with hyphens;
Python modules use underscores. Keep generated contexts, wheels and run output
outside this source tree.
