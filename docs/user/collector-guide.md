# Collect measurements

Use Collector to time real GPU execution of a model's operations. A collect
job names the work; `simopus collector --run` executes it inside the collector
container and stores what it measured in a SQLite PerfDB.

One `simopus collector --run` of a job for one model is one run. It stores rows:
for most Collections one latency per operation and shape, reduced from the
samples of the Collection. A prediction reads the rows of the `completed` runs its recipe
names; see [from collection to prediction](#from-collection-to-prediction).

| Your task | Route |
| --- | --- |
| Write and collect a first small job | [First collection](#first-collection) |
| Check a job before collecting | [Dry run](#3-assess-the-job-with-a-dry-run) |
| See what can be collected | [collection adapters and Collections](#collection-adapters-and-collections) |
| Read what a run stored | [What a run stores](#what-a-run-stores) |
| Write a job for another model, grid or request set | [Run a custom job](#run-a-custom-job) and the [collect job reference](reference/collect-jobs.md) |
| Repeat a collection from its plan | [Complete plan](reference/collect-jobs.md#complete-plan) |
| Operate a long collection | [Collection runbook](../developer/runbooks/standard-collection.md) |

Collection executes real GPU kernels. For predictions from existing data, use
[the Built-in Estimator](built-in-estimator-guide.md); for request scheduling,
use the [SGLang Simulator guide](sglang-simulator-guide.md).

## First collection

This example writes a small **DeepSeek-R1** job and collects it on one
reserved MI350X or MI355X GPU, with SGLang 0.5.22: one request of 128 tokens.
Its TP1/EP1 plan is routed to six Collections with twenty-seven run points,
collected into one run. Five Collections store twenty-six rows together, and
the calibration Collection stores calibration entries instead of a row. Every
GEMM and
fused MoE shape is collected once eager and once inside a CUDA graph. The
attention Collections build a two-layer model with dummy weights, so the job
needs no checkpoint and does not measure a complete trained model. The job
names no GPU: the same file is collected on either GPU.

### 1. Prepare the GPU environment

Use a Linux GPU host with Docker and the AMD driver. Collection runs
inside the SimOpus image: the SGLang 0.5.22 ROCm runtime with SimOpus installed
from your checkout. The host needs neither SimOpus nor SGLang nor Torch: every
`simopus` command of this guide runs in a container of the image.

From a SimOpus checkout, build the unified runtime image:

```bash
docker build -f docker/Dockerfile -t simopus \
  --build-arg SIMOPUS_IMAGE_SOURCE_COMMIT=$(git rev-parse HEAD) .
JOB_DIR=$(mktemp -d "${TMPDIR:-/tmp}/simopus-jobs.XXXXXX")
cat > "$JOB_DIR/deepseek-r1.yaml" <<'EOF'
schema_version: 3
description: DeepSeek-R1, one request of 128 tokens at TP1.
collect:
  model:
    model: deepseek-ai/DeepSeek-R1
    grid: {batch_size: [1], prefill_extend_len: [128], decode_prefix_len: [128], tp_size: [1], moe_ep_size: [1]}
EOF
GPUS=0
```

The entry `model` of the job names the model and one value of each axis of its
[grid](reference/collect-jobs.md#model-grid): one request, a 128-token prefill
and a decode from 128 tokens, at TP1 and EP1. Every further value of an axis
multiplies the run points, and a TP size above one needs as many GPUs. The
commands below mount `JOB_DIR` read-only at `/jobs` in the container.

Set `GPUS` to the index of the GPU reserved for this run; several GPUs are a
comma-separated list such as `0,1`. The image holds the SimOpus code of the
checkout at build time, so rebuild it after changing that code.
[The SimOpus image](../../docker/README.md) describes the build
arguments and what the image changes in the runtime. The image holds the two
Rust extensions of the runtime compiled, so a collection container neither
compiles them nor needs network access for them.
The image also holds a new PerfDB, which holds no runs.

### 2. Choose the PerfDB

Collection writes an existing PerfDB and never creates one. Name the host
directory that holds the `perfdb.sqlite` this job collects into:

```bash
PERFDB_DIR="<path of perfDB>"
```

The commands below mount it at `/perfdb`, where the image looks for the PerfDB
(`SIMOPUS_PERFDB_DIR`). A new directory holds no PerfDB yet:
[initialize it](../../docker/README.md#initialize-the-perfdb) once,
before the first collection into it. The collector must be able to write the
directory; the run of the job is added to that file. Without the mount the
run stays inside the container and is gone when the container
is removed.

### 3. Assess the job with a dry run

`--dry-run` does what a collection does before it registers its run, and
stops. Run it in the container that will run the job:

```bash
docker run --rm --device /dev/kfd --device /dev/dri --shm-size 16g \
  -e HIP_VISIBLE_DEVICES="$GPUS" \
  -v "$PERFDB_DIR":/perfdb -v "$JOB_DIR":/jobs:ro \
  simopus \
  simopus collector --run --config /jobs/deepseek-r1.yaml --dry-run
```

The command loads the job, observes the GPU and the framework release of the
container, plans the job for them, routes its work to Collections and prints
the assessment. The report starts with its result and the six Collections with
their twenty-seven run points:

```text
Collection assessment: incomplete
Dry run: nothing collected, nothing stored, no weights loaded.
[collection] generic/ffn_block: 2 run point(s)
[collection] generic/fused_moe: 4 run point(s)
[collection] generic/gemm: 16 run point(s)
[collection] deepseek-r1/mla_decode: 2 run point(s)
[collection] deepseek-r1/mla_prefill: 2 run point(s)
[collection] generic/calibration: 1 run point(s)
```

The findings follow, one line each (`[ok]`, `[unknown]` or `[blocked]`), then
the known allocations per device and stage (`[known allocation]`) and on the
host (`[host]`); the [CLI reference](reference/cli.md#dry-run) describes the
report.

Each Collection would store its rows in the run of the model. A dry run registers
no run, starts no target, loads no model weights and stores no row, so it reads
the PerfDB the job collects into and leaves it as it is.
Mount any referenced job and weights directory at the same paths
you will use for collection.

| Result | Meaning |
| --- | --- |
| `blocked` (exit 1) | A known requirement is not met; the report names the problem, and a collection would stop on it before it registers its run |
| `incomplete` (exit 2) | Some requirements cannot be assessed; this is not a successful feasibility result. A collection reports them and continues |
| `no_known_blocker` (exit 0) | The assessed conditions show no blocker; loading and execution still need a real trial |

The memory comparison uses lower bounds, and a Collection that does not
describe its allocations is reported as unknown. The assessment reserves no
device and does not observe other users of the node, so start with a small job
before a long one. Outside the container, where no GPU and no
framework are visible, a dry run checks the job file alone; see the
[CLI reference](reference/cli.md#dry-run).

### 4. Run the job

Run the job in a container with the GPU device nodes and the PerfDB directory:

```bash
docker run --rm --device /dev/kfd --device /dev/dri --shm-size 16g \
  -e HIP_VISIBLE_DEVICES="$GPUS" \
  -v "$PERFDB_DIR":/perfdb -v "$JOB_DIR":/jobs:ro \
  simopus \
  simopus collector --run --config /jobs/deepseek-r1.yaml
```

`HIP_VISIBLE_DEVICES` selects the GPUs the job may use, by the numbers of the
runtime, which [are not always those of
`rocm-smi`](../developer/runbooks/standard-collection.md#gpu-numbers). The PerfDB directory
is mounted at `/perfdb` in the container, so the database path the command
prints starts with `/perfdb` and names the file under `$PERFDB_DIR` on the
host. The task files a worker logs are in the container, under
`/work/scratch`; see [run files](#run-files).

A collection makes the same assessment first. It stops on a known blocker
before any run is registered, and prints unassessed requirements to stderr
while it continues. Then the command is stored as one row of the table
`invocation`, and the work of the model is registered as one new run. Every
Collection that received work executes in a worker process of its own, its
samples are reduced to rows and the rows are stored under the run. The run ends
`completed` when every Collection completed and `failed` otherwise. A job
collects one run per model and one run for its `op` entries; this job has
one model.

While the job runs, the command passes on what its workers write: their
standard output on its standard output, and their standard error, which holds
their log lines, on its standard error. The run stores the same text; see
[output and GPU checks](#output-and-gpu-checks). The last line of standard
output is the result, one JSON object on one line, shown here over several
lines:

```json
{
  "database": "/perfdb/perfdb.sqlite",
  "invocation_id": 1,
  "runs": [
    {"collections": ["generic/ffn_block", "generic/fused_moe", "generic/gemm",
                     "deepseek-r1/mla_decode", "deepseek-r1/mla_prefill",
                     "generic/calibration"],
     "model": "deepseek-ai/DeepSeek-R1",
     "rows": 26, "run_id": 1, "status": "completed"}
  ],
  "status": "collection_complete"
}
```

`runs` has one entry per run. `collections` names the Collections the run
executed and `rows` counts the rows it stored.

For a completed run the command also prints the minute the collection started,
on stderr:

```text
run_id=1 collected_at=2026-11-27T09:14Z
```

A prediction recipe names the run by this minute; see
[from collection to prediction](#from-collection-to-prediction).

The collector writes the PerfDB directory as the container's user, root. Give
the directory back to your user when you need to write it from the host:

```bash
docker run --rm -v "$PERFDB_DIR":/perfdb simopus \
  chown -R "$(id -u):$(id -g)" /perfdb
```

### 5. Inspect the result

The PerfDB is one SQLite file; query it with any SQLite client. These commands
use the `sqlite3` command-line shell, which a GPU host may not have installed:

```bash
sqlite3 "$PERFDB_DIR/perfdb.sqlite" \
  "SELECT run_id, gpu, status, started_at, ended_at FROM run;"
sqlite3 "$PERFDB_DIR/perfdb.sqlite" \
  "SELECT run_id, kernel_source, exec_mode, m, n, k, latency_ms FROM collection_gemm;"
```

`collection_gemm` shows the GEMM rows of this job as its run stored them; the
other Collections stored `ffn_block`, `mla_module` and `fused_moe`
rows, each readable through the view `collection_<row>`. The `rows` value of
the JSON result is the number of rows of the run: twenty-six when every run
point executed.

## From collection to prediction

A prediction reads the rows and the calibration entries of the runs its recipe
names. The `generic/calibration` Collection writes the `layer_overhead` and
`pipeline_bubble` entries, so a run that did not execute it, such as a run of
[`op` entries](reference/collect-jobs.md#scope-and-limits), holds neither;
the supplied entries that selected measurement runs may carry, fixed PD
TTFT parameters and offline prefill and decode fits, stay with those runs, so a
prediction from a new collection of the same points is computed without them.
The recipe names a collection by the UTC minute it started, the
`collected_at` that `simopus collector --run` prints for a completed run:

```yaml
perfdb:
  release_id: perfdb-5c6075ffe1b404ff25635a0ecd3f3d5207c36a59
  collected_at: ["2026-09-10T19:51Z", "2026-11-23T17:22Z"]
```

- `collected_at` lists one or more minutes. For each minute, the prediction reads all
  completed runs that match the recipe's GPU, framework and framework release.
- A point that several of the named runs hold is answered by the run that
  ended last. Naming a later collection of a point therefore replaces its
  cost for that prediction without deleting the earlier row. When that run
  started its target several times and measured the point more than once, the
  last start answers.
- Each minute must contain a matching completed run. A run measured the
  framework release of its image, SGLang 0.5.22 in the SimOpus image, so it
  matches a recipe whose `framework.version` is that release and whose
  `platform.gpu` is the GPU it ran on, and no recipe of another release or
  GPU. Rows of a `failed` run stay stored and are never returned.
- A prediction that reported a missing cost for a point finds it once its
  recipe also names a completed collection of the same point: operation,
  shape, kernel source and execution mode.
- A collected row is a measurement of its Collection, on the stack the run
  recorded. It does not establish the accuracy of a prediction that uses it.
- A DeepSeek-V4.1-Flash simulation of the SGLang Simulator names no run: it takes its
  costs from the `dspark_segments` rows of its TP size among the completed runs of its
  GPU and of the SGLang release its server configuration names
  (`simulation.scheduler.backend_version`;
  [run a fixed-length workload](sglang-simulator-cli.md#run-a-fixed-length-workload)).
  The server examples of that model name 0.5.21 and read the runs of that release in the
  released PerfDB (`perfdb.sqlite`, published with a SimOpus release and not part of the
  checkout). A collection of
  that model in the SimOpus image records SGLang 0.5.22, and a simulation reads it when
  its server configuration names 0.5.22.

[`simopus perfdb --list`](reference/cli.md#perfdb---list) lists the runs of a
PerfDB with their status and start times.

Point prediction at the PerfDB directory with `estimator --run --perfdb-dir DIR` or
`SIMOPUS_PERFDB_DIR`; see [PerfDB directory](built-in-estimator-setup.md#perfdb-directory).

## Run a custom job

A job names the work to collect and how its targets are launched. Write it in a
local directory, as the [first collection](#first-collection) does, and mount that
directory into the container:

```bash
docker run --rm --device /dev/kfd --device /dev/dri --shm-size 16g \
  -e HIP_VISIBLE_DEVICES=<gpu-indices> \
  -v /data/perfdb:/perfdb -v "$PWD":/jobs:ro \
  simopus \
  simopus collector --run --config /jobs/my-job.yaml
```

Assess it first with `--dry-run`. The
[collect job reference](reference/collect-jobs.md) lists the parameters of a
job, its entries, the grid axes and the option of each parameter.

| Change | What to do |
| --- | --- |
| Collect another model | Write a job that names the model; every job runs in the same image and on both GPUs |
| Change batch, lengths or placement | Edit the `grid` of the model entry, or replace an axis with `--collect`; see the [model grid](reference/collect-jobs.md#model-grid) and the [command line](reference/collect-jobs.md#command-line) |
| Collect one phase or one execution mode | Name only the length axis of that phase, and set `prefill_exec_mode` or `decode_exec_mode`; see the [model grid](reference/collect-jobs.md#model-grid) |
| Collect part of a model | List the Collections to keep under `collections` of the model entry; see [entries](reference/collect-jobs.md#entries) |
| Collect an operation without a model | Write an `op` entry with the shapes to collect; see the [operation grid](reference/collect-jobs.md#operation-grid) |
| Use more GPUs | List their indices in `HIP_VISIBLE_DEVICES` and select a job whose ranks fit them; `--parallel-workers` is independent of TP/EP |
| Collect a job that loads trained weights | Give the entry its `checkpoint` and mount that directory, as [the SimOpus image](../../docker/README.md#run-a-collection) shows |
| Repeat a collection exactly | Write its plan with `--write-plan FILE`, or read it from the table `invocation`, and collect it with `--plan FILE`; see the [complete plan](reference/collect-jobs.md#complete-plan) |

### Match the model precision

Check the precision of each operation in the plan `--write-plan` writes. Attention
and KV-cache precision do not select the weight precision of the routed
experts: the model description sets that separately. A BF16 checkpoint and a
block-FP8 expert configuration are different workloads, even when both use
BF16 attention.

The `generic/fused_moe` Collection builds the SGLang `FusedMoE` layer of the planned
precision: unquantized BF16, block FP8 or MXFP4. Collect the precision the
serving configuration runs. See
[model configuration](../developer/architecture/model-config.md#precision-overrides)
for a local override of a model description.

## Repeated collection and failures

Every `simopus collector --run` is a new invocation that creates new runs, each
with its own `run_id`. The same run point may be collected any number of
times: a collection never refuses because the PerfDB already holds data, it
resumes nothing and it deletes nothing. To recover from a failed run, fix the
cause and run the job again.

A job stops at the first Collection that fails: its run ends `failed`, the runs
that ended before it stay `completed`, and the remaining Collections and runs
are not started. The rows the failed run stored before it failed
stay in the PerfDB, and no prediction reads them.

[Troubleshooting](troubleshooting.md#gpu-collection) lists the failures of the
collection commands and the next action for each.

## Validated collection domains

A job, a written plan or a dry run without a blocker does not
establish that its GPU domain was executed. The
[collection validation scope](../developer/validation.md)
records the domains that were exercised on hardware. A completed bounded job
establishes that workload, not every model configuration, trained-weight
performance or prediction accuracy.

## Collection adapters and Collections

Use `simopus collector --list` in the collector container to list the models
and the GPU/framework combinations accepted by planning.

| Term | Meaning |
| --- | --- |
| Collection adapter | How one model is collected; every model has one adapter, and `generic` supplies model-independent operations |
| Collection | The operations supplied by one measurement procedure, with its task, timer and reduction into stored rows |
| Task | How the measured target runs: `simple`, `torchrun`, `server` or `engine` |
| Timer | How time is recorded: `simple` with a named clock, `profiler` or `rocprof` |

Every Collection receives its run points from a CollectPlan. A model's job
can use both its own collection adapter and `generic`: the DeepSeek-R1 job,
for example, combines model-independent GEMM and MoE measurements with its
attention modules. Planning fails when no Collection supplies required work.

The [measurement reference](../developer/reference/collector-measurements.md#catalog)
lists Collections and their operations. The
[collector architecture](../developer/architecture/collector.md#entities)
explains routing, tasks, timers and reductions.

## What a run stores

All stored results are in `perfdb.sqlite`. A run records the GPU and software
stack it measured, its model, its rows and any calibration entries. The
command that started it is an invocation, which records the command line,
complete plan, image and SimOpus revision when available.

| Information | Where to read it |
| --- | --- |
| Run ID, status, times, GPU and software stack | `run` and its `stack` row |
| Command, plan and image | The run's `invocation` row |
| Model | `run_model`; a model-free run has none |
| Measurements | The `collection_<row>` views, selected by `run_id` |
| Derived parameters | `calibration` entries of the run |
| Worker output and GPU observations | [Output and GPU checks](#output-and-gpu-checks) |
| Task working files | [Run files](#run-files) |

The [PerfDB design](../developer/architecture/perfdb.md#what-the-file-holds)
and [schema reference](../developer/reference/schemas.md#core-tables) describe
the tables and fields.

### Rows

A Collection reduces its samples into stored measurements. Each kind has a
name, such as `gemm` or `mla_module`, and a view named `collection_<row>`.
The view includes `run_id`, the operation's shape and realization fields,
and its measured latency. A shared prefill/decode row records its `phase`.
The [measurement reference](../developer/reference/collector-measurements.md#catalog)
defines the statistic used by each Collection. `generic/calibration` stores
calibration entries instead of measurement rows.

Rows are stored when a worker finishes its run points. If it fails while
measuring, it stores no rows; completed workers' rows remain in the failed
run. A point that the installed stack cannot execute is skipped with a
warning and stores no row. Check the row count and worker output as well as
the run status. Completed runs can have partial coverage. Timing warnings
describe the stored measurements. Prediction reads only completed runs.

The PerfDB does not retain the samples or trace files used to reduce a row;
task files are in the [run directory](#run-files).

### Output and GPU checks

Worker output is forwarded to the terminal and retained in `run.stdout` and
`run.stderr`. Worker labels identify the Collection, kernel source, shard
and device. Read the stored stderr to investigate skipped points or a failed
Collection.

`run_gpu_check` holds the GPU observations made before the first Collection
and after each Collection or, for a Collection that launches its rank group
once per group of run points, after each launch. A busy GPU or an
unsuccessful check is recorded and does not stop the job; use the devices
allocated to your run.
`run_worker.spec` records what each worker was given to execute.

<details>
<summary>Read stored diagnostics with SQLite</summary>

Replace `1` with the `run_id` printed by your collection:

```bash
sqlite3 -readonly "$PERFDB_DIR/perfdb.sqlite" \
  "SELECT stderr FROM run WHERE run_id = 1" > run-1.stderr
sqlite3 -readonly "$PERFDB_DIR/perfdb.sqlite" \
  "SELECT position, exit_status, num_gpus, gpus_idle, error
   FROM run_gpu_check WHERE run_id = 1 ORDER BY position"
```

Write long stored output to a file, then open the file: a database query left
open in a pager can delay collection writes.

</details>

For output capture, interrupted runs and the full inspection queries, see
the [collection runbook](../developer/runbooks/standard-collection.md#logs-and-run-files).

### Run files

Tasks write their working files in the scratch directory, under
`run-<run_id>/`: temporary model directories, kernel
traces, worker inputs and outputs, and private tuning-table copies. These
files are outside the PerfDB, and SimOpus removes none of them after success
or failure. In the SimOpus image the scratch directory is `/work/scratch`,
inside the container, so the files are gone with a container started with
`--rm`.

To keep them while investigating a run, mount a directory of a local disk of
the host there: add `-v <scratch-dir>:/work/scratch` to the `docker run`
command. Once the command
has ended and you no longer need them, you can remove that run's directory;
SimOpus does not read it for later collections or predictions. The
[runbook](../developer/runbooks/standard-collection.md#logs-and-run-files)
lists the files produced by each task.

The device code and the SGLang kernels that the software of a collection
compiles are kept for later collections in
the cache directory, which the image places in the PerfDB directory: the
mounted directory holds `cache/` beside `perfdb.sqlite` after a collection.
It can be deleted while no collection or prediction uses it; the next collection then
compiles again, and a simulation that runs offline needs what it downloaded there again. See
[scratch and cache directories](../developer/runbooks/standard-collection.md#scratch-and-cache-directories).
