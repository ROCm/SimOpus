# Run a collection

Collection runs inside a container of the
[SimOpus image](../../../docker/README.md). One command routes the
work of a job to Collections, executes each Collection, reduces what it
collected to rows and stores them in the SQLite PerfDB:

```bash
docker build -f docker/Dockerfile -t simopus \
  --build-arg SIMOPUS_IMAGE_SOURCE_COMMIT=$(git rev-parse HEAD) .

docker run --rm --device /dev/kfd --device /dev/dri --shm-size 16g \
  -e HIP_VISIBLE_DEVICES=0 \
  -v /data/perfdb:/perfdb \
  simopus \
  simopus collector --run --perfdb-dir /perfdb \
    --collect '{"model": {"model": "deepseek-ai/DeepSeek-R1", "grid": {"batch_size": [1], "prefill_extend_len": [128], "decode_prefix_len": [128], "tp_size": [1]}}}'
```

The commands, from the root of the checkout, build the image and collect a
DeepSeek-R1 job given on the command line, without a job file: one request of 128 tokens at TP1, on one GPU. An invocation
adds one new **collection run** to `/data/perfdb/perfdb.sqlite` for every part
of its plan ([runs of an invocation](#runs-of-an-invocation)); a run holds the
rows of all its Collections. This runbook covers operating a collection: the
container, the two entries of the command, what a run records, its logs and
working files, the scratch and cache directories, inspection and recovery.
Other pages own the rest:

| Topic | Owner |
| --- | --- |
| A first collection, step by step | [Collect measurements](../../user/collector-guide.md) |
| Command options | [CLI reference](../../user/reference/cli.md#collection) |
| The job file, its parameters and options, the grid axes and the complete plan | [Collect job reference](../../user/reference/collect-jobs.md) |
| Collections, the flow and what a reduction stores | [Collector architecture](../architecture/collector.md) |

## Preconditions

- **A PerfDB.** Collection writes an existing PerfDB and never creates one;
  without it `simopus collector --run` fails. The directory comes from
  `--perfdb-dir`, then `SIMOPUS_PERFDB_DIR`. The SimOpus image
  sets `SIMOPUS_PERFDB_DIR=/perfdb` and holds a new PerfDB there, which holds
  no runs; a PerfDB directory mounted at `/perfdb` takes its place, and
  without a mount the rows stay in the container. The
  [image page](../../../docker/README.md#initialize-the-perfdb)
  creates the PerfDB of a new host directory. The `gpu` table of
  the PerfDB must describe the GPU the container shows. A hardware description records
  known constants; it does not validate a new GPU SKU or establish collected
  performance.
- **A writable directory.** SQLite keeps its journal beside the database, and
  in the image the [cache directory](#scratch-and-cache-directories) of a
  collection is `cache/` in the same directory, so mount the directory
  writable. The collector writes it as the container's
  user, root; the [image guide](../../../docker/README.md#run-a-collection)
  shows how to give the directory back to the host user.
- **The image.** It holds the SimOpus wheel built from the checkout at build
  time: rebuild it to collect with changed SimOpus code.
- **Reserved GPUs.** SimOpus selects no devices, sets no CPU or memory limits
  and stops no other container. Reserve the GPUs yourself and follow the
  [AMD operating procedure](silicon-reproducibility-amd.md) on a shared host.

## Start the collector container

You start the container; a job only says what to collect. The `docker run`
command decides everything about the container:

| `docker run` argument | Purpose |
| --- | --- |
| `--device /dev/kfd --device /dev/dri` | Give the container the GPU device nodes |
| `-e HIP_VISIBLE_DEVICES=0,1` | Select the GPUs the job may use, by the number the runtime gives them, which is not always the number `rocm-smi` prints ([GPU numbers](#gpu-numbers)). A TP8 Collection needs eight |
| `-v /data/perfdb:/perfdb` | Mount the PerfDB directory writable at `/perfdb`, where the image looks for the PerfDB and keeps the [cache directory](#scratch-and-cache-directories) |
| `-v <jobs>:/jobs:ro` | For a job file: its directory, mounted read-only. The image holds no job |
| `-v <dir>:<dir>:ro` | For a job that reads a checkpoint: the directory its `checkpoint` names, mounted read-only at its host path |
| `-e MAX_JOBS=8` | Bound the parallel jobs of native compilation ([model jobs](#model-jobs)); the image sets 8 |
| `--shm-size 16g` | Size of the container's shared memory, `/dev/shm` |

The container supplies the visible GPUs. The Collector uses the installed
SGLang build by default. For a source build, pass its exact version to the
command with `--framework-build BUILD`.

### GPU numbers

`HIP_VISIBLE_DEVICES` counts the GPUs as the runtime does, in the order of the
compute nodes of the driver. `rocm-smi` counts them in the order of their PCI
addresses. The two orders can differ: on one MI350X host the GPUs 0 to 7 of the
runtime are GPU 3, 0, 2, 1, 7, 4, 6 and 5 of `rocm-smi`. Before you select GPUs
beside another tenant, pair the two numbers by PCI address. `rocm-smi --showbus`
prints the address of each of its GPUs. `location_id` in
`/sys/class/kfd/kfd/topology/nodes/<n>/properties` holds it for node `n`, as the
bus number times 256 plus device and function, and the nodes that have a GPU
are, in the order of `n`, the GPUs 0, 1 and so on of the runtime.
`ROCR_VISIBLE_DEVICES` selects GPUs by the same numbers; `HIP_VISIBLE_DEVICES`
then counts the selected ones from 0.

### A host with automatic NUMA balancing

Read `/proc/sys/kernel/numa_balancing` on the host before a collection that runs an
Engine. With 1, the kernel scans the memory of a process to see where its pages are
used, and the forwards of the Engine can stall while it does. The
[checks of a run point](../architecture/collector-v41.md#checks-of-a-run-point)
then refuse the point: it stores no row, and the run completes. Do not change the
setting of a shared host. Start the collection with an explicit memory policy, which
the balancer leaves alone, on CPUs that run at their full frequency
([preflight](silicon-reproducibility-amd.md#1-preflight)):

```bash
docker run --rm --cap-add SYS_NICE --device /dev/kfd --device /dev/dri --shm-size 16g \
  --cpuset-cpus 96-191 --cpuset-mems 0 -e SGLANG_SET_CPU_AFFINITY=0 \
  -e HIP_VISIBLE_DEVICES=0,1 \
  -v /models/DeepSeek-V4.1-Flash:/models/DeepSeek-V4.1-Flash:ro \
  -v /data/perfdb:/perfdb \
  simopus \
  numactl --membind=0 simopus collector --run --perfdb-dir /perfdb \
    --collect '{"dspark_segments": {"model": "deepseek-ai/DeepSeek-V4.1-Flash", "collections": ["dspark_segments"], "grid": {"batch_size": [1], "prefill_prefix_len": [8], "prefill_extend_len": [8], "decode_prefix_len": [128], "tp_size": [2]}, "checkpoint": "/models/DeepSeek-V4.1-Flash"}}'
```

| Argument | Purpose |
| --- | --- |
| `numactl --membind=0` | The memory policy: memory of NUMA node 0 only, here the node of the selected GPUs (`rocm-smi --showtopo` prints the node of each GPU). Every process the collection starts inherits the policy |
| `--cap-add SYS_NICE` | Lets `numactl` set the policy inside a container |
| `--cpuset-cpus 96-191 --cpuset-mems 0` | CPUs of that node which nothing else uses, and its memory |
| `-e SGLANG_SET_CPU_AFFINITY=0` | Goes with a CPU set. The runtime image sets 1, and the runtime then pins rank `r` to the `r`-th share of all CPUs of the host, which can lie outside the set |

On MI350X at TP2, one `dspark_segments` job of 18 run points was collected three
times, each time on CPUs of its own, on a host that ran the busy cores of one socket
at 0.6 GHz and those of the other at 3.7 GHz:

| CPUs | Memory policy | Run points without a row |
| --- | --- | --- |
| 0.6 GHz | None | 6: 5 of the 6 decode steps and 1 of the 12 prefill forwards, whose whole call scattered by 8.7% to 377% (limit 8%) |
| 0.6 GHz | `numactl --membind` | 1 decode step: its segments added up to 1.1% from the whole call (limit 1%), at a scatter of 3.8% |
| 3.7 GHz | None | None |

The slow socket cost this job most of its lost run points, and the memory policy
recovered all but one of them there. The job is too short to say what a policy
changes on the fast socket.

A run records the serving framework, its installed build and the
operator-library versions it detects in the container as its software stack.
To declare a version on this host, pass `--operator-library rocm=7.2.0` to
`simopus collector --run`, substituting the actual name and version.
`--framework-build BUILD` supplies the exact build of a source installation.

## Collect

`simopus collector --run` has two entries, which cannot be combined.

| Entry | Options | Use it when |
| --- | --- | --- |
| Job | `--config JOB`, any job parameter as an option, `--perfdb-dir`, `--dry-run`, `--write-plan` | You say what to collect: models or operations |
| Complete plan | `--plan FILE`, `--dry-run`, local execution options | You repeat a collection from the plan a job wrote or the PerfDB stored |

Both collect **all** of their work. A collection never refuses because the
PerfDB already holds data, never deletes and never compares at write time.
`simopus collector --list` lists the models, GPUs and SGLang releases a job can
plan; the [measurement reference](../reference/collector-measurements.md#catalog)
lists every Collection with its collection adapter and the operations it supplies.

### Run a job

Inside the collector container:

```bash
simopus collector --run --config collection.yaml --perfdb-dir /perfdb
```

`--config` takes the path of a job file visible in the container, such as
`/jobs/collection.yaml` when the directory of the file is mounted at `/jobs`.
Every parameter of the job is also an option, and a value on the command line
replaces the value of the file; without `--config` the options are the job.
The [collect job reference](../../user/reference/collect-jobs.md#command-line)
owns the parameters and their options. `--perfdb-dir` names the PerfDB
directory; omitted, `SIMOPUS_PERFDB_DIR` does.

The collection is assessed against the current container before the run is
registered. A known blocker stops the command; unknown requirements are
printed to stderr and do not stop it. Add `--dry-run` to print the whole
report and end there ([dry run](#dry-run)).

The last line of standard output is the result, one JSON object:

```json
{"database": "/perfdb/perfdb.sqlite", "invocation_id": 3, "runs": [{"collections": ["generic/gemm"], "model": null, "rows": 8, "run_id": 7, "status": "completed"}], "status": "collection_complete"}
```

`invocation_id` is the row of the table `invocation` that holds the command
line and the complete plan of this command. `runs` holds one entry per run, in
the order the runs were collected: the run, the model it belongs to (`null`
for operations collected without a model), the Collections it executed as
`<adapter>/<collection>`, its status (`completed`) and how many rows it
stored.

Progress lines go to stderr. Every run prints the database, two lines per
Collection (per start of its target for a Collection that starts it more than
once) and, when it completed, the UTC minute its collection started; the
last progress line lists the completed runs of the command:

```text
database=/perfdb/perfdb.sqlite
run_id=7 generic/gemm
run_id=7 status=completed rows=8
run_id=7 collected_at=2026-11-27T09:14Z
runs ended: [7]
```

A prediction recipe names the run by that minute, in `perfdb.collected_at`.

The command passes on what its workers write while they run: their standard
output precedes the result on standard output, and their standard error
appears on stderr between the two lines of their Collection. The run stores
the same text ([logs and run files](#logs-and-run-files)).

When a Collection fails, the command prints the error, exits 1 and prints no
result. The run of the failed Collection ends `failed` and keeps the rows of
the Collections that completed before it; the runs collected before it stay
completed in the PerfDB, and the later Collections and runs of the job are not
started.

### Runs of an invocation

The command collects every part of its plan as one run, one after the other:

| Work of the job | Runs |
| --- | --- |
| The entries of one model | One run: every Collection the model's operations reach, the `generic` ones included; `run_model` holds the model |
| The `op` entries | One run for all of them, which belongs to no model |

`run.invocation_id` names the command of a run, and the `runs` of
`invocation.plan` hold what each run was to collect.

### Run a complete plan

`--write-plan FILE` writes the complete plan of a job: what the job means on
the platform of the container, with its launch parameters. With `--dry-run`
the command writes the plan and collects nothing. `--plan FILE` collects such
a plan:

```bash
simopus collector --run --config collection.yaml --perfdb-dir /perfdb \
  --dry-run --write-plan /perfdb/plan.yaml
simopus collector --run --plan /perfdb/plan.yaml
```

`--plan` fixes the work and job parameters. It accepts the local execution options of
the [CLI reference](../../user/reference/cli.md#collector---run) and collects into the PerfDB that `--perfdb-dir` or `SIMOPUS_PERFDB_DIR` names,
`/perfdb` in the SimOpus image. `--write-plan` needs the GPU and the
framework of the container and is refused where none is visible. A plan is
refused on another GPU or framework release than the one it was written for.
Every collection stores its plan in the table `invocation`, so the plan of an
earlier command can be read from the PerfDB and collected again; the
[collect job reference](../../user/reference/collect-jobs.md#complete-plan)
owns the document and shows the query.

### Parallel workers

Each Collection executes in a worker process of its own,
`python -m simopus.sdk.collector.worker`, which reads what it executes from
standard input ([collection worker](../reference/api.md#collection-worker-internal)).
The run holds what every worker was given, in the table `run_worker`
([what a run records](#what-a-run-records)).

`--parallel-workers N` (the job parameter `parallel_workers`) spreads the run
points of a Collection whose task allows it over `N` worker processes, each
bound to one visible GPU; give the container at least `N` GPUs. A Collection,
or one kernel source of it, with fewer than `N` run points starts one worker
for each of them. Of the current
Collections, `generic/gemm` and the MLA, DSA and KDA module Collections allow
it; a module Collection executes every run point in a fresh process, and each
GPU executes its points one after the other while the others execute theirs.
The command keeps four open files and two threads for every worker it started
until that Collection, or that kernel source of it, has ended. A module
Collection with 300 run points of one kernel source needs 1,200 open files:
where the limit (`ulimit -n`) is lower, the command fails with
`Too many open files`.
Any other Collection runs its points in one process and logs that the option is
not used. A Collection that starts a rank group or a server needs as many
visible GPUs as it has ranks, whatever the worker count.

The Collections that call SGLang linear, attention and fused-MoE kernels
execute every kernel source of their run points in a worker process of its
own, one source after the other; see
[one process per kernel source](../architecture/collector.md#one-process-per-kernel-source).

Parallel workers keep the container's visible-device order. With
`--parallel-workers 2 --parallel-gpus 3,1`, worker 0 selects logical device 3
and worker 1 selects device 1. Every worker has a private directory
`w<shard>-<random>/` in the [run directory](#logs-and-run-files) for its
temporary files, and a worker that was given a device keeps its copies of the
AITER tuning tables there. The directory is in the scratch directory, which
therefore needs a local disk and a short path
([scratch and cache directories](#scratch-and-cache-directories)). The workers
share the `cache/` of their run and the cache directory, and each builds the
extensions of PyTorch in its private directory; AITER keeps its own
compiled-module cache and locking. `--worker-stagger-sec` sets how long the session waits between the first
worker starts on parallel devices (default 2 seconds). For native attention modules,
`--dist-init-attempts` sets the total number of ModelRunner initialization attempts
on rendezvous port collisions (default 12).

### GPU check

A `rocm-smi` check runs before the first Collection of a run and after each
Collection; a Collection that starts its target more than once, such as a
rank group for each number of ranks, is checked after each start. Every check
is stored as one row of the table `run_gpu_check`
([what a run records](#what-a-run-records)). The
check never stops the run: SimOpus
records an occupied node but still collects on it. `HIP_VISIBLE_DEVICES` does
not narrow the check, which reports what
`rocm-smi --showproductname --showtopo --showpids` shows in the container. A
dry run registers no run and does not run the check.

## Dry run

`--dry-run` does what a collection does before it registers its first run and
stops. Run it inside the collector container, with the mounts and devices of
the collection:

```bash
simopus collector --run --perfdb-dir /perfdb --dry-run \
  --collect '{"model": {"model": "deepseek-ai/DeepSeek-R1", "grid": {"batch_size": [1], "prefill_extend_len": [128], "decode_prefix_len": [128], "tp_size": [1]}}}'
```

It plans the job or reads the complete plan, routes the work to Collections
and prints the assessment of each part of the plan: one
`[collection] <adapter>/<collection>: <n> run point(s)` line per Collection,
the blockers, the requirements that cannot be assessed, and the known
allocations per device and stage. It exits 0 with no known blocker, 1 for a
blocker or an invalid job and 2 when incomplete; the
[CLI reference](../../user/reference/cli.md#dry-run) owns the report and the
exit status.

A dry run registers no run and stores no row, and SimOpus writes nothing but
the plan `--write-plan` names, so a dry run uses the PerfDB the collection
writes. It starts no target and loads no weights. The software that observes
the GPUs for the assessment writes small files of its own, as in a
collection: [scratch and cache directories](#scratch-and-cache-directories)
lists them.

On a machine that shows no GPU, a dry run of a job checks what it can and
exits 2:

```text
The job is valid as far as it was checked.
[not checked] no GPU is visible: kernel sources, the run points of grids, launch parameters against the Collections, weights, devices and memory were not checked
```

There it checks the format of the job, its models against the support
registry, the Collections named under `collections` and, when the command names a
PerfDB, the `op` entries as planning does; when it names none
it says so and does not fail. `--write-plan` is refused there; the
[CLI reference](../../user/reference/cli.md#dry-run) owns the rest. A dry run executes no GPU kernel and does not establish
silicon execution or serving accuracy.

## What a run records

A run is registered in the `run` table before anything executes, and the
database assigns its integer `run_id`. It starts with status `running` and
ends `completed` or `failed`. A run is `completed` only when the task of
every Collection executed every pass over its run points, the rows of every
reduction were stored and the software stack was recorded.

The PerfDB holds the run with its GPU, its status, its start and end time in
UTC, the software stack the collector detected (the framework, its build
and the library versions) and what its worker processes wrote, then the rows
and calibration entries of its reductions. The start time names the run
outside the database: a recipe reads the run by its minute. A version the
collector could not detect is stored as `unrecorded`; `pytorch` and
`amd_driver` are NULL instead. Four tables say more about a run:

| Table | Content |
| --- | --- |
| `run_model` | The model the run belongs to, also when the run stores only rows of `generic` Collections; a run of operations collected without a model has no row |
| `invocation` | The command the run belongs to, named by `run.invocation_id`: `command` (the command line), `plan` (the complete plan), `image` and `source_revision` |
| `run_gpu_check` | The [GPU checks](#gpu-check) of the run, one row per check |
| `run_worker` | What every worker process of the run executes, one row per worker: its unit specification as JSON (`spec`) |

The PerfDB design describes the tables, under
[performance data](../architecture/perfdb.md#performance-data) and
[what a run records about itself](../architecture/perfdb.md#what-a-run-records-about-itself).

`run_worker` keeps what the collect session gave every worker process of the
run to execute. `spec` names the collection adapter and the Collection, the
run points with their inputs, the options of the job and the environment the
collection adds, the shard and the device of the worker, and the kernel source
the worker is bound to with the environment that selects it. The session
stores the rows of the workers of a Collection before the first of them
starts, of each kernel source in turn when every source runs in workers of its
own, and gives every worker the same specification on standard input: a row
does not say that its worker started. `position` counts the workers of the run
from 0 in that order: GPU by GPU, and the workers of one GPU in the order it
starts them.

```bash
sqlite3 -readonly /data/perfdb/perfdb.sqlite \
  "SELECT position, json_extract(spec, '$.collection'),
          json_extract(spec, '$.kernel_source'),
          json_extract(spec, '$.shard_index'), json_extract(spec, '$.device')
   FROM run_worker WHERE run_id = 7 ORDER BY position"
```

`invocation.image` is the runtime image the command measured in, the value of
`--image IMAGE` when supplied. In the SimOpus image it defaults to the SGLang
base image identifier recorded at build time. When running a newer Collector
in an older image without that metadata, pass `--image` to record the image.
With neither source, the field is NULL.
`invocation.source_revision` is the Git commit of the SimOpus that ran the
command: in the SimOpus image, the `SIMOPUS_IMAGE_SOURCE_COMMIT` build argument. It is
NULL when SimOpus has no source revision, as in an image built without that
argument. Neither is required or compared.

`run_gpu_check` keeps every check of the run. `position` counts the checks
from 0: check 0 precedes the first Collection, and each later check follows
one Collection, or one start of its target, in the order they executed. A row
holds the check
command (`command`), its exit status (`exit_status`), what it wrote to
standard output and standard error together (`output`) and, when the output
could be read, the number of GPUs it shows (`num_gpus`) and whether no process
used one (`gpus_idle`, 1 or 0). `num_gpus` and `gpus_idle` are NULL when the
command failed or its output could not be read, and `error` says why a command
could not be started or its output not read. The
[schema reference](../reference/schemas.md#core-tables) owns the columns. The
checks are made when `simopus collector --run` drives the collection; a
`collect` call of the SDK makes none.

`run.stdout` and `run.stderr` hold what the worker processes of the run wrote
to standard output and to standard error;
[logs and run files](#logs-and-run-files) describes the two texts.

Rows are stored and read through the view `collection_<row>` of their row
class. Most Collections store one row per cost
point, with a latency reduced from the samples; `generic/calibration` stores
calibration entries and no row. The
[measurement reference](../reference/collector-measurements.md#what-a-run-stores)
lists the row class of each Collection and how it reduces its samples.

The rows of one reduction are stored together, after the last pass, and the
PerfDB refuses a point stored twice in one run. A prediction reads the
completed runs it names, and a point that several of them hold is answered by
the run that ended last; the
[PerfDB design](../architecture/perfdb.md#what-a-prediction-reads) owns that rule.
[`schema.sql`](../../../src/simopus/sdk/perfdb/schema/schema.sql) lists the
tables, views and columns.

## Logs and run files

The log of a run is in the PerfDB. `run.stdout` holds what the worker
processes of the run wrote to standard output and `run.stderr` what they wrote
to standard error; the command writes the same text to its own standard output
and standard error while the workers run. A worker writes its own messages as
log lines on standard error, and standard output holds what the target prints.
The processes a task starts (a torchrun rank group, an SGLang server, an
Engine with its scheduler processes) write to the two streams of their worker.

In both texts the lines of a worker follow a line `==> <worker name> <==`, for
example:

```text
==> generic/gemm kernel_source=aiter device=0 <==
INFO generic/gemm: 4 run point(s), 1 pass(es), run 7, task files /work/scratch/run-7/generic/gemm/<execution>
INFO generic/gemm: stored 4 row(s) in run 7
```

The worker name is `<adapter>/<collection>`. Separated by spaces,
`kernel_source=<source>` follows for a worker bound to one kernel source,
`shard=<i>/<n>` for worker `i`, counted from 0, of `n` parallel workers, and
`device=<d>` for a worker that was given a device. The line is repeated when
another worker wrote in between, which happens only for parallel workers.

The text of a worker is stored when the worker and the workers that ran
beside it have ended, also after a failure and after the command was
interrupted or told to end
([a collection that ends early](#a-collection-that-ends-early)). An interrupt
that arrives while the command stores the text leaves the run without it:
after Ctrl-C, let the command end and do not interrupt it again. The command
writes that text to no file: it holds it in memory until it stores it. A
command that is killed (`SIGKILL`) leaves its run `running` and stores
nothing of the workers that were running. What they wrote is where the command
wrote it: redirect the standard output and standard error of a long collection
into files to keep them in that case. The command goes on when nobody reads
the two streams any more, and ends with the exit status of its work. A column
is NULL when no worker process wrote to its stream. A byte that is not UTF-8
text and a NUL character are stored as U+FFFD. A Collection that the SDK
executes in the calling process has no worker: what the processes its task
starts write (a rank group, a server) is stored the same way, under the name
of the Collection.

Write a stored text to a file, not to a pager: an open read keeps writers of
the PerfDB waiting.

```bash
sqlite3 -readonly /data/perfdb/perfdb.sqlite \
  "SELECT stderr FROM run WHERE run_id = 7" > run-7.stderr
```

`<scratch directory>/run-<run_id>/`, for example `/work/scratch/run-7/` in the
SimOpus image, is the run directory: the working directory of the tasks of a
run, in the [scratch directory](#scratch-and-cache-directories). Each execution of
a task works in `<adapter>/<collection>/<execution>/` below it, where
`<execution>` is a random id; the worker logs the path. A task writes there
what has to be a file while it executes, and every process that executes a
unit keeps its temporary files in a directory of its own:

| Path | Content |
| --- | --- |
| `<adapter>/<collection>/<execution>/torchrun-<nnn>-ranks-<n>/` | Torchrun task, one directory per launch: `spec.json`, which the ranks read, each rank's `rank-<r>.jsonl` and `rank-<r>.done`, the files a fixture of the ranks needs and, with the `rocprof` timer, the kernel traces in `dispatch/`. `kimi-k3/trace_decode` has two launches per expert-parallel size: the untraced one, then the traced one, which alone has `dispatch/` |
| `<adapter>/<collection>/<execution>/server/` | `site-<random>/` holds `sitecustomize.py` and `probe.json` for the server processes. The profiler writes the Kineto traces of every profiled run point in `traces/` |
| `<adapter>/<collection>/<execution>/engine/` | Engine task: `points.json` and, in `records/`, the records of every rank and pass ([the Engine task](../architecture/collector-v41.md#the-engine-task)) |
| `w<shard>-<random>/` | Every worker process: `simopus collector --run` executes every unit in a worker, so a Collection whose task isolates run points has one for every run point. `tmp/` is the temporary directory (`TMPDIR`, and `ROCPROF_TMPDIR` for rocprofv3) of the process and of every process it starts: rank processes, the SGLang server, the Engine and its scheduler processes, compilers. It holds AITER's merged tuning tables (`tmp/aiter_configs/`), the log directories of `torchrun` (`tmp/torchelastic_*/`), the IPC endpoint files of an SGLang server or Engine, compiler temporaries and the buffers of rocprofv3 (`tmp/.rocprofv3/`). A worker that was given a device (a parallel worker, a worker of one kernel source) also has `aiter_configs/`, with its copies of the AITER tuning tables the environment names |
| `<adapter>/<collection>/<execution>/model-config/` | Simple task of a Collection that runs on a dummy-weight runner: the model directory the runner is built from, `<adapter>-<collection>/` with its `config.json` |

None of these files is stored in the PerfDB, and SimOpus removes none of
them: they stay when the task and its run have ended, completed or failed.
The trace files of the `profiler` and `rocprof` timers are extracted into
records and stay like the other files; the PerfDB stores no trace file.
Nothing reads the files of a run directory again, and trace files can be
large: delete the run directory when the command has ended and you no longer
need it. A launch directory of `kimi-k3/trace_decode` holds, for each rank, a
directory `checkpoint-view-rank-<r>/` of symbolic links to the files of the
checkpoint: deleting the run directory removes the links and leaves the
checkpoint, and a copy that follows links (`scp -r`, `cp -L`, `rsync -L`)
copies the weights once per rank.
Inside the container of the examples above the run directory is
`/work/scratch/run-<run_id>/`. It is in the container and is gone with a
container started with `--rm`: to keep the files of a run, mount a host
directory at `/work/scratch`
([scratch and cache directories](#scratch-and-cache-directories)).

## Scratch and cache directories

Besides the PerfDB, a collection writes in two directories: the scratch
directory, for what it writes while it executes, and the cache directory, for
what a later collection or prediction uses again. `SIMOPUS_SCRATCH_DIR` and
`SIMOPUS_CACHE_DIR` name them; the
[environment variable reference](../reference/environment-variables.md#directories)
lists the variables and their defaults. A dry run writes in neither.

**The scratch directory.** Every run has a directory of its own there, the
[run directory](#logs-and-run-files) `run-<run_id>/`. It holds the working
files of the tasks of the run, the caches that only the workers of the run
share, in `cache/`, and, for every worker process, a private directory whose
`tmp/` is the temporary directory of that process and of every process it
starts. A Collection that the SDK executes in the calling
process has no worker and keeps the temporary directory and the caches of
that process. Nothing reads these files once the collection has
ended, and SimOpus removes none of them: delete a run directory, or the whole
scratch directory while no collection executes, once you have no use for the
files.

**The cache directory.** It holds only the caches that are fit to be shared
by collections that run at the same time and to be used again by a later
collection, also one of another image. Such a cache names an entry by
everything that produced it, its compiler and its sources included, and
publishes an entry whole, so that a process that dies while it writes leaves
nothing that another process loads. Two caches of the software a collection
runs are of that kind, each in a subdirectory of the name of its component:

| Subdirectory | Variable | What it holds |
| --- | --- | --- |
| `comgr/` | `AMD_COMGR_CACHE_DIR` | Device code the ROCm runtime compiles. It is by far the largest: in the jobs that were measured, one job left 0.7 to 1.8 GB there |
| `sglang/jit/` | `SGLANG_JIT_CACHE_DIR` | Kernels SGLang compiles when they are first used |

Every GPU process also adds to `comgr/` an entry of about 40 KB that no later
process uses, the copy kernels of the ROCm runtime under a name of that
process, and a process that is killed can leave an unfinished file that no
process loads: the directory grows with every collection. It can be deleted
while no collection or prediction uses it, which is while no container that
mounts it runs: a component then compiles again.

**The caches of a run.** The other caches of that software are in the scratch
directory, where a run starts without them and no other run finds them, as
every container had them before the cache directory existed. Each is unfit
to be shared between collections or kept for another image:

| Directory, in `run-<run_id>/` | Variable | What it holds | Why collections do not share it |
| --- | --- | --- | --- |
| `cache/triton/` | `TRITON_CACHE_DIR` | Kernels Triton compiles, and the configurations its autotuning chose | A later collection would run the configuration an earlier one measured to be the fastest, on its GPU and under its load, and nothing in the run would tell |
| `cache/torchinductor/` | `TORCHINDUCTOR_CACHE_DIR` | What `torch.compile` generates and tunes | The same |
| `cache/tilelang/` | `TILELANG_CACHE_DIR` | Kernels TileLang compiles | It names a kernel without the compiler that built it, so another image would load the build of an older compiler |
| `cache/tvm-ffi/` | `TVM_FFI_CACHE_DIR` | The torch DLPack extension tvm-ffi compiles when it is first used, in about 11 s | It names the extension by the minor version of PyTorch only, and publishes it by moving it from the temporary directory, which copies it where that directory is on another file system: a process that starts meanwhile loads half of it |
| `cache/sglang/` | `SGLANG_CACHE_DIR` | The other caches of SGLang | They were not examined one by one |
| `cache/` | `XDG_CACHE_HOME` | Software that follows `XDG_CACHE_HOME`, each under its own name, such as what Hugging Face downloads (`huggingface/`) unless `HF_HOME` names the caller's cache of models | The same |
| `w<shard>-<random>/torch_extensions/` | `TORCH_EXTENSIONS_DIR` | Extensions PyTorch builds, such as the KDA kernels of gfx950, each in about 25 s | PyTorch names a build by the name of the extension and builds again by file times: with one directory for two images, it loaded the build of the other sources. It also waits for ever on the lock of a build that died |
| `w<shard>-<random>/hf_modules/` | `HF_MODULES_CACHE` | The model code Transformers copies for a model with remote code | Transformers copies in place, so another process can import half a file |

The workers of one run share its `cache/`; the last two directories are of one
worker process alone, with the processes it starts.

Before it imports a GPU library, every worker process of a
collection sets these variables, whatever its environment named for them
before: neither `docker run -e` nor the environment a collection adds to its
processes places one of these caches; `SIMOPUS_CACHE_DIR` and
`SIMOPUS_SCRATCH_DIR` place them all. In the SimOpus image
the container names `/work/cache` for three of them, for the processes that
are no workers of a collection, and a worker replaces these values
([why the two differ](../../../docker/README.md#cache-variables-of-the-container-and-of-a-collection-worker)).

A simulation keeps what it downloads in two subdirectories of the cache
directory: `huggingface/` and `aiperf/`, the Hugging Face files and the dataset
files of its AgentX client
([the environment of a simulation](../../../docker/README.md#the-environment-of-a-simulation)).
What a simulation downloaded has to be downloaded again with network access
before a simulation that runs offline. The model code Transformers copies for
a simulation is in the scratch directory, in a directory of that simulation:
`simulation-<random>/hf_modules/`.
The model configurations that `simopus collector --list` downloads are not in
the cache directory: `--cache-dir` names their directory,
`~/.cache/simopus/model_configs` by default.

**Not in the cache directory.** Four things stay where their software puts
them, by decision or because nothing can name another place:

- AITER keeps the modules it compiles, and the FlyDSL kernel cache it ships,
  in its own installation, `/sgl-workspace/aiter/aiter/jit` in the image,
  where the image holds 133 modules already compiled. SimOpus does not set
  `AITER_JIT_DIR`: once the variable is set, AITER looks for modules in that
  directory only and compiles every module the image ships again. A module
  that the image does not hold compiled is therefore compiled in the
  container and is gone with it; in one measured job, one MoE module took
  233.5 s to compile. An `AITER_JIT_DIR` that the caller sets is respected;
  do not name a directory that containers share, because AITER never breaks
  the lock of a build that died in another container. The kernels that
  AITER generates from templates, such as `pa_ragged` of paged attention,
  are built in a second place, `.aiter/build` of the home directory,
  `/root/.aiter/build` in a collection container: SimOpus does not set
  `AITER_ROOT_DIR`, which names another place for `.aiter`. They are gone
  with the container too; in three measured jobs, the first kernel of a
  container took about 17 s to build and a later one 3 to 4 s.
- The ROCm SMI library writes small state files, `/tmp/rocmsmi_boot_*` and
  `/dev/shm/rocm_smi_*`, and SGLang, RCCL and Python create shared-memory
  segments under `/dev/shm`. These paths are fixed. A dry run makes the
  library write its files under `/tmp` too.
- TileLang writes one file, `.git_commit.txt`, in its own installation.
- A collect command observes the GPUs before its first run, once for the
  command and once for every part of its plan, and a dry run does the same.
  The process that does it is no worker: it imports PyTorch and asks every
  visible GPU for its memory with the temporary directory and the cache
  variables of the command. What that software writes is where the container
  names it, in the image under `/tmp` and `/work/cache`: the cache directory
  that PyTorch creates when it is imported, and the files of the ROCm SMI
  library above.

**In the SimOpus image.** The image sets both variables; the
[image page](../../../docker/README.md#directories) describes all its
directories and what each mount keeps:

| Directory | In the container | How to keep it |
| --- | --- | --- |
| Scratch | `/work/scratch` | It is in the container, so the files of a run are gone with a container started with `--rm`. To keep them, for example the trace files or the records of a run you investigate, mount a host directory at `/work/scratch` |
| Cache | `/perfdb/cache` | It is in the PerfDB directory: with a host directory mounted at `/perfdb`, as in the commands of this runbook, it is `cache/` of that directory on the host, and later containers that mount the directory use it again. Without a mount it is in the container |

A PerfDB directory that is mounted at another path and named with
`--perfdb-dir` does not hold the cache directory: `/perfdb/cache` is then in
the container. To keep the cache of such a collection, name a directory of a
mounted host directory: `-e SIMOPUS_CACHE_DIR=<directory>`. The files of both directories
are written by the container's user, root for a collection. Outside the image
the two directories are `scratch/` and `cache/` of the work directory unless
their variables name other places, and their files stay until you delete
them.

**Where to keep them.** Keep the scratch directory on a local disk of the GPU
host, and keep its path short, about 40 bytes at most:

- A worker whose temporary files were on a network file system ended with a
  segmentation fault at its first kernel launch.
- The temporary directory of a worker is about 30 bytes longer than the path
  of the scratch directory, and a Unix socket that a library creates in it
  fails with `AF_UNIX path too long` beyond 107 bytes; the listener of
  Python's `multiprocessing` adds about 30 more. A worker that creates such
  a socket fails with the error of its library, which names the path when it
  comes from ZeroMQ and not when it comes from Python, and its run ends
  `failed`. A collection whose processes create no socket in that directory
  does not meet this limit.

`/work/scratch` of the image satisfies both. The processes of a collection
load the kernels and extensions of both directories: the scratch directory
must be on a file system that programs can be loaded from, and the cache
directory on a local disk of the GPU host too, which in the image is the disk
of the PerfDB directory. On a file system that is slow, name another cache
directory with `SIMOPUS_CACHE_DIR`.

**Collections that run at the same time.** Collections that execute at the
same time can share the scratch directory, the cache directory and the PerfDB
directory, as several containers that mount the same host directories do.
They do not see each other's scratch files: every run of the PerfDB has its
own `run-<run_id>/` with its own `cache/`, every worker its own
`w<shard>-<random>/` and every execution of a task its own `<execution>/`.
In the cache directory they share the two caches above. Three rules hold for
them:

- **One PerfDB.** Collections into different PerfDBs need scratch directories
  of their own, because their run ids repeat: one scratch directory shared
  between them is not supported. For the same reason, empty a scratch
  directory before a collection into another PerfDB uses it: it can already
  hold a `run-<run_id>/` with the files of an earlier run of that id, its
  `cache/` included. One PerfDB repeats run ids too: it gives a new run the
  id that follows the highest it holds, so the ids of its last runs come
  again when these were dropped, or when its
  file was replaced or put back from a copy. A collection that finds the
  place of the directory of its new run taken in the scratch directory
  starts no worker: it names the path and ends the run `failed`. That run
  keeps its id, so the next collection has the next id and meets the
  directory of that one. While no collection uses the scratch directory,
  remove that `run-<run_id>/` and those of the other earlier runs, or empty
  it; or name another scratch directory. Then collect again.
- **One user.** The containers that share a cache directory run as the same
  user: a cache that another user wrote is not used, or stops the collection
  with a permission error.
- **Another minute, where the runs must stay apart.** A recipe names the runs
  of a collection by the minute it started
  ([`collected_at`](../architecture/perfdb.md#released-data-trial-data-and-test-data)),
  so it reads together the
  completed runs of one GPU and framework release that started in the same
  minute. Start two collections whose rows must not be read together in
  different minutes.

## A collection that ends early

A collection starts processes that hold GPUs: its workers, and what their
tasks start (an SGLang server with its scheduler processes, a `torchrun` rank
group, the scheduler processes of an Engine). A collection that ends before
its work is done stops them, so that they do not take memory and time from
the next collection on the host:

| The collection ends because | The command | Its run | The processes it started |
| --- | --- | --- | --- |
| Ctrl-C, or the command is told to end: `kill`, `docker stop`, a cancelled job (SIGTERM) | Stops its workers, stores what they wrote and exits with status 130 | `failed` | Stopped before the command exits |
| A worker failed, or was killed (a crash, the OOM killer) | Stops at that Collection and exits with status 1 | `failed` | Stopped before the command exits |
| The command is killed (`SIGKILL`), or its terminal is closed | Ends at once and stores nothing | `running` | The workers stop what they started and end, within seconds of the command; a worker that is busy in native code, when that code returns |

The command tells its workers to end and gives them 5 seconds, in which a
worker stops the server or the rank group of its task. It then kills the
workers that still run and every process a worker left, and waits until they
have ended, 30 seconds at most: a process with much memory or a GPU context
takes seconds to end after its kill. When one has not ended then, the
command names it in a warning
(`... process(es) its workers started do not end: <pid>, ...`). A
second Ctrl-C during the 5 seconds makes the command kill at once. SIGTERM
changes nothing once the command is ending, whether Ctrl-C or SIGTERM made
it end. Python's resource
trackers get up to 5 seconds more, from when the processes that were killed
have ended and within the 30 seconds: they remove the shared memory of these
processes, such as the message queue of a rank group, from `/dev/shm`, and
end by themselves when they have.

- `docker stop` kills the container 10 seconds after it told the command to
  end, and every process of the container with it. A command that had not
  ended by then leaves its run `running`; `docker stop -t <seconds>` gives it
  more time.
- A command that is killed cannot end its run and stops nothing itself. Its
  workers are told to end by the kernel and stop what they started, and a
  worker that had not started yet executes nothing. A worker that is busy in
  native code hears it when that code returns, and nothing kills a worker
  that does not end. Check the host after such an end, with the container
  gone or `rocm-smi --showpids` empty of the processes of the collection,
  before the next one starts.
- A PerfDB that another process keeps locked delays the end. The command ends
  with three or four reads and writes of the PerfDB, each of which waits up to
  a minute for the lock before it fails with `database is locked`; the command
  acts on no signal while it waits. Its run then stays `running`, and the
  output of its workers is not stored.
- The [Collector architecture](../architecture/collector.md#ending-early)
  describes how each process is stopped.

## Repeated collection and failed runs

Every invocation is a new collection that executes all of its work from the
start. The same point may be collected any number of times; nothing is
resumed.

- A worker that failed while measuring stored no row; the failed run keeps
  the rows of the Collections that completed before it. With parallel workers
  or a worker for each kernel source, each worker reduces its own run points;
  the workers that completed have stored their rows. Prediction reads none of
  the rows of a failed run. A run whose command was killed stays `running`
  ([a collection that ends early](#a-collection-that-ends-early)).
- A reduction that cannot reduce its records fails the run with a
  `ReductionError` that names the run point and the region, for example a
  region without a sample or a repetition without a sample of every rank.
- A run point the stack cannot execute is not a failure: the task records the
  fact `unsupported` for it, with the reason, and no sample. The reduction
  stores no row for the point, and the run can still complete. Facts reach the
  reduction and are not stored; the
  [measurement reference](../reference/collector-measurements.md#how-a-run-point-is-executed)
  lists them.
- No step compares a completed run with its plan. Compare the run's rows
  with the plan when every point matters.

To recover from a failed run, read what the worker that failed wrote: the
error message names the worker and the run, and the text is on the streams of
the command and in `stdout` and `stderr` of the run
([logs and run files](#logs-and-run-files)). Fix the cause and run the
command again. The new run has a new `run_id`; prediction never reads the
failed one.

## Inspect a run

Open the file read-only with any SQLite client, for example
`sqlite3 -readonly /data/perfdb/perfdb.sqlite`:

```sql
-- every run: its command, GPU, status, times, the framework build it measured and its model
SELECT r.run_id, r.invocation_id, r.gpu, r.status, r.started_at, r.ended_at,
       k.framework, k.framework_build, m.model_path
FROM run r LEFT JOIN stack k USING (stack_id) LEFT JOIN run_model m USING (run_id)
ORDER BY r.run_id;

-- the command of one run, its image and its SimOpus revision
SELECT i.command, i.image, i.source_revision
FROM run r JOIN invocation i USING (invocation_id) WHERE r.run_id = 7;

-- the GPU checks of one run, in order
SELECT position, exit_status, num_gpus, gpus_idle, error
FROM run_gpu_check WHERE run_id = 7 ORDER BY position;

-- what the first check command of one run wrote
SELECT output FROM run_gpu_check WHERE run_id = 7 AND position = 0;

-- the rows one run stored, here GEMM rows
SELECT * FROM collection_gemm WHERE run_id = 7;

-- the software stack of one run
SELECT k.* FROM run r JOIN stack k USING (stack_id) WHERE r.run_id = 7;

-- the calibration entries of one run
SELECT name, value FROM calibration WHERE name LIKE '%/7' OR name LIKE '%/7/%';
```

A prediction reads the rows of the completed runs it names, and for a point
that several of them hold the row of the run that ended last. From Python,
`simopus.sdk.open_runs([7, 12], perfdb_dir="/data/perfdb").read_rows("gemm")`
returns what it reads of two runs.

`calibration.value` and `gpu.description` are JSON text; read
their fields with `json_extract()`, and so are `invocation.command`,
`invocation.plan`, `run_gpu_check.command` and `run_worker.spec`. `run.stdout` and `run.stderr`
are long texts: name the columns you read from `run`, and
[write a stored text to a file](#logs-and-run-files).

## Model jobs

A model entry with a grid collects every operation of the model over that
grid. For a bounded first run, give a DeepSeek-R1 entry a small grid on
the command line:

```bash
simopus collector --run --perfdb-dir /perfdb \
  --collect '{"model": {"model": "deepseek-ai/DeepSeek-R1", "grid": {"batch_size": [1], "prefill_extend_len": [128], "decode_prefix_len": [128], "tp_size": [1]}}}'
```

The grid names no `moe_ep_size`, which is then 1. This grid of
one request, a 128-token prefill and a decode from 128 tokens at TP1 has 27
run points on one GPU and reaches
six Collections: `generic/gemm`, `generic/ffn_block`, `generic/fused_moe`,
`generic/calibration`, `deepseek-r1/mla_prefill` and `deepseek-r1/mla_decode`.
The attention Collections run on a dummy-weight runner and need no weights. It
is not the full workload.

Native compilation is bounded by `MAX_JOBS`, which the SimOpus image sets
to 8; replace it in the container environment (`docker run -e MAX_JOBS=4`). Choose a positive value that fits the
container's CPU and memory allocation. This setting controls untimed
compilation; warmups, repetitions, clocks and the statistic of a row are those
of the Collection.

For another small job, give other grid values on the command line:

```bash
simopus collector --run --perfdb-dir /perfdb \
  --collect '{"model": {"model": "deepseek-ai/DeepSeek-R1", "grid": {"batch_size": [4], "prefill_extend_len": [128], "decode_prefix_len": [128], "tp_size": [1]}}}'
```

The [collect job reference](../../user/reference/collect-jobs.md#model-grid)
defines the grid axes and their limits. An entry collects what it names: no
axis takes a value from the model family and no point is added. Review the
plan rather than inferring its task count from the Cartesian grid alone:
`--dry-run --write-plan FILE` writes it, and the dry run lists the Collections
it reaches with their run points.

### Jobs that read a checkpoint

The `dspark_segments` Collection of DeepSeek V4.1 Flash, the `trace_decode`
Collection of Kimi-K3 and the `server_modules` Collections of DeepSeek V4 Pro
and Qwen3.8-Flash-Next load trained weights from the `checkpoint` of their model
entry, the V4.1 Flash `server_prompt` Collection reads its tokenizer there, and
a tokenizer-only job needs the directory locally. To reuse a local checkpoint,
give it on the command line and mount the directory at the same path.
This command collects the job of
the [Kimi-K3 TP8 example](../../examples/collector/kimi-k3-tp8/README.md), whose
directory is mounted at `/jobs`:

```bash
simopus collector --run --config /jobs/kimi-k3-tp8.yaml \
  --collect '{"model": {"checkpoint": "/models/Kimi-K3"}}'
```

The Collector can [fetch missing trained weights](../../user/reference/collect-jobs.md#checkpoint-resolution).
With SGLang's `dummy` load format
([collect without weights](../../user/reference/collect-jobs.md#collect-without-weights))
the jobs that load weights load random ones, and the directory needs its
configuration and tokenizer only. The `server_modules`
Collections and the Kimi-K3 `trace_decode` Collection load the weights on
eight ranks and need eight visible GPUs. A Hugging Face cache snapshot links into its sibling
`blobs/` directory, so mount the model's whole cache directory; the
[image guide](../../../docker/README.md#run-a-collection)
has the complete command.

The [collect job reference](../../user/reference/collect-jobs.md#job-file)
lists the launch parameters a job can set.

## DeepSeek V4.1 Flash Engine collection

The `dspark_segments` Collection of DeepSeek V4.1 Flash runs TP2 unless the
job names another size under `engine_arguments`. For TP2, start
the container with two GPUs and the weights mounted read-only at their host
path. This command collects a `dspark_segments` job given on the command line: one
request, a prefill of 8 tokens after an 8-token cached prefix and a decode step after a
prompt of 128 tokens:

```bash
docker run --rm --device /dev/kfd --device /dev/dri --shm-size 16g \
  -e HIP_VISIBLE_DEVICES=0,1 \
  -v /models/DeepSeek-V4.1-Flash:/models/DeepSeek-V4.1-Flash:ro \
  -v /data/perfdb:/perfdb \
  simopus \
  simopus collector --run --perfdb-dir /perfdb \
    --collect '{"dspark_segments": {"model": "deepseek-ai/DeepSeek-V4.1-Flash", "collections": ["dspark_segments"], "grid": {"batch_size": [1], "prefill_prefix_len": [8], "prefill_extend_len": [8], "decode_prefix_len": [128], "tp_size": [2]}, "checkpoint": "/models/DeepSeek-V4.1-Flash"}}'
```

The job is one run of one Collection. The Engine is built once and every pass of the Collection
runs over the run points. The task sets the Engine's process environment
itself; a variable that the container environment set to another value is
replaced, and the worker logs the replacement on standard error, a line of
`run.stderr`:

```text
INFO engine environment: SGLANG_USE_AITER=1 (was '0')
```

The job collects 2 run points. To collect other requests, change the `grid` of its
entry. The
[V4.1 collection design](../architecture/collector-v41.md) describes the
Collections, their jobs and the
[run points of a grid](../architecture/collector-v41.md#run-points); a `dspark_segments`
run holds the
[rows of the dspark_segments Collection](../architecture/collector-v41.md#rows-of-the-dspark_segments-collection),
which a prediction reads from every run it reads. A run collected in the SimOpus image
is of SGLang 0.5.22: a simulation reads it when its server configuration names the GPU of
the run and that release (`simulation.platform.accelerator.name`,
`simulation.scheduler.backend_version`). The DeepSeek-V4.1-Flash server examples name
MI355X and 0.5.21, the GPU and the release of the runs they read in the released
PerfDB (`perfdb.sqlite`, published with a SimOpus release and not part of the checkout).

## Verify resource or build-reuse changes

For installed-package verification, build the image from a clean commit and run
outside the source checkout. Select a small job that includes the
changed Collection and leaves each tensor shape, precision, execution mode,
routing distribution and repetition count intact. Use a writable scratch PerfDB.

| Check | Expected result |
| --- | --- |
| `collector --run --config JOB --dry-run` | The Collections with their run points, the assigned worker and device, and stage storage; undescribed allocations make the result incomplete; no run is registered and SimOpus writes nothing |
| A necessary allocation larger than visible capacity | The job stops before a run is registered |
| A requested pool cap larger than free memory | An advisory budget deficit, not a blocker |
| The same job run twice | Two completed runs with rows of the same points |
| Parallel workers | Correct logical device order; separate tuning tables and temporary files |
| Cold then warm native builds in one runtime | The cold run publishes the device code and the SGLang kernels it compiles in the [cache directory](#scratch-and-cache-directories); the warm run, in the same container or in a second one that mounts the same PerfDB directory, reuses them without another build. Every run builds the caches of a run again. A module that AITER compiles in a container is reused in that container only |
| Native build failure or interrupted builder | The error propagates and the run ends `failed`; a new attempt can build normally |

For a controlled cold/warm check, start the cold run with an empty cache
directory: a PerfDB directory without `cache/`, or an empty directory that
`SIMOPUS_CACHE_DIR` names. The warm run can be a second container that mounts
the same PerfDB directory, because the cache directory is in it. The check
shows the two caches of the cache directory alone: a run starts without the
caches of a run, so the warm run builds them as the cold run did. AITER modules
are in neither, because AITER keeps them in its own installation in the
container: check them **inside one owned container**, with an empty task-owned
`AITER_JIT_DIR` chosen before starting the first run. Keep the same native
runtime, architecture, compiler flags and cache directory for the warm run.
Use an explicit `MAX_JOBS` in the container environment only to bound compilation resources. Do not delete
another runtime's cache or locks.

Separate compilation and host startup wall time from kernel timing. Static
arithmetic, functional runs and cache reuse do not establish model accuracy,
isolated timing or complete OOM prediction.
