# Troubleshooting

Find the symptom under the workflow you ran: [all workflows](#all-workflows),
[Built-in Estimator](#built-in-estimator), [SGLang Simulator](#sglang-simulator)
or [GPU collection](#gpu-collection).

## All workflows

### `unmaterialized Git LFS pointer`

The `perfdb.sqlite` of the selected PerfDB directory is a Git LFS pointer, not the
SQLite file. The SimOpus checkout holds no Git LFS file: the `git lfs pull` that
the message names fetches the real file only in a repository that keeps it in
Git LFS. Select the directory containing the real `perfdb.sqlite` file.

### `perf_data_not_available` or unsupported profile

Read the nested provider error and compare model, GPU, precision, topology,
framework build, execution mode and shape with the selected data. Use a PerfDB
whose rows cover the configuration. Relabeling data or switching
modes is not a fix. A completed collection of the configuration on the target
GPU [adds the rows prediction reads](collector-guide.md#from-collection-to-prediction).

### CUDA Graph fails but eager works

The prepared shape may be outside the captured graph strata. Use a captured
workload or extend and validate the profile. Report eager and graph coverage
separately instead of silently substituting one for the other.

### An image build cannot pull or runs out of space

The build pulls public base images and fetches the other public sources that the
[image reference](sglang-simulator-cli.md#build-the-image) lists, and needs no
registry login and no token.
Check the free space of Docker's storage before retrying: the image takes about
75 GB, and its build about 100 GB ([build the image](../../docker/README.md#build)).
Never put a token in a Dockerfile, a build argument or a source file.

## Built-in Estimator

| Symptom | Next action |
| --- | --- |
| `PerfDB error` or an LFS pointer | Follow [data setup](built-in-estimator-setup.md#perfdb-directory); use the materialized database directory |
| `perfdb_validation_failed` | Read the specific finding, check `--perfdb-dir` and inspect the database with `simopus perfdb --list --detail`. Prediction needs compatible completed collection runs; an initialized seed alone supplies none |
| `Cannot read recipe ...` | Check `--recipe`, read permission and YAML/JSON syntax |
| `unsupported_work_point` | Read the rejected coordinate in the message and check the model, precision and parallel layout against the [support matrix](built-in-estimator-support.md) |
| `No silicon data for ...` or an unsupported profile | The runs the prediction reads lack that measurement; the message names its operation. Match the full model ID, GPU, exact release, precision and graph mode before choosing another workload |
| `has no completed collection run that started at ...` | A minute of the recipe's `perfdb.collected_at` matches no completed run in your PerfDB. Use the minute printed by your compatible collection, or a supplied data release that contains the recipe's named collections. See [recipe selection](reference/cli.md#recipe-prediction) |
| `requires ... but the completed runs that started at ... measured ...` | The minute names completed runs, and none was measured on the recipe's `platform.gpu` with its `framework.name` and `framework.version`; the message lists what they measured, each framework with its full build. `framework.version` is the release of a build, `0.5.22` for `0.5.22.dev7+g01`, not the build. A recipe reads only runs of its own GPU and framework release: name a collection of that GPU and release in `perfdb.collected_at`. A [copy of the recipe](built-in-estimator-guide.md#use-the-cli) that states the GPU and release of the runs predicts a different configuration, outside the support row of the original |
| `has no completed collection run ...` from the Python API | A run id given to `open_runs` is not a completed run of the PerfDB; `simopus perfdb --list` lists the runs with their status |
| `execution_mode_mismatch`, or `ExecutionModeMismatchError` from the Python API (`requested ... but matching data used ...`) | The requested phase mode has no attention measurements; see [phase execution modes](reference/api.md#phase-execution-modes) |
| A plot dependency is missing | Plot on the host in an environment that holds the `analysis` extra, as the [Pareto example](../examples/estimator/pareto-scan/README.md#plot-and-read-the-result) does |
| A result already exists | Use a new export destination; recipe runs choose their own new result directories unless `--release-id` names one, which must not exist under `--output` |

Setup failures, such as `the PerfDB has no completed collection run` in a container that
reads the PerfDB of the image, which holds no runs, or a directory without a
PerfDB mounted at `/perfdb`, are listed with
[Built-in Estimator setup](built-in-estimator-setup.md#common-setup-problems).

## SGLang Simulator

Read the command's console output, `server.log` and `client.log` before restarting.
Remove only stopped containers and files owned by your run.

| Symptom | Next action |
| --- | --- |
| An AgentX workload fails before its first request, and `client.log` reports `Failed to load tokenizer` | The Hugging Face cache, `huggingface/` in the cache directory (`/perfdb/cache` in the image), is empty or not mounted; the offline client loads its tokenizer from it before its dataset. Mount at `/perfdb/cache` the cache directory that the first [AgentX run](../examples/simulator/agentx-replay/README.md) prepared |
| A simulation fails with `Permission denied` for a path under `/perfdb/cache` | The user of the container cannot write `cache/` of the PerfDB directory mounted at `/perfdb`: a collection wrote it as root. Mount a directory of your user at `/perfdb/cache`, as the [AgentX run](../examples/simulator/agentx-replay/README.md) does, or give the PerfDB directory to your user ([directories](../../docker/README.md#directories)) |
| `has no completed collection run of sglang ... on ...` in `server.log` | The PerfDB at `/perfdb` holds no completed run of the GPU and SGLang release the server configuration names (`simulation.platform.accelerator.name` and `simulation.scheduler.backend_version`). The PerfDB of the image holds no runs: mount a PerfDB directory that holds such runs ([run a fixed-length workload](sglang-simulator-cli.md#run-a-fixed-length-workload)). Where the mounted directory holds runs of another GPU or SGLang release, name that GPU and release in the server configuration: the DeepSeek-V4.1-Flash server examples name 0.5.21, and a collection in the SimOpus image records SGLang 0.5.22 |
| `no run of TP size ... holds worker-segment rows` in `server.log` | The completed runs at `/perfdb` of the GPU and SGLang release the server configuration names hold no `dspark_segments` rows of the TP size of the simulated server. Name the release of runs that hold such rows in `simulation.scheduler.backend_version`, or mount a PerfDB directory that holds such rows ([run a fixed-length workload](sglang-simulator-cli.md#run-a-fixed-length-workload)) |
| `No silicon data for server_prompt: no prompt of ... reached it as ...` in `server.log` | The completed runs at `/perfdb` of the GPU and SGLang release the server configuration names hold no `server_prompt` rows of the simulated model for the workload (`sglang_generate` for a fixed-length workload, `sglang_chat` for AgentX): mount a PerfDB directory that holds them ([run a fixed-length workload](sglang-simulator-cli.md#run-a-fixed-length-workload)) |

### A simulation still uses older SimOpus code

The SimOpus image installs the SimOpus wheel built from its source checkout.
Rebuild the image after changing SDK code; pulling a newer checkout on the host
does not update an existing image. Follow the
[image build instructions](sglang-simulator-setup.md#3-build-the-image),
then run into a new output directory. Check that `/perfdb` is mounted from the
prepared database directory.

### A CPU run imports GPU-only modules

Use the [maintained simulator environment](sglang-simulator-setup.md), which prepares the
required external source and CPU bootstrap. Installing SimOpus into an arbitrary
SGLang image is not equivalent. Do not mount GPU devices to hide a CPU setup error.

## GPU collection

### `holds no perfdb.sqlite`

Collection writes an existing PerfDB and never creates one. Correct
`--perfdb-dir` or `SIMOPUS_PERFDB_DIR` so that it names the directory that
holds your `perfdb.sqlite`; both take the directory, not the file. In the
collector container the PerfDB is read at `/perfdb`: mount the host directory
that holds your `perfdb.sqlite` there.

### `collector --run` rejects the job

The message names the job file, then the path of each key it refuses with the
reason, such as `target: Extra inputs are not permitted`. Fix the key or value;
the [collect job reference](reference/collect-jobs.md#job-file) lists the accepted
parameters. A job names no GPU, framework version or PerfDB directory.
`--config` takes the path of a file: `No such file or directory` means that
the path does not exist in the container, where a job needs its directory mounted.

### `no GPU is visible`

The command runs where it sees no ROCm device, for example on a CPU machine or
in a container started without the GPU device nodes. Run the collection in the
[collector container](collector-guide.md#4-run-the-job). Where no GPU is
visible, a `--dry-run` of a job checks only what it can and `--write-plan` is
refused; see the [dry run](reference/cli.md#dry-run). A message `a <gpu> GPU
is visible but sglang is not` means that the GPU is visible and no SGLang
distribution is installed: install it, or give its exact build with
`--framework-build BUILD`.

### Another process uses the selected GPU

Resolve its allocation with the owner before running. A run stores what
`rocm-smi` showed before its first Collection and after every Collection, as
its rows of the table `run_gpu_check`
([GPU checks](collector-guide.md#output-and-gpu-checks)), and the run
executes on a busy GPU all the same.

### The collector cannot write the PerfDB

The collector process inserts rows into `perfdb.sqlite`, SQLite keeps its
journal beside the file, and in the SimOpus image the software of a collection
keeps the compiled code that collections share under `cache/` in the same directory, so the process
needs write access to the directory and the file. Mount the PerfDB directory into the collector container
without `:ro`. The collector writes as the container's user, root; to write
the directory from the host afterwards, give it back to your user:

```bash
docker run --rm -v <perfdb-dir>:/perfdb simopus \
  chown -R "$(id -u):$(id -g)" /perfdb
```

### A run failed or was interrupted

The run stays in the PerfDB as `failed`, also after Ctrl-C and after the
command was told to end (`kill`, `docker stop`), or as `running` when the
`simopus collector --run` process was killed (`SIGKILL`) or its terminal was
closed. In each case the collection stops the processes it started on the
GPUs; the runbook says
[what is stopped and when](../developer/runbooks/standard-collection.md#a-collection-that-ends-early).
A worker process stores its rows
together when it is complete, so the run holds the rows of the Collections
that completed before the failure and none of a worker that failed while
measuring. Where the failed Collection has several workers, the run also
holds the [rows of those that completed](collector-guide.md#rows). Prediction
reads nothing of the run.

The error names the worker that failed, the exit status of its process and
its run:

```text
generic/calibration: the worker failed (1); what the workers wrote is in stdout and stderr of run 7
```

A negative status is the number of the signal that ended the process, such as
`-9` for a kill. What the worker wrote, with its traceback, precedes the error
on the standard error of the command, and the run holds the same text in its
`stderr`, also after an interrupt of the command (Ctrl-C or `kill`; an
interrupt that arrives while the command stores the text leaves the run
without it). A worker the command stopped ends with the traceback of a
`KeyboardInterrupt`, which shows what it was doing. Write the text to a file
to read it:

```bash
sqlite3 -readonly <perfdb-dir>/perfdb.sqlite \
  "SELECT stderr FROM run WHERE run_id = <run_id>" > run-<run_id>.stderr
```

The lines of a worker follow a line `==> <worker name> <==`, and `stdout` of
the run holds what the target printed; the collection guide describes the
[output of the workers](collector-guide.md#output-and-gpu-checks). A run that
a killed command left `running` holds the text of the workers that had ended
and nothing of those that were running. What they wrote is where the command
wrote it, on its standard output and standard error, and nowhere else
([output and GPU checks](collector-guide.md#output-and-gpu-checks)).

Fix the cause and run the command again. Nothing is resumed: the command
collects all of its work again in new runs. A job stops at the first
Collection that fails, so the Collections and runs after it do not execute;
the runs that ended before it stay `completed`. The working files of the
tasks, also those of a run that failed, are in the scratch directory, which
is inside the container in the SimOpus image: they are gone with a container
started with `--rm` unless a host directory is mounted at `/work/scratch`,
and can be deleted once the command has ended
([run files](collector-guide.md#run-files)).

### A run was written to an unexpected PerfDB

`--perfdb-dir` takes precedence over `SIMOPUS_PERFDB_DIR`, also for a complete
plan (`--plan`); neither a job file nor a plan names a PerfDB directory. Inside the collector container the
path is the container's: check which host directory the `-v` option mounts
there. The result of the command names the `database` it wrote. The
[first-collection walkthrough](collector-guide.md#first-collection)
mounts the host directory at `/perfdb`, which `SIMOPUS_PERFDB_DIR` names in the image.

### Selected devices or ranks do not match

List the indices of the reserved GPUs in `HIP_VISIBLE_DEVICES`, as the runtime
[numbers them](../developer/runbooks/standard-collection.md#gpu-numbers). A job names no
GPU: the command observes the GPU model of the visible devices, and refuses
devices of several models. A Collection whose task starts several ranks needs
all of them visible in the container, for example eight for a TP8 job;
increasing `--parallel-workers` does not supply missing ranks. Read
[what the failed worker wrote](#a-run-failed-or-was-interrupted) before
another GPU attempt.

### Collection assessment reports `incomplete`

Some allocation requirements are unknown. The collection prints them and
continues; `incomplete` is not a memory-fit guarantee. Run `simopus collector
--run --config JOB --perfdb-dir DIR --dry-run` in the same collector container to
inspect the findings without registering a run, loading weights or storing
a row. That command returns 2 for an incomplete assessment and 1 for a
blocker. A collection stops on a blocker. A dry run outside the collector
container also returns 2: it sees no GPU and no framework, checks the job file
alone and cannot answer whether the GPU job fits; see the
[dry run](reference/cli.md#dry-run).

### `Cannot detect installed 'sglang' version`

The Python API reports this where the command line reports
`a <gpu> GPU is visible but sglang is not` ([no GPU is visible](#no-gpu-is-visible)).
A run records the build of the installed framework, and no framework
distribution is installed where the collection runs. Run the collection in the
collector container. Where the framework is present but not installed as a
Python distribution, pass its exact version in `CollectConfig.framework_build`
or use `--framework-build BUILD` on the command line.

### `no Collection of CollectionAdapter ... supplies operation ...`

The plan holds an operation that no Collection supplies. The
[measurement reference](../developer/reference/collector-measurements.md#catalog)
lists the operations each Collection supplies. The
[`collector --run` reference](reference/cli.md#collector---run) explains how the command routes work.
A model without a collection adapter fails with `model ... has no CollectionAdapter`.
The [`collections`](reference/collect-jobs.md#entries) of a model entry are
applied while routing: work they exclude is skipped and does not have to be
supplied.

### `... read the checkpoint of the model; give its directory as the checkpoint`

A Collection of the job reads the checkpoint of its model, the trained weights
or, as the `server_prompt` Collection of DeepSeek V4.1 Flash does, the
tokenizer, and the job names no directory for it;
`the checkpoint ... is not a directory` means that the directory it names
does not exist in the container. Give the model entry its `checkpoint`,
in the job file or as `--collect '{"<entry>": {"checkpoint": "<directory>"}}'`,
and mount the directory read-only at the same path in the container, as
[the SimOpus image](../../docker/README.md#run-a-collection)
shows. The messages `checkpoint has no readable config.json` and `must name
the model directory` mean that the path is not the directory that holds
`config.json` in the container. A job that gives the target SGLang's
[dummy load format](reference/collect-jobs.md#collect-without-weights) still
needs local configuration files. For a missing trained checkpoint, check the
[download rules](reference/collect-jobs.md#checkpoint-resolution), the Hub
client's access and available disk space. A dry run never fetches files.

### A run failed with a `ReductionError`

The Collection executed, but its samples cannot be reduced to a row: the
message names the run point and the region, for example a region without a
sample or a repetition without a sample of every rank. The worker that raised
it stored no row, and the run ended `failed`.
Read [what the worker wrote](#a-run-failed-or-was-interrupted) in `stderr` of
the run.

### Prediction does not see newly collected data

A prediction reads the rows of the `completed` runs its recipe names in
`perfdb.collected_at`. Check, in this order:

| Check | Meaning |
| --- | --- |
| The run's `status` in the `run` table | Rows of a `failed` or `running` run are never read. A `--dry-run` registers no run and stores no row |
| The recipe names the run | Add the `collected_at` minute that `simopus collector --run` printed for the run to the recipe's `perfdb.collected_at`. A prediction reads no run its recipe does not name |
| Prediction reads the same PerfDB | Pass the directory with `estimator --run --perfdb-dir DIR` or `SIMOPUS_PERFDB_DIR`; `sqlite3 DIR/perfdb.sqlite "SELECT run_id, gpu, status, started_at FROM run"` lists its runs |
| The row is the point prediction queries | The GPU and the framework release of the run, operation, shape, kernel source and execution mode must match; a run point the stack could not execute has no row |

See [from collection to prediction](collector-guide.md#from-collection-to-prediction).
