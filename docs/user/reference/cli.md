# Command-line reference

Use `simopus` or `python -m simopus` in the environment for your
[workflow](../README.md). All three tools use the same SimOpus image. The Built-in Estimator and
SGLang Simulator run on CPU. The Collector uses the GPU to measure operation costs.
Choose a command, then the action option that says what it does, such as
`--run` in `simopus collector --run`. `simopus`, every command and every action
have `--help`, for example `simopus collector --run --help`. A command takes one
action option: the first one on the command line names the action, wherever
it stands, and every other argument is an argument of that action.
`simopus --version` prints the [version](#version) of the running code.

| Exit status | Meaning |
| --- | --- |
| 0 | Success |
| 1 | The operation failed. A known SDK error prints `simopus: <code>: <message>` to standard error; `collector --run` prints the plain error message, also for an invalid job or plan, a refusal and an assessment blocker; `simulator --run` prints `simopus simulator: <message>` and the output directory; an unexpected failure keeps its Python traceback. A value that is read and then refused is a failure too: an invalid value of a job parameter given as an option of `collector --run` (`--parallel-workers abc`), or an invalid `fixed_length` workload of `simulator --run` |
| 2 | A command line that cannot be read, reported as a usage error: an unknown option, a missing required option, a value outside the choices of an option, or an option combination an action refuses. For `collector --run` also `--config`, `--plan`, `--write-plan`, `--perfdb-dir`, `--framework-build` or `--image` given twice, a `--collect` or `--engine-arguments` value that is not a JSON mapping, `--plan` with a job parameter and nothing to collect. Also a `collector --run --dry-run` whose assessment is incomplete |

## Common workflows

| Task | Guide |
| --- | --- |
| Model-forward predictions and AIPerf summaries | [Built-in Estimator](../built-in-estimator-guide.md#use-the-cli) |
| Serving simulation on CPU | [SGLang Simulator](../sglang-simulator-guide.md) |
| GPU measurements into the PerfDB | [Collection](../collector-guide.md) |
| Python integration | [SDK API](api.md) |

## Commands

| Command | Purpose |
| --- | --- |
| `simopus collector` | Collect measurements on the GPU into the PerfDB; list the registered models and inspect a model |
| `simopus estimator` | Run model-forward predictions and export results |
| `simopus simulator` | Run a simulated SGLang server with a workload on CPU |
| `simopus perfdb` | [List collection runs](#perfdb---list) or [initialize a PerfDB](#perfdb---init), a destructive operation |

## Recipe grids

Use a list or an integer range on a numeric axis in a Collector entry's
`grid`, an Estimator `search_space.static` or `search_space.disagg`, or a
Simulator `grid`. For example, `batch_size: {start: 1, stop: 8, step: 2}`
expands to `[1, 3, 5, 7]`. The stop is exclusive. The step defaults to 1
and may be negative. A range must produce 1 to 10,000 values.
For a Collector entry or an Estimator search space that uses ranges, the
product of the axis lengths must also fit within 10,000 combinations.
List-only recipes keep their existing limits.

A mapping crosses independent axes. Collector keeps the order of values and
plans prefill and decode separately. Estimator sorts values for stable case
IDs. Simulator follows declaration order and also accepts a
[list of linked groups](#simulator-recipe-grids). These rules apply to grid
axes only. Lists inside a server setting or a named variant stay intact.

## Version

`simopus --version` prints `simopus` and the version of the running code, then
exits with status 0. `simopus.__version__` is the same version.

| Running code | Version |
| --- | --- |
| A build of a commit: the checkout had no uncommitted files | `0.1.0.dev+g4a7e0062` |
| A build of a checkout that had uncommitted files | `0.1.0.dev+g4a7e0062.20261129t153012z` |
| A build that knows no commit | `0.1.0.dev+20261129t153012z` |
| Code that no build made: a checkout that runs directly or through an editable install | `0.1.0.dev` |

The number is that of the next release, `version` in `pyproject.toml`. Code
on the way to that release has `.dev` after the number. A build adds what it
knows after `+`:

- `g` and the first eight characters of the commit it was built from.
- The time of the build in UTC, when the commit does not name the files the
  package holds: `20261129t153012z` is 2026-11-29 15:30:12.

Uncommitted files are modified tracked files and files that Git neither tracks
nor ignores, anywhere in the checkout; a checkout whose status Git cannot read
counts as having some. A build knows no commit when its source tree holds no
record of a build and Git names no commit for it: the tree is not the top of a
Git checkout (a source archive downloaded from GitHub), Git is not available,
or Git refuses the checkout, as it does for one that another user owns. A wheel
built from an sdist has the version of the sdist. The build of an image sees no
checkout: it names the commit given as its `SIMOPUS_IMAGE_SOURCE_COMMIT` build argument
and cannot show files that were uncommitted when the image was built. Without
the argument the [SimOpus image](../../../docker/README.md#build) knows no
commit. Code that no build made has the same version at every commit;
`simopus.__revision__` is the commit of its checkout.

The distribution itself has the number alone as its version for every build:
the names of the wheel and the sdist and `pip list` show `0.1.0`. The versions
follow PEP 440, whose normal form writes `.dev0` for `.dev`, so a tool that
parses a version prints it with the `0`.

## Recipe prediction

| Action | Input and result |
| --- | --- |
| `--run` | Execute `--recipe` and print the result location |
| `--export-aiperf` | Write the AIPerf summaries of `--result`, the result directory that holds `prediction-run-manifest.json`, under `--out`, a directory that must not exist and must lie outside `--result`, and print that directory |

```bash
simopus estimator --run --recipe /path/to/recipe.yaml --perfdb-dir "<path of perfDB>"
simopus estimator --export-aiperf --result /path/to/result --out results/aiperf
```

`--run` selects the data from `--perfdb-dir`, then `SIMOPUS_PERFDB_DIR`. The
selected directory must contain `perfdb.sqlite`.
Prepare measured data separately. In the
[SimOpus image](../built-in-estimator-setup.md#perfdb-directory) the variable names
`/perfdb`: mount your directory there and use that container path. The PerfDB of the
image at `/perfdb` holds no runs; a PerfDB directory mounted there takes its place.
Outside the image, pass the local directory or set
`SIMOPUS_PERFDB_DIR="<path of perfDB>"`. When neither the option nor the variable is
given, `--run` fails with `perfdb_not_found`.

A recipe names the collections it reads in `perfdb.collected_at`, each by the
UTC minute it started, such as `["2026-10-20T04:35Z"]`. For each minute,
`--run` reads all completed runs that match `platform.gpu`, `framework.name`
and `framework.version`. Each named minute must have at least one match: `--run`
fails with `perf_data_not_available` when a minute has no completed run and
when none of its runs matches. A PerfDB that holds no completed run at all is
refused before that, as `PerfDB strict gate failed`. The maintained recipes of
`docs/examples/estimator/support-recipes/` record reference collection selections.
Use a supplied data release that contains those collections, when available, or set
`perfdb.collected_at` to compatible collections in your own database. A path alone
does not supply those measurements. See
[from collection to prediction](../collector-guide.md#from-collection-to-prediction).

An optional top-level `model_config` in the recipe selects a bundled model
configuration, a `<name>_config.json` file, by filename. This makes numerical formats reproducible without
setting `SIMOPUS_ESTIMATOR_MODEL_CONFIGS_DIR`: the selection takes precedence over
environment-based model lookup and is kept in the expanded cases and the saved
result. Omit it to retain the default model lookup.

### `estimator --run`

| Option | Use |
| --- | --- |
| `--recipe PATH` | Required: the YAML/JSON recipe to run |
| `--perfdb-dir DIR` | The directory containing `perfdb.sqlite` |
| `--perfdb-commit COMMIT` | Record this declared data revision, a full lowercase Git commit. Without it the release records `perfdb-local` and an unknown data revision. The prediction lists its selected run IDs |
| `--max-cases N` | Reject a recipe larger than N cases; default 256 |
| `--output DIR` | The parent directory for recipe results; default `results/predictions` |
| `--case-id ID` | Run one case of the recipe by its ID, such as `case-000003`; repeat for a subset. The `case_id` column of the `summary.csv` of a result of the recipe lists the IDs |
| `--release-id ID`, `--created-at UTC` | Supply a result name and timestamp for controlled automation; defaults `prediction-<UTC time>-<random hex>` and the current time. A run whose result directory `ID` already exists under `--output` fails with `prediction release already exists`. The timestamp is ISO 8601 UTC, such as `2026-11-12T00:00:00Z` |
| `--simopus-commit COMMIT` | Declare the SDK revision, the full lowercase Git commit of the loaded source, for code that has no revision of its own, such as a copy of the source outside Git or an installed package without revision metadata. The commit is recorded as declared. Without the option such a run records no SDK revision: `simopus_commit` of its `prediction-run-manifest.json` is `null`. Code that has a revision records it and refuses a different commit |

A recipe run creates a unique result directory, records UTC time, the data
revision and the SDK revision if the loaded code has one or `--simopus-commit`
declares it, executes the recipe and writes
`summary.csv`. Progress and a completion summary (model, target GPU, framework,
completed cases, the cases with a lookup outside the measured range and host
wall time) go to standard error; standard output names the absolute result and
CSV paths. A progress line names each case, with its recipe, before the case
runs: the last one names the case that was running when a case fails.
Configuration substitutions are reported in `has_substitutions` and
`substitutions`, and lookups outside the measured range as `extrapolated` in
`resolutions`; see
[reading results](../results.md#check-which-configuration-supplied-the-costs).

## Collection

`simopus collector --run` collects into `<perfdb-dir>/perfdb.sqlite`: one new
collection run for every part of its plan: one per model and one for the
operations that belong to no model. A
run stores the rows its Collections reduce their samples to. The command takes
a collect job (`--config` and the options of its parameters) or a complete
plan (`--plan`); the two cannot be combined. Run it inside a container of the
[SimOpus image](../../../docker/README.md), with the PerfDB
directory mounted writable. Collection writes an existing PerfDB and does not
create one.

```bash
simopus collector --list
simopus collector --run --config job.yaml --perfdb-dir /data/perfdb --dry-run
simopus collector --run --config job.yaml --perfdb-dir /data/perfdb
simopus collector --run --config job.yaml --perfdb-dir /data/perfdb --write-plan plan.yaml --dry-run
SIMOPUS_PERFDB_DIR=/data/perfdb simopus collector --run --plan plan.yaml
```

| Action | Purpose |
| --- | --- |
| `--run` | Collect measurements into a new collection run of the PerfDB; with `--dry-run`, assess the collection and store nothing |
| `--list` | Print the [support registry](#collector---list): the models collection plans, with their GPUs and framework releases; with `--model`, inspect one model |

The [collection guide](../collector-guide.md#first-collection) walks through
the image, the container command and a first run, and describes the
[data a run stores](../collector-guide.md#what-a-run-stores). The
[collect job reference](collect-jobs.md) owns the job file, the option of
every job parameter and the complete plan, and the
[standard collection runbook](../../developer/runbooks/standard-collection.md)
covers operating procedures.

### `collector --run`

| Option of `collector --run` | Use |
| --- | --- |
| `--config FILE` | The collect job, a YAML or JSON file named `.yaml`, `.yml` or `.json`. The path is read as given: mount the directory of the job in the container. `--config`, `--plan`, `--write-plan`, `--perfdb-dir`, `--framework-build` and `--image` may be given once |
| `--collect JSON`, `--description`, `--parallel-workers`, `--timeout`, `--server-arguments`, `--engine-arguments`, `--acceptance-law` | The parameters of a job; a value given here replaces the value of the file. See the [command line of a job](collect-jobs.md#command-line) |
| `--perfdb-dir DIR` | Directory that holds `perfdb.sqlite`; default `SIMOPUS_PERFDB_DIR` |
| `--framework-build BUILD` | Exact SGLang build on this host, for planning, assessment and recording. Defaults to the installed distribution version |
| `--operator-library NAME=VERSION` | Declare the version of one component on this host. Repeat for further components. Each measurement worker probes the remaining libraries |
| `--image IMAGE` | Record the runtime image identifier for this invocation. Defaults to the SGLang base image recorded inside the SimOpus image, or NULL outside it |
| `--parallel-gpus INDICES` | Logical GPU indices for independent workers. For example, `--parallel-gpus 3` selects one device and `--parallel-workers 2 --parallel-gpus 3,5` selects two. Indices refer to the devices visible to the process |
| `--worker-stagger-sec SECONDS` | Delay between the first worker launches on parallel devices. Defaults to 2 seconds, and 0 disables the delay |
| `--dist-init-attempts N` | Total attempts to initialize an attention module ModelRunner on rendezvous port collisions. Defaults to 12 |
| `--dry-run` | Do what a collection does before it registers its first run, print the assessment and stop. See [dry run](#dry-run). The help also lists `--no-dry-run`, the default, which `--plan` does not take |
| `--write-plan FILE` | Write the [complete plan](collect-jobs.md#complete-plan) of the job, as JSON for a `.json` name and as YAML otherwise; name it `.yaml`, `.yml` or `.json`, the names `--plan` reads. With `--dry-run`, SimOpus writes nothing else. Refused where no GPU and no framework are visible |
| `--plan FILE` | Collect a complete plan instead of a job. It fixes the job parameters and accepts `--dry-run` and local execution options |

The command observes the GPU from the visible devices and plans the job for
that GPU and the release of the installed or explicitly declared SGLang build. A complete plan is refused where
the GPU or the framework release differs from the one it was written for. Replay
checks the build declared for the current execution or the installed distribution,
including when the original plan was generated with an explicit build.

A new PerfDB describes the MI325X for standalone operator jobs such as a BF16
GEMM sweep. Use an SGLang build for that GPU. The Collector records the GPU as
`mi325x`. For an existing database, see [GPU metadata](../../developer/architecture/perfdb.md#metadata).
Model jobs still require a matching entry in the [support registry](#collector---list).

The work is first routed to Collections, as
[collection planning](api.md#collection-planning) describes; work
that the `collections` of a model entry exclude does not have to be supplied
by any Collection. The command then collects every part of its plan as one
run: the entries of one model as a run that belongs to that model, its
generic Collections included, and all `op` entries as one run without a
model. A run is registered, every
Collection of it executes in a worker process of its own and stores the rows
it reduced what it collected to, and the run ends `completed` when every
Collection completed and `failed` otherwise. A Collection that fails ends its
run `failed` and stops the command. Every
command collects all of its work, and the same run point may be collected
any number of times; nothing is resumed, replaced or deleted. Everything a
run stores is in the PerfDB. Its tasks write working files in
`run-<run_id>/` of the scratch directory (`SIMOPUS_SCRATCH_DIR`), and the
software it runs keeps the compiled code that collections share in the cache
directory (`SIMOPUS_CACHE_DIR`), as the collection
guide describes under [run files](../collector-guide.md#run-files).

A collection is assessed before it registers its first run, for a job and for
a plan.
Known blockers stop the command before any run is registered; requirements that
cannot be assessed are reported to stderr while collection continues. A
[dry run](#dry-run) prints the same assessment and ends there.

Standard output carries what the workers of the collection wrote to standard
output and then the result: one JSON object on one line, the last line of
standard output, with `status: collection_complete`, `database`,
`invocation_id` and `runs`. `runs` has one entry per run, which names its
`run_id`, `model` (`null` for a run that belongs to no model), `collections`
(the `<collection_adapter>/<collection>` names it executed), `status` and
`rows` (how many rows it stored).

Standard error carries the progress lines and what the workers wrote to
standard error. `--write-plan` prints
`plan written: <file>` first. Every run prints `database=<file>`, then
`run_id=<id> <collection_adapter>/<collection>` and
`run_id=<id> status=<status> rows=<count>` for every Collection, and for every
launch of a Collection that launches its rank group once per group of run points, and when it
completed `run_id=<id> collected_at=<YYYY-MM-DDTHH:MM>Z`: the UTC minute
the collection started, by which a prediction recipe names the run. The last
progress line, `runs ended: [<id>, ...]`, lists the completed runs of the
command and is left out when there is none. When a
Collection fails, the lines of the Collections and runs that ended before it
are still printed, its run is not in `runs ended:`, and no JSON object is.
The error names each worker that failed, with the exit status of its
process, and the run:
`generic/calibration: the worker failed (1); what the workers wrote is in stdout and stderr of run 7`.
A command that is interrupted (Ctrl-C) or told to end (SIGTERM: `kill`,
`docker stop`, a cancelled job) stops the processes it started, ends its run
`failed` and exits with status 130
([a collection that ends early](../../developer/runbooks/standard-collection.md#a-collection-that-ends-early)).

On both streams the lines of a worker follow a line `==> <worker name> <==`.
The run stores the same text in `run.stdout` and `run.stderr`; the collection
guide describes the
[output of the workers](../collector-guide.md#output-and-gpu-checks).

Every collect command is stored as one row of the table `invocation` of the
PerfDB: its command line, its complete plan, the runtime image identifier
(`image`), and the
Git commit of the SimOpus that ran it (`source_revision`). Each of its runs
names it in `run.invocation_id`. The command checks the GPUs with `rocm-smi`
before the first Collection of a run and after every Collection, and stores
every check as a row of the table `run_gpu_check`; a Collection that launches
its rank group once per group of run points is checked after every launch.
The collection guide
describes the [GPU checks](../collector-guide.md#output-and-gpu-checks). What
each worker process of a run executes is a row of the table `run_worker`.

A job file that holds an unknown key is refused with the path of the key.

The operator starts the container, and `HIP_VISIBLE_DEVICES` selects its GPUs by
index. The Collector [resolves checkpoints](collect-jobs.md#checkpoint-resolution)
before execution. Only a task that loads trained weights can trigger a Hub
download. A dry run, tokenizer or configuration lookup stays local.

A prediction reads the `completed` runs its recipe names; see
[from collection to prediction](../collector-guide.md#from-collection-to-prediction).

### Collection through a Collection Daemon

Where `SIMOPUS_COLLECTION_SOCKET` names the socket of a
[Collection Daemon](../../../.github/scripts/collection/README.md#collecting-through-simopus-collector---run)
and the Daemon's client, `collection-daemon`, is on the search path,
`collector --run` gives its collection to the Daemon. The Daemon collects the job
on the sites it schedules, in place of this machine. The command waits, leaves the
result in the PerfDB directory and ends with the exit status of the client. The
directory holds a PerfDB without runs, or no PerfDB: the result takes its place.
The command then takes `--config` or `--plan`, and the PerfDB directory from
`--perfdb-dir` or `SIMOPUS_PERFDB_DIR`; the client refuses every other option. A
dry run and `--help` are answered on this machine.
Without the variable, and when no Daemon answers, the command collects on this
machine.

### Dry run

`simopus collector --run ... --dry-run` does what a collection does before it
registers its first run, and stops. It takes a job or a complete plan with the
options of a collection. It loads the job, observes the platform, plans the
job or reads the plan, routes the work to Collections and assesses the
collection in the current container, with the actual HIP-visible devices.

A dry run registers no run and stores no row, writes nothing in the scratch
and cache directories, starts no target and loads no model weights. Its report is
its only output on standard output; with `--write-plan` it also prints
`plan written: <file>` on standard error, and that file is the only file
SimOpus writes. The software that observes the GPUs for the assessment writes
small files of its own, as in a collection; the collection runbook lists them
under [scratch and cache directories](../../developer/runbooks/standard-collection.md#scratch-and-cache-directories).
A dry run only reads the PerfDB. Run it in the collector container that will
run the collection, with the same mounts and devices.

| Exit status | Assessment |
| --- | --- |
| 0 | `no_known_blocker`: the assessed conditions show no blocker |
| 1 | `blocked`: a collection would stop before it registers its first run. Also a job or plan that is not valid or is refused |
| 2 | `incomplete`: some requirements cannot be assessed; a collection reports them and continues. Also a job checked where no GPU is visible, and a command line that cannot be read |

The report has one assessment per part of the plan, which is one run of a
collection: a model, or the operations that belong to no model. Each lists
the Collections the work is
routed to with their run points, the findings, the devices a run point
occupies and the known allocations per device and stage.
[Collection feasibility](api.md#collection-feasibility) describes its contents
and limits: neither a lower-bound estimate nor a version string proves that
loading or graph capture will work.

On a machine that shows no GPU, such as a CPU checkout, a dry run of a job
checks what it can and exits 2:

```text
The job is valid as far as it was checked.
[not checked] no GPU is visible: kernel sources, the run points of grids, launch parameters against the Collections, weights, devices and memory were not checked
```

It checks the format of the job, its models against the support registry, the
Collections named under `collections`. With a PerfDB
(`--perfdb-dir` or `SIMOPUS_PERFDB_DIR`) it also checks the `op` entries as
planning does; when the command names none it prints a second `[not checked]`
line and does not fail. A `--perfdb-dir` or a `SIMOPUS_PERFDB_DIR` that does
not name a directory holding `perfdb.sqlite` (a missing or empty directory,
or the file itself) is refused, also in a dry run, and `--write-plan` is
refused there. The dry run of a complete plan is not reduced where no GPU is
visible: it needs the PerfDB and is assessed as in the container, and the
missing collection runtime or GPU is a blocker (exit 1). A machine where a
GPU is visible and SGLang is not installed as a Python distribution is not a
CPU machine: the command refuses with the reason; install SGLang or give its
exact build with `--framework-build BUILD`.

### Plan generation

A job is planned when it runs: the CollectPlan of each model is derived
through UMD for the observed GPU and framework release. `--write-plan FILE`
writes the [complete plan](collect-jobs.md#complete-plan) of a job, and
`--plan FILE` collects it. To derive the CollectPlan of a model without a GPU,
call the SDK:

```python
from simopus.sdk import generate_collect_plan, write_collect_plan

plan = generate_collect_plan(
    "mi350x_sglang_framework", version="0.5.22",
    models=["deepseek-ai/DeepSeek-R1"],
    scan_grid={"B": [1], "S": [128], "G": [128], "tp": [1], "ep": [1]},
)
write_collect_plan(plan, "results/collect-plan")
```

This derives the bounded R1 workload used in the collection guide and writes
`collect_plan.json`, `collect_plan.yaml` and
`collect_plan_summary.md`. `scan_grid` takes the planner's own axis names; the
[SDK reference](api.md#collection-planning) describes them. Planning needs
no GPU or container. It needs a PerfDB, which supplies the operations and
kernel sources: `SIMOPUS_PERFDB_DIR` names its directory. The result is a
CollectPlan, the content of one run of a
complete plan: collect it through the [SDK](api.md#gpu-collection).

### Recorded software versions

A collection run records the software stack it measures. It names the serving
framework and its installed build, and it detects the versions of ROCm, the
AMD driver, PyTorch, AITER, hipBLASLt, RCCL and Composable Kernel.
`--operator-library rocm=7.2.0` supplies the version of ROCm. Accepted library
names are `rocm`, `amd_driver`, `pytorch`, `aiter`, `hipblaslt`, `rccl`
and `composable_kernel`. A worker probes each component without an explicit
version. The
settings of a kernel source are the table `kernel_source`, which a row selects
by its `kernel_source`. The specification of a worker
(`run_worker.spec`) holds the variables the collection added to its
environment (`environment`, `source_environment`); the environment the worker
inherited is not recorded. A model whose server keeps a library on that a
kernel source turns off is collected as it is served: the attention modules
of Kimi-K3 run with `SGLANG_USE_AITER=1` under the kernel source `triton`,
and `environment` holds the variable.

A job is planned for the release of the build on the executing host. By
default the Collector reads the installed framework distribution. A source
installation without distribution metadata needs `--framework-build BUILD`;
without it the command is refused where a GPU is visible
(`a <gpu> GPU is visible but sglang is not`).

### `collector --list`

`simopus collector --list` prints the support registry: one row per model and
GPU, with the family of the model, the framework releases collection planning
accepts for them and whether the model description declares a latency
composition. `collector --run` plans a model entry for the observed GPU and
framework release only when the registry lists them for that model, and
refuses the job otherwise. A registration supplies no measurements and makes
no workload supported; see
[registration, data and support](../README.md#select-a-supported-configuration).
With `--model`, the command prints the description or the operation trace of
that model, or fetches its configuration. It needs no GPU.

```bash
simopus collector --list
simopus collector --list --model moonshotai/Kimi-K3 --view description
simopus collector --list --model deepseek-ai/DeepSeek-R1 --view trace \
  --batch 64 --isl 1024 --prefix-len 1024 --tp 4 --ep 2
simopus collector --list --model ID --fetch --revision REVISION
```

| Option | Use |
| --- | --- |
| `--model ID` | Model ID: print its description or its trace, or fetch its configuration, instead of the registry. `--view` and `--fetch` need it |
| `--view VIEW` | What to print of `--model`: `description` (default) prints the model description as JSON, `trace` the operations at one runtime point |
| `--backend NAME` | Backend name recorded in the description and the trace; default `sglang` |
| `--batch`, `--tp`, `--ep` | The runtime point of `--view trace`: requests of a forward, tensor-parallel ranks and expert-parallel size; default 1 each |
| `--isl`, `--prefix-len` | Its token lengths: tokens the prefill forward adds to a request that has no tokens in the KV cache, and tokens of a request in the KV cache before the decode forward; default 128 each |
| `--format FORMAT` | Output format of the registry and of `trace` on standard output: `md` (default) or `json` |
| `--out FILE` | Write the description or the trace to FILE and print its path. A trace file is Markdown when FILE ends in `.md`, otherwise JSON |
| `--fetch` | Download the model configuration from Hugging Face into the directory of `--cache-dir`, unless the directory already holds that revision, instead of inspecting, and print its path. `--force` downloads it again |
| `--allow-download` | When the configuration is not found locally, let a description or a trace download it, or reuse the copy of `--revision` that the directory of `--cache-dir` holds; without the option they are offline and do not read that directory |
| `--revision REVISION`, `--cache-dir DIR` | The revision (default `main`) of a download and the directory that keeps it (default `~/.cache/simopus/model_configs`) |

## Serving simulation

### `simulator --run`

Run a simulated SGLang server with one workload:

```bash
simopus simulator --run --server-config /inputs/server.yaml \
  --workload-config /inputs/workload.yaml --out /runs/my-workload
```

The server configuration, a YAML or JSON file, holds the SGLang server arguments
(`server_args`), the SGLang Simulator settings (`simulation`) and, optionally, the
environment variables the server process starts with (`env`), a mapping of names to
strings; the variables the command sets for the run take precedence over them. The
workload configuration is a `fixed_length` workload, which SimOpus sends itself, or a
native AgentX Harness configuration. Source and wheel installations use the same entry.
The command needs Linux.

| Option of `simulator --run` | Use |
| --- | --- |
| `--server-config FILE`, `--workload-config FILE` | Run one server and workload pair |
| `--recipe FILE` | Run a [grid of simulations](#simulator-recipe-grids) in place of the file pair |
| `--out DIR` | New directory for the run or grid |
| `--dry-run` | With `--recipe`, preview the cases in place of writing to `--out` |
| `--perfdb-dir DIR` | The PerfDB directory the server reads; default `SIMOPUS_PERFDB_DIR` |
| `--client-python PATH` | Interpreter of the AgentX Harness, for a Harness workload; default `agentx/venv/bin/python` in the work directory ([`SIMOPUS_WORK_DIR`](../../developer/reference/environment-variables.md#directories)) when that file exists, otherwise the one running `simopus` |

The run starts the server on its own loopback socket, waits until it answers, runs the
workload and stops the server. See the [installed command](../sglang-simulator-cli.md)
for the image, mounts and outputs. A successful run prints the path of its `run.json` as
JSON. A failure prints the error and the output directory to standard error and exits
1; a failure while the server and the workload run ends with the last lines of
`server.log` or `client.log`, or says that the log is unavailable. The excerpt is
context, not a diagnosis; the complete logs remain in the output directory.

#### Simulator recipe grids

A YAML or JSON recipe contains the usual server and workload mappings under
`server` and `workload`. Use `{param: name}` anywhere in either mapping to
insert a value from `grid`. A name can supply several fields. For example,
keep the server settings for a deployment and vary the workload as follows.

```yaml
# Include the full server mapping under server in the same file.
workload:
  fixed_length:
    isl: {param: isl}
    osl: 128
    concurrency: {param: concurrency}
grid:
  - isl: {start: 512, stop: 2049, step: 512}
  - concurrency: [1, 4, 8]
```

This gives 12 runs, with concurrency varying fastest. Each group in the
`grid` list combines with every row of the other groups. Within one group,
columns have equal length and advance together. For instance, put
`tp: [2, 4]` and `concurrency: [1, 8]` in the same group to run only TP2
at concurrency 1 and TP4 at concurrency 8. Bind `tp` to the matching fields
in the server. See the complete [Fixed](../../../.github/config/simulator/fixed.yaml)
and [AgentX](../../../.github/config/simulator/agentx.yaml) recipes.

Columns take nonempty lists or integer ranges with an exclusive `stop` and
an optional nonzero `step` (default 1). A list can itself be a column value,
such as a graph batch list. A `null` choice omits the corresponding mapping
key. Other literal lists and nulls retain their native meaning. The grid allows
at most 10,000 distinct combinations.

For tuned deployments, give each parameter row a name. Each selected row
overrides individual `base` parameters. A list such as graph capture sizes is
one value. Omit `select` to use all variants in declaration order. The
example below runs concurrency 4 before concurrency 1 for each input length.

```yaml
grid:
  - isl: [512, 1024]
  - base: {tp: 2}
    select: [tp2_c4, tp2_c1]
    variants:
      tp2_c1: {concurrency: 1}
      tp2_c4: {concurrency: 4}
```

Use a keyed `per_case` table for measurements. The [Fixed example](../../../.github/config/simulator/fixed.yaml)
uses `rows: [isl, osl, prefix_len]` and `columns: [tp, concurrency]`.
Each `data` row starts with its three coordinates, followed by one measurement
per pair in `header`. Lookup uses the actual parameters, independent of the
selection order. Missing or duplicate coordinates fail before launch. Keep
the measurement table specific to the model, runtime and sampling settings
that produced it. Changing these settings requires matching measurements.

A grid of linked columns alone also accepts positional `per_case` lists,
one value per combination in expansion order. Named variants require keyed
tables so that selecting a subset cannot shift measurements to another case.

Run `simopus simulator --run --recipe study.yaml --dry-run` to check the grid,
server inputs and fixed-length fields and print case IDs and parameters.
This needs no PerfDB. The AgentX Harness validates its native workloads at
execution. Use `--out /runs/study` in place of `--dry-run` to start a fresh
server for each case in sequence. Relative paths resolve from the recipe
directory. Each `case-000001`-style directory holds its resolved inputs, logs,
results and manifest. The first failure stops the grid and identifies the case.
Completed runs remain available. After all cases succeed, the top-level
`run.json` maps the parameters to the individual manifests.

## SQLite performance data

`simopus collector --run` is the only command that adds performance data to a
PerfDB: collection runs with their rows and calibration entries. To read the
data, query the file with any SQLite client, as
[inspect the result](../collector-guide.md#5-inspect-the-result) shows, or
open it through the [PerfDB API](api.md#perfdb).

A PerfDB
file holds what the workers of its runs were given to execute and what they
wrote and the output of their GPU checks; the working files of the scratch
directory remain local.

### `perfdb --list`

`simopus perfdb --list` displays one row per run, including running and failed runs.
An explicit `--perfdb-dir DIR` takes precedence. When omitted, the command reads
from `SIMOPUS_PERFDB_DIR`.
The columns are `run_id`, `status` and `models`, followed by GPU, framework and
build, ROCm version, UTC start time, duration in seconds and `ops`.
`ops` lists the operations the run stored measurements for, once each in
alphabetical order. `models` are the model the run belongs to and the models that
have a layer-overhead calibration of the run. A dash marks missing values,
including a run with no measurements in `ops`. A recipe names a completed run by
the minute of its start time.

Runs appear oldest first by end time, or by start time while running. Ties use
`run_id`. Use `--tail` for the latest ten runs, `--tail N` for a specific count,
and `--detail` to show each run's timestamps, software stack and row count one field per line.

```bash
simopus perfdb --list
simopus perfdb --list --tail 1 --detail
```

### `perfdb --init`

`simopus perfdb --init` writes a new PerfDB file that holds no performance data.
With `--force` it is a destructive operation: the new file replaces the PerfDB
that the directory holds. It is not a step of collection or prediction, and it
is not a troubleshooting measure. Read this section to the end before running it.

- **What is lost.** With `--force` the new file replaces `DIR/perfdb.sqlite`.
  Everything the replaced file held is gone: its runs with their rows, what
  their workers were given to execute and what they wrote, their GPU checks,
  the collect commands with their complete plans, its
  calibration entries, including parameters that were supplied rather than
  collected, and the hardware descriptions, operations and dispatch rows added
  to it later. Run ids start again at 1. The scratch directory is left as it
  is. It holds nothing a run stored, only the
  [working files](../collector-guide.md#run-files) the tasks and the workers of
  the replaced runs left there. A run of the new file gets the id of a
  replaced run, and a collection refuses the `run-<run_id>/` directory that
  the replaced run left, because its workers would use the caches there:
  delete a scratch directory that was kept from the replaced
  file. A cache directory in `DIR`, `DIR/cache/` after collections in the
  SimOpus image, is left as it is too; later collections use it again.
- **It cannot be undone.** SimOpus keeps no copy of the replaced file and has
  no command that restores it.
- **Back up first.** While no collection is writing the file, copy
  `DIR/perfdb.sqlite` to another place. A file that is put back from such a
  copy numbers its next runs from the highest id it holds, so the ids of the
  runs that were made after the copy come again: delete the `run-<run_id>/`
  directories of those runs from a scratch directory that was kept, as after
  `--force`.
- **It is not a troubleshooting measure.** Initialization repairs nothing. A
  failed collection, a missing row, a prediction without data, a file refused
  for its schema version and a directory without `perfdb.sqlite` each have
  their own cause, and initializing leaves that cause in place.
  [Troubleshooting](../troubleshooting.md) lists the failures and what to do.

| Action | Input and result |
| --- | --- |
| `--init` | Write a new `perfdb.sqlite` into `--perfdb-dir DIR`, which is required; print its path |
| `--force` | Replace a `perfdb.sqlite` that is already there; see above |

```bash
simopus perfdb --init --perfdb-dir /data/new-perfdb
```

On a GPU host the command runs in a container of the SimOpus image, with the
new host directory mounted: see
[initialize the PerfDB](../../../docker/README.md#initialize-the-perfdb).

The tables are created from the schema of this SimOpus. The initialization
data of the package, `sdk/perfdb/schema/initial_data.sql`, is then loaded in
one transaction: the hardware description of every GPU SimOpus describes and
the operation registry with its dispatch rows. Nothing else is read: not a
`perfdb.sqlite` that is already there, not another file of `DIR` and not
`SIMOPUS_PERFDB_DIR`. The directory is
created when needed.

`--init` exits 1 and changes nothing when `DIR/perfdb.sqlite` exists, whatever
the file holds. `--force` removes this refusal: the file is replaced without
being read, and everything it held is discarded.

`init_perfdb(directory, *, force=False)` is the SDK form.
