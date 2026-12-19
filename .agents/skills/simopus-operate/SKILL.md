---
name: simopus-operate
description: Run SimOpus as a user. Covers setup, performance estimation, serving simulation, memory budgets, reading results, collecting and inspecting PerfDB data, and validating results. Use for any task that predicts, simulates or collects data, or validates results.
---

# Skill: SimOpus operator lens

Use this skill to choose and complete a usage task. Read its linked walkthrough
before execution; it owns the complete inputs, preparation and expected output.
Use [Develop](../simopus-develop/SKILL.md) for code changes and
[Silicon ops](../simopus-silicon-ops/SKILL.md) for remote or shared-host work.

## Choose a workflow

| Goal | Start here | GPU needed locally? |
| --- | --- | --- |
| First CLI estimation or direct Python call | [Estimate performance](#estimate-performance) | No |
| Run supplied Fixed or AgentX serving workloads | [Serving simulation](#serving-simulation) | No |
| Author server settings and a native Harness workload | [Authored server and workload](#authored-server-and-workload) | No |
| Estimate model storage and KV capacity | [Resource and memory budgets](#resource-and-memory-budgets) | No |
| Read metrics, compare configurations or draw a Pareto plot | [Read results](#read-results-and-handle-missing-costs) | No |
| Investigate missing costs and collect the required work | [Collect measurements](#collect-measurements) | Yes for collection; no for CPU model inspection |
| Validate accuracy or calibrate memory | [Validation](#validation) | Depends on the claim |

## Prepare the environment

- **Estimation and serving simulation:** use the SimOpus image on a Linux CPU host, from
  [Estimator setup](../../../docs/user/built-in-estimator-setup.md) or
  [Simulator setup](../../../docs/user/sglang-simulator-setup.md). Prepare measured
  PerfDB data separately, through collection or an official data release when available,
  and mount its directory at `/perfdb`. The image's initialized seed contains no runs.
  A mounted checkout does not update installed code.
- **Estimation commands below:** run in the setup guide's container, from the
  checkout mounted at `/workspace`. The image reads `/perfdb`. An explicit
  `--perfdb-dir` overrides `SIMOPUS_PERFDB_DIR`.
  CLI PerfDB options name the directory holding `perfdb.sqlite`; `open_runs` accepts the
  directory or SQLite filename. Use a writable result location.
- **Serving commands:** follow the host/container boundary of the selected
  walkthrough. Persist results with its output mount. Simulator RAM/disk budgets
  are not general Built-in Estimator minimums. AgentX replay needs its dataset
  and client cache; authored workloads may need tokenizer/configuration downloads.
- **Collection:** use the same [SimOpus image](../../../docker/README.md)
  on a Linux AMD GPU host. It holds the framework and SimOpus; do not install them
  on the host as an alternative collection procedure.
- **Development installs:** follow [Contributing](../../../CONTRIBUTING.md#set-up).
  Ordinary users do not need development checks before running an example.

Choose the model, GPU, framework release, precision, placement and execution
profile from the relevant support matrix. Registration, available measurements
and maintained support are [separate](../../../docs/user/README.md#select-a-supported-configuration).

## Estimate performance

Start with [First Kimi-K3 estimation](../../../docs/examples/estimator/first-prediction/README.md).
It shows all workload inputs and both public interfaces:

```bash
simopus estimator --run --recipe docs/examples/estimator/first-prediction/recipe.yaml --perfdb-dir "<path of perfDB>" --output results/examples/first-prediction
python docs/examples/estimator/first-prediction/run.py --perfdb-dir "<path of perfDB>" --run-id <run_id>
```

Replace the path and run ID with those of your database; inside the setup container,
the path is `/perfdb`. Set recipe `perfdb.collected_at` to its matching completed
collections. The recipe command saves a release and prints its directory and `summary.csv`.
The Python example opens the selected runs, builds the model and passes explicit
runtime values through `simopus.sdk`; it prints metrics without saving a release.
Read the program before changing its model or runtime inputs. A case ID selects
a subset of a recipe; it is not an input to core model-cost logic.

| Change or inspect | Walkthrough |
| --- | --- |
| Batch and input/output lengths | [Batch and length](../../../docs/examples/estimator/batch-and-length/README.md) |
| One forward versus prefill, decode sequence or static E2E | [Static scopes](../../../docs/examples/estimator/static-modes/README.md) |
| Independent prefill/decode pools and placement | [PD placement](../../../docs/examples/estimator/pd-placement/README.md) |
| Prefix reuse and chunking | [Prefix and chunking](../../../docs/examples/estimator/prefix-and-chunking/README.md) |
| Batch scan and throughput trade-off | [Estimator Pareto plot](../../../docs/examples/estimator/pareto-scan/README.md) |
| AIPerf-compatible export | [Saved-result export](../../../docs/examples/estimator/export-results/README.md) |

The [Estimator guide](../../../docs/user/built-in-estimator-guide.md) and
[API reference](../../../docs/user/reference/api.md#estimator) own runtime fields.
Prefill and decode select execution modes separately. A fixed-history decode
forward differs from a decode-sequence average; output length includes the first
token. Context/storage advisories do not establish data coverage or deployment
feasibility. Keep reported means distinct from serving percentiles.

## Serving simulation

The SGLang Simulator runs native scheduling and cache behavior on a virtual
clock; the SDK supplies costs. Choose a supplied comparison or authored workload.
Client concurrency, server admission, modeled TP and physical CPU workers are
different inputs.

### Fixed and AgentX replay

Follow [First fixed-length simulation](../../../docs/examples/simulator/first-simulation/README.md)
for a complete host command, persistent output mount and result interpretation.
Inside the prepared image, one interface runs both, here with
`docs/examples/simulator/` mounted as the working directory:

```bash
simopus simulator --run --server-config first-simulation/server-tp2.json \
  --workload-config first-simulation/fixed-length.yaml --out fixed
simopus simulator --run --server-config agentx-replay/agentx-server-tp2.json \
  --workload-config agentx-replay/agentx.json --out agentx
```

Use a fresh mounted output location: `--run` refuses an existing output directory.
A fixed-length workload keeps its raw-token requests, prefix preparation and formal
request waves. The AgentX workload replays 3,600 virtual seconds and needs the cache
directory that holds its dataset and client caches mounted; a 30-second phase, with `unsafe_override`, is a startup
exercise. Given
acceptance assumptions remain conditions of the result, not measured hardware behavior.

Use [Fixed comparisons](../../../docs/examples/simulator/fixed-comparison/README.md),
the [five-point Pareto exercise](../../../docs/examples/simulator/pareto-scan/README.md)
and [AgentX replay](../../../docs/examples/simulator/agentx-replay/README.md) for the
complete procedures. The [command reference](../../../docs/user/sglang-simulator-cli.md)
owns cache preparation and output locations;
[Simulator setup](../../../docs/user/sglang-simulator-setup.md) lists the memory and
disk a simulation needs.

### Authored server and workload

`simopus simulator --run` runs a server configuration with a workload configuration
of your own; [`simulator --run`](../../../docs/user/reference/cli.md#simulator---run)
in the CLI reference says what the two files hold.

No case registration is needed. Keep server settings in the server configuration
and load generation in the native AgentX Harness configuration. Harness is the
AIPerf-derived client and retains the `aiperf` namespace; it is not a second
independent client product. Change one input at a time when studying its effect.

- Client concurrency, rate, token distributions, phases and replay timestamps
  belong to the workload. Reuse Harness's generators and timers.
- Server admission, cache and chunking belong to `server_args`. Modeled parallel
  sizes belong to `simulation.scheduler`, not duplicated in `server_args`.
- Model revision, PerfDB and execution profiles must match the selected costs.
  A new collection alone does not supply an offline fitted decode profile.
- `--out` must not exist. The server and a fixed-length workload run under the
  interpreter that runs `simopus`; a Harness workload runs under `--client-python`,
  by default the Harness interpreter of the image.

Inspect `run.json`, resolved workload settings and original Harness exports. A
failing child ends the run and retains logs; do not add a new workload schema,
compatibility registry or launcher around it.

## Resource and memory budgets

Use the [Kimi-K3 memory-budget example](../../../docs/examples/estimator/memory-budget/README.md):

```bash
python docs/examples/estimator/memory-budget/run.py
```

This CPU calculation loads no model weights, runs no GPU work and reads no
PerfDB. The example declares placement, capacity, cache format, state slots and
runtime allowances. Read `status` first, then `max_cache_tokens` and
`limiting_ranks`; an over-budget zero is not usable capacity. These are analytical
budgets, not measured allocations or OOM guarantees. Do not infer state capacity
from client concurrency or invent an allowance for an unsupported layout.

The [resource API](../../../docs/user/reference/api.md#model-storage-and-kv-budgets)
owns calls; the [resource reference](../../../docs/developer/reference/resource-budget.md)
owns supported scope and optional measured parameters. GPU memory calibration
is a separate [validation task](#validation).

## Read results and handle missing costs

1. Read [prediction results](../../../docs/examples/estimator/read-results/README.md) or
   [Simulator results](../../../docs/user/results.md#read-an-sglang-simulator-run).
   Report units, token/GPU denominators, request population and time boundary.
   Simulator virtual time differs from host elapsed time.
2. Inspect `has_substitutions`, `substitutions`, lookup resolutions and detailed
   query evidence. An exact shape match may still substitute another realization;
   extrapolation is outside the measured range. Sequence evidence may sample steps.
3. Use [database modes](../../../docs/user/reference/api.md#database-modes-and-fallback-diagnostics)
   to compare SILICON, HYBRID and SOL. A mode permits a lookup policy; it does not
   label every component's actual source or make every unsupported point runnable.
   Missing data, unsupported implementation and invalid input are distinct failures;
   see [Unsupported inputs](../../../docs/examples/estimator/unsupported-inputs/README.md).
4. For missing measurements, inspect the failing operation, shape, source, phase
   and execution mode. Follow [CollectPlan requirements](../../../docs/examples/collector/missing-data/README.md),
   then [collect the Kimi workload](../../../docs/examples/collector/kimi-k3-tp8/README.md).
   Collection executes its complete selected work; there is no missing-only diff
   or resume command.
5. After collection completes, select the new run explicitly with `open_runs`
   or add its printed UTC minute to `perfdb.collected_at`. Keep the GPU and
   framework release consistent; a new run does not inherit old calibration.
   [From collection to prediction](../../../docs/user/collector-guide.md#from-collection-to-prediction)
   describes how a recipe reads the added run.

Use the [deployment study](../../../docs/examples/simulator/deployment-study/README.md)
to interpret a serving trade-off. Plotting uses saved results and the example's
optional host plotting environment; it is not a new measurement. The
[results guide](../../../docs/user/results.md) owns shared interpretation limits.

## Collect measurements

Follow the [collection guide](../../../docs/user/collector-guide.md#first-collection)
and run inside the collector container with the selected GPUs visible and an
existing writable PerfDB mounted. The image page owns preparation for a new
host directory. Collection never creates a database. A dry run never downloads weights.

```bash
simopus collector --list
simopus collector --run --config <job> --perfdb-dir <perfdb-dir> --dry-run
simopus collector --run --config <job> --perfdb-dir <perfdb-dir>
```

`--dry-run` makes the collection's assessment and stops before registering a run.
Exit 0 means no known blocker, 1 a blocker/refusal, and 2 an incomplete assessment
or invalid command line. A CPU-only dry run checks less than one in the target
container. Neither reserves devices or proves GPU execution. Known blockers stop
collection; unknown requirements remain visible while collection continues.

### Jobs and complete plans

The [job reference](../../../docs/user/reference/collect-jobs.md) owns grids,
overrides, model checkpoints, parallel workers and complete plans. Jobs name work;
the container supplies the visible GPUs and installed software versions. Declare
an exact source build or operator library version on the executing host with
`--framework-build` or `--operator-library`. Authored grids add
no default points. Rank parallelism differs from independent collection workers.
Only tasks that read trained weights can fetch a missing checkpoint. Keep
configuration and tokenizer inputs local. See [checkpoint resolution](../../../docs/user/reference/collect-jobs.md#checkpoint-resolution).

To retain and repeat a complete plan in the matching collector environment:

```bash
simopus collector --run --config <job> --perfdb-dir <perfdb-dir> --dry-run --write-plan <plan-file>
simopus collector --run --plan <plan-file> --perfdb-dir <perfdb-dir>
```

A complete plan fixes the work and its launch parameters. `--plan` accepts
`--dry-run` and the local execution options in the job reference. The current
GPU and framework release must match the plan. Every collect command creates a new
invocation and new runs for its selected model or model-free work. Nothing is
compared, resumed or deleted. A failure stops later work; fix its cause and
collect again. Predictions read no rows of failed runs.

The
[runbook](../../../docs/developer/runbooks/dashboard-collections.md)
says what the collections behind the Dashboard curves cover and how a recipe or a
simulation reads them, lists the parts of the DeepSeek-V4.1-Flash plan, and names the
calibration entries that no collection writes.

### Inspect the data

```bash
simopus perfdb --list --perfdb-dir <perfdb-dir>
```

Keep the printed run IDs and start times: a recipe names a run by the minute it
started (`collected_at`). `run`, `invocation`,
`run_worker`, `run_gpu_check` and `collection_<row>` hold the stored facts;
`open_runs` reads selected completed runs. Each Collection defines its statistic.
Check row counts and logs. A completed run can hold fewer rows than its plan
describes when the stack could not execute some inputs. Timing warnings describe
the rows the run stored. GPU checks record observations and do not stop work
on a busy GPU.

The [inspection procedure](../../../docs/user/collector-guide.md#what-a-run-stores)
and [runbook](../../../docs/developer/runbooks/standard-collection.md) own queries,
interrupt behavior and the
[scratch and cache directories](../../../docs/developer/runbooks/standard-collection.md#scratch-and-cache-directories).
Do not edit rows with a SQLite client. End a collection with Ctrl-C or `kill`
(SIGTERM), which
[stop what it started](../../../docs/developer/runbooks/standard-collection.md#a-collection-that-ends-early);
`kill -9` leaves the run `running` and the cleanup to the workers. Run files are
in the scratch directory,
which is inside the container in the image: mount a host directory at
`/work/scratch` to keep them while investigating, and remove only the ended
run's files when no longer needed. The cache directory, `cache/` in the mounted
PerfDB directory, keeps the device code and the SGLang kernels a collection
compiled for later ones; every run builds its other caches again. Collect
experiments into a separate owned PerfDB.

## Validation

| Task | Procedure |
| --- | --- |
| Compare changed predictions with real measurements | [Metric definitions and diagnosis](../../../docs/developer/reference/simulation-metrics.md), [accuracy rules](../../../docs/developer/design-rules.md#accuracy-changes-and-generalization) |
| Review Simulator numerical behavior | [Simulator maintenance](../../../docs/developer/runbooks/simulator-maintenance.md) |
| Measure and validate memory parameters | [Optional measured reserve](../../../docs/developer/reference/resource-budget.md#optional-measured-runtime-reserve), [memory calibration checks](../../../docs/developer/runbooks/native-measurement.md#memory-calibration-acceptance) |

Match workload, realization, metrics and comparison scope before calculating
error. Shared cost changes need the complete affected maintained-model/consumer
comparison, including regressions and unmeasured cases. CPU repeatability does
not establish hardware accuracy. Retain raw, calibrated and adjusted costs
separately; same-sample agreement is not held-out validation.

Runtime records stay
outside Git except approved published data. Finish with input identities,
output locations, actual execution scope, unresolved limits and any
owned-resource cleanup.
