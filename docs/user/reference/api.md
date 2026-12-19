# Python API reference

Import application interfaces from `simopus.sdk`, not from implementation
module paths. Estimation and PerfDB reads
run on CPU; collection runs in the [SimOpus image](../../../docker/README.md).
Complete workflows are in the guides below.

## Common workflows

| Task | Interface | Guide |
| --- | --- | --- |
| Estimate a model forward or static workload | [Estimator](#estimator) | [Use the Built-in Estimator](../built-in-estimator-guide.md#use-the-python-api) |
| Estimate model storage and KV capacity | [Resource APIs](#model-storage-and-kv-budgets) | [Memory-budget example](../../examples/estimator/memory-budget/README.md) |
| Plan and collect GPU work | [Collector](#collector) | [Collect measurements](../collector-guide.md) |
| Open or inspect measured costs | [PerfDB](#perfdb) | [PerfDB directory](../built-in-estimator-setup.md#perfdb-directory) |
| Read costs and query evidence | [Result types](#prediction-result-types) | [Read results](../results.md) |
| Integrate a serving simulator | [SGLang Simulator provider](#sglang-simulator-provider) | [Provider contract](../../developer/reference/sglang-simulator-provider.md) |

## Estimator

### Latency prediction

Open the runs that hold the measurements, build a model, then choose the work
to estimate. The model ID, GPU, framework version, precision and execution
profile must fit the [supported configuration](../built-in-estimator-support.md).
Where calibration binds a model revision, pass that revision to the builder.

| Entry point | Inputs | Returns |
| --- | --- | --- |
| `build_umd_static_model(database, hf_id, revision=...)` | Open database, full model ID and optional revision pin | `UMDStaticModel` |
| `model.estimate_prefill_ms(...)` | `batch_size`, `isl` and placement | Prefill cost in ms |
| `model.estimate_decode_forward_ms(...)` | `batch_size`, `prefix_len` and placement | One decode-forward cost in ms |
| `model.estimate_decode_sequence_ms(...)` | `batch_size`, `isl`, `osl` and placement | Decode-sequence cost in ms |
| `backend.run_static(model, mode=..., runtime=...)` | Model, static mode and `StaticRuntimeConfig` | `StaticRunSummary` |
| `backend.run_static_disagg(prefill_model, decode_model, runtime=...)` | Two models and `DisaggRuntimeConfig` | `DisaggStaticRunSummary` |

After [setup](../built-in-estimator-setup.md), this example estimates one decode forward for
GLM-5.2-MXFP4 on MI355X / SGLang 0.5.16. It needs a PerfDB directory that holds a
completed collection run of that model on that GPU and SGLang release; replace 72
with the `run_id` of the run. The modeled GPU is not needed locally:

```python
from simopus.sdk import build_umd_static_model, open_runs

# Replace 72 with a completed GLM-5.2-MXFP4 / MI355X / SGLang 0.5.16 run in your PerfDB.
database = open_runs([72], perfdb_dir="<path of perfDB>")
model = build_umd_static_model(database, "amd/GLM-5.2-MXFP4")
latency_ms = model.estimate_decode_forward_ms(
    batch_size=1, prefix_len=512, tp_size=4, moe_ep_size=1
)
print(latency_ms)
```

`batch_size` must be a positive integer; decode `prefix_len`, the tokens of
each request in the KV cache before the forward, must be a nonnegative
integer. Invalid values raise `ValueError`. A single forward has
no output-length argument and does not average a decode sequence. See
[the PerfDB class](#perfdb-class) to find the runs of a PerfDB and to choose
the data directory.

### Runtime configuration and results

| Static mode | Work included | Main result |
| --- | --- | --- |
| `static_prefill` | Prefill and the first-token boundary | `ttft_ms` |
| `static_decode` | Decode forwards as history grows | Mean `tpot_ms`; prefill excluded |
| `static_e2e` | Prefill and decode | `ttft_ms`, `tpot_ms` and throughput |

Reuse `database` and `model` from the preceding example:

```python
from simopus.sdk import SglangRocmBackend, StaticRuntimeConfig

runtime = StaticRuntimeConfig(
    isl=512, osl=16, batch_size=1, tp_size=4, moe_ep_size=1,
    prefill_exec_mode="eager", decode_exec_mode="cuda_graph",
)
backend = SglangRocmBackend(database)
summary = backend.run_static(model, mode="static_decode", runtime=runtime)
print(summary.tpot_ms, summary.tokens_per_s_per_gpu)
```

`run_static_disagg` models independent prefill/decode pools and rate-matches
their capacities; it does not execute a request scheduler.
[Fixed PD TTFT parameters](#fixed-pd-ttft-parameters) that a run the
prediction reads holds for the model set its reported mean TTFT.
Use the [R1 placement example](../../examples/estimator/pd-placement/README.md) for a
recipe with matching data and model revisions.

| Input group | `StaticRuntimeConfig` | `DisaggRuntimeConfig` |
| --- | --- | --- |
| Lengths | `isl`, `osl` | `isl`, `osl` |
| Batch and placement | `batch_size`, `tp_size`, `pp_size`, `attention_dp_size`, `moe_tp_size`, `moe_ep_size` | Independent `prefill_` and `decode_` batch, TP, PP, attention-DP, MoE TP/EP and `num_workers` fields |
| Phase modes | `prefill_exec_mode="eager"`, `decode_exec_mode="cuda_graph"` | Same independent phase fields |
| Precision | `attn_dtype`, `kv_cache_dtype` | Same fields |
| Prefill work | `prefix_len`, `chunked_prefill_size`, `max_prefill_tokens`, `prefill_max_requests` | `chunked_prefill_size` within the supported PD path |
| Decode progress | `mean_acceptance`, the tokens a request accepts per decode step on average, from 1 to 6: required for a DeepSeek V4.1 model, which is built with `native_segment_assets`, and refused for every other model | Not available |
| Assumptions | `prefill_latency_factor`, `decode_latency_factor`, optional `moe_distribution` | Same factors plus rate-matching, TTFT and KV-transfer inputs |
| Resolved placement | `runtime.resolved_layout()` | `runtime.resolved_prefill_layout()`, `runtime.resolved_decode_layout()` |

The two phase fields select measurements by mode; see
[phase execution modes](#phase-execution-modes).

Omitted precision fields resolve from the model configuration, then from the
defaults of the model family: `bfloat16` attention and an `fp8` KV cache unless
the family overrides them.
Placement methods return `SglangParallelLayout`; attention and MoE groups share
devices. GPU normalization counts that world once, including attention-DP and
PP. `resolve_sglang_moe_tp_size` exposes the same
[placement rules](../../developer/reference/api.md#resolved-parallel-placement).

See [summary fields and limits](#static-and-pd-summaries) to interpret the result.

### Phase execution modes

Static and PD estimation default to eager prefill and CUDA-graph decode. Set
`prefill_exec_mode` and `decode_exec_mode` independently in a runtime
record; a recipe lists them in its search space. A mode selects the
measurements and calibration of that mode. It does not model first capture
time or choose captured batch buckets, and a Graph default does not supply
Graph measurements.

| Lookup | When the requested mode has no measurements |
| --- | --- |
| Attention | The call raises `ExecutionModeMismatchError`. Collect the requested mode on the same GPU and framework version and read that run as well, or select the available mode explicitly |
| GEMM | A `cuda_graph` query may use historical rows without a recorded mode as an eager approximation. Query evidence records requested `cuda_graph` and resolved `eager` |
| Fused MoE | Historical rows without a recorded mode remain readable. Query evidence keeps the resolved mode null |

`summary.csv` reports the GEMM and fused-MoE cases in `substitutions`, with
`has_substitutions=True`. These substitutions do not establish
eager or Graph performance. Rows with a recorded matching mode take precedence;
explicitly eager-only data is not substituted for Graph.

A forward call on a model, such as `estimate_decode_forward_ms`, takes one `exec_mode`.
A call that names none takes the mode of the model for both phases: the default of its
family, or the `simopus.exec_mode` of its configuration in the families that read that
key. Where the runs
hold GEMM or fused-MoE rows and each records its mode, a call on a model whose graph
names no mode for a GEMM node or its routed-MoE node takes the default of its phase
instead: eager for a prefill forward, CUDA graph for a decode forward or sequence. A
ragged prefill with an execution profile then takes the mode of its profile. Static and
PD estimation do not use this default. The
[PerfDB design](../../developer/architecture/perfdb.md#rows-without-a-recorded-execution-mode)
owns the conditions and the rows such a call reads. Inspect
[query evidence](#predictionresult) for the mode a component used.

The deprecated shared `exec_mode` override, one mode for both phases, cannot
be combined with the phase fields; see its
[compatibility rules](../../developer/reference/api.md#runtime-configuration-compatibility).

### Prediction recipes and saved results

| Call | Returns |
| --- | --- |
| `load_benchmark_recipe(path)` | `BenchmarkRecipe` |
| `expand_recipe(recipe)` | `ExpandedCaseSet`, containing the expanded cases |
| `build_prediction_release(...)` | Path of the result directory; see the required inputs below |
| `load_prediction_release(release_dir)` | `(manifest, recipe, cases, points)`: `PredictionRunManifest`, `BenchmarkRecipe`, `ExpandedCaseSet` and a tuple of `PerformancePoint` |
| `export_aiperf(release_dir, output_dir)` | Path of the AIPerf export directory |

Creating a result release takes these required arguments:

```python
build_prediction_release(
    recipe_path, perfdb_dir, output_root,
    release_id=release_id, created_at=created_at,
    simopus_commit=source_commit, perfdb_commit=data_commit,
)
```

`created_at` is an ISO 8601 UTC timestamp. Pass `None` for a commit that is unknown.
Keep the returned directory together when loading or exporting it.

For model-work inspection:

| Call | Returns |
| --- | --- |
| `build_model_description(hf_id, ...)` | `ModelDescription` |
| `write_model_description(model_desc, path)` | Path of the written model description |
| `resolve_op_trace(model_desc, runtime_point)` | `OpTrace` for the supplied runtime point |
| `write_op_trace(trace, out_path)` | Path of the written trace |
| `op_trace_to_markdown(trace)` | Markdown string |
| `render_support_matrix()` | Markdown string of registered support |

See the [recipe workflow](../built-in-estimator-guide.md#use-the-cli),
[saved-result example](../../examples/estimator/export-results/README.md) and
[persisted schemas](../../developer/reference/schemas.md#benchmark-recipe-and-expanded-cases)
for full inputs and file formats. The [CLI reference](cli.md#recipe-prediction)
owns the command options and the recipe's `model_config` selection.

### Model storage and KV budgets

These analytical APIs need a model configuration and declared capacity, not
PerfDB. A result is a budget under the declared capacity and allowances. It is
not a measured allocation and does not guarantee that a deployment avoids
out-of-memory failures. The automatic warning of `simopus estimator --run` and
of the SDK backend is a storage lower bound with no runtime reserve; the
absence of a warning is not a feasibility result.

| Interface | Purpose |
| --- | --- |
| `ResourceTopology(tp_size=..., ep_size=..., pp_size=...)` | Declare placement; rank count is TP times PP |
| `ResourceBuildOptions(...)` | Declare family state slots, cache layout, request limits and SWA capacity |
| `build_model_resources(model_id, topology=..., kv_cache_dtype=..., kv_page_size=..., options=...)` | Build decoder storage and cache inventory (`ModelResources`) |
| `MemoryBudgetPolicy(mem_fraction_static=..., runtime=...)`, `RuntimeMemoryPolicy(...)` | Declare the static memory fraction and runtime allowance |
| `estimate_memory_budget(resources, device_capacity_bytes=..., policy=...)` | Return a `MemoryBudgetEstimate` with `status`, page-aligned `max_cache_tokens` and `limiting_ranks` |

Read `status` before using the capacity result. Some families require explicit
state or layout inputs. Start with the [Kimi-K3 budget example](../../examples/estimator/memory-budget/README.md);
the [resource reference](../../developer/reference/resource-budget.md) defines
the remaining options, formulas and calibration.

## Collector

Use the [container workflow](../collector-guide.md) to run jobs from the CLI.
The Python API works in the same SimOpus image and uses a CollectPlan to
describe the measurements.

| Task | Read |
| --- | --- |
| Execute a saved plan | [GPU collection](#gpu-collection) |
| Choose work and execution settings | [Collection configuration](#collection-configuration) |
| Build or inspect a plan | [Collection planning](#collection-planning) |
| Inspect requirements without collecting | [Collection feasibility](#collection-feasibility) |
| Manage run ownership, workers or callbacks | [Advanced collection control](#advanced-collection-control) |

### GPU collection

In the matching ROCm/framework environment, with a saved `collect_plan.json`
and the directory of an existing PerfDB:

Before starting Python, run `export SIMOPUS_PERFDB_DIR=/data/collection-perfdb`
so plan loading and collection use the same operation registry.

```python
from simopus.sdk import CollectConfig, collect_measurements, load_collect_plan

plan = load_collect_plan("collect_plan.json")
results = collect_measurements(CollectConfig(
    gpu="mi355x",
    perfdb_dir="/data/collection-perfdb",
    collect_plan=plan,
))
for result in results:
    print(result.run_id, result.collection_adapter, result.collection,
          result.status, result.rows)
```

| Interface | Inputs | Returns |
| --- | --- | --- |
| `CollectConfig(...)` | Target GPU, writable PerfDB directory and work | Collection configuration |
| `collect_measurements(config)` | Collection configuration | One `CollectResult` per Collection that receives work; a Collection that launches its rank group once per group of run points has one per launch |

The example creates one run and collects all its work into the existing
PerfDB; it does not resume a run. The run records its GPU and installed framework
build. Work for one model belongs to that model, including its `generic`
Collections; model-free operation work belongs to none.

Each `CollectResult` names the `database`, `run_id`, `collection_adapter`,
`collection`, `status` and stored `rows`. The run ends `completed` when every
Collection completes and `failed` otherwise. A missing PerfDB raises
`PerfDBLocationError`. A scratch directory in which the place of the directory
of the new run, `run-<run_id>/`, is taken raises `CollectArgumentError`, and
the run ends `failed`. Usually an earlier run of that id left its directory
there, a run of another PerfDB or one that this PerfDB no longer holds. The
failed run keeps its id, so the next run has the next id and meets the
directory of that one. While no collection uses the scratch directory, remove
what the message names and the `run-<run_id>/` directories of the other
earlier runs, or empty it; or name another scratch directory. Then collect
again.

The call follows the process's visible-device settings. It does not assess
requirements or check the GPUs; use [assessment](#collection-feasibility) to
inspect requirements. For a separate process per Collection and recorded
GPU observations, see [advanced control](#advanced-collection-control).

When the stack cannot execute a point (`UnsupportedSiliconCase`), `simple`
and `torchrun` tasks emit an `unsupported` fact, store no row for that point
and continue. The fact itself is not stored. A reduction that cannot reduce
its records raises `ReductionError` (`simopus.sdk.collector.reduce`) and
fails the run. Optional GPU dependencies load only for the Collection being
executed. See [collection results](../collector-guide.md#what-a-run-stores)
and [from collection to prediction](../collector-guide.md#from-collection-to-prediction).

### Collection configuration

`CollectConfig` selects the work, destination and execution settings:

| Field | Meaning |
| --- | --- |
| `collect_plan` | Required work: a CollectPlan for one model or for model-free operations |
| `gpu`, `perfdb_dir` | Required GPU name and writable directory holding `perfdb.sqlite` |
| `backend` | Default and only supported value: `sglang` |
| `framework_build` | Exact build of the framework on this host. Defaults to the installed distribution version |
| `operator_libs` | Mapping of library names to version strings, such as `{"rocm": "7.2.0"}`. The measurement process detects every omitted library |
| `collection_adapter`, `collections` | Restrict the plan to one collection adapter and selected Collections; excluded work need not be supplied |
| `options` | Task launch parameters such as `checkpoint`, `server_arguments`, `engine` and `timeout`. For attention module ModelRunners, `dist_init_attempts` sets the maximum number of rendezvous attempts (default 12) |
| `environment` | Variables added to child processes |
| `limit` | Maximum run points per Collection; default `None` keeps all points |
| `parallel_workers`, `parallel_gpus` | Spread independent points over workers. Logical devices default to 0, 1, … in worker order. With one worker, `parallel_gpus=(3,)` selects visible device 3 |
| `worker_stagger_sec` | Seconds between initial worker launches on parallel devices. Default 2, or set to 0 for an immediate start |

`parallel_gpus` must contain at least `parallel_workers` devices when
provided. The GPU name is lower-cased before registration. A worker's
`options` and added `environment` are stored in `run_worker.spec`: give no
credentials there. Credentials needed by a child belong in the calling
process's inherited environment, which is not stored by this mechanism.

Caller-owned runs and explicit shards use additional fields described under
[advanced control](#advanced-collection-control).

### Collection planning

| Interface | Inputs | Returns |
| --- | --- | --- |
| `generate_collect_plan(capability_key, version=..., models=..., scan_grid=..., model_scan_grids=...)` | Capability, exact release, models and optional shared or model-specific grids | `CollectPlan` |
| `operation_collect_plan(operations)` | `{operation: [shape, ...]}` in the operation's plan fields | Model-free `CollectPlan` |
| `merge_collect_plans(plans)` | Sequence of plans | One plan with each operation, kernel source and normalized shape identity once |
| `load_collect_plan(path, *, text=None)` | File path and optional text already read by the caller | Loaded plan |
| `write_collect_plan(plan, out_dir)` | Plan and destination directory | Paths of the written files |
| `plan_work(config)` | Collection configuration | `WorkUnit` list: a collection adapter, Collection and run points per unit |

Planning reads the operation registry and the dispatch rows of the PerfDB the
process names: its active PerfDB, or the one of `SIMOPUS_PERFDB_DIR`. In a
process that names none, `generate_collect_plan`, `operation_collect_plan` and
`load_collect_plan` raise `PerfDBLocationError`. The
[PerfDB design](../../developer/architecture/perfdb.md#operation-registry-and-dispatch)
describes the registry.

`plan_work` routes shapes that name `model_path` to that model's collection
adapter. Other work goes to `generic` when supplied there, otherwise to the
one plan model whose collection adapter supplies it.

It raises `CollectArgumentError` for no work, an empty selection, a missing
reduction, work reaching several model adapters, or non-finite numbers in
options or run points. `CollectionError` reports unsupplied work or an
inconsistent Collection declaration.

<details>
<summary>Model and operation grids</summary>

`generate_collect_plan(..., phases=("prefill",))` selects prefill;
`phases=("decode",)` selects decode. The default expands both. For PD pools,
generate one plan per phase with that pool's grid, then use
`merge_collect_plans`.

| Axis of `scan_grid` or a grid in `model_scan_grids` | Meaning |
| --- | --- |
| `B` | Requests in a forward |
| `E`, `P` | New prefill tokens per request, and tokens already in its KV cache |
| `S` | Total tokens per request, in place of `E` |
| `G` | Tokens per request in the KV cache before a decode forward |
| `target_attention_variant` | DeepSeek V4.1 Flash DSpark decode only. Select `candidate_unfiltered`, `candidate_filtered` or both for each `G`. Omit it to derive one graph per prefix |
| `tp`, `attention_dp_size`, `ep` | Tensor-parallel size of the attention, its data-parallel copies, and the expert-parallel size of the MoE on their `tp × attention_dp_size` ranks |
| `exec_mode`, `kv_cache_dtype` | Execution mode and cache format |

A supplied grid expands only the product of its axes. It adds no points or
family defaults: omitted `P` is 0, omitted `tp`, `attention_dp_size` or `ep` is
1, and a phase whose required axis is missing is refused. `ep` divides
`tp × attention_dp_size` and the expert count, and a model whose operations do
not describe attention data parallelism takes `attention_dp_size` 1, as the
[model grid](collect-jobs.md#model-grid) of a collect job does.
`model_scan_grids` maps model IDs to axes that override or extend `scan_grid`
for that model. A model with neither grid uses its family's default plan.

For model-free work:

```python
from simopus.sdk import operation_collect_plan

plan = operation_collect_plan(
    {"gemm": [{"m": 128, "n": 4096, "k": 4096, "quant": "bfloat16"}]},
)
```

Without `exec_mode`, a shape is planned in all execution modes of its
operation. Without `kernel_source`, it is planned on all sources selected
by dispatch for the operation, quantization and execution mode. When requests or
merged plans overlap, each kernel source gets the first shape requested for that
identity. For example, a GEMM requested on both AITER and hipBLASLt and again on
AITER runs once on each library.
`operation_collect_plan` raises `KeyError` for an unregistered collected
operation, `ValueError` for a missing field or exceeded collector limit,
and `DispatchConfigError` (`simopus.sdk.perfdb.dispatch`) when no dispatch
row answers the shape.

</details>

### Collection feasibility

`assess_collection(config, node=..., environment=...)` returns a
`CollectAssessment` without loading weights, starting a target or storing
anything. It routes the work as collection would, just as the CLI's
[dry run](cli.md#dry-run) does.

| Status | Meaning |
| --- | --- |
| `blocked` | A known requirement is not met, such as a PerfDB with no description of the target GPU |
| `incomplete` | Some requirements, allocations or runtime behavior cannot be assessed |
| `no_known_blocker` | The assessed conditions show no blocker; this does not reserve devices or prove execution will succeed |

`report.collections` lists the routed Collections and their run points.
`report.to_dict()` also contains findings, observed resources and memory
lower bounds. GPU rows use the assigned workers and devices; host rows show
private-memory budgets. Unknown loading, workspace or Graph requirements
keep the report incomplete even when known tensors fit.

With no `node`, `observe_collection_node(environment=...)` observes effective
CPU/RAM limits and HIP-visible devices in a disposable HIP child process.
A supplied `NodeResources` holds `NodeDevice(name, total_bytes, free_bytes)`
records in process-visible order, not SMI order. `environment` supplies child
overrides without mutating the caller.
`assess_collection_environment(gpu=..., backend=..., perfdb_dir=..., node=...)`
assesses common node, framework, host-memory and output conditions only.
The [assessment reference](../../developer/reference/api.md#collection-assessment-details)
owns task requirements and memory arithmetic.

### Advanced collection control

<details>
<summary>Run ownership, worker isolation and callbacks</summary>

| Interface | Inputs and result |
| --- | --- |
| `collect(config, *, isolate=False, observer=None, on_run=None, invocation_id=None)` | Execute collection with explicit process and run handling; return `CollectResult` records |
| `start_invocation(perfdb_dir, command, plan=..., image=...)` | Store a command line, optional complete plan, image and detected SimOpus revision; return `invocation_id` |
| `add_run_gpu_check(run_id, check)` | Append a GPU observation to the active writable PerfDB; return nothing |
| `run_directory(run_id)` | Return `run-<run_id>` in the scratch directory (`SIMOPUS_SCRATCH_DIR`), for task working files |

**Run ownership.** By default a call creates and ends its own run.
`CollectConfig.run_id` instead names an already registered run: the caller
must end it, and results retain status `running`. An unregistered ID raises
`CollectArgumentError`. Model work binds an unbound run to its model before
measurement; a run of another model is refused.

Calls sharing a run append worker output, give each Collection execution its
own working directory and use distinct start positions for its rows.
`invocation_id` associates the run with a stored command. The CLI creates
one invocation per command and one `collect` call per run of its plan;
an SDK call with no `invocation_id` names none.

**Workers.** `collect_measurements` runs the session in the calling process.
Parallel shards and tasks that isolate kernel sources or run points use
child workers. `collect(config, isolate=True)` puts every other Collection
in its own worker too, releasing its GPU context when the worker ends.
Only a worker has a private temporary directory and the cache variables of
a collection, in the
[scratch and cache directories](../../developer/runbooks/standard-collection.md#scratch-and-cache-directories).
A Collection that executes in the calling process keeps the temporary
directory and the cache settings of that process, and so do the processes
its task starts. Processes that collect at the same time pass `isolate=True`,
as `simopus collector --run` does, so that their files stay apart.

`CollectConfig.shard_index=0` and `num_shards=1` keep every run point.
Otherwise a shard executes positions whose remainder modulo `num_shards`
equals `shard_index`. `num_shards` is a positive integer and `shard_index`
one of its shards, from 0 to `num_shards - 1`: any other value is a
`CollectArgumentError` when the configuration is built. The session sets
these fields for its parallel workers and source-isolated Collections.

**Callbacks and GPU observations.** A `RunObserver` receives
`started(run_id, unit)` before each Collection and `finishing(run_id, unit)`
after execution. `on_run` receives each result after its Collection ends.
A Collection with one result per launch is observed and reported once per
launch.
If an observer fails after a Collection failed, its error is logged and the
Collection's own error is raised. A failed Collection stops later ones and
ends an automatically managed run as `failed`.

Neither collection call checks GPUs itself. The CLI uses an observer with
`add_run_gpu_check`: `check` is a mapping with `command` (a list) and the
available `exit_status`, `num_gpus`, `gpus_idle`, `error` and `output` fields.
Inside an observer the active PerfDB is that of its `collect` call.

**Output.** A child worker's stdout and stderr are forwarded and stored in
the run; output written directly by a Collection in the calling process is
not stored. The output of task child processes, such as ranks or a server,
is stored and forwarded when the Collection ends. Engine scheduler
processes write directly to the caller's streams and are not captured this
way. A failed worker raises `RuntimeError` naming the worker and run. See
[stored output and interruptions](../../developer/runbooks/standard-collection.md#logs-and-run-files).

</details>

### Collection adapters, Collections and records

<details>
<summary>Inspect or extend the collection catalog</summary>

| Interface | Input and result |
| --- | --- |
| `list_collections()` | Return mappings with `collection_adapter`, `model`, `collection`, `ops`, `task`, `timer`, `clock`, `regions`, `passes` and `summary` |
| `all_collection_adapters()`, `get_collection_adapter(name)`, `collection_adapter_for_model(model)` | Return collection adapter classes; an unknown name or model raises `CollectionError` |
| `supplied_operations()` | Return `{operation: ["collection_adapter/collection", ...]}` |

| Type | Role |
| --- | --- |
| `CollectionAdapter` | One model's collection adapter: `name`, `model` and `collections`; `generic` supplies model-independent operations |
| `Collection` | Supplied operations, task, timer, regions, observations, passes and reduction into stored rows |
| `Region`, `Observation` | A named timing interval, and CPU-side facts read at an edge |
| `Pass` | `label`, `warmups`, `repetitions`, `window`, selected regions (`only`), whether it observes (`observe`), and reduction `rounds` |
| `RunPoint`, `Sample`, `KernelEvent`, `Fact`, `Records` | Inputs and records supplied to reduction; records are not stored, while a worker's run points are part of `run_worker.spec` |
| `CollectionError` | Inconsistent Collection declaration or unsupplied requested work |

The [collector architecture](../../developer/architecture/collector.md)
owns tasks, timers, locators and how to add a model or Collection.

</details>

## PerfDB

### PerfDB class

`open_runs(run_ids, *, perfdb_dir=..., database_mode=...)` opens the measured
costs of the completed collection runs it names and returns a `PerfDB`. The
runs must use the same GPU model, such as MI355X. When several runs measured
the same point, the one that ended last answers it. A collection prints its `run_id`, and
[`list_runs`](#sqlite-files) lists the runs of a PerfDB.

For reads, `perfdb_dir` accepts a directory containing `perfdb.sqlite` or the
SQLite file. Selection order is the explicit argument, then `SIMOPUS_PERFDB_DIR`.
Reading needs no GPU dependencies.

| Interface | Purpose |
| --- | --- |
| `open_runs(run_ids, ...)` | Open the runs that model and operation queries read. An id that is not a completed run raises `FileNotFoundError`; no id, or runs from different GPU models, raise `ValueError` |
| `database.run_ids`, `database.system`, `database.stack` | The runs a prediction reads, the one that ended first first, none in `SOL`; the GPU they ran on; the software stack of the run that ended last, with its `framework` and `framework_build` |
| `database.pd_ttft_fit(model_path)` | Return the fixed PD TTFT parameters stored for this model with one of the runs, or `None` |
| `operation.query(database)` | Return a `PerformanceResult` for that operation |
| `operation.estimate(database)` | Return the estimate of that operation from the hardware description, a `PerformanceResult` whose source is `sol`: the price of the work the operation states, or of its steps. An operation that states neither raises `PerfDataNotAvailableError` |
| `PerfMatrix(perfdb_dir).query_table(database, "gemm", kernel_source=...)` | Read the stored rows of one operation without interpolation, optionally filtering by kernel source. Rows are mappings under the plan field names |
| `PerfDB(system, *, backend, version, perfdb_dir=..., database_mode=...)` | The entry of the SGLang Simulator: open every completed run on the GPU `system` whose stack is `backend` at the framework release `version`, such as `0.5.22`. No such run raises `FileNotFoundError`, except with `database_mode="SOL"`, which [reads no run](#database-modes-and-fallback-diagnostics) and needs none |

Native V4.1 queries name no run: the `dspark_segments` rows of every opened run answer.
The [PerfDB design](../../developer/architecture/perfdb.md#what-a-prediction-reads)
defines which rows of the named runs answer and what a prediction reads of a
[native run](../../developer/architecture/perfdb.md#deepseek-v41-native-runs).

### SQLite files

Collection takes a writable **directory**. To list runs, pass a PerfDB
directory or name it in `SIMOPUS_PERFDB_DIR`.

| Interface | Input and result |
| --- | --- |
| `require_perfdb(directory)` | Return the existing file path or raise `PerfDBLocationError` |
| `list_runs(perfdb_dir=None, *, tail=None)` | Return run mappings in the order shown by [`perfdb --list`](cli.md#perfdb---list); a non-negative `tail` selects the latest runs |

```python
from simopus.sdk import list_runs

for run in list_runs("<path of perfDB>"):
    print(run["run_id"], run["status"], run["gpu"], run["started_at"], run["models"], run["rows"])
```

Each mapping contains `run_id`, `gpu`, `status`, `ops`, `models`, `rows`,
`started_at`, `ended_at` and individual software-stack fields. `ops` is the
sorted list of measured operations, empty for a run without measurements.
`models` includes the run's model and any models with layer-overhead
calibration in that run. Missing scalar values are `None`.

A recipe selects a completed run by the UTC minute of `started_at`:
`2026-11-22T20:11Z` for `2026-11-22T20:11:20.083579Z`.

<details>
<summary>Inspect or maintain a PerfDB file</summary>

Pass a SQLite **filename** to these inspection calls:

| Interface | Input and result |
| --- | --- |
| `describe_registry(path)` | Return the kernel sources, the operations with their plan fields and the dispatch rows of the file as plain data |
| `check_perfdb(path)` | Check the application ID, schema version, SQLite integrity and foreign keys, and the presence of a completed collection run; raise `PerfDBFileError` on failure or `PerfDBLocationError` for a path without a database file |

`init_perfdb(directory, *, force=False)` is the SDK form of
`simopus perfdb --init`; with `force=True` it is a destructive operation that
replaces the PerfDB of the directory. [`perfdb --init`](cli.md#perfdb---init) is its one description: what is
lost, why it cannot be undone and what to back up first.

The [store functions](../../developer/reference/api.md#store-functions)
register runs and store rows directly. Ordinary collection uses Collector.

</details>

### Fixed PD TTFT parameters

When a run the prediction reads has fixed parameters for the model, PD
estimation reports this mean TTFT:

```text
mean_ttft_ms = K + offset_ms + scale_ms * (A / 100 ms) ** exponent
```

`A` is the request-weighted mean prefill completion cost, estimated by grouping
the configured concurrency into prompt batches under the token budget. `K` is
the corresponding mean KV-transfer contribution; both are in milliseconds. This
is an empirical serving estimate, not a replay of the server's scheduler, and
it sets no limit on the real server's prefill requests. The formula replaces
the `disagg_ttft_merge_factor` multiplier and the prefill-queue adjustment,
which apply only when no parameters match. It changes the reported mean TTFT
(`ttft_merged_ms`) and derived E2E metrics, not phase costs, capacity
throughput, TPOT, static estimates, model forward costs or SGLang Simulator
calls. [Prefill cost and serving TTFT](../../developer/notes/prefill-ttft.md#with-fixed-parameters)
describes the batch approximation.

`PDTTFTFit` is a frozen record:

| Fields | Meaning |
| --- | --- |
| `model_path`, `run_id` | The model and the collection run whose measurements the parameters go with; both are required |
| `offset_ms`, `scale_ms`, `exponent` | The fixed parameters of the formula. Offset and scale are finite and nonnegative; the exponent is finite and positive |
| `created_at`, `provenance` | Optional UTC creation time and concise JSON source/domain information; storing a record supplies the current UTC time when creation time is omitted |

The PerfDB holds a parameter set as a calibration entry under the name
`pd_ttft/<run_id>/<model>`.
`put_pd_ttft_fit(fit)` stores a supplied
record in the writable PerfDB that is active; the run must be registered in
that PerfDB. A second set for the same model and run raises `PerfDBWriteError`;
there is no update or replacement operation. This API stores known constants: no API or
command derives them. Raw reference observations and logs do not belong in the
record. The [PerfDB design](../../developer/architecture/perfdb.md#fixed-pd-serving-ttft-parameters)
lists the storage calls.

Read the selected parameters through the database handle. Replace `57` with a
completed run in your database that holds parameters for this model:

```python
from simopus.sdk import open_runs

database = open_runs([57], perfdb_dir="<path of perfDB>")
fit = database.pd_ttft_fit("Qwen/Qwen3.5-397B-A17B")
print(fit)
```

Lookup asks the runs the handle reads, the run that ended last first, and
returns the first set stored for the model. Precision, TP/EP and batch size
do not select another parameter set. A missing record returns `None`.
Reopen an existing handle after a parameter set is stored,
just as after a collection run completes.

`provenance` records the reference domain of the parameters;
agreement with those references does not establish accuracy for other
deployments or workloads.

### Database modes and fallback diagnostics

Set `database_mode=DatabaseMode.SILICON`, `HYBRID` or `SOL` when opening data.
`SILICON` and `HYBRID` are query policies, not labels for an entire model's cost
source; in `SOL` no cost is measured.

| Mode | Missing-cost policy |
| --- | --- |
| `SILICON` | Required measured costs fail on strict lookup paths; documented row selection and empirical terms retain their own evidence |
| `HYBRID` | Permit implemented alternatives; some composite operations still require a measured primary |
| `SOL` | Read no run: no measured row, calibration entry or PD TTFT parameter. Every cost is the implemented analytical estimate from the hardware description, and an operation without one fails |

No mode makes every missing configuration runnable or reads a run the caller
did not name. Inspect [query evidence](#predictionresult) for actual
sources and substitutions. Unreadable tables use the operation's missing-table
policy; database-open, identity and row-validation errors still propagate.

Static/PD calls summarize ordinary fallback warnings; enable DEBUG for per-query
details. Direct operation queries retain individual warnings. The SGLang Simulator
launcher configures process-wide summaries through
`configure_process_fallback_summary()`. See
[diagnostic behavior](../../developer/architecture/sglang-simulator-integration.md#query-diagnostics).

## Prediction result types

### Static and PD summaries

| Result | Fields to read |
| --- | --- |
| `StaticRunSummary` | `ttft_ms`, mean `tpot_ms`, `decode_tokens`, `tokens_per_s`, `tokens_per_s_per_gpu`, `tokens_per_s_per_user`, `runtime`, `mode` |
| `DisaggStaticRunSummary` | `ttft_raw_ms` (unadjusted prefill plus KV transfer), `ttft_merged_ms` (reported TTFT, including a selected empirical fit), `tpot_ms`, rate-matched throughput and GPU allocation |

Use `summary.to_dict()` for JSON-ready metrics. These are modeled costs and
averages, not request percentiles.

<a id="osl1-and-throughput-denominators"></a>

Static decode uses `decode_tokens = max(osl - 1, 0)`. At OSL=1, its zero decode
metrics mean **not applicable**. Static and PD throughput use different token
conventions; see [metric definitions](../../developer/reference/simulation-metrics.md#built-in-estimator-metric-conventions)
before comparing them.

Context beyond the loaded model's `max_position_embeddings` emits a warning
and estimation continues. High-level static/PD calls also report supported
storage lower bounds against nominal HBM. Neither warning establishes serving
feasibility or data coverage; see [context bounds](../built-in-estimator-support.md#model-context-bounds)
and [resource limits](../../developer/reference/resource-budget.md#automatic-runtime-budget).

### PerformanceResult

A float-compatible cost in milliseconds with `.source`, `.latency_ms` and
optional `.energy_mj`. Mixed sources compose as `mixed`. Nonzero declarative
constants use `empirical` with `basis="constant"`; structural zero costs are
neutral. An exact constant is not a measured operator. A result of
`operation.estimate(database)` carries `.evidence`, the work or the steps it was
priced from and the terms of its price; every other result carries `None`.

### PredictionResult

| Numeric method | Structured method |
| --- | --- |
| `estimate_prefill_ms` | `estimate_prefill_result` |
| `estimate_decode_forward_ms` | `estimate_decode_forward_result` |
| `estimate_decode_sequence_ms` | `estimate_decode_sequence_result` |

Both forms use the same execution and return the same numerical latency.
With `model` from the first example:

```python
from pathlib import Path
from simopus.sdk import write_prediction_result

result = model.estimate_decode_forward_result(
    batch_size=1, prefix_len=512, tp_size=4, moe_ep_size=1
)
Path("results").mkdir(exist_ok=True)
write_prediction_result(result, "results/prediction-result.json")
print(result.latency_ms)
```

`result.nodes` links UMD node IDs to queries, interpolation, substitutions and
provenance. `read_prediction_result(path)` restores the saved record. Decode
sequences retain first/last step evidence by default; `evidence_policy="all"`
records every step.

Check `requested_key`, `resolved_key` and `substitutions`: an exact shape match
can still use a substituted precision, mode or head layout.
The evidence identifies the actual measurement, not validation of the requested
configuration. See [interpreting substitutions](../results.md#check-which-configuration-supplied-the-costs)
and the [result schema](../../developer/reference/schemas.md#predictionresult-v2).

## SGLang Simulator provider

The separately delivered adapter supplies already-scheduled forward work;
SimOpus returns its modeled latency in milliseconds.

| Interface | Work supplied by the caller |
| --- | --- |
| `model.estimate_extend_forward_ms(...)` | Uniform batch, new-token length, visible prefix and placement |
| `model.estimate_ragged_extend_forward_ms(...)` | Ordered `ExtendRequestShape` values, `EXTEND`/`MIXED` mode and exact `ExtendExecutionProfile` |
| `model.estimate_profiled_decode_forward_ms(...)`, `model.estimate_prepared_forward_ms(...)` | Ordered request work and the matching source/execution profile (`DecodeExecutionProfile` for decode) |
| `ServerPrompt(...).query(database)` | The model, how a prompt reaches the server (`sglang_chat` or `sglang_generate`), the prompts in handling at once and their length; the result is what the server needs before its scheduler has their requests ([lookup](../../developer/reference/api.md#the-cost-of-a-prompt)) |

The model is built once from its canonical ID; callers do not choose a family
per forward. `estimate_prefill_ms` is the zero-prefix uniform extend form.
Positive-prefix and ragged costs require their matching data and profiles;
changed request order, execution mode or runtime identity can invalidate a lookup.
Families without prefix support raise `prefix_prediction_not_supported`,
compatible with `NotImplementedError`.

Use the [provider contract](../../developer/reference/sglang-simulator-provider.md)
for request construction, exact failures and units, and
[initialization and records](../../developer/reference/sglang-simulator-provider.md#sdk-initialization-and-records)
for native segment assets. Runtime calls have no contract-version or reduction-policy
selector.

## Diagnostics

| Interface | Purpose |
| --- | --- |
| `inspect_mla_provenance` | Recheck the stored SGLang MLA module rows of a PerfDB against their lookup and return the report for the caller to format |
| `diagnose_fp8_block_gemm(m=..., n=..., k=...)` | Run and print a native GEMM diagnostic in its ROCm environment |

Set `SIMOPUS_ESTIMATOR_DECODE_TRACE=1` for detailed decode row-pick logging through logger
`simopus.sdk.log.diagnostics.decode_trace`. Use `PredictionResult.nodes` for
compact machine-readable attribution.

## Specialized interfaces and development

| Reference | Contents |
| --- | --- |
| [Specialized SDK contracts](../../developer/reference/api.md) | Recipe and release records, PerfDB store functions, UMD runtime binding, stack identity, collection tooling and the standalone DeepSeek V4.1 CPU APIs with explicit source, topology and execution domains; `run_static` prices a V4.1 model only when it is built with `native_segment_assets` |
| [V4.1 collection](../../developer/architecture/collector-v41.md) | DeepSeek V4.1 Flash Collections |
| [Resource reference](../../developer/reference/resource-budget.md) | Memory layouts, formulas, runtime parameters and calibration |
| [SDK extension guide](../../developer/sdk.md) | Add models, operations or adapters; preserve the public import boundary |
