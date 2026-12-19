# Collector development constraints

Read this before changing code under `src/simopus/sdk/collector/`. The
[collector architecture](architecture/collector.md) explains the entities and the
flow; this page states the rules a change must keep. The
[DeepSeek V4.1 Flash collection](architecture/collector-v41.md) and the
[measurement reference](reference/collector-measurements.md) show the rules
applied.

## Two layers

The decision layer is one collection adapter class (`CollectionAdapter`) per
model, plus the model-free `generic` adapter, under `adapters/`. The
implementation layer is the tasks (`tasks/`), timers (`timers/`), locators and
in-process delivery (`attach/`), the session (`session.py`) and the shared parts
of reduction (`reduce.py`); see [layers](architecture/collector.md#layers).

- The implementation layer names no model and no operation. What to build and
  which code locations matter come from the Collection the task is declared in.
- A collection adapter chooses among the mechanisms. It may hold a small amount of code that
  only its model needs: `build_config`, `after_load`, the mapping from work items
  to run-point inputs (`inputs`, `run_points`), the settings every worker of a
  run of its model holds (`run_environment`), edge predicates, capture
  functions, request builders, server layouts (`ServerTask.layout`: the parallel
  layout a server needs for its run points) and the reduction of each Collection.
- Builders and fixtures under `sglang/` construct the SGLang target of a run
  point. A fixture that serves several models asks the collection adapter for what differs; the
  dummy-weight runner fixture does so through `RunnerDecisions` in
  `sglang/attention/mla_module_bench.py`.
- Every model of the support registry has exactly one collection adapter class, also when the
  generic collection adapter supplies all of its operations. Two classes with one name or one
  model are rejected when the catalog loads.
- Collection adapter modules import on CPU. The catalog is read by `list_collections()`,
  by planning, by a dry run and by the `sitecustomize.py` of a profiled server.
  Import `torch` and `sglang` inside functions, and name builders, fixtures,
  requirement and check functions as `"package.module:function"` strings.

## A Collection

A Collection is one way of collecting. A runtime instance is one collection adapter with one of
its Collections, so it holds one model, one task and one timer.

| Part | Meaning |
| --- | --- |
| `ops` | Operations it supplies (registry names of the operation registry) |
| `task` | How the target is started, driven and stopped, with its launch parameters |
| `timer` | How time is recorded; its `clock` is recorded with every sample |
| `regions` | The region table: a name, a start edge and an end edge each |
| `observations` | CPU-side facts read at one edge each |
| `passes` | The pass sequence: label, warmups, repetitions, window, the regions the pass marks, whether it observes, and the rounds a reduction groups the repetitions into |
| `schedule` | Optional: adjusts a pass for one run point |
| `points` | Optional: returns the run points of a companion operation from the plan |
| `graphs` | Where the target captures and replays graphs; required by the `graph_event` clock |
| `reduce` | Reduces what the Collection collected to the rows it stores. A Collection without it cannot be collected |

`check_collection` runs before anything starts and raises `CollectionError` for the
first inconsistency. A change must keep these true:

- a Collection has at least one region; region names and pass labels are unique;
  a pass names only existing regions;
- an operation is listed once per Collection and supplied by one Collection per collection adapter;
  a region's `op` is one of the Collection's operations;
- the timer's marker can mark the locator kind of every region edge
  (`Timer.locators`);
- the task can reach the locator kind of every region edge and of every
  observation (`Task.reachable`);
- an observation is located at a `Method` or `GraphNode` location, and its task
  delivers into the process where the located code runs (`same_process`,
  `rank_entry` or `worker_entry`): a server task records no observation;
- the task offers one delivery mechanism of every group the timer needs
  (`Timer.needs`, `Task.deliveries`).

`list_collections()` returns the catalog. A collected operation
(`OpSpec.collected`) must be supplied by a Collection.

## Attachment

Attachment has three parts. Keep them independent.

| Part | Owner | Rule |
| --- | --- | --- |
| Delivery | The task | Carries markers and observations into the process where the located code runs. Install it before the target builds or captures anything: a mark that belongs inside a graph must exist when the graph is captured |
| Locators | `attach/locators.py` | Name a code location without saying what happens there. An edge is the entry or exit of a location; a predicate (`when`) narrows it to the calls it accepts |
| Markers | The timer | What is left at an edge. A marker does not know how the target is started or where its edges are |

- A `Method` edge marks only while the delivery is armed and the current pass
  marks the region. A `GraphNode` edge marks whenever its method runs during
  graph capture.
- Exit hooks run whether the located call returns or raises, so begin and end
  marks stay paired. An edge that finds no partner is not an error of the
  target; it is counted and recorded as a fact. An end edge without a start edge
  is `unpaired_end`. A start edge still open when the marker is flushed between
  timed intervals is dropped, so it cannot pair with a later interval, and is
  `unpaired_start`.
- The `profiler` timer marks `ModulePath` and `Method` edges inside the processes
  of a server with `torch.profiler` spans. They mark every forward of the server,
  whatever the pass; a profile records the spans of the forwards it holds. An end
  edge closes the span of its occurrence once the GPU has reached it; an end edge
  whose occurrence is not open closes nothing and records no fact.
- Resolve marks outside timed intervals. The `cuda_event` and `graph_event`
  markers read elapsed time in `flush()`; the Engine worker flushes after each
  step, outside its forwards.
- A capture function runs inside the measured call. Read host values only;
  never read a device tensor there.
- The `rocprof` timer numbers its marker kernels by the position of a region in
  the table: append new regions. Such a Collection needs at least one region the
  task marks outside a graph.
- Use `Marked` for code no import path can name, for example a class a factory
  returns. The builder or fixture that creates it calls `context.marker` itself.

## Measurement lifecycle

Every Collection follows one lifecycle, driven by the session (`execute_unit`).

1. **Prepare** on CPU: `task.prepare(context, points)` checks what can be
   checked without a GPU, for example a missing checkpoint.
2. **Start**: `task.start(context)` starts the target with the delivery in place.
3. **Execute** the pass sequence over the run points. Warmups are untimed and
   leave no record. Each timed repetition yields one sample per marked region
   occurrence.
4. **Take**: every batch of records goes through `timer.finish()` and is kept
   in memory until the run points are executed.
5. **Stop**: `stop()` always runs. Records that only exist once the target has
   stopped are taken then.
6. **Reduce**: `collection.reduce(collected)` returns a `Reduction`. The session
   stores its rows with `store.insert`, all or none, and then its calibration
   entries with `store.put_calibration`.

A dry run ends before step 1 of this list: it routes and assesses the work,
registers no run and stores no row
([dry run](architecture/collector.md#dry-run)).

- Untimed work stays outside regions: `Prepared.setup`, `Prepared.before_each`,
  state restore between Engine repetitions, prefix prefill.
- A Collection that asks for a CUDA graph times the replay. A capture that fails
  raises; eager execution is never timed in its place.
- A run point the stack cannot execute raises `UnsupportedSiliconCase` from the
  builder. The task records the fact `unsupported` for it, takes no sample and
  continues; a reduction returns no row for such a point.
- Any other failure ends the run `failed`. The process that failed stores
  nothing; rows another worker or an earlier Collection of the same run stored
  stay in the failed run, which predictions never read. Every collection is a new run; nothing is resumed.
- A task stops what it started, also when it is interrupted: a collection
  that ends early leaves no process on a GPU
  ([ending early](architecture/collector.md#ending-early)). Start a process as
  a process group of its own (`start_new_session=True`), stop it with
  `simopus.utils.processes.stop`, and let it write to the streams of its
  context (`CollectionContext.streams()`): the session finds a process that a
  killed worker left by those streams.
- Records cross a process boundary as JSON-lines files (`dump_records`,
  `load_records`) in the working directory of the launch or of the Engine. A
  rank writes a `.done` file when it has finished all of its work, and the
  task fails when one is missing. An Engine rank writes it per pass and only
  when the pass ended without an error. The files stay when the launch has
  ended or the Engine has stopped
  ([working files](architecture/collector.md#working-files)).
- The Engine is built once when the task of its Collection starts and serves
  every run point. Its session
  restores the state the measured forwards start from before every warmup and
  repetition, through the scheduler's own calls. A native collective that fails
  on one attention-DP peer cannot be recovered: the Engine is retired.

## Reduction and storage

A run stores what the reductions of its Collections return: row objects of the
PerfDB row classes and calibration entries. Records are not stored. See
[what a run stores](architecture/collector.md#what-a-run-stores) and the
[row classes](architecture/perfdb.md#row-classes).

Rules for a reduction (`Collection.reduce`, a function from `Collected` to
`Reduction`):

- It lives in the collection adapter module that declares the Collection, or in a module the
  collection adapter classes of a model family share. `reduce.py` holds only what every
  reduction shares.
- It decides the statistic of a row. State it in its docstring
  and in the [measurement reference](reference/collector-measurements.md).
  Include every observed sample belonging to that statistic and preserve a
  recorded zero. Use timing variation for diagnostics, and keep missing
  observations visible in the run's output.
- Build the row of an operation's point with
  `collected.row(op, identity, latency_ms=...)`, so a stored row and the plan
  shape it came from use the same field names. The identity holds the plan
  fields and, for an operation measured per kernel library, `kernel_source`. A
  row whose identity is observed, not planned, is built from its row class
  directly, with the contract prediction queries with, as the DeepSeek V4.1
  Flash `dspark_segments` reduction does.
- Store only what the Collection varies or a prediction keys on. What one start of
  the target fixes is a run-level column, what the model determines is not stored, and a
  field a point did not record is the text `unrecorded`
  ([column rules](architecture/perfdb.md#decide-which-columns-a-row-stores)).
- Return no row for a run point with the fact `unsupported`.
- Raise `ReductionError`, naming the run point and the region, for records
  that cannot be reduced. Do not return a partial or a guessed row: the rows of
  a reduction are stored all or none.
- Read another Collection's rows only through `collected.earlier(RowClass)`,
  which returns the rows of that class the run holds already: those the
  Collections executed before it in the same `collect` call stored.
- Return parameters a prediction reads as calibration entries in
  `Reduction.calibration`, named with `calibration_name`. Do not open the PerfDB
  from a reduction.
- `Pass.rounds` only groups repetitions for a reduction; it must not change
  what executes.
- The only processing before the reduction is extracting a trace into records.
  No trace file is stored: the files stay in the working directory of their
  task.

## Source and input identity

A run records what it measured. The stack with the installed framework build,
the image and the source revision are observations and are not compared with
expected values.

| Recorded | Where | Source |
| --- | --- | --- |
| GPU | `run.gpu` | The collect configuration; `simopus collector --run` observes it from the visible devices |
| What a worker process executes | Its row of `run_worker`: `spec` holds the collection adapter, the Collection, the run points, the options and the environment the collection adds. The name of the worker is on the line above what it wrote, in `run.stdout` and `run.stderr` | The work unit the session gave the worker |
| Requested inputs | The key columns of the rows | The plan work item |
| Observed values | What the reduction returns from them, for example the run-level columns of a `dspark_segments` run | Observations, builder facts, timer facts |
| Software stack | The `stack` row the run references | `probe_stack`, in the process that executes the unit |
| Framework and its installed build | `stack.framework`, `stack.framework_build` | The backend of the configuration, and the declared `framework_build` or the installed distribution; without a build the unit does not start |
| Model the run belongs to | `run_model.model_path` | The model of the plan |
| Settings of a kernel source | The `kernel_source` row a row names, and `source_environment` in the `run_worker` row of a worker bound to the source | The PerfDB registry |
| Command line, complete plan, image, source revision | The `invocation` row the run references: `command`, `plan`, `image`, `source_revision` | `simopus collector --run` |
| GPU checks before the first Collection of the run and after each Collection, or after each group of run points for a Collection whose task starts its target once per group | The `run_gpu_check` rows of the run | `simopus collector --run` |
| Output of the worker processes and of the targets they start | `run.stdout`, `run.stderr` | The session: for a unit in a worker process, and for the rank group or the server that the task of a unit in the calling process starts |

- Keep requested inputs separate from observed state. A run point holds what
  was asked for; batch, prefix, mode and graph use of a call are facts.
- A CollectPlan names no GPU and no framework version: the run records the GPU
  of the configuration and the installed framework build.
- Launch parameters come from the job (`checkpoint`, `timeout`,
  `server_arguments`, `engine_arguments`, `acceptance_law`) as collection
  options: read an optional one from `CollectionContext.options` and a required
  one through `CollectionContext.option()`; the model directory is
  the option `checkpoint`.
  Do not read a checkpoint path or server arguments from an environment variable.

## Add a Collection or a collection adapter

1. Decide the task and the timer from what has to be reached and marked. Check
   the [delivery](architecture/collector.md#delivery) and
   [marker](architecture/collector.md#markers) tables.
2. For a simple or torchrun task, write a builder that returns a `Prepared`
   target for one run point, and a fixture when something is built once for all
   run points of the Collection.
3. Declare the `Collection` in the model's collection adapter module. For a new
   model, implement the adapter by subclassing `CollectionAdapter`, with `name` and `model`.
   Export it in the module's `ADAPTERS`
   and list the module in `_MODULES` of `adapters/catalog.py`.
4. Override `inputs` or `run_points` when a work item does not map to one run
   point with the item's shape.
5. Give the Collection a row class when no existing one fits
   ([add a row class](architecture/perfdb.md#add-a-row-class)), write the
   reduction and name it as the Collection's `reduce`.
6. Assess a job that reaches the Collection with `simopus collector --run --config
   JOB --dry-run`, then collect a
   bounded job on an owned GPU allocation and inspect its rows; see
   [standard collection](runbooks/standard-collection.md#inspect-a-run).

## Costs and validation

Prediction uses registered family preparation and the common executor for
numeric and structured results. Module or region sums are not whole-forward
costs unless their boundaries cover the full forward without overlap.
Interpolate only inside the admitted measured brackets; unsupported layouts
remain errors. See the [native segment costs](reference/native-segment-costs.md),
the [prepared native segment API](reference/native-segment-prepared.md) and the
[maintenance procedures](runbooks/README.md).
