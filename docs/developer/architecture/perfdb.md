# PerfDB architecture

The PerfDB is the one place where measurements taken on target hardware wait for
predictions. A **Collection** (one way a collection adapter measures something) stores rows in
it; a **Prediction** (the Built-in Estimator, the serving simulator, any code that
estimates from stored data) reads back the rows of the runs it names.
It is one SQLite file, `perfdb.sqlite`, reached through SQLAlchemy.

Read this page to design the storage of a new Collection, to read stored data from
a Prediction, or to change the schema. The
[schema reference](../reference/schemas.md#perfdb-sqlite-schema) lists every
table and column; `src/simopus/sdk/perfdb/schema/schema.sql` is the generated SQL.

## Ownership and data flow

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/simopus-perfdb-flow-dark.svg">
  <img alt="PerfDB ownership and data flow: a Collection reduces what it measured to rows and stores them in a run; predictions read the rows of the completed runs they name and return compatible costs with their source." src="../../assets/simopus-perfdb-flow.svg">
</picture>

| Component | Owns |
| --- | --- |
| Collector | Measuring, and the reduction of what a Collection measured to row objects and calibration entries |
| PerfDB | The schema, the engine of the process, runs, the views that store rows, and which rows of the named runs a prediction reads |
| Prediction | Which rows it needs, interpolation and extrapolation, fallback policy, how calibration is applied |

The PerfDB imports neither Collector execution nor Estimator implementations. The CLI
uses it through `simopus.sdk`.

```text
Collection.reduce(Collected)            Prediction
        |  Reduction(rows, calibration)       ^  dict rows under plan field names
        v                                     |
store.insert(rows)                      PerfDB.read_rows(op) / .calibration(kind)
        |                                     ^
        v                                     |
collection_<row> view --trigger--> tables --> collection_<row> view, named runs
```

## What the file holds

| Kind | Tables | Written by | Supports |
| --- | --- | --- | --- |
| Metadata | `gpu`, the [operation registry and dispatch](#operation-registry-and-dispatch) tables | [Initialization](../../user/reference/cli.md#perfdb---init) | Collection, planning and Prediction |
| Performance data | `stack`, `invocation`, `run`, `run_model`, `run_gpu_check`, `run_worker`, the row tables, `calibration` | Collection; offline fits and supplied parameters for some calibration entries | Prediction |

The SimOpus package holds no measured data, and a checkout holds no PerfDB file. The
collection runs that go with a release are in the released PerfDB: `perfdb.sqlite`,
published with a SimOpus release and not part of the checkout. Keep that file in a
directory of your own and name the directory as the PerfDB directory. A PerfDB
directory is found in this order: an explicit
`--perfdb-dir` or `perfdb_dir=`, then `SIMOPUS_PERFDB_DIR`.
See [PerfDB directory](../../user/built-in-estimator-setup.md#perfdb-directory).

The schema version is 23 (`PRAGMA user_version`), and readers never change a file.

### Metadata

| Table | One row is |
| --- | --- |
| `gpu` | One GPU model, for example `mi355x`, and its whole hardware description as JSON |
| `op`, `op_field` and three small tables beside them | One operation: its names at every layer, its row, and its CollectPlan shape fields |
| `kernel_source` | One value of `kernel_source`: what it names and the environment that selects it |
| `dispatch`, `dispatch_source` | For one operation, quantization and execution mode: the kernel sources a collection sweeps and the default a prediction reads |

An initialized PerfDB holds the schema and these tables filled from the
initialization data of SimOpus, `src/simopus/sdk/perfdb/schema/initial_data.sql`: a
hardware description for every GPU SimOpus describes and the operation registry with
its dispatch rows. It holds metadata only and is ready for collection. Initialization
is described in one place, the [CLI reference](../../user/reference/cli.md#perfdb---init).

Collection never creates a PerfDB: `require_perfdb` raises `PerfDBLocationError` when
the directory holds no `perfdb.sqlite`. Performance data
references the metadata: a run names a GPU of `gpu` (`store.start_run` refuses a GPU
the table does not describe). A run that belongs to a model names it
by its HuggingFace repository id in `run_model`; the configuration of a model is a
file of the package ([model configuration](model-config.md)), not a row. `store.put_gpu`
adds or replaces the description of one GPU in an existing PerfDB. The shipped
descriptions store integer hardware peaks. `gpu.matrix_flops_per_second` counts dense
matrix operations per second at each precision a model computes in, under the dtype
words of a model configuration: `bf16` (BF16 or FP16), `fp8` (OCP FP8 without
structured sparsity), `fp4` (OCP MXFP4) and `fp32` (single precision).
The MI325X description gives BF16 and FP32 rates. Its CDNA 3 FP8 format is
FNUZ, so the description omits the OCP FP8 rate. It also omits MXFP4.
`gpu.vector_flops_per_second` counts vector operations per second, the rate of the
arithmetic that is not a matrix product: the architecture white papers publish one
figure for FP32 and FP16 vectors, and a GPU without a published figure holds no such
fact. `gpu.hbm_bandwidth_bytes_per_second` is per GPU. `node.intra_node_link` names the
link between the GPUs of a node.
`node.<intra_node_link>_gpu_bandwidth_bytes_per_second` is the rate of all the links
of one GPU together, in one direction: a GPU receives from its peers no faster than
that, however many they are, so a collective is priced at this rate
(`SystemSpec.link_bandwidth_bytes_per_second`). A GPU on direct links (`xgmi`) has
one link to each peer, and its description also holds the rate of one GPU pair alone,
`node.xgmi_bandwidth_bytes_per_second`, which the transfer of a KV cache from a
prefill worker to a decode worker reads (`estimate_pd_kv_transfer_ms`).
`node.num_gpus_per_node` counts the
GPUs the link connects, which hold a tensor-parallel group: the 8 GPUs of an
MI325X or MI350-series node. `SystemSpec`
reads these facts for the [estimates](#the-estimate-of-an-operation) and refuses a
description without the fact it reads.
To update an older PerfDB, read the shipped descriptions from a new PerfDB with
`store.gpu_description` and write the affected descriptions with `store.put_gpu` in the
target. For a custom board, use its own link rate and preserve its other hardware facts.
The collector process needs a writable directory, because SQLite creates its
journal beside the file.

### Operation registry and dispatch

An operation is named at each layer (the collector, a UMD op-graph, a CollectPlan), and
the kernel that realizes it is selected per quantization and execution mode.
Both facts are authored once,
as rows: the tables are declared in `src/simopus/sdk/perfdb/schema/registry.py`, and
the [schema reference](../reference/schemas.md#operation-registry-and-dispatch-tables)
lists their columns. No YAML file and no Python literal holds a second copy, and no
command compares two copies: the relations between the rows are constraints of the tables
([what the database guarantees](../reference/coverage.md#what-the-database-guarantees)).

| Question | Answer |
| --- | --- |
| Who owns the rows | The initialization data, `src/simopus/sdk/perfdb/schema/initial_data.sql`: the rows a new PerfDB starts with. An operation or a dispatch row is added or changed there |
| How a PerfDB gets them | [Initialization](../../user/reference/cli.md#perfdb---init) loads the file into the new PerfDB, which therefore carries the registry it was initialized with. `simopus.sdk.perfdb.store` changes the rows of an existing PerfDB |
| What SimOpus ships | The initialization data, in the wheel and the sdist. They hold no database |
| Which database a process reads | The PerfDB it names: its active PerfDB, or the one of `SIMOPUS_PERFDB_DIR`. In a process that names none a lookup raises `PerfDBLocationError`, which says how to provide a PerfDB |
| How it is read | `simopus.sdk.perfdb.op_registry.current()` loads the mapped objects of a database once and shares them; the lookups of that module (`spec_by_plan_op`, `OP_SPECS`, `validate_kernel_source`) and `simopus.sdk.perfdb.dispatch` read from them. Nothing is read when a module is imported |

`OpSpec`, `PlanField`, `KernelSource` and `DispatchEntry` are the mapped classes. An
`OpSpec` a lookup returns is shared by the process and must not be changed by assignment.

Because a process reads the registry of its own PerfDB, a PerfDB may hold operations
the initialization data does not: a local model integration registers its operations in
its own PerfDB and plans, collects and predicts against it. Operations registered in
a PerfDB are among what initialization with `--force` destroys: the new file holds
the initialization data only.

The row tables and views of a PerfDB are still created from the row classes of the
code. `OpSpec.row_name` names a row class, and the registry of the initialization data
agrees with the row classes, the Collections and the family op-graphs of the code.

#### Change the registry or the dispatch rows

Add or change the row in `initial_data.sql`, which every new PerfDB is filled from. An
existing PerfDB does not follow that file: change it through
`simopus.sdk.perfdb.store`:

```python
from simopus.sdk.perfdb.op_registry import spec_by_plan_op
from simopus.sdk.perfdb import engine, store
from simopus.sdk.perfdb.schema import OpSpec, PlanField

engine.configure("/data/perfdb", writable=True)

# A new operation, with the fields that identify one measured point.
store.put_operation(OpSpec(
    "new_module", graph_op="new_module", plan_op="new_module",
    collected=True, row_name="new_module",
    row_constants=(("kernel_source", "sglang"),),
    plan_fields=(PlanField("num_tokens", "int"), PlanField("quant", "str"),
                 PlanField("exec_mode", "str")),
    token_fields=("num_tokens",), plan_exec_modes=("eager", "cuda_graph"),
    dispatch_quant="bfloat16", kernel_source_kind="framework_module"))

# Its dispatch rows: the sources a collection sweeps; the first is the default.
store.put_dispatch(op="new_module", quant="bfloat16", exec_mode="eager",
                   collect_kernel_sources=["sglang"])

# A change to an existing operation keeps its dispatch rows.
store.put_operation(spec_by_plan_op("gemm").replace(plan_exec_modes=("eager",)))
```

| Call | Effect |
| --- | --- |
| `put_operation(spec)` | Stores the operation with its plan fields, replacing the operation of that registry name; its dispatch rows stay |
| `delete_operation(name)` | Removes an operation that has no dispatch row |
| `put_dispatch(op=, quant=, collect_kernel_sources=, default_kernel_source=None, exec_mode=None)` | Stores one dispatch row, replacing the row of the same identity |
| `delete_dispatch(op=, quant=, exec_mode=None)` | Removes one dispatch row |
| `put_kernel_source(name, kind, env)` | Stores one kernel source; `env=None` is a source dispatch cannot select |

A call the database refuses raises `PerfDBWriteError` and stores nothing. Each call
drops the objects the process loaded from that database, so the next lookup sees the
change; code that writes the tables another way calls `op_registry.clear_cache()`.

A change of `initial_data.sql` is a text difference that a review reads.
`perfdb.sqlite` is a binary file and has no readable difference. Review a
change of it by the result of `describe_registry("/data/perfdb")` before and after it
([see the rows](../reference/coverage.md#see-and-change-the-rows)): a
registry change is a restructuring of the PerfDB, not collected data.

### Performance data

| Table | One row is |
| --- | --- |
| `stack` | A software stack that was measured: the serving framework, its build and the operator-library versions |
| `invocation` | One collect command: its command line, its [complete plan](../../user/reference/collect-jobs.md#complete-plan), the runtime image it measured in (`image`) and the Git commit of the SimOpus that ran it (`source_revision`) |
| `run` | One collection: the GPU it ran on, its status, its start and end time, its stack, the invocation it belongs to, how many starts of a target it has given a place (`num_starts`) and what its worker processes wrote to standard output and to standard error (`stdout`, `stderr`) |
| `run_model` | The model a run belongs to; a run of operations collected without a model has no row |
| `run_gpu_check` | One GPU check of a run: the check command, its exit status, what it showed and what it wrote |
| `run_worker` | One worker process of a run: the unit specification it executes |
| Row tables | What a Collection stored, derived from the [row classes](#row-classes) |
| `calibration` | A parameter set a prediction reads by name |

The [schema reference](../reference/schemas.md#core-tables) lists the columns and
constraints of these tables.

A run is the unit of everything stored: every row belongs to exactly one run. One
`collect` call of the SDK registers one new run for all of its Collections, or stores
them under a run the caller registered: `store.bind_run_model` binds that run to the
model of the work before anything is measured and refuses another model, and
`store.allocate_starts` gives every start of a target the call makes (a Collection, or each
launch of a Collection whose rank group is launched once per group of run points) the next place among the
starts of the run, so the `position` of `server_run` and `trace_run` rows stays unique
across calls. A
`simopus collector --run` command collects every part of its plan as one run: the entries
of one model, the `generic` Collections of that model included, are one run that belongs
to the model, and all `op` entries are one run without a model. Nothing is resumed and nothing is compared with what the
file already holds; collecting a point again adds a run.

Every run of `simopus collector --run` names its
[invocation](#what-a-run-records-about-itself) (`run.invocation_id`), and
collecting the stored plan of an invocation with `--plan` repeats that collection
when the plan has the complete-plan version this SimOpus reads; `--plan` refuses a
plan of another version. A run stored without a collect command has no invocation.

A run is identified by `run_id`, which only the database knows, and the SDK reads data
by run id. Outside the database a run is named by the time its collection started
(`run.started_at`): a prediction recipe names the UTC minute, and
`store.runs_started_in(minute)` returns the completed runs that started in it.

| Run status | Meaning | Read by predictions |
| --- | --- | --- |
| `running` | Registered and not ended | No |
| `completed` | Ended with its stack recorded, including runs with partial coverage or no measurements | Yes |
| `failed` | Stopped by an error; rows stored before the failure stay | No |

Every run records the stack its workers probed (`store.set_run_stack`) before
`store.finish_run` ends it: the serving framework (`stack.framework`), its installed
build (`stack.framework_build`) and the library versions. The first worker binds the
stack to the run. A later worker reporting a different stack fails before it measures
or inserts any rows. The framework release of a
run is the release part of that build, `0.5.17` for `0.5.17.dev36+gcb05a44f3`
(`framework_release_version`); it is derived and not stored. The runs a prediction
reads may have different stacks; `PerfDB.stack` is the stack of the one that ended
last. The [store functions](../reference/api.md#store-functions) list every call.

#### What a run records about itself

`invocation`, `run_gpu_check`, `run_worker` and the columns `stdout` and `stderr` of
`run` say what a run ran with and what happened while it ran. No prediction reads them.
A collection stores them in the PerfDB directly, with the rows of the run: none of it is
written to a file first. The
[working files](collector.md#working-files) of the tasks and the private directories of
workers are in the scratch directory: the PerfDB does not store them, and nothing reads
them again or removes them.

What started a run is the `invocation` row of its command. `image` and `source_revision`
are names that Docker and Git give to things outside the database, an image and a
commit: no code computes or compares them.

What a worker process of a run executes is its row of `run_worker`. The collect session
stores the unit specification of a worker there before it starts the worker, and gives
the worker the same specification on standard input, through a pipe: no file holds it.
It holds the run points of the Collection, or of the kernel source the worker is bound
to, the options of the job and the environment the collection adds, the shard of a
parallel worker, which executes the run points whose place among them modulo
`num_shards` is `shard_index`, the device given to a parallel worker or to the worker of
a kernel source, and that kernel source with the environment that selects it. A
Collection that executes in the process of the session has no row.

`simopus collector --run` checks the GPUs before the first Collection of a run and after
every Collection (after each start of the target, for a Collection whose task starts it once
per group of run points), and stores every check as one row of `run_gpu_check`. A check is an
observation: a busy GPU or a check command that fails is stored and stops nothing.

`stdout` and `stderr` are the last two columns of `run` and are read only by name
(`store.run_output`). `store.run`, the completed runs a prediction opens and `list_runs`
do not load them, so no other reader of a run pays for the text.

The released PerfDB holds no collect command, plan, image name or source revision of its
runs, no unit specification of their workers, and no output of their workers or GPU
checks.

## Row classes

A Collection stores **rows**. One row class describes one stored shape: a Python class in
`src/simopus/sdk/perfdb/schema/` whose attributes are the columns of a row. From one
declaration the schema derives how a row is stored and what a prediction reads of it.

| Derived object | Name | Purpose |
| --- | --- | --- |
| Insertable view | `collection_<row>` | The row class is mapped to it. A Collection adds row objects; an `INSTEAD OF INSERT` trigger stores each one in the tables. A prediction reads the rows of the runs it names through the same view |
| Normalized tables | `<row>`, and a run-level table when the class names one | Hold the data once: what one start of the target determines is stored once per start |
| Prediction columns and key | `prediction_columns` and `prediction_key` of the class | The columns a prediction reads, and those that identify a measured point |

### Declare a row

Column names are the CollectPlan field names, so a field has one name in the plan, in
the row object, in the view and in the table. Each column carries one mark:

| Mark | Meaning | Where it is stored |
| --- | --- | --- |
| `key()` | A coordinate of the measured point | Primary key of the row table, after `run_id` or the key of the run-level table |
| `value()` | A measured value | Row table, `NOT NULL` and never negative |
| `start()` | The start of the target that measured the row; the column is always `position` | One row per start, in the table `__run_table__` names |
| `run_level()` | A fact of one start of the target, such as a server or a rank group | Once per start, in the row of the start |
| `model()` | The model of the run; the column is always `model_path` | Once per run, in `run_model` |

`run_id` is a column of every row class. A run-level table has a key of its own,
`<run_table>_id`, and the columns `run_id` and `position`, unique together: every start
of the target is one row of that table, two starts with the same facts are two rows, and
the rows hang off that key. `position` is the place of the start among the starts of
its run, 0 for the first (`store.allocate_starts`).

```python
class TraceDecode(CollectionRow):
    """One component of a kernel-traced decode step of the whole model, per layer that holds it."""

    __row__ = "trace_decode"
    __run_table__ = "trace_run"
    __collections__ = ("kimi-k3/trace_decode",)

    model_path: Mapped[str] = model()
    position: Mapped[int] = start()
    exec_mode: Mapped[str] = run_level("execution mode of the traced step")
    tp_size: Mapped[int] = run_level("tensor-parallel size of the traced model")
    moe_ep_size: Mapped[int] = run_level("expert-parallel size of the traced model")
    component: Mapped[str] = key("kda_compute, moe_routed, custom_allreduce, ...")
    batch_size: Mapped[int] = key()
    latency_ms: Mapped[float] = value("GPU busy time of the component's kernels")
```

This declaration derives the tables
`trace_run(trace_run_id, run_id, position, exec_mode, tp_size, moe_ep_size)` and
`trace_decode(trace_run_id, component, batch_size, latency_ms)`
and the view `collection_trace_decode`, which shows `run_id` and the columns of the
class. A prediction reads every column but `run_id` and `position`, and `model_path`,
`exec_mode`, `tp_size`, `moe_ep_size`, `component` and `batch_size` identify a measured
point.

The [schema reference](../reference/schemas.md#row-tables-and-views) lists the class
attributes of a row class and the columns of every derived object.

### Decide which columns a row stores

Store a column only when the Collection varies it or a prediction keys on it.

| The value is determined by | Storage |
| --- | --- |
| The measured point | A `key()` column |
| One start of the target (server set-up, execution mode of a trace) | A `run_level()` column |
| The model (attention type, a quantization, the head count of a module) | Not stored. The operation that reads the rows of its own model supplies it: [`model_rows(model, fill)`](#how-a-prediction-reads) |
| The Collection, always the same | Not stored. The operation declares it once in `OpSpec.row_constants` |

Key columns cannot be NULL. A field a point did not record is the text `"unrecorded"`
(`schema.UNRECORDED`); `gemm` and `fused_moe` rows that record no execution mode carry it in
`exec_mode`.

### What an insert enforces

- The rows of one `store.insert` call are stored together or not at all.
- A point measured twice in one run, or twice by one start of the target for a row with
  run-level columns, is refused (primary key: `run_id`, or the key of the run-level
  table, plus the key columns).
- A second model in one run aborts the insert, and so do run-level values that differ
  within one start of the target. The
  hand-written triggers abort an insert whose captured sizes differ from those of its
  run, or whose requests and decode facts differ from those of its work of the DSpark
  worker.
- A row that carries a vector needs it: a missing or empty `requests`, or `capture_sizes`
  of a `dspark_segments` row, is refused.
- A value column below zero is refused.

A refused insert raises `PerfDBWriteError`.

### Rows that carry a vector

The derivation covers one shape: run-level columns plus row-level columns. A row that
carries a vector (the requests of a batch, the graph sizes a run captured) declares
`__derive__ = False` in `schema/vectors.py` and writes its tables, views and trigger by
hand. In the view the vector is a JSON array, which the trigger expands into a child
table with `json_each`. The classes are `MlaRaggedExtend`, `DsparkSegmentPrefill` and
`DsparkSegmentDecode`; the
[schema reference](../reference/schemas.md#row-tables-and-views) lists their tables.

### The row classes

The [schema reference](../reference/schemas.md#row-classes) lists every row class with
the Collections that store it and its run-level and key columns. Collections that
measure the same shape share a row class: the eight MLA collection adapters store
`MlaModule` rows. `generic/calibration` stores no row; it returns
[calibration entries](#calibration).

## What a prediction reads

A prediction reads the rows of the **completed** runs it names
(`store.prediction_rows`): the `prediction_columns` of the row class, through its
`collection_<row>` view. A run that is not named answers nothing.

A point that several of the named runs measured is answered by the run that ended
last (`run.ended_at`, then `run_id`), and a point that several starts of the target
measured in that run by the last start (`position`). The point is the model, the
run-level columns and the key columns together (`prediction_key`), so runs with different
server set-ups or different models never replace each other. Earlier rows stay stored.
The rows a prediction reads show neither `run_id` nor `position`.

The rows that carry a vector differ, because the key of such a row is a point index
that means something only inside its run. A prediction reads their `run_id` and
`point`. For `MlaRaggedExtend` the latest-run rule applies to a whole batch of
requests. For `DsparkSegmentPrefill` and `DsparkSegmentDecode` a prediction reads every
row of every named run: the worker-segment operation applies the latest-run rule to
the coordinates of a work ([native runs](#deepseek-v41-native-runs)). The
[schema reference](../reference/schemas.md#row-tables-and-views) states what
identifies a batch.

## How a prediction reads

A prediction opens the runs it reads and asks them for rows and calibration. `PerfDB`
is that object: the runs (`run_ids`), the GPU they ran on (`system`), the stack of the
run that ended last (`stack`) and the query mode. It is not a connection.

```python
from simopus.sdk import open_runs

# Replace 57 with a completed run in your database.
db = open_runs([57], perfdb_dir="<path of perfDB>")
rows = db.read_rows("gemm")
# [{"kernel_source": "aiter", "quant": "bfloat16", "exec_mode": "cuda_graph",
#   "m": 1, "n": 512, "k": 4096, "latency_ms": 0.0076}, ...]
```

`open_runs(run_ids, perfdb_dir=..., database_mode=...)` raises `FileNotFoundError`
when an id is not a completed run of the PerfDB, and `ValueError` when no id is given
or the runs ran on several GPUs. `list_runs(perfdb_dir)` lists the runs of a PerfDB
with their status, GPU, start and end time, operations, models, row count and stack. A recipe names
runs by the minute their collection started; `simopus.sdk.estimator.batch` resolves
the minutes with `store.runs_started_in` and opens each minute's completed runs that
match the recipe's GPU, framework and framework release.

An operation reads its rows with
`db.read_rows(op)`, as dicts under plan field names. `db.model_rows(model, fill)`
restricts the runs to the rows of one model and adds the `fill` fields, which that
model determines and a row does not store. `db.calibration(kind, *, model=None)` returns a
[calibration entry](#calibration). The
[schema reference](../reference/schemas.md#sqlite-read-view) lists every call with
what it returns and what it reads, and the read errors.

`read_rows` finds the rows through the operation's `OpSpec`, a row of the
[operation registry](#operation-registry-and-dispatch): `row_name` names the row class,
`row_filter` selects the operation's rows in a row class several operations share,
and `row_constants` adds the fields the Collection never varies. An operation gets the
rows of kernel sources of its own `kernel_source_kind`, so a framework module can store
its points as rows of a table an operator library fills. For example
`dsv4_c128_prefill_module` reads the `server_attn_module` rows
where `layer_group = 'c128'`, `phase = 'prefill'` and `prefix_len = 0`, and gets
`kernel_source = "aiter"` on every row.

An operation loads the rows of the runs once and keeps the tables it builds from them in
its own cache, keyed by `db.cache_key()`. The key includes a token of the file, so a file
that changed is not served from a stale cache; an open `PerfDB` raises "PerfDB revision
changed; reopen the database" when the file changed after it was opened.

Tools that inspect a PerfDB without predicting read the stored rows of one operation
with `PerfMatrix.query_table`, and a whole file with the calls of the
[PerfDB catalog reference](../reference/api.md#perfdb-catalog-and-writing).

### The entry of the SGLang Simulator

The SGLang Simulator names data by GPU, framework and framework release instead of by run.
`runs_of_release(gpu, framework, release)` resolves the three values against run
facts: `run.gpu`, `stack.framework` and the release part of `stack.framework_build`.

| Entry | Consumer | Reads |
| --- | --- | --- |
| `PerfDB(system, backend=..., version=..., perfdb_dir=..., database_mode=...)` | SGLang Simulator | Every completed run that matches the three values, whatever its model, with the stack of the one that ended last; `FileNotFoundError` when there is none. The values are those of the simulator configuration: `mi355x`, `sglang` and `0.5.21` in the Fixed and AgentX server examples |

With `database_mode="SOL"` the constructor needs no completed run: `system` is a GPU
the PerfDB describes (`ValueError` otherwise) and `stack` holds the framework and the
version of the call. Everything else names runs.

### Query mode

`PerfDB.default_mode` is the configured policy for a missing cost (`SILICON`, `HYBRID`
or `SOL`). The operation applies it, not the PerfDB: `effective_query_mode()` and
`require_silicon_or()` in `src/simopus/sdk/estimator/operations/query.py` are the helpers, and
`query_mode_scope()` limits an override to one context and one `PerfDB` object, so
`FallbackOp` can try a HYBRID primary as SILICON and restore the caller's policy.
In `SOL` the `PerfDB` reads no run, however it was opened and also after
`set_default_database_mode`: `run_ids` is empty, so `rows`, `calibration` and
`pd_ttft_fit` return nothing, the cache key of an operation differs from that of the
same runs in another mode, and every cost is estimated from the hardware description.
A scoped override does not change what is read.
Configured modes still govern native asset eligibility and result provenance. The
[mode reference](../../user/reference/api.md#database-modes-and-fallback-diagnostics)
owns the fallback behavior.

### The estimate of an operation

Where a mode lets an operation answer without a row, it answers its estimate,
`Operation.estimate(database)`: a `sol` result whose evidence holds what was priced
and the terms of its price. A leaf is an operation that is one library call. It states
the work of the call (`Operation.work()`, a `Work`), and one function, `price()` in
`src/simopus/sdk/estimator/operations/work.py`, turns a work into a time on the
hardware description. A composite is an operation of several calls. It states its
steps (`Operation.steps()`, a `(name, Work)` for each, in their order): a step needs
the result of the step before it, so the works of two steps cannot overlap, and
`price_steps()` beside `price()` prices each step by itself and adds the times. The
[worker segments](../reference/native-segment-costs.md#quantities) of DeepSeek V4.1
state the stages of their forward as their steps. No operation holds a formula of
its own. An operation that states neither has no estimate, and its missing row is
missing data in every mode: `MLAModule`, which does not hold what determines the
calls of its kernel chain, or a GEMM at `int8`, a precision the description gives no
rate of.

A work is counted by one principle:

- **FLOPs:** two for each multiply-add of the matrix products the call computes, at
  the precision it computes in: `bfloat16` is `bf16`, `fp8` and `fp8_block` are `fp8`,
  `fp4` and `mxfp4` are `fp4`, `float32` is `fp32`.
- **Vector FLOPs:** the arithmetic of the call that is not a matrix product: a norm,
  an activation, a softmax, a selection, the quantization of an operand. One for each
  elementary operation on an element (an add, a multiply, a compare, a divide, a
  square root or an exponential), and the least the algorithm does: an operation an
  implementation can leave out without changing the result is not counted. It cannot
  run on the matrix units, and the vector rate is far below the matrix rates.
- **HBM bytes:** every tensor the call reads or writes, once, at its stored width
  `w`: 4 bytes an element at FP32, 2 at BF16, 1 at FP8 and 0.5 at FP4.
- **Link bytes:** what must enter one GPU over its links, and the number of
  collective calls it arrives in.
- **Synchronization points:** where the GPU waits for data that is not its own. A
  collective call waits for the data of the other GPUs of its tensor-parallel group,
  and a host call (`host_calls`) for the host, which hands the inputs of a forward to
  the GPU. Everything a GPU does between two consecutive synchronization points can
  be one kernel, and no kernel starts before the data it waits for has arrived. So a
  work launches one kernel a synchronization point, `collective_calls + host_calls`:
  no algorithm needs more, and none can do with fewer. A kernel an implementation
  launches beyond these is not counted. An operation that is one library call is
  part of the kernel around it and states a host call only where it waits for the
  host itself; no leaf does.

| Operation | Work of one call |
| --- | --- |
| `GEMM(m, n, k, quant)` | `2 m n k` FLOPs at `quant`; the input `2 m k`, the weight `w(quant) n k` and the output `2 m n` bytes |
| `Allreduce(size_bytes, tp_size)` | `size_bytes` link bytes in one collective call: the parts of the other GPUs, whose sum is as large as the tensor; none in a group of one GPU |
| Attention over `pairs` query-key pairs, a score of `s` and a value of `v` dimensions in each of `H` heads | `2 x pairs x H (s + v)` FLOPs at `attn_dtype`; `2 x pairs x H` vector FLOPs, the exponential of a pair and its add to the sum in the softmax of a head; the queries and the output `2 x queries x H (s + v)` bytes and the context `w(kv_cache_dtype) x context x cached` bytes, where a token of the context holds `cached` elements |
| `AttnPrefill`, `B` requests of `S` new tokens | Attention with `pairs = B S (S + 1) / 2`, `queries = context = B S`, `s = v = head_dim` and `cached = 2 x num_kv_heads x head_dim` |
| `AttnDecode`, `B` requests after `P` tokens | Attention with `pairs = context = B (P + 1)`, `queries = B` and the dimensions of `AttnPrefill` |
| `MlaPrefill`, `B` requests of `S` new tokens after `P` | Attention with `pairs = B S ((S + 1) / 2 + P)`, `queries = B S`, `context = B (S + P)`, `s = qk_head_dim`, `v = v_head_dim` and `cached = H (s + v)` |
| `MlaDecode`, `B` requests after `P` tokens | Attention in the latent space with `pairs = context = B (P + 1)`, `queries = B`, `s = cached = kv_lora_rank + qk_rope_head_dim` and `v = kv_lora_rank` |
| `MLABmm`, `B` requests | `2 B H x head_dim x kv_lora_rank` FLOPs at `quant`; the vectors in and out `2 B H (head_dim + kv_lora_rank)` bytes and the matrices `w(quant) H x head_dim x kv_lora_rank` bytes |
| `FusedMoe`, `T` tokens on one rank | With `a = T x num_experts_per_tok / moe_ep_size` assignments, `i = moe_intermediate_size / moe_tp_size` and `g` matrices an expert (3 gated, 2 otherwise): `2 a g x hidden_size x i` FLOPs at `quant`; `4 a i` vector FLOPs in a gated expert, the SiLU of a gate value (an exponential, an add and a divide) and its product with the up value, and `a i` otherwise; the activations `2 a (2 x hidden_size + g i)` bytes and the weights `w(quant) x touched / moe_ep_size x g x hidden_size x i` bytes |

The pairs of a prefill are causal within the new tokens and hold all of the prefix.
A fused MoE reads the weights of the experts its tokens touch: `touched` is
`min(num_experts, T x num_experts_per_tok)` under `balanced` routing, which spreads
the assignments evenly, and the number expected under uniform routing,
`num_experts x (1 - (1 - num_experts_per_tok / num_experts) ** T)`, for any other
distribution. The dimensions of the MLA kernels are those of the DeepSeek-V3 geometry
in `src/simopus/sdk/estimator/models/deepseek_mla.py`, from which their kernel chain
is built.

```text
compute_ms    = each precision's FLOPs / its matrix rate, summed
              + vector FLOPs / the vector rate
roofline_ms   = max(compute_ms, hbm_bytes / HBM rate)
collective_ms = link_bytes / rate of all the links of a GPU + collective_calls x collective_latency_ms
launch_ms     = (collective_calls + host_calls) x launch_latency_ms
time          = roofline_ms + collective_ms + launch_ms
time of steps = the roofline_ms of the steps, added in their order
              + the collective_ms of the steps, added in their order
              + the launch_ms of the steps, added in their order
```

The vector rate is the one figure the architecture white papers publish for FP32
and FP16 vectors. They publish none for an exponential or a square root, so every
elementary operation is priced at that rate, which keeps the term a bound. A work
with vector FLOPs is refused on a description without the vector rate, as a matrix
product is at a precision without a rate.

No GPU receives faster than all its links carry, whatever the algorithm of the
collective and the number of its peers, so the collective term is a bound as the
roofline is. `collective_latency_ms` and `launch_latency_ms` are arguments of
`price()` and `price_steps()`, 0 where a caller has none: a hardware description
holds no latency of a collective call or of a launch. `Operation.estimate` gives
neither, so the estimate of an operation is the bound of the hardware description for
its work or its steps: the peak rates of the description and nothing measured or
fitted. The
[worker-segment model](../reference/native-segment-costs.md#explicit-analytic-native-segment-fallback)
prices the stages of a segment with the latencies of its document. The validation
record compares the estimates with the
[MI355X rows](../validation.md#leaf-estimates-against-the-mi355x-rows).

### Rows without a recorded execution mode

`gemm` and `fused_moe` rows distinguish `eager` and `cuda_graph` in `exec_mode`; some rows
carry `"unrecorded"`. What a query does with them is decided by the operations:

- **GEMM.** Rows without a mode were measured eagerly. They stay available as their
  own bucket and also answer eager queries, with explicitly eager rows taking
  precedence. When the selected source and precision have no `cuda_graph` rows, a
  `cuda_graph` query may use the bucket as an eager approximation; its evidence records
  the requested and the resolved mode and the reason, and `summary.csv` reports the
  substitution.
- **Fused MoE.** When no row of the requested mode exists for the requested geometry, the
  operation may use rows without a mode from the same source and precision. The
  evidence keeps the requested mode and records the resolved mode as null. Rows with a
  recorded mode are never substituted for each other.
- **A node that names no mode.** The GEMM nodes and the routed-MoE node of some model
  graphs name no execution mode. A forward call on a model, such as
  `estimate_decode_forward_ms`, prices them as they are, and such a node reads the rows
  without a mode. Where the runs hold none for the source and the precision (GEMM) or
  the geometry (fused MoE), as runs whose rows all record their mode do, the node reads
  the rows of the execution mode of its phase, when the runs hold rows of that mode, and
  its evidence records that mode as the resolved one. Each lookup decides for itself:
  runs that hold both kinds of rows can answer one node from rows without a mode and
  another from the rows of the mode of its phase. On runs whose rows all record their
  mode, a forward call and a
  [phase query](../../user/reference/api.md#phase-execution-modes) of the same mode
  read the same rows for these nodes. The rows of a mode cover the shapes their phase
  was collected for. A node of another shape that reads them, such as the router of a
  prefill priced in `cuda_graph` from rows collected for decode batches, is answered
  outside their grid: its query says `extrapolated` and its source stays `silicon`.
  The rule is that of the nodes of a forward call alone: the adapter of a node gives
  the mode of the phase to its operation. A GEMM that another operation prices in place
  of rows it lacks (the four projections of the MLA kernel fallback, the three products
  of an FFN block without fused rows) and a query of an operation outside a model call
  read rows without a mode only, or the rows of the mode they name.
- **A forward call that names no mode.** Its phase is then priced in the mode of the
  model when the runs hold a `gemm` or `fused_moe` row without a mode. That mode is the
  one [runtime binding](umd.md#runtime-binding) resolves: the default of the family of
  the model, or the `simopus.exec_mode` of its configuration in the families that read
  that key. A collection made before modes were recorded stored the rows of both phases
  without one, and one mode prices both phases from them. When the runs hold rows of either
  kind and every one records its mode, each phase was measured in its own mode and no
  single mode prices both. A forward call on a model whose graph holds a node of the
  previous rule then takes the mode that static estimation uses for its phase by
  default: `eager` for a prefill forward, `cuda_graph` for a decode forward and a
  decode sequence. A ragged prefill that gives an execution profile takes the mode its
  profile describes instead, so that the profile, the calibration and the forward are of
  one mode. The mode a call takes also selects the calibration entries that are keyed by
  execution mode. Every other case keeps the mode of the model for both phases: runs
  that hold a row without a mode under any source or precision, runs without a `gemm`
  or `fused_moe` row, a table that cannot be loaded, a model whose graph holds no GEMM
  or routed-MoE node without a mode (DeepSeek-V4.1-Flash, for one) and a handle that
  reads no run (`SOL`). Where runs that mix the two kinds of rows hold the rows of a
  phase under another mode only, a forward of that phase names the mode itself, such as
  `eager` for a prefill.
- **A bound runtime point.** `bind_runtime_point` with `evaluate_phase_composition`
  prices a phase in the mode its point binds. The rule of the nodes applies to it; the
  default of a forward call does not. A point that names no mode binds the mode of the
  model for either phase, so on runs whose rows all record their mode the caller names
  the mode of the phase in the point, as a forward call does by default: `eager` for
  prefill, `cuda_graph` for decode.
- **Static and PD estimation.** The phase query of an estimation follows neither rule
  and prices as before on every PerfDB. Its strict scope names the mode of every GEMM
  and routed-MoE node, from the phase modes of the runtime record. A record of the
  deprecated shared mode, also a null one, keeps its family-default resolution
  ([compatibility](../reference/api.md#runtime-configuration-compatibility)): its nodes
  read rows without a mode only, so on runs whose rows all record their mode it needs
  the phase fields.

The source of a result is not a statement about each node. A composition that takes the
larger of two branches reports the source of the branch that wins, so in `HYBRID` an
analytic estimate that loses leaves no trace in a `silicon` result, and a node answered
outside its grid counts as `silicon`. The
[queries of a result](../../user/results.md#check-which-configuration-supplied-the-costs)
say how each node was answered.

None of these rules rewrites stored rows. Estimator owns the
[MLA table-derived estimate rules](../reference/api.md#mla-table-derived-estimates).

## The engine of the process

`src/simopus/sdk/perfdb/engine.py` holds the one database connection of a process.
Nobody passes a connection or a session between functions: code that needs the PerfDB
calls `engine.session()` where it reads or writes, and every function of
`src/simopus/sdk/perfdb/store.py` opens its own short session.

`configure` makes a PerfDB directory or file the active PerfDB of the process,
`session()` opens a new SQLAlchemy session on it, `use_database` makes another one
active inside a block, for tools that work on two files in turn, and `close()` closes
the engine ([engine calls](../reference/schemas.md#engine-calls)).

Without `configure`, the first use finds the PerfDB the usual way. Opening runs
(`open_runs`, or the `PerfDB` constructor) configures the engine for its `perfdb_dir`;
collection configures it writable. A reader opens the file read-only. Each use takes a short-lived
connection (no pool), so a reader sees what a writer of another process committed, and a
forked child opens its own connections.

Every new connection checks the SQLite library and the
application id and schema version of the file; the
[schema reference](../reference/schemas.md#sqlite-requirements) lists the requirements
and the error each raises.

SQLAlchemy's engine and dialect are the adapter to the database. Everything above
`engine.py` works with mapped classes, `select` statements and sessions; `engine.py`
is the only module of `src/simopus/` that imports `sqlite3`. What is specific to SQLite
is in a few places:

| Place | SQLite-specific part |
| --- | --- |
| `engine.py` | The connection URL and the checks on connect |
| `schema/core.py`, `schema/registry.py`, `schema/derive.py`, `schema/vectors.py` | `STRICT` and `WITHOUT ROWID` tables, `json_valid` checks, and the text of the views and triggers (`INSTEAD OF` triggers, `RAISE(ABORT, ...)`, `json_each`, `json_group_array`) |
| `schema/ddl.py`, `inspection.py` | `PRAGMA application_id`, `user_version`, `integrity_check`, `foreign_key_check`; `ddl.py` loads the initialization data with the `executescript` of the SQLite connection |
| `store.py` | `BEGIN IMMEDIATE` before a stack is looked up and stored, and SQLite's `INSERT ... ON CONFLICT DO NOTHING` in `bind_run_model` |
| `database.py` | The revision token of the database file (`os.stat`) |
| `files.py` | Recognizing a SQLite file and an unmaterialized Git LFS pointer |

Serving the PerfDB from another relational database means replacing those parts. The
row classes, the Collections and the predictions stay as they are.

## Calibration

`calibration` is a name and a JSON value. The code that writes an entry and the code that
reads it agree on the name and on the content; the PerfDB knows neither. `put_calibration`
replaces an entry of the same name, and `calibration_names(prefix)` lists names.

The name convention (`src/simopus/sdk/perfdb/calibration.py`, `calibration_name`) is
`<kind>/<run_id>[/<model>]`: an entry belongs to a run. A prediction reads the entries
of the runs it names with `db.calibration(kind, *, model=None)`, which asks the run that
ended last first and returns the first entry it finds. The
[schema reference](../reference/schemas.md#calibration-entries) lists every kind with
what it belongs to, its writer and its content.

A reduction returns its entries in `Reduction.calibration`, by name, and the session
stores them. The other kinds are written by offline fits and by
`put_pd_ttft_fit`. `load_estimator_calibration_meta`
joins the `layer_overhead`, `runtime_fit` and `decode_forward` entries of one model with
the `pipeline_bubble` entry of the runs
([estimator calibration](../reference/schemas.md#estimator-calibration-v2)); a model
without a `layer_overhead` entry is not calibrated.

### Fixed PD serving TTFT parameters

A `pd_ttft` entry holds one fixed parameter set for a model and a run. The parameters
are supplied, not measured by a Collection: they go with the measurements of the run
they name, and nothing in SimOpus calculates them
(`src/simopus/sdk/perfdb/pd_ttft.py`). `put_pd_ttft_fit(fit)` stores a `PDTTFTFit` and
never replaces one, `stored_pd_ttft_fit` reads one by its name, and
`PerfDB.pd_ttft_fit(model_path)` returns the set of one of the runs it reads, the run
that ended last first, or `None`. The
[schema reference](../reference/schemas.md#fixed-pd-ttft-parameter-sets) lists the
fields of a set and what each call checks.

The parameters are fixed for the entry; they are not selected by case, batch, precision
or TP/EP configuration.

The PerfDB owns the storage and lookup of the parameters; Estimator owns the
[empirical PD TTFT estimate](overview.md#empirical-pd-serving-ttft) that applies them.
The released PerfDB holds a set for `Qwen/Qwen3.5-397B-A17B` with its collection on
MI355X with SGLang 0.5.22 and one for `deepseek-ai/DeepSeek-R1` with its collection on
MI355X with SGLang 0.5.17; the [validation record](../validation.md) states their reference workloads.

### DeepSeek V4.1 native runs

A completed run that holds rows of `deepseek-v4.1-flash/dspark_segments` is a **native run**.
A prediction names no native run. The rows of every native run among the runs it reads
answer a query: where several of them measured one point, the run that ended last answers
([coordinates of a work](../reference/native-segment-costs.md#coordinates-of-a-work-and-the-lookup)).
Exact reads preserve a recorded zero. Analytical scaling uses positive timings
as anchors.

The engine set-up of a run is in the run-level columns of its rows. Besides the TP
size a prediction reads two of them, the acceptance law and whether the attention
backend needed the sequence lengths on the CPU: `source_facts(database, tp_size)`
(`src/simopus/sdk/perfdb/dspark.py`) returns them for the runs of a TP size
that hold rows and refuses runs that recorded different values. The graph a decode batch
replays is chosen from the capture profile of the caller
([prepared forwards](../reference/native-segment-prepared.md#initialize-verified-assets)), and no
calibration kind belongs to a native run.

The worker-segment operation reads native runs from a stack of SGLang at a release in
`>=0.5.21,<0.6`, development builds included, and refuses any other stack
(`require_native_runtime_stack`, on `PerfDB.stack`). The run-level column
`supports_source_work` is narrower: it is 1 only for a release in `>=0.5.22,<0.6`
(`is_source_work_release`), and no prediction reads it
([columns of the run](collector-v41.md#columns-of-the-run)).

## What the PerfDB does not do

| Not done | Where it happens instead |
| --- | --- |
| Interpolation or extrapolation | `read_rows` returns stored points only. Each operation interpolates in its own code under `src/simopus/sdk/estimator/operations/`; `src/simopus/sdk/estimator/operations/interpolation.py` only offers the shared one-dimensional primitives |
| Fallback for a missing point | `read_rows` returns what is stored, or `None`. The operation applies the query mode |
| Record identity | A run is identified by `run_id`, a row by its run and key columns, and a calibration entry by name. Predictions record the selected run IDs. |
| Updating or merging stored rows | A new run adds rows; among the runs a prediction names, the run that ended last answers for a point |

## Names of tables and columns

These rules name the tables, views, indexes and columns of the PerfDB, and the CollectPlan
fields and registry attributes that carry the name of a column. Code that carries such a
value uses the same name: a parameter, an attribute, a key of a document.

Tables:

- A name is lowercase snake_case and singular. It says what one row is or what was
  measured. It does not say which library, method, Collection or model produced the row:
  no table is named after a model, and `run_model.model_path` holds the model of a run.
- A table of things that stand by themselves has the name of the thing: `gpu`,
  `kernel_source`, `op`, `dispatch`, `stack`, `invocation`, `run`, `calibration`. Their
  first words are reserved.
- A table that belongs to another one is `<parent>_<part>` and has a foreign key to the
  parent, as `dispatch_source` and `run_model` have. No other table starts with the name
  of a table followed by an underscore.
- A row is `[<family>_]<subject>`. Its views have its name, and so has its table when it
  has one of its own. The subject of an operator that needs no model and is keyed by its
  shape is the operator: `gemm`, `ffn_block`. The subject of a whole module of a model,
  keyed by `model_path`, is `<type>_module`. Another way of measuring that module is
  `<type>_<variant>`: `mla_extend`.
- A row that depends on facts of its run has a family prefix, and `<family>_run` holds
  those facts once for every start of the target in a run, with the `position` of the
  start. The families are `server` (a module inside a server process, and what that
  process does with a prompt before its scheduler sees the request: `server_prompt`
  depends on no fact of `server_run` and belongs to `run_model`), `trace` (a kernel
  trace of one step of the whole model; the row is named by the phase of the step) and
  `dspark` (the DSpark worker of a resident Engine; a run starts its Engine once, so
  `dspark_run` has one row per run and no `position`).
- The phase is the column `phase`, `prefill` or `decode`, when both phases have the same
  key columns. A row that exists for one phase, or whose phases differ in columns, has
  the phase at the end of its name.
- A measured point that has the key columns of an existing row is stored as that row: its
  operation names the row, a filter of the operation selects its rows, and `model_path`
  tells models apart. It gets no table of its own.
- Views, triggers and indexes take their names from the table: `collection_<row>`,
  `<object>_<event>`, `ix_<table>_<purpose>` and
  `ux_<table>_<purpose>`. SQLite keeps the names of indexes with those of tables and
  views, so an index needs its prefix.

Columns:

- One thing has one name in every table, in the CollectPlan and in the registry, and one
  name means one thing. Take a word from the table below, or add it there first. An
  operation has one name too: `op.graph_op` and `op.plan_op` repeat `op.name`, or are
  NULL where no op-graph or CollectPlan names the operation.
- A name says what the value is. `num_<things>` is a count, `<thing>_size` a size,
  `<thing>_capacity` the largest size a thing accepts, `<span>_len` a number of tokens of
  one request and `<thing>_dtype` a number format. A value with a unit ends in the unit:
  `_ms`, `_ns`, `_bytes`.
- Model geometry keeps the name the model configuration gives it: `hidden_size`,
  `intermediate_size`, `num_experts`, `head_dim`.
- A truth value reads as a statement: `required`, `in_identity`, `supports_source_work`.
  The place of a member in a list is `position`.
- The key of a table of named things is `name`, and a generated key is `<table>_id`. A
  column that refers to another table has the name of that table (`op`, `gpu`,
  `kernel_source`) or of its generated key (`run_id`).
- Key columns come in one order: how the operation is realized (`kernel_source`,
  quantization or dtype, `exec_mode`), its shape, the parallel sizes, `phase`, and the
  load (`distribution`, `batch_size`, `prefix_len`, `extend_len`, `num_tokens`).

| Word | Meaning |
| --- | --- |
| `prefill`, `decode` | The phases: a forward over prompt tokens, and a forward that adds one token to every request |
| `exec_mode` | How the timed call ran: `eager` or `cuda_graph` |
| `prefix_len`, `extend_len`, `seq_len` | Tokens of one request in the KV cache before a forward, tokens the forward adds (a decode forward adds 1), and their sum: the tokens of the request after the forward, which for a prompt is its length, the tokens of its request after the prefill |
| `num_tokens` | Tokens of the whole batch |
| `tp_size` | Ranks of a tensor-parallel group |
| `attention_dp_size` | Data-parallel copies of the attention, each on `tp_size` ranks with requests of its own; the MoE runs on all their ranks |
| `quant` | Weight quantization of an operator, such as `bfloat16` or `fp8_block` |
| `kernel_source` | What realizes an operation: an operator library, a framework module or a profiler label |
| `attn` | Dense (MHA or GQA) attention as an operator, without projections |
| `fused_moe` | The routed experts of a MoE as one operator |
| `allreduce` | All-reduce of a tensor-parallel group |
| `mla`, `kda` | Module types: the MLA family of attention, DSA included, and Kimi Delta Attention |
| `gdn`, `qsa`, `ple` | Qwen4-Exp: a Gated DeltaNet layer, a full-attention layer with Qwen Sparse Attention, and the n-gram per-layer embedding. The layer groups are `gdn`, `qsa` and `gdn_ple`, the GDN layer that holds the embedding |
| `work`, `segment` | What one call of the DSpark worker had to do (its requests and decode facts), and one of the disjoint parts of that call |
| `acceptance_law` | How a DeepSeek V4.1 server accepts the tokens its draft proposes: the law of the AgentX benchmark, `dspark_match_expected_351_v1`, or `natural` |
| `image`, `source_revision` | What a collect command ran with: the runtime image it measured in, as Docker names it, and the commit of its SimOpus, as Git names it |
| `stdout`, `stderr` | What processes wrote to standard output and to standard error, each as one text |
| `output` | What a command wrote to standard output and standard error together |
| `spec` | What one worker process of a run executes: its unit specification, as JSON |

## Add a row class

1. **Decide what one row is** and name its columns after the plan fields of the
   operation. The [naming rules](#names-of-tables-and-columns) say how a row, its
   tables and its columns are named. Apply the [column rules](#decide-which-columns-a-row-stores): mark what the
   Collection varies `key()`, the measurement `value()`, what one start of the
   target fixes `run_level()`, and leave out what the model or the Collection determines.
2. **Declare the class** in `src/simopus/sdk/perfdb/schema/rows.py` with `__row__`,
   `__collections__` and, when it has run-level columns, `__run_table__` and the column
   `position: Mapped[int] = start()`. Export it from
   `src/simopus/sdk/perfdb/schema/__init__.py`. A row with a vector goes to `vectors.py`
   with hand-written DDL.
3. **Raise the schema version and regenerate the SQL text.** Raise `SCHEMA_VERSION`
   in `src/simopus/sdk/perfdb/schema/types.py`, so that a connection refuses a file
   written before the declaration, then regenerate and review the diff of
   `src/simopus/sdk/perfdb/schema/schema.sql`:

   ```bash
   python -m simopus.sdk.perfdb.schema.ddl
   ```

4. **Point the operation at the row** in the
   [operation registry](#change-the-registry-or-the-dispatch-rows): `collected=True`,
   `row_name="<row>"`, and `row_filter` / `row_constants` when the row class is
   shared or a field is constant. `op_row` fills the row from a point's plan identity by column
   name: a column that no plan field, filter or measured value supplies, and a measured
   value that names no column, are errors of the reduction.
5. **Return rows from the reduction.** `collected.row(op, identity, latency_ms=...)`
   builds the row of an operation's point for the current run; a reduction may also
   construct the row class directly with `run_id=collected.run_id`. Return
   `Reduction(rows=[...], calibration={...})`.
6. **Read it in the prediction** with `db.read_rows(plan_op)` or
   `db.model_rows(model, fill).read_rows(plan_op)`.
7. **Use a PerfDB that has the row.** A PerfDB file written before the declaration has
   no tables for the new row class, and neither a reader nor a collection adds them.

## Released data, trial data and test data

In a PerfDB, runs accumulate: collecting again, more shapes or another
calibration add runs and entries. A recipe reads the runs it names in
`perfdb.collected_at`, so a new run changes its prediction only when the recipe names
it.

The SGLang Simulator reads every completed run of a GPU, framework
and framework release, so a run in your PerfDB directory is its input as
soon as it completes. Collect trial, diagnostic or test data into a separate PerfDB
directory.

Being in the released PerfDB identifies the current prediction source; it does not
certify accuracy or extend model coverage.

The V4.1 Flash native costs of the released PerfDB are completed `dspark_segments` runs
on MI355X, measured on works of the plan of the family under the acceptance law of the
AgentX benchmark. Those of SGLang 0.5.21, the release the Fixed and AgentX server examples
name, hold 617 of the 687 works of the plan at TP2 and 573 of 614 at TP4.
Other runs hold the `server_prompt` rows of the model on
MI355X, of prompts as a chat message and as token ids
([prompts before the scheduler](collector-v41.md#prompts-before-the-scheduler)). A row
collected before 2026-12-11 starts where the server has the decoded request. A row
collected from then on starts at the bytes of the request body: with SGLang 0.5.21 a
request of 131072 token ids takes 14.2 ms there and 1.1 ms in the earlier collection.
These are no native runs; the Simulator reads them with the
other runs of its GPU and release, and a point that several of them hold is answered by
the one that ended last.
The Collector of this checkout collects the model with the SGLang 0.5.22 of the SimOpus
image: the [V4.1 collection](collector-v41.md) page says where rows of SGLang 0.5.21
differ from those it collects.
A query is answered
from the rows of the native runs the prediction reads: the point with the coordinates of the query before a
supported interpolation. An unsupported
interpolation domain remains a gap and does not establish simulation accuracy.

## Implementation map

| Concern | Owner |
| --- | --- |
| Metadata, run core and calibration tables | `src/simopus/sdk/perfdb/schema/core.py` |
| Operation registry and dispatch tables, with their constraints and triggers | `src/simopus/sdk/perfdb/schema/registry.py` |
| The registry of the PerfDB a process works with | `src/simopus/sdk/perfdb/op_registry.py` |
| Dispatch lookups | `src/simopus/sdk/perfdb/dispatch.py` |
| Row classes; the derivation of their tables and views | `src/simopus/sdk/perfdb/schema/rows.py`, `src/simopus/sdk/perfdb/schema/vectors.py`, `src/simopus/sdk/perfdb/schema/derive.py` |
| Creating the schema, rendering `schema.sql` | `src/simopus/sdk/perfdb/schema/ddl.py` |
| The engine of the process | `src/simopus/sdk/perfdb/engine.py` |
| Reading and writing through the mapped classes | `src/simopus/sdk/perfdb/store.py` |
| The runs a prediction reads, model rows | `src/simopus/sdk/perfdb/database.py` |
| From a measured point of an operation to its row object | `src/simopus/sdk/perfdb/op_rows.py` |
| Calibration names and loaders | `src/simopus/sdk/perfdb/calibration.py` |
| Fixed PD TTFT parameters | `src/simopus/sdk/perfdb/pd_ttft.py` |
| Initialization, requiring a PerfDB for collection | `src/simopus/sdk/perfdb/initialization.py` |
| Initialization data: the rows of a new PerfDB | `src/simopus/sdk/perfdb/schema/initial_data.sql` |
| Checking and summarizing a file | `src/simopus/sdk/perfdb/inspection.py`, `src/simopus/sdk/perfdb/gate.py` |
| PerfDB directory resolution | `src/simopus/sdk/perfdb/location.py`, `src/simopus/sdk/perfdb/files.py` |
| Query mode helpers | `src/simopus/sdk/estimator/operations/query.py` |
| Plan identity of a stored row | `src/simopus/sdk/perfdb/row_schema.py` |
| Native runs: stored rows and their acceptance law | `src/simopus/sdk/perfdb/dspark.py` |
| Lookups into the operation registry (`spec_by_plan_op`, `validate_kernel_source`) | `src/simopus/sdk/perfdb/op_registry.py` |
| Reduction of a Collection's records to rows | `src/simopus/sdk/collector/reduce.py`, `src/simopus/sdk/collector/session.py` |
