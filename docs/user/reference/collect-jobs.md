# Collect job reference

A collect job says what `simopus collector --run` collects. This page owns the
job file, every parameter with its command-line option and the complete
plan. To run a first job, follow
[Collect measurements](../collector-guide.md).

A job names no GPU, framework version or PerfDB directory. The visible GPUs
and the installed or explicitly declared framework build identify its platform.
The PerfDB directory is an option of the command.

## Job file

A job is a YAML or JSON file, named `.yaml`, `.yml` or `.json`:

```yaml
schema_version: 3
description: DeepSeek-R1 bring-up, and a GEMM sweep that belongs to no model.
collect:
  r1:
    model: deepseek-ai/DeepSeek-R1
    grid:
      batch_size: [1]
      prefill_extend_len: [128]
      decode_prefix_len: [128]
  gemm_sweep:
    op: gemm
    grid: {m: [1, 128], n: [4096], k: [4096], quant: [bfloat16]}
```

| Parameter | Default | Meaning |
| --- | --- | --- |
| `schema_version` | 3 | Version of the job format; only 3 is read |
| `description` | empty | What the job collects; the [complete plan](#complete-plan) keeps it |
| `collect` | required | The [entries](#entries): a name the author chooses for each |
| `parallel_workers` | 1 | Worker processes for a Collection whose run points may be spread over GPUs, currently `generic/gemm` and the MLA, DSA and KDA module Collections; not a TP or EP size |
| `timeout` | the Collection's own | Seconds one pass of an `engine` Collection may take |
| `server_arguments` | empty | Further `sglang.launch_server` arguments of a `server` Collection, as one shell-quoted string; the parallel layout of the Collection comes after them, and a server whose `GET /server_info` reports another layout is stopped before any request |
| `engine_arguments` | none | `ServerArgs` fields that replace those of an `engine` Collection; Kimi-K3 `trace_decode` takes their `load_format` |
| `acceptance_law` | `dspark_match_expected_351_v1` | How the server of the `dspark_segments` Collection of DeepSeek V4.1 Flash accepts the tokens its draft proposes: `dspark_match_expected_351_v1`, the law of the AgentX benchmark, or `natural`. The [V4.1 collection design](../../developer/architecture/collector-v41.md#the-engine-task) describes both |

A file that holds another key is refused with the path of the key, and so is a
launch parameter (`timeout`, `server_arguments`, `engine_arguments`,
`acceptance_law`) that no Collection of the job reads, a key given twice, a
YAML alias and a file over 16 MiB. A job holds no credential: a
credential-shaped key anywhere in
`engine_arguments` and a credential-shaped flag in `server_arguments` are
refused with their path, never their value, because the job text, the command
line and the complete plan are stored in the PerfDB (table `invocation`); give
credentials to the container. A name is credential-shaped when its last word
is `token` or `key`, or when one of its words is `secret` or `password`; case
does not matter, and `_` and `-` separate words. `api_key`,
`HUGGING_FACE_HUB_TOKEN`, `--api-key` and `--ssl-keyfile-password` are
refused; `max_total_tokens` and `--ssl-keyfile` are accepted. Only the name is
read, so a `ServerArgs` field that is no credential but ends in `token`, such
as `bucket_time_to_first_token`, is refused as well. A relative `checkpoint`
path starts at the directory of the job file, of the file a symbolic link
names, or at the working directory when the entries come from the command
line without a file.

## Entries

An entry names its subject, a `model` or an `op`, and its `grid`:

| Entry | Collects | The run belongs to |
| --- | --- | --- |
| `model` | Every operation of the model over the [model grid](#model-grid) | The model |
| `op` | One operation at the shapes of its [operation grid](#operation-grid) | No model |

| Key | Meaning |
| --- | --- |
| `model` | Model ID, such as `deepseek-ai/DeepSeek-R1` |
| `op` | Operation name, such as `gemm` or `fused_moe` |
| `grid` | Axis to list of values; the entry is the product of its axes |
| `collections` | Model entry: keep only these Collections, by the names of the [catalog](../../developer/reference/collector-measurements.md#catalog) |
| `checkpoint` | Directory shared by every entry for this model. Give one directory per model. See [checkpoint resolution](#checkpoint-resolution) for local files and downloads. |

Several entries may name one model: their work is collected together, each
shape once. The command collects the entries of one model as one run of
that model, its generic Collections included, and all `op` entries as one run
without a model. An entry collects what it names: no point is added to it and no
axis takes a value from the model family. Write a second entry for points
outside the product of the first.

### Model grid

| Axis | Default | Meaning |
| --- | --- | --- |
| `batch_size` | required | Requests of a forward |
| `prefill_extend_len` | none | Tokens a prefill forward adds to a request. Given: prefill is collected |
| `prefill_prefix_len` | `[0]` | Tokens of a request in the KV cache before a prefill forward; a positive value needs a model with a prefix operation |
| `decode_prefix_len` | none | Tokens of a request in the KV cache before a decode forward. Given: decode is collected |
| `target_attention_variant` | derived from each decode prefix | DeepSeek V4.1 Flash DSpark only. Select `candidate_unfiltered`, `candidate_filtered` or both at every `decode_prefix_len`. Each value may appear once. Prefill is unchanged |
| `tp_size` | `[1]` | Ranks of the tensor-parallel group of the attention |
| `attention_dp_size` | `[1]` | Copies of the attention, each on `tp_size` ranks with requests of its own; the MoE runs on all `tp_size × attention_dp_size` ranks. A model whose operations do not describe attention data parallelism, Qwen3-32B-FP8, Kimi-K3, DeepSeek V4 Pro or V4.1 Flash, GLM-5.3-Flash or Qwen3.8-Flash-Next, takes 1: the planner refuses another value and names the model |
| `moe_ep_size` | `[1]` | Expert-parallel size of the MoE; it divides `tp_size × attention_dp_size` and the expert count, and `tp_size × attention_dp_size / moe_ep_size` divides the expert width (`moe_intermediate_size`). A model whose operations do not describe expert parallelism, a dense model or DeepSeek V4.1 Flash, takes 1; Qwen3.8-Flash-Next takes more than 1 |
| `prefill_exec_mode`, `decode_exec_mode` | every mode an operation has | `eager`, `cuda_graph` or both, for the operations of that phase |
| `kv_cache_dtype` | the model's own | `bfloat16`, `fp8` or both; a positive prefix of an MLA model needs `fp8` |

An entry names `prefill_extend_len`, `decode_prefix_len` or both. The planner
limits the tokens an operation processes in one forward to 65,536 and an
all-reduce message to 256 MiB, and refuses an entry that asks for more. For most
operations a decode forward processes one token for each request, so a
`decode_prefix_len` above the limit is accepted; the server modules of DeepSeek
V4 Pro and of Qwen3.8-Flash-Next count the prefix. The MLA prefill of Kimi-K3 counts
`prefill_prefix_len` with `prefill_extend_len`. The
[V4.1 collection design](../../developer/architecture/collector-v41.md#run-points)
describes the run points the `dspark_segments` Collection of DeepSeek V4.1
Flash executes for a grid. The `server_prompt` Collection of that model takes
the prompts of the prefill points, `batch_size` prompts of
`prefill_prefix_len + prefill_extend_len` tokens, and reads the tokenizer of
the `checkpoint` directory, not its weights
([prompts before the scheduler](../../developer/architecture/collector-v41.md#prompts-before-the-scheduler)).

SGLang's `--tp-size 8 --attn-dp-size 8` is `tp_size` 1 and
`attention_dp_size` 8; with `--ep-size 8` it is `moe_ep_size` 8 as well. Such a
point collects the operations the operation graph of the model prices for one
copy of the attention, on the tokens of that copy's `batch_size` requests: the
attention with all heads of the model, the routed experts with a `moe_tp_size`
of `tp_size × attention_dp_size / moe_ep_size`, and the dense MLP and the shared
expert at the widths the graph gives them from `tp_size` or `moe_tp_size`.
SGLang runs the router, the shared expert and the routed experts of that layout
on the rows of all copies, `attention_dp_size` times as many, and gathers and
returns the rows with collectives around them. By default it does the same for
the dense MLP, sharded over all `tp_size × attention_dp_size` ranks; with
`--moe-dense-tp-size 1` each rank runs the dense MLP on its own rows, which is
the dense work such a point collects at `tp_size` 1. The point collects neither
the work on the gathered rows nor those collectives.

### Operation grid

The axes of an `op` entry are the plan fields of the operation, which are the
columns of its rows. `simopus.sdk.describe_registry(FILE)` lists the fields of
every operation of a PerfDB, and the
[measurement reference](../../developer/reference/collector-measurements.md#generic)
describes the operations that need no model:

| Operation | Fields |
| --- | --- |
| `gemm` | `m`, `n`, `k`, `quant` |
| `ffn_block` | `num_tokens`, `hidden_size`, `intermediate_size`, `tp_size`, `quant` |
| `attn_prefill` | `batch_size`, `extend_len`, `num_heads`, `num_kv_heads`, `head_dim`; optional `attn_dtype`, `kv_cache_dtype` (default `bfloat16`) and `residual_hidden_size` |
| `attn_decode` | `batch_size`, `prefix_len`, `num_heads`, `num_kv_heads`, `head_dim`; the same optional fields |
| `fused_moe` | `quant`, `num_tokens`, `hidden_size`, `moe_intermediate_size`, `num_experts_per_tok`, `num_experts`, `moe_tp_size`, `moe_ep_size`, `distribution` |
| `allreduce` | `tensor_dtype`, `tp_size`, `size_bytes` |

Two more axes select how a shape is realized. `exec_mode` is `eager` or
`cuda_graph`; omitted, a `gemm` or `fused_moe` shape is collected in both
modes, an `ffn_block` shape as `cuda_graph` and an attention shape as `eager`;
`allreduce` has no `exec_mode`. `kernel_source` names a library; omitted, the shape is collected on
every kernel source the dispatch rows of the PerfDB select for the operation,
its quantization and the execution mode. `allreduce` is collected with
`rccl` only, and another `kernel_source` is refused. A field the operation
does not have is refused, and so is an operation whose rows belong to a model:
collect it through a `model` entry. An `op` entry takes the six operations of
the table.

## Command line

Every parameter of the job has an option of `simopus collector --run`, and a
value on the command line replaces the value of the file:

| Parameter | Option |
| --- | --- |
| `description`, `parallel_workers`, `timeout`, `server_arguments`, `acceptance_law` | `--description`, `--parallel-workers`, `--timeout`, `--server-arguments`, `--acceptance-law` |
| `engine_arguments` | `--engine-arguments '{"tp_size": 2}'`: a JSON mapping, merged into the mapping of the file; repeatable |
| `collect` | `--collect '{"NAME": {...}}'`: a JSON mapping of entries, merged into the entries of the file; repeatable |

`schema_version` is a key of the file only. A value of `--server-arguments`
or `--description` may start with a dash
(`--server-arguments --disable-cuda-graph`).

```bash
# replace one axis of the entry r1, then give the model its weights
simopus collector --run --config job.yaml \
  --collect '{"r1": {"grid": {"batch_size": [4]}}}' \
  --collect '{"r1": {"checkpoint": "/models/r1"}}'

# no file: one operation at one shape
simopus collector --run \
  --collect '{"g": {"op": "gemm", "grid": {"m": [128], "n": [4096], "k": [4096], "quant": ["bfloat16"]}}}'
```

Every `--collect` and `--engine-arguments` is merged into the file key by
key, in the order given, so two values may change different fields of one
entry. A merged entry keeps what the command line does not name: the first
command leaves the other axes of `r1` and every other entry as the file has
them. A name the file does not hold adds an entry.

These options are not parameters of a job, and a job file that holds one is
refused. `--config`, `--perfdb-dir`, `--write-plan`, `--plan`, `--framework-build`
and `--image` may be given once:

| Option | Use |
| --- | --- |
| `--config FILE` | The job file |
| `--framework-build BUILD`, `--operator-library NAME=VERSION`, `--image IMAGE` | Describe the software on this host for a job or complete plan. See [recorded software versions](cli.md#recorded-software-versions) |
| `--perfdb-dir DIR` | Directory of the PerfDB to collect into; default `SIMOPUS_PERFDB_DIR` |
| `--parallel-gpus INDICES`, `--worker-stagger-sec SECONDS`, `--dist-init-attempts N` | Logical devices for independent workers, start delay and attention module rendezvous attempts. See the [CLI reference](cli.md#collector---run) |
| `--dry-run` | Check and assess the collection, then stop; see the [CLI reference](cli.md#dry-run) |
| `--write-plan FILE` | Write the [complete plan](#complete-plan) of the job, as JSON for a `.json` file and as YAML otherwise. It needs the platform and is refused where no GPU and framework are visible, and it does not write over the job file |
| `--plan FILE` | Collect a complete plan instead of a job; it fixes all job parameters and accepts the local execution options |

## Complete plan

The complete plan is what a job means on one platform: for every run, the
operations, shapes and kernel sources it collects, with the launch
parameters and the job it came from. The platform is observed
where the command runs: the GPU model of the visible devices and the installed
framework build or the local `--framework-build` value.

```yaml
schema_version: 4
platform: {gpu: mi355x, framework: sglang, framework_build: 0.5.22.dev7+g01}
runs:
  - model: deepseek-ai/DeepSeek-R1
    plan: {...}            # a CollectPlan: operations, shapes, kernel sources
  - model: deepseek-ai/DeepSeek-V4.1-Flash
    plan: {...}
  - model: null            # the operations that belong to no model
    plan: {...}
launch:
  checkpoint: {deepseek-ai/DeepSeek-V4.1-Flash: /models/flash}
  parallel_workers: 1
  timeout: null
  server_arguments: ""
  engine_arguments: {}
  acceptance_law: null
source: {description: "...", job: "<text of the job file>", command: [...]}
```

- **It repeats a collection.** A plan holds everything a collection needs, so
  `simopus collector --run --plan FILE` accepts local execution options and `--dry-run`. It collects into the PerfDB that `--perfdb-dir` or
  `SIMOPUS_PERFDB_DIR` names. `launch.checkpoint` maps each model to the
  absolute directory of its weights.
- **It is checked where it is read.** `runs` is a nonempty list; every part
  names the model of its CollectPlan (`null` for operations without a
  model); the launch values are checked as job parameters;
  `launch.checkpoint` maps models to absolute directories; `platform` and
  `source` have their types. Where no GPU is visible a plan is not collected,
  as a job is not, and nothing is stored.
- **Every collection stores its plan.** The table `invocation` of the PerfDB
  holds the command line and the complete plan of each collect command, and
  every run names its invocation. Write the stored plan to a file and collect
  it with `--plan` to repeat that collection; `--plan` refuses a plan that
  another complete-plan version stored:

  ```bash
  sqlite3 /data/perfdb/perfdb.sqlite \
    "SELECT plan FROM invocation WHERE invocation_id = 3" > plan.json
  ```

- **It belongs to its platform.** The models a plan may name and the
  operations of a model follow from the GPU and the framework release, which
  is the release of the build. `--plan` is refused where the GPU or the
  framework release differs. Write the plan where the job will run: on a
  machine that shows no GPU and no framework, `--write-plan` is refused.

The [schema reference](../../developer/reference/schemas.md#collectplan-v2)
describes the CollectPlan of a run. A CollectPlan names no platform.

## Checkpoint resolution

Before a collection starts, the routed tasks determine which models read
trained weights. For each such target, the Collector reuses local files or
downloads the missing checkpoint with `huggingface_hub` using the model ID.
The invocation records the resolved directory in `launch.checkpoint`.

- With no directory, a local collection checks the default Hugging Face cache
  and fetches the default revision on a miss. The Hub client reads its usual
  credentials, including the saved token file.
- A path ending in `models--ORG--MODEL/snapshots/COMMIT` selects that cache
  and full Hub commit. The Collector checks `config.json` and the indexed
  shards before fetching missing files. If the Hub reuses an empty cached
  file, the Collector fetches that file again at the same revision.
  Mount the whole cache so links to
  `blobs/` work. When no index is present, a numbered shard set must
  contain every part. A missing or empty custom directory receives a local
  copy. In a nonempty custom directory without complete weights, the
  Collector uses a separate Hub snapshot below that directory. The invocation
  names the snapshot and the original loose files stay untouched.
- [Daemon sites](../../../.github/scripts/collection/README.md#site-settings)
  require a named snapshot for automatic downloads. An approved site can
  prepare it in the node cache before mounting it read-only. The measurement
  container stays offline.
- A dry run never downloads. Tasks that read only a configuration or tokenizer
  need those files locally. These include a dummy target and Flash
  `server_prompt`. A separate draft uses its own local directory. A bundled
  draft that loads trained weights requires the target snapshot.

A server Collection checks the directory's `config.json` against the model's
bundled `architectures` and `quantization_config` before storing any rows.

## Collect without weights

The Collections that load a checkpoint can run on random weights, with SGLang's
`dummy` load format: `server_arguments: "--load-format dummy"` for a `server`
Collection, `engine_arguments: {load_format: dummy}` for an `engine` Collection
and for Kimi-K3 `trace_decode`. `trace_decode` takes no other field of them: a job
that reaches no `engine` Collection is refused when its `engine_arguments` hold
another field. A dummy target reads its configuration and, where needed, its tokenizer.

For the V4.1 Engine, `engine_arguments.speculative_draft_model_path` can name a
separate draft directory. The bundled draft uses the target's `checkpoint` by default.
The draft inherits `load_format` unless `speculative_draft_load_format` overrides it.
The dry run checks `config.json` in each directory and checks the indexed weight
shards wherever a model loads weights. For example, a dummy target and an `auto`
draft in separate directories need shards only in the draft directory. When they
share a directory, it needs shards if either model loads them.

The job, and with it the load format, is stored
with the runs (table `invocation`). Such a run tests the collection and the
storage of its rows: its rows do not describe the trained model, so collect it
into a PerfDB of its own, not into one that predictions read.

## Scope and limits

- A job, a plan or a dry
  run without a blocker does not establish that its GPU domain was executed,
  and a completed job does not establish prediction accuracy; the
  [validation scope](../../developer/validation.md) records what was run on
  hardware.
- An `op` entry stores rows of the operation and no calibration entry. A model
  is ready for prediction when the rows of completed runs cover the plan of
  the model, whichever job collected them.
- The operations and kernel sources a job can name are those the PerfDB it
  collects into registers. A new job file does not add support for a GPU, a
  framework release or a model.
