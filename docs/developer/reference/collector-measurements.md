# Collector measurements

This reference lists the Collections of the catalog and states, for each, what
is inside the timed region, which clock stamps it, the pass sequence, the facts
recorded with a run point and what the rows of a run hold. The
[collector architecture](../architecture/collector.md) explains the entities.
The collection adapter modules under `src/simopus/sdk/collector/adapters/` are the source of
truth.

## Catalog

`list_collections()` returns the catalog from the code. There is one
collection adapter per model, plus the model-free `generic`:

| Collection adapter | Model |
| --- | --- |
| `generic` | — |
| `qwen3-32b-fp8` | `Qwen/Qwen3-32B-FP8` |
| `qwen3.5-397b-a17b` | `Qwen/Qwen3.5-397B-A17B` |
| `qwen3.8-2.4t-a95b-quark-mxfp4` | `amd/Qwen3.8-2.4T-A95B-Quark-MXFP4` |
| `deepseek-r1` | `deepseek-ai/DeepSeek-R1` |
| `deepseek-r1-0528-mxfp4` | `amd/DeepSeek-R1-0528-MXFP4` |
| `deepseek-v3.2` | `deepseek-ai/DeepSeek-V3.2` |
| `glm-5.2` | `zai-org/GLM-5.2` |
| `glm-5.2-mxfp4` | `amd/GLM-5.2-MXFP4` |
| `glm-5.3` | `zai-org/GLM-5.3` |
| `kimi-k3` | `moonshotai/Kimi-K3` |
| `deepseek-v4-pro` | `deepseek-ai/DeepSeek-V4-Pro` |
| `deepseek-v4.1-flash` | `deepseek-ai/DeepSeek-V4.1-Flash` |
| `glm-5.3-flash` | `zai-org/GLM-5.3-Flash` |
| `qwen3.8-flash-next` | `Qwen/Qwen3.8-Flash-Next` |

`qwen3-32b-fp8`, `qwen3.5-397b-a17b` and `qwen3.8-2.4t-a95b-quark-mxfp4` declare
no Collection: every operation those models need is supplied by `generic`. The
other collection adapters declare the Collections below. Plan work items reach a
Collection by operation. Every Collection has a reduction, which stores rows of
the row classes named here; the [schema reference](schemas.md#row-classes) lists
their columns.

| Collection | Collection adapters | Operations | Task | Timer (clock) | Row class |
| --- | --- | --- | --- | --- | --- |
| `gemm` | `generic` | `gemm` | simple | simple (`perf_counter`) | `Gemm` |
| `ffn_block` | `generic` | `ffn_block` | simple | simple (`perf_counter`) | `FfnBlock` |
| `attn_prefill` | `generic` | `attn_prefill` | simple | simple (`perf_counter`) | `Attn` |
| `attn_decode` | `generic` | `attn_decode` | simple | simple (`perf_counter`) | `Attn` |
| `fused_moe` | `generic` | `fused_moe` | simple | simple (`perf_counter`) | `FusedMoe` |
| `allreduce` | `generic` | `allreduce` | torchrun | simple (`perf_counter`) | `Allreduce` |
| `calibration` | `generic` | `predictor_calibration` | simple | simple (`perf_counter`) | None: [calibration entries](#generic) |
| `mla_prefill` | `deepseek-r1`, `deepseek-r1-0528-mxfp4`, `deepseek-v3.2`, `glm-5.2`, `glm-5.2-mxfp4`, `glm-5.3`, `kimi-k3`, `glm-5.3-flash` | `mla_prefill_module` | simple | simple (`cuda_event`) | `MlaModule` |
| `mla_decode` | `deepseek-r1`, `deepseek-r1-0528-mxfp4`, `deepseek-v3.2`, `glm-5.2`, `glm-5.2-mxfp4`, `glm-5.3`, `kimi-k3`, `glm-5.3-flash` | `mla_decode_module` | simple | simple (`cuda_event`) | `MlaModule` |
| `mla_extend` | `deepseek-r1` | `mla_extend_module` | simple | simple (`cuda_event`) | `MlaExtend` |
| `mla_ragged_extend` | `deepseek-r1` | `mla_ragged_extend_module` | simple | simple (`cuda_event`) | `MlaRaggedExtend` |
| `kda_prefill` | `kimi-k3`, `glm-5.3-flash` | `kda_prefill_module` | simple | simple (`cuda_event`) | `KdaModule` |
| `kda_decode` | `kimi-k3`, `glm-5.3-flash` | `kda_decode_module` | simple | simple (`cuda_event`) | `KdaModule` |
| `latent_moe` | `kimi-k3` | `kimik3_latent_moe_prefill_module`, `kimik3_latent_moe_decode_module` | torchrun | simple (`cuda_event`) | `MoeModule` |
| `trace_decode` | `kimi-k3` | `kimik3_decode_component` | torchrun | rocprof (`rocprof`); its pass `step`: simple (`perf_counter`) | `TraceDecode` |
| `server_modules` | `deepseek-v4-pro` | `dsv4_c128_prefill_module`, `dsv4_c4_prefill_module`, `dsv4_c128_decode_module`, `dsv4_c4_decode_module`, `dsv4_moe_prefill_module`, `dsv4_moe_decode_module` | server | profiler (`profiler`) | `ServerAttnModule`, `MoeModule` |
| `server_modules` | `qwen3.8-flash-next` | `qwen4exp_gdn_prefill_module`, `qwen4exp_gdn_ple_prefill_module`, `qwen4exp_qsa_prefill_module`, `qwen4exp_moe_prefill_module` and the four `_decode_module` operations of the same stages | server | profiler (`profiler`) | `ServerAttnModule`, `MoeModule` |
| `dspark_segments` | `deepseek-v4.1-flash` | `dsv41_dspark_segment_module` | engine | simple (`cuda_event`) | `DsparkSegmentPrefill`, `DsparkSegmentDecode` |
| `server_prompt` | `deepseek-v4.1-flash` | `server_prompt` | simple | simple (`perf_counter`) | `ServerPrompt` |

The tasks of `gemm`, `ffn_block`, `attn_prefill`, `attn_decode`,
`fused_moe`, the four `mla_*` Collections, `kda_prefill` and `kda_decode`
isolate kernel sources: every kernel source of their run points executes in a
worker process of its own, started with the settings of that source
([one process per kernel source](../architecture/collector.md#one-process-per-kernel-source)).
The Kimi-K3 workers among them keep AITER on and the tuned geometry of the MLA
decode kernel, as the model is served: their kernel source, `triton`, names the
attention backend.
The sections below name the regions of each Collection.
[DeepSeek V4.1 Flash collection](../architecture/collector-v41.md) describes
the Engine Collection.

## How a run point is executed

The simple task and every rank of the torchrun task execute a run point the
same way. A builder turns the run point's inputs into prepared callables.

1. The builder's `setup` runs once, untimed (for example filling a KV history).
2. The pass's warmups run untimed.
3. When the builder asks for a graph, each callable is captured into a CUDA
   graph and its replay replaces it. A capture that fails raises; eager
   execution is never timed in its place.
4. For each repetition, `before_each` runs untimed, then the region's
   callable is called between the start mark and the end mark.
5. The marks are resolved into samples after the last repetition.

Every sample stores the clock that timed it:

| Clock | Timer | What the two marks are |
| --- | --- | --- |
| `perf_counter` | simple | At both edges the GPU is synchronized, when the task supplies a `sync` function, and then the host clock is read |
| `cuda_event` | simple | A `torch.cuda.Event` is recorded on the stream at both edges. The elapsed time is read after the timed interval, so nothing synchronizes inside it |
| `graph_event` | simple | A HIP timing event that is a node of the captured graph, at both edges; it is stamped at every replay |
| `stub` | simple | No mark and no measurement: every call of an occurrence takes 1 ms. No Collection of the catalog names this clock |
| `profiler` | profiler | A span named `simopus:<region>` in a `torch.profiler` (Kineto) trace |
| `rocprof` | rocprof | A marker kernel `simopus_marker_<n>` in the `rocprofv3` kernel trace |

One occurrence of a region is one sample. A sample spans `window` consecutive
calls of the region's callable; its time per call is its duration divided by
that count.

Facts every Collection may record:

| Fact | Meaning |
| --- | --- |
| `unsupported` | The stack cannot execute the run point: the pass and the reason. The point has no sample |
| `unpaired_end` | An in-process marker reached an end edge without its start edge: the region and the count |
| `unpaired_start` | A start edge was still open when the marker was flushed between timed intervals. The open occurrence is dropped and counted: the region and the count |

Passes below are written `warmups / repetitions`, and
`warmups / repetitions × window` when one sample spans several calls.

## What a run stores

A run stores the rows of the reductions of its Collections, as objects of a PerfDB
row class. The samples and facts the reduction reads are not stored. The
[catalog](#catalog) names the row class of each Collection, the
[schema reference](schemas.md#row-classes) lists the columns of every row
class, and the sections below state the statistic of each Collection under
**Row**. Latencies are in milliseconds.

A row is stored and read through the view `collection_<row>`, where `<row>` is
the snake-case name of the row class, for example `collection_gemm` or
`collection_mla_module`. A prediction reads the rows of the completed runs it
names.

Columns carry the CollectPlan field names. A
field the model determines, such as the quantization of an MLA module, is not
stored: `model_path` names the model. A constant of a Collection, such as the
kernel source of a module that has one implementation, is not stored either.

### What a reduction works with

The [collector architecture](../architecture/collector.md#what-a-run-stores)
describes the reduction hook: a function from a `Collected` to a `Reduction`.
The reduction module (`src/simopus/sdk/collector/reduce.py`) holds what every
reduction shares:

| Shared part | What it does |
| --- | --- |
| `Collected.samples`, `Collected.facts`, `Collected.fact` | Select the records of one run point: the samples by region, pass and rank, the facts by key |
| `Collected.latency_ms`, `latency_ms` | Reduce the samples of one region to a time per call: an inner statistic over each round, an outer statistic over the rounds. `Pass.rounds` splits the repetitions of a pass into equal consecutive rounds; it does not change what executes |
| `Collected.row` | Build the row object of one measured point of an operation |
| `Collected.earlier` | Return the rows of one row class that the run holds already, stored by the Collections executed before this one in the same `collect` call |

`Collected.row(op, identity, **values)` returns the row object of the
operation's row class. The identity holds the plan fields of the point and,
for an operation measured per kernel library, `kernel_source`. The row gets
the run id and, for a
model-specific row class, the model of the collection adapter as `model_path` unless the
run point names one. A column the operation fixes for all of its rows takes
that value, for example `phase`, or `extend_len`, which is 1 in a decode row.
An optional plan field the point leaves out takes the
field's default, or the text `unrecorded` when the field has none. `ReductionError`
is raised when the point misses a column of its row class, names a kernel
source its operation does not accept or differs from a constant of the
Collection. A reduction may also build objects of a row class directly.

A run point with the fact `unsupported` has no row.

## Generic

The `generic` collection adapter supplies the operations that do not depend on a model. Its
builders call a kernel with synthetic inputs of the planned shape.

| Collection | Inside the region `kernel` | Pass `main` | Run-point inputs |
| --- | --- | --- | --- |
| `gemm` | One GEMM through the SGLang quantization method of its dtype: `UnquantizedLinearMethod.apply` for `bfloat16`, `Fp8LinearMethod.apply` for `fp8`, the AITER block-scale kernel for `fp8_block` | Eager: 16 / 160 in 5 rounds; 48 / 512 in 8 rounds when `m` is at most 8. In a graph: 16 / 1 × 160; 48 / 1 × 512 when `m` is at most 8 | `m`, `n`, `k`, `quant`, `exec_mode` (optional), `kernel_source` |
| `ffn_block` | The gate, up and down GEMMs of a dense MLP block as one call, sized per tensor-parallel rank | 16 / 1 × 50 | `num_tokens`, `hidden_size`, `intermediate_size`, `tp_size`, `quant`, `exec_mode`, `kernel_source` |
| `attn_prefill` | The `RadixAttention` forward on the EXTEND path, on a mock model runner and forward batch | 3 / 1 × 10 | `batch_size`, `extend_len`, `num_heads`, `num_kv_heads`, `head_dim`, `attn_dtype`, `kv_cache_dtype`, `exec_mode`, `kernel_source` |
| `attn_decode` | The `RadixAttention` forward of one decode token per request against a history KV. The untimed setup fills the history | 3 / 1 × 10 | As `attn_prefill`, with `prefix_len` in place of `extend_len` |
| `fused_moe` | `FusedMoE.forward` through AITER, the kernel serving runs | In a graph: 5 / 1 × 10. Eager: 50 / 1 × 50 | `quant`, `num_tokens`, `hidden_size`, `moe_intermediate_size`, `num_experts_per_tok`, `num_experts`, `moe_tp_size`, `moe_ep_size`, `distribution`, `exec_mode` (optional), `kernel_source` |
| `calibration` | AITER's fused add + RMSNorm on a `[batch_size * isl, hidden_size]` BF16 tensor | 20 / 1 × 100 | `model_path`, `hidden_size`, `batch_size` 1, `isl` 128 |

- An eager `gemm` is sampled call by call, one sample per call, in rounds of
  32. Points with `m` at most 8 are so short that timer and launch overhead
  dominate one sample, so they take more samples, in rounds of 64. A `gemm`
  whose `exec_mode` is `cuda_graph` is captured into a CUDA graph after the
  same warmups and timed as one window over as many replays as the eager
  schedule has timed calls. A `fp8_block` GEMM whose `n` or `k` is below 128 or
  not a multiple of 128 is unsupported.
- Every other Collection times one host-clock window over its calls after the
  warmups: one sample per run point.
- `gemm` and `fused_moe` are collected per execution mode. `exec_mode` is `eager`
  or `cuda_graph`; any other value fails the run point. The field is
  optional in a plan file. A run point that names none is timed in the
  default of its Collection: a `gemm` eagerly and a `fused_moe` inside a graph,
  because serving runs the decode MoE inside the decode graph.
- `ffn_block` and `fused_moe` time the graph replay when `exec_mode` is
  `cuda_graph`. An eager `fused_moe` pays launch and sort overhead on every call,
  hence its longer schedule. `attn_prefill` and
  `attn_decode` are eager unless `exec_mode` is `cuda_graph`. Their mock forward
  batch gives the cache locations of its new tokens as int64, as SGLang's own
  batches do: the FP8 KV write of SGLang computes the offset of a slot in the
  dtype of the locations.
- `fused_moe` supports the dtypes `bfloat16`, `fp8_block`, `fp4` and `mxfp4` with
  the kernel source `aiter`. Each dtype builds the SGLang `FusedMoE` layer
  with its own native weight preparation: unquantized BF16 weights filled in
  place, block-FP8 weights with block scales, or packed MXFP4 weights. A BF16
  layer is built for one run point and released after it; a BF16 layer that
  did not select the AITER runner is unsupported. `num_experts` is the
  routed-expert count. The Collection records the fact
  `moe_default_kernel_config`: whether SGLang logged that the shape has no
  tuned kernel configuration and fell back to a generic one. The reduction
  logs a warning for such a run point; its row is stored as any other.
- The BF16 `gemm` builder compares the binding SGLang cached at import with
  the requested source and fails the run point when they disagree; it never
  changes a framework flag.
- `calibration` is reached through the companion operation
  `predictor_calibration` of a CollectPlan, so it executes after the Collections of
  the plan's tasks. It has one run point per model of the plan, authored from the
  model's hidden size.

`allreduce` runs in a torchrun launch:

| Collection | Inside the region `collective` | Pass `main` | Run-point inputs |
| --- | --- | --- | --- |
| `allreduce` | SGLang's `tensor_model_parallel_all_reduce` on the tensor-parallel group of the launch, over a tensor of `size_bytes` bytes | 3 / 1 × 10 | `tensor_dtype`, `tp_size`, `size_bytes` |

The launch has `tp_size` ranks; run points with the same `tp_size` share one
launch. Every rank times the same window of collectives, with the clock
`perf_counter`.

**Row.** One row per run point, with the plan fields of the run point.

| Collection | `latency_ms` |
| --- | --- |
| `gemm` | Eager: the median over the rounds of the median of each round. In a graph: the time per replay of the window |
| `ffn_block` | The time per block of the window |
| `attn_prefill` | The time per forward of the window |
| `attn_decode` | The time per forward of the window |
| `fused_moe` | The time per forward of the window |
| `allreduce` | The time per all-reduce of the window on rank 0 |
| `calibration` | No row; see below |

The latencies of these six rows are rounded to four decimals.

The execution mode is a key column of a `Gemm` and a `FusedMoe` row: prediction
looks a cost up by `exec_mode`, so the prefill and the decode phase can
read different costs of one shape. A row of a run point that names no mode
holds `unrecorded`; the
[PerfDB design](../architecture/perfdb.md#rows-without-a-recorded-execution-mode)
states when a query of an explicit mode may use such a row.

`calibration` stores no row. Its reduction returns calibration entries, which
the session stores by name:

| Name | Value |
| --- | --- |
| `layer_overhead/<run_id>/<model>` | One entry per probed model. `micro_overhead_ms_per_layer` is the time per probe call of the window, times two (a layer runs the fused add + RMSNorm before attention and before the MLP). The entry also holds `micro_benchmark_ms_per_iter` (the time per probe call), `hidden_size`, `batch_size`, `seq_len`, `norms_per_layer`, `micro_overhead_samples` (the number of timed calls) and `source` |
| `pipeline_bubble/<run_id>` | `pp_bubble_source` and, when the bubble can be derived, `pp_bubble_per_extra_rank`: the upper quartile of the all-reduce latencies of messages up to 1 MiB over the median of those of 16 MiB and more, kept within 0.02 and 0.15 |

The bubble is derived from the `Allreduce` rows the run holds already: those the
Collections executed before the probe in the same `collect` call stored. It needs at least three small and two large
messages; without them the entry names the reason under `pp_bubble_source`
and has no bubble. An entry of the same name is replaced.

> Native dense-hybrid module development is taught in the [Qwen3.8-27B patch tutorial](../../examples/model-support/qwen38/README.md).

## MLA and DSA attention modules

DeepSeek-R1, DeepSeek-R1-0528-MXFP4, DeepSeek-V3.2, GLM-5.2, GLM-5.2-MXFP4,
GLM-5.3, Kimi-K3 and GLM-5.3-Flash time one attention module of a loaded model. A
fixture builds a
dummy-weight SGLang `ModelRunner` from the bundled model configuration, cut to
two layers. The builder constructs requests and a forward batch on the
runner's pools and hands back the forward of `model.layers.0.self_attn` as
the callable `module`. Each run point has a fresh worker process, even when the
next point uses the same model configuration and kernel source. Warmup, graph
capture and all timed forwards share that point's runner. The worker exits
before the next point starts on its device, releasing SGLang's process state
and GPU allocations. [Parallel workers](../runbooks/standard-collection.md#parallel-workers)
spread the points over several devices.

All of these Collections time one region, `module`.

| Collection | Inside the region `module` | Pass `main` |
| --- | --- | --- |
| `mla_prefill` | The module forward over `batch_size * extend_len` new tokens after `prefix_len` KV slots per request, which an earlier chunk of the request allocated and no forward wrote. The QKV latent is a prefilled buffer, so the QKV-A projection is not included | 5 / 10 |
| `mla_decode` | The module forward over one new token per request against `prefix_len` allocated KV slots. The QKV latent is a prefilled buffer | 10 / 2 × 10 |
| `mla_extend` | The module forward over the new tokens of every request, on top of prefix KV that a real forward wrote. The model's own QKV-A projection runs inside | 10 / 30; 10 / 31 for a graph replay |
| `mla_ragged_extend` | As `mla_extend`, with a prefix length and an extend length per request (`prefix_lens`, `extend_lens`) | 10 / 30; 10 / 31 for a graph replay |

DeepSeek-R1 has all four Collections. DeepSeek-R1-0528-MXFP4, DeepSeek-V3.2,
GLM-5.2, GLM-5.2-MXFP4, GLM-5.3, Kimi-K3 and GLM-5.3-Flash have `mla_prefill` and
`mla_decode`.

SGLang can allocate fewer KV slots than the fixture requests. The worker rounds
each request up to a whole page and records the point as `unsupported` if the
sum exceeds its runner's allocated capacity. Before timing, the builder runs the forward once.
A point that runs out of device memory is also recorded as `unsupported`.
The GPU is synchronized before every repetition, outside the timed interval.
With `exec_mode` `cuda_graph` the forward is captured after warmup and the
replay is timed.

| Fact | Meaning |
| --- | --- |
| `outer_cuda_graph` | Whether the timed call is a graph replay |
| `runner` | The KV pool size of the runner and the `ServerArgs` fields the collection adapter added |
| `hidden_scale` | Extend Collections: the factor the synthetic hidden states were scaled by so an FP8 KV cache holds nonzero values |

**Row.** One row per run point, with the plan fields of the run point and the
model of the collection adapter as `model_path`. The module runs on one rank: `num_heads`
is the head count of that rank. `exec_mode` says whether the forward was
timed eagerly or as a graph replay.

| Collection | Timed after the warmups | `latency_ms` |
| --- | --- | --- |
| `mla_prefill` | 10 forwards, one sample each | The mean of the last 8; the first two are left out |
| `mla_decode` | 2 windows of 10 forwards | The time per forward of the second window |
| `mla_extend` | 30 forwards, one sample each; 31 replays of a captured graph | The median of the last 30; the first replay of a graph is left out |
| `mla_ragged_extend` | As `mla_extend` | As `mla_extend` |

A `MlaRaggedExtend` row holds the index of its run point as `point` and the
requests of the batch as `requests`, a list of `[prefix_len, extend_len]`
pairs.

The repetitions that are left out run in the timed mode: the first forwards
after warmup, and the first replays of a captured graph, are slower than the
ones that follow. Latencies are rounded to four decimals. The samples of a
run point that executed are exactly one of the module for every repetition
of its pass, including the repetitions left out of the statistic. A
sample must belong to that pass and region, and a sample with a zero duration
contributes wherever the statistic uses its repetition. If samples cannot
be matched to their repetitions, the reduction fails. Its worker stores no
row, and the run ends `failed`. A run point that the stack could not execute
has no samples and no row.

What the collection adapter classes decide for the runner:

| Collection adapter | Decision |
| --- | --- |
| All | The dummy weights are built at the precision of the run point (`quant`): `bfloat16` drops the quantization section, `fp8_block` writes block-scaled FP8. With the kernel source `aiter`, a head count outside 4, 8, 16, 32, 64, 128 is unsupported |
| `deepseek-r1` | Each prefix-prefill or extend point sizes its runner with a floor of `8 * (8192 + 1024)` KV slots before headroom |
| `deepseek-v3.2`, `glm-5.2`, `glm-5.2-mxfp4`, `glm-5.3` | Loaded as `deepseek_v3` with the sparse-attention backend `tilelang` and 64-slot KV pages. A graph decode batch above 256 is unsupported |
| `glm-5.2`, `glm-5.2-mxfp4`, `glm-5.3` | A cache kernel for 256-wide value heads; on SM 10.0 devices short prefills stay on the sparse path |
| `kimi-k3` | The language backbone is presented as SGLang's `kimi_linear` model with a small MoE. Self-attention stays BF16 under `fp8_block` |
| `glm-5.3-flash` | SGLang's own `Glm5NextForConditionalGeneration`, cut to one sparse-attention and one delta-attention layer with dense FFNs, the measured type first. `fp8_block` keeps the checkpoint's quantization: its BF16 modules are renamed from the first layer of each attention type to the layer of that type. Sparse attention runs on SGLang's `dsa` backend with TileLang kernels and 256-slot KV pages, which hold whole pooled index groups (`index_kpool` 4). A graph decode batch above 256 is unsupported. The unmeasured sparse layer of a KDA point keeps one index key per token: without Aiter (`triton`) SGLang pages sparse attention by single tokens. Serving runs the delta attention with Aiter, which on gfx950 sends the BF16 output projection of a batch of up to 64 tokens to Aiter's Triton `gemm_a16w16`; the KDA rows time `torch`'s linear there |

The FFNs of GLM-5.3-Flash are rows of the generic Collections: the shared expert
as `gemm` and `ffn_block` rows over the tensor-parallel group, the routed experts as
`fused_moe` rows of 288 experts with 8 per token. At TP4 and TP8 without expert
parallelism on gfx950, SGLang serves both as one fused kernel of 289 experts with 9
per token, the shared expert always selected. No Collection measures that kernel; the
[GLM5NEXT family](../../../src/simopus/sdk/estimator/models/umd/templates/glm5_next.py)
prices the two parts as separate work.

## Kimi-K3

Besides `mla_prefill` and `mla_decode`, the `kimi-k3` collection adapter has four
more Collections. `glm-5.3-flash` has the two delta-attention ones too.

| Collection | Pass `main` |
| --- | --- |
| `kda_prefill` | 5 / 10 |
| `kda_decode` | 10 / 2 × 10 |
| `latent_moe` | 5 / 10 in a rank group; 5 / 1 × 10 on one rank |
| `trace_decode` | Its passes are `step`, 20 / 3 × 20, and `trace`, 20 / 3 |

**`kda_prefill`, `kda_decode`.** The delta-attention module, timed and
reduced like `mla_prefill` and `mla_decode`. Layer 0 of the dummy model is a delta-attention layer and
layer 1 a full-attention layer (a sparse-attention layer for GLM-5.3-Flash). Delta attention keeps convolution state where
MLA keeps a KV cache, so the run point's `conv_state_dtype` is the runner's
cache dtype. A Kimi-K3 graph replay is supported only for SGLang's own
`KimiK3DeltaAttention`.

**`latent_moe`.** The region `forward` is one call of `KimiK3MoE.forward`:
router, shared experts, latent projections, routed experts, normalization and
the tensor-parallel all-reduce. The module is built from the model
configuration with synthetic weights, in a rank group of `moe_tp_size * moe_ep_size`
ranks; one rank runs in a real one-rank group. Inputs realize balanced
routing. Every rank records its samples. With `exec_mode` `cuda_graph` the
call is the replay of a graph captured in the group's capture context; an
eager point warms up twice as long, 10 forwards. A rank group times its 10
forwards one by one, and a single rank times them in one window. The ranks form
one tensor-parallel group; with `moe_ep_size` above 1 each of them holds
`num_experts / moe_ep_size` whole experts, as SGLang's `--tp-size N --ep-size
moe_ep_size` without an all-to-all backend places them. The module supports the
kernel source `aiter` and MXFP4 experts.

Of the two operations the Collection supplies, the plans hold
`kimik3_latent_moe_prefill_module` only: the graph of Kimi-K3 builds its
LatentMoE node for the prefill. `kimik3_latent_moe_decode_module` is declared
and registered, and no maintained job plans a run point of it.

**Row.** One `MoeModule` row per run point, with the plan fields of the run
point. The ranks
execute a forward together, so a forward takes as long as its slowest rank:
`latency_ms` is the mean over the 10 forwards of the largest time among the
ranks, rounded to four decimals. On a single rank it is the time per forward
of the one window. The reduction preserves a recorded zero. A repetition
without one sample per rank fails the run.

| Fact | Meaning |
| --- | --- |
| `mxfp4_dispatch` | The AITER dispatch selected for the MXFP4 experts |
| `runner_backend` | The MoE runner backend of the built layer |
| `routing_counts` | The smallest and the largest number of tokens routed to an expert |
| `output_finite` | Whether the untimed first forward returned finite values |

**`trace_decode`.** Decode steps of the full model of the checkpoint
on eight tensor-parallel ranks, at the expert-parallel size `moe_ep_size` of the
run point, replayed from its CUDA graph. The points of one `moe_ep_size` are
launched twice, and the model is built once per launch:

| Pass | Launch | Gives |
| --- | --- | --- |
| `step` | No profiler and no mark in the graphs. The wall clock times twenty consecutive steps, with the GPU synchronized before the first and after the last; the ranks meet at their barrier before the first only, as the steps of a server follow each other | The time of a decode step |
| `trace` | Under a `rocprofv3` kernel trace, with the marker kernels of the regions below in the graphs | How that time divides among the components |

The trace is not the time: the kernels of a traced step are busy longer than the
whole untraced step takes. The weights are those of the `checkpoint` of the job's
entry, which the task reads as the collection option `checkpoint`, unless the
`load_format` of the job's `engine_arguments` is `dummy`: the weights are then
random and the checkpoint needs its configuration only. The
untimed setup extends a synthetic batch of `batch_size` prompts of 16 tokens.
The batch decodes 20 steps before the measured ones of either pass: with the
trained weights a step grows while the requests decode their first tokens.
Before each of these 20 steps and before every repetition the ranks meet at a
barrier with their GPUs idle.

| Region | Location |
| --- | --- |
| `decode` | The decode step the task calls |
| `decoder_layer` | `KimiK3DecoderLayer.forward` |
| `kda_attention` | `KimiK3DeltaAttention.forward` |
| `mla_attention` | `KimiK3MLAAttention.forward` |
| `mlp` | `KimiK3MLP.forward`: the MLP of a dense layer, and the shared experts inside a MoE |
| `moe` | `KimiK3MoE.forward` |
| `moe_routed` | `KimiK3MoE._forward_routed` |
| `moe_routed_deferred` | `KimiK3MoE._forward_routed_deferred` |
| `moe_shared` | `KimiK3MoE._forward_shared` |
| `moe_shared_experts` | `KimiK3MoE._forward_shared_experts` |
| `moe_expert` | The forward of the routed-expert class SGLang chooses when the model is built |

The task marks `decode` around the step. In the traced launch the other regions are marked while
the decode graphs are captured, so their marker kernels are graph nodes and
replay with every step. Extraction cuts each rank's kernel trace at the
marker kernels. Every occurrence is one sample with its start time, GPU busy
time and kernel count, nested as the model nests its calls, with the kernel
events inside it.

A plan lists one work item per component and batch size. All components of a
batch size come from the same decode steps, so they share one run point. A
run point that asks for an execution mode other than `cuda_graph`, another
rank count or a batch size without a captured graph is unsupported. The fixture
uses the batch sizes captured by SGLang's decode graph runner. On models with
linear attention, the available state-cache slots can limit those sizes. The
collector skips an unsupported point and continues with the remaining points.

| Fact | Meaning |
| --- | --- |
| `geometry` | Layer counts of the checkpoint configuration |
| `loaded_layers` | Decoder layers of the loaded model |
| `load_format`, `quantization` | How the runner loaded the model |
| `mxfp4_dispatch` | The AITER dispatch selected for the MXFP4 experts |
| `logits_finite` | Whether the last decode step returned finite logits |

**Row.** Eight `TraceDecode` rows per run point, one per component,
with the plan fields of the run point. `exec_mode`, `tp_size` and `moe_ep_size` are stored
once for every start of the rank group, in the `trace_run` row of that start. A kernel belongs to the component of the innermost
occurrence that holds it; an all-reduce kernel is `custom_allreduce` wherever
it runs.

| Component | Kernels of | Divided by |
| --- | --- | --- |
| `outside_layers` | `decode`, outside every layer | 1 |
| `micro` | `decoder_layer`, outside the modules of the layer | The layers of the model |
| `kda_compute` | `kda_attention` | The delta-attention layers |
| `dense_ffn_compute` | `mlp` outside a MoE | The dense layers |
| `moe_front_tail` | `moe`, outside its routed and shared branches | The MoE layers |
| `moe_routed` | `moe_routed`, `moe_routed_deferred`, `moe_expert` | The MoE layers |
| `moe_shared` | `moe_shared`, `moe_shared_experts`, and `mlp` inside a MoE | The MoE layers |
| `custom_allreduce` | All-reduce kernels | Two per layer and one more |

The time of a component in one traced step on one rank is the GPU busy time
of its kernels, overlapping kernels counted once, divided as above. Routed
and shared experts run side by side and prediction adds the longer of the
two, so the time their kernels are busy beyond it counts as `moe_front_tail`.
`latency_ms` is that time as a share of the traced step, times the untraced
step, rounded to six decimals:

- The untraced step is the mean, over the three samples of the pass `step`, of
  the time per step the slowest rank took.
- In a traced step every collective kernel, an all-reduce or the all-gather of
  the logits, counts with its shortest duration among the ranks. A rank that
  reaches a collective before the others waits inside its kernel, and that
  wait is the time in which the others compute.
- The step is then taken from one rank, the rank whose GPU was busy longest:
  the rank the others wait for.
- The share of a component is its time over the GPU busy time of all kernels of
  that step, and the mean over the three traced steps.

The kernels of `mla_attention` have a share and give no row: the MLA module is
collected by `mla_decode`. Composed as the Built-in Estimator composes them, the
rows of a run point are the untraced step without its MLA layers.

The reduction fails the run when the ranks recorded different layer counts,
the model was loaded with fewer layers than it is configured with, the
checkpoint's layer counts are not those of `moonshotai/Kimi-K3`, an untraced
or a traced step is missing on a rank, the ranks ran different numbers of
collective kernels in a traced step, a required component or the MLA layers
have no observed kernels, or a step has no kernel time from which to compute
shares. A component may have a measured zero share.

## DeepSeek V4 Pro

`server_modules` times the attention module and the MoE module of every
decoder layer inside the real server. The server task starts SGLang on the
checkpoint of the job's entry, whose `config.json` must have the architecture
and the quantization of the bundled configuration of the model, eagerly on
eight tensor-parallel ranks, and the
`profiler` timer records a `torch.profiler` trace on every rank. The server loads
the trained weights of the checkpoint, or initializes them at random when the job's
`server_arguments` hold `--load-format dummy`
([collect without weights](../../user/reference/collect-jobs.md#collect-without-weights)).

| Region | Location |
| --- | --- |
| `attention_<layer>` | The module `layers.<layer>.self_attn` of the model |
| `moe_<layer>` | The module `layers.<layer>.mlp` of the model |

A span opens when the module's forward starts and closes once the GPU has
reached the end of the module. Component modules such as the indexer or the
projections are part of the span, not regions of their own.

**Run points.** A run point is one request case: `batch_size` prompts of
`input_len` equal tokens. Several plan work items are realized by the same
case, so the run point lists the items it serves under `serves`, each with
its operation, shape and region template.

| Work item | Request case |
| --- | --- |
| Attention, prefill | `batch_size` prompts of `num_tokens / batch_size` tokens; `output_len` 1 |
| Attention, decode | `batch_size` prompts of `prefix_len` tokens (at least one); `output_len` 2 |
| MoE | Joins the smallest attention case of its phase that processes its `num_tokens`; otherwise a case of its own |

A work item that asks for anything other than eager execution, TP8, one
attention-DP group, MoE TP8 or MoE EP1 cannot be served and fails routing.
The server runs one replica and one pipeline stage on one node. The Collection
appends `--nnodes 1 --tp-size 8 --dp-size 1 --pp-size 1 --attn-dp-size 1
--attn-cp-size 1 --dcp-size 1 --ep-size 1 --moe-dp-size 1` after the job's
server arguments. If `GET /server_info` reports a different value for any of
these fields, the Collection stops the server before sending requests.
Expert parallelism is not served because the prompts of a case repeat
one token: the experts that token selects (by token id in the first three
layers, and alike for every request of a decode case) would decide the busiest
rank, not the `distribution` of the work item.

**Pass.** `main` is 0 / 1: one profiled execution and none before it. The
profile covers every forward between `/start_profile` and `/stop_profile`,
and the warm-up of a case runs inside it:

- a prefill case sends its batch twice, with different tokens. The forwards
  of the first batch are the warm-up; those of the second follow, one per
  prefill chunk;
- a decode case sends its batch once. The prefill of its history is the
  warm-up and its single decode forward comes last.

**Samples.** One sample per rank, per layer module and per forward, with the
GPU kernel events inside it. The repetition of a sample is the position of
that forward among the occurrences of its region. Every request body of every
run point uses a prompt token of its own, so the server's prefix cache holds
no prefix of a prompt before it is sent. The run point's `profile_stages`
names the stage its work items are about (`EXTEND` or `DECODE`); SGLang
0.5.22 records every forward whatever the stage list says.

The Collection records no fact of its own.

**Row.** One row per served work item, with the plan fields of the item: a
`ServerAttnModule` row for an attention operation, whose `layer_group`
column names the group of layers the operation covers (`c128` or `c4`), and
a `MoeModule` row for a MoE operation. The server set-up (`attn_dtype`,
`kv_cache_dtype`, `exec_mode`, `tp_size`, `attention_dp_size`) is stored
once for every start of the server, in the `server_run` row of that start. The row is read
from the trace of tensor-parallel rank 0. An attention operation covers the
layers whose `compress_ratios` entry equals the `compression_ratio` of its
shape; a MoE operation covers every layer. The first occurrence of every
layer module is left out, and `latency_ms` is the median duration of all the
other occurrences of the covered layers together, rounded to four decimals. A
layer without an occurrence after its first fails the run.

## Qwen3.8-Flash-Next

`server_modules` times the two stages of every decoder layer of the BF16
checkpoint inside the real server. SGLang runs a layer of
`Qwen4ExpForConditionalGeneration` in two stages, two methods of
`Qwen4ExpLayerExtensionMixin`, and fuses its reductions, norms and
hyper-connection updates across their edges, so the stages, not their modules,
are the measured boundaries:

| Region | Location | Work |
| --- | --- | --- |
| `attention_<layer>` | From the entry of `_prepare_attn_stage` to the entry of `_run_ffn_stage` | The hyper-connection read of the streams (on layer 1 with the n-gram embedding added first), then the Gated DeltaNet or the full attention with Qwen Sparse Attention; the output is a partial tensor-parallel sum |
| `moe_<layer>` | `_run_ffn_stage` | The tensor-parallel sum of the attention output and its write into the streams, the read for the MoE, the router, the routed experts and the gated shared expert, their sum over the MoE group and its write |

A span opens at the start edge and closes once the GPU has reached the end
edge; the profiler timer wraps the two methods when the server process imports
their module. The server task starts SGLang on eight tensor-parallel ranks,
eagerly, with SGLang's own choice of kernels (QSA for the full-attention
layers, Triton GDN, 64-token pages), a BF16 KV cache and no radix cache. Its
layout follows from the work items, after the server arguments of the job: one
replica and one pipeline stage on one node, `--nnodes 1 --tp-size 8 --dp-size 1
--pp-size 1 --attn-dp-size 1 --attn-cp-size 1 --dcp-size 1 --ep-size
<moe_ep_size> --moe-dp-size 1`, and a server whose `GET /server_info` reports
other values is stopped before any request. A run of one collect call therefore holds one
expert-parallel size: work items of two sizes are refused before a run is
registered, and each layout is collected by a collect call of its own. The
`checkpoint` of the entry names the model directory, whose `config.json` must
have the architecture and the quantization of the bundled configuration of the
model, as for DeepSeek V4 Pro: the rows of the FP8 checkpoint are not stored as
those of the BF16 model, and a dry run and the collection refuse it before a run
is registered; with
`--load-format dummy` in `server_arguments` the server reads its configuration
files and no weight.

The prompts of a case repeat one token, so the router of the model would send
every token of a forward to the same experts. The server therefore runs with
`SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS=1`: after the router and its top-k, one
kernel per layer deals the routed slots of the tokens round-robin over the
expert-parallel ranks and over the experts of each rank, with equal weights,
and the fused shared-expert slot keeps its own. The `distribution` of a
`MoeModule` row of the model is `balanced`, the routing it measured.

**Run points and samples** are those of
[DeepSeek V4 Pro](#deepseek-v4-pro): a prefill case of `batch_size` prompts of
`extend_len` tokens sent twice, and a decode case whose prefill of `prefix_len`
tokens leads its decode forward; a MoE work item joins the case of its token
count. A decode work item without a prefix (`prefix_len` 0) is refused before a
run is registered. Every run point also names the expert-parallel size of the
server (`moe_ep_size`).
A prefill forward may hold as many tokens as the planner puts into one shape
(`--chunked-prefill-size` and `--max-prefill-tokens` 65536), so the prompts of
a request body are one forward and a profile holds two forwards of every
layer.

**Pass.** `main` is 1 / 1: the case is executed once before its profile. The
profiled forwards then find the kernels SGLang builds for their batch size,
also in the one layer of `gdn_ple`, whose row is that single layer.

**Row.** One row per served work item, read from the trace of tensor-parallel
rank 0: a `ServerAttnModule` row for an attention stage, whose `layer_group`
is the group the operation covers, and a `MoeModule` row for an FFN stage,
with the MoE layout of the plan. The groups follow from the model
configuration:

| `layer_group` | Layers |
| --- | --- |
| `gdn` | The 35 `linear_attention` layers without the n-gram embedding |
| `gdn_ple` | Layer 1, whose attention stage adds the n-gram embedding (`ple_layer_ids` counts layers from 1) |
| `qsa` | The 12 `full_attention` layers |

A MoE operation covers every layer. The first occurrence of every layer is
left out, and `latency_ms` is the median of the other occurrences of the
covered layers together. The median leaves out the widening of the input into
the streams on layer 0; the embedding, the preparation of the n-gram ids, the
final mix of the streams and the logits lie outside the layers.

Where a stage ends depends on the expert parallelism of the server. Without
it, SGLang normalizes the streams an attention stage reads at the end of the
FFN stage before it, fused into the write of that stage; with it, the
attention stage normalizes them itself (except on layer 1, which always does).
A `ServerAttnModule` row has no expert-parallel column, so the Collection
serves expert-parallel layouts only (`moe_ep_size` > 1, the single-node TP8 +
EP8 of the recipes) and refuses a work item of `moe_ep_size` 1 before a run is
registered.

## DeepSeek V4.1 Flash

| Collection | Inside the regions | Passes |
| --- | --- | --- |
| `dspark_segments` | Disjoint segments of one speculative worker call, and the whole call | `B` 8 / 32; 1 / 2 for a run point of the phase `decode` |

`dspark_segments` records the facts `batch` and `result` of every worker
call, `accepted` when the scheduler resolves the tokens of a speculative
result, and `preparation` and `step` of every repetition.
[DeepSeek V4.1 Flash collection](../architecture/collector-v41.md) defines
the regions, edges, passes and run points.

It also records what identifies the work of a forward and of its run:

| Fact | Recorded | Meaning |
| --- | --- | --- |
| `work` | Every prefill and decode worker call | Phase, requests with prefix and extend length, normalized sampling parameters; for a decode call the verify-plan lengths and the proposal buffer the step finds |
| `graph_selection` | Every target graph selection of a decode call | The longest host-mirrored sequence length, or the length bound of the requests |
| `graph_replay` | Every graph replay of a decode call | The graph key and whether the draft runner replayed it |
| `engine` | Once per rank, with no run point | Tensor-parallel size, framework version, captured graphs per worker role, request pool size, padding flag, sampler capacity, whether sequence lengths are mirrored on the host, the acceptance law of the process and what source-work support depends on |

`dspark_segments` stores none of these records. It stores one
`DsparkSegmentPrefill` or `DsparkSegmentDecode` row per segment and distinct
work of the run, whose
`latency_ms` is the median over the forwards of the pass `B` of the time of the
segment's region on the slowest rank, each with the engine set-up of its run.
The [timing diagnostics](../architecture/collector-v41.md#checks-of-a-run-point)
are written to the run log. When the Engine cannot hold a run point's
requests, the ranks record `not_run` with the requested and available KV
tokens. That point has no measured rows.
[Rows of the dspark_segments Collection](../architecture/collector-v41.md#rows-of-the-dspark_segments-collection)
defines the columns and what the reduction refuses.

`server_prompt` times what a server does with the prompts of a batch before its
scheduler sees their requests. It uses the application of the HTTP server of the
installed SGLang, the tokenizer of the checkpoint, the host clock and no GPU.

| Collection | Inside the region `prompts` | Pass `main` | Run-point inputs |
| --- | --- | --- | --- |
| `server_prompt` | The bytes of the request bodies of `batch_size` prompts of `seq_len` tokens are given to the application of the HTTP server at once, and the region ends when the last request is sent. `sglang_chat`: the application decodes every chat request, its message is rendered and encoded in the default executor of the loop, then the loop makes its tokenized request and sends it. `sglang_generate`: the application decodes and checks every request, then the loop makes the request of the token ids and sends it | 2 / 10 | `kernel_source`, `batch_size`, `seq_len` |

**Row.** One `ServerPrompt` row per run point, with the plan fields of the run
point and the model of the collection adapter as `model_path`. A sample is the
time of the whole batch: what the prompt that is sent last needs. `latency_ms`
is the median over the 10 repetitions, unrounded. The row holds no time of a
forward and nothing of the admission of the scheduler.
[Prompts before the scheduler](../architecture/collector-v41.md#prompts-before-the-scheduler)
names the calls that are timed and what they leave out of a server.

## Regions and costs

Timings of a parent region and its children have different boundaries; do not
add a parent sample to its children.
