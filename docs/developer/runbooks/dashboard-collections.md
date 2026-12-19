# Collections of the Dashboard curves

The [Dashboard example](../../examples/dashboard/README.md) pairs eight collection
jobs with 136 Built-in Estimator cases and 171 SGLang Simulator cases. Follow
[Run a collection](standard-collection.md) to measure a job on the target host.

## Built-in Estimator

The five model jobs cover the decode endpoints of the six
[Dashboard recipes](../../examples/dashboard/estimator/cases.csv). Prefill produces
the first output token, so the first and last decode prefixes are `isl` and
`isl + osl - 2`. The Estimator interpolates between samples. For Kimi-K3 at
8192 input tokens, a 16384-token chunk holds at most two requests. The job
collects prefill batches 1 and 2 and both decode endpoints at all seven batches.
The released PerfDB has different coverage and requires additional extrapolation.

A model entry of Qwen3.5-397B-A17B collects the FP8-block routed experts of the registered
description. Its recipe reads BF16 routed experts: `fused_moe`
[operation entries](../../user/reference/collect-jobs.md#operation-grid) with
`quant: [bfloat16]` collect them, in a second run that belongs to no model.

The planner accepts no forward of more than 65536 tokens. Such a collection leaves out the
prefill forwards of the recipes of DeepSeek-R1-0528-MXFP4 and GLM-5.2-MXFP4 that hold
more, 64 requests of 2048 tokens and 16, 32 and 64 requests of 8192 tokens, and a
prediction extrapolates them.

| [Dashboard recipe](../../examples/dashboard/estimator/) | Cases whose prefill forward holds more than 65536 tokens |
| --- | --- |
| `r1-fp8-short.yaml` | 0 |
| `r1-mxfp4-8k.yaml` | 3 |
| `r1-mxfp4-short.yaml` | 1 |
| `glm52-mxfp4-short.yaml` | 1 |
| `kimi-k3.yaml` | 0 |
| `qwen35-bf16.yaml` | 0 |

On MI350X the Engine of Kimi-K3 captures decode graphs for 38 requests at most, so the
`trace_decode` step of 64 requests stores no row there, and its run completes all the
same: the five cases of the Kimi-K3 recipe with 64 requests then read the step of 32
requests and are extrapolated.

## DeepSeek V4.1 Flash

The Dashboard jobs omit the 16 prefill points used to check interpolation at
each TP size. The [default family plan](../architecture/collector-v41.md#run-points)
retains them. A prediction can use these points as interpolation anchors if
they are already in the selected PerfDB. A smaller job does not remove old rows.

| Dashboard job | Collection | Job points | Default family points | GPUs to allocate | Checkpoint input |
| --- | --- | ---: | ---: | ---: | --- |
| [TP2](../../examples/dashboard/collector/deepseek-v4.1-flash-tp2.yaml) | `dspark_segments` | 436 prefill + 235 decode = 671 | 687 | 2 | Weights |
| [TP4](../../examples/dashboard/collector/deepseek-v4.1-flash-tp4.yaml) | `dspark_segments` | 406 prefill + 192 decode = 598 | 614 | 4 | Weights |
| [Shared prompts](../../examples/dashboard/collector/deepseek-v4.1-flash-server-prompt.yaml) | `server_prompt` | 128 | 128 | 1 | Tokenizer |

Both worker jobs set `target_attention_variant: [candidate_unfiltered, candidate_filtered]`
at decode prefixes 256 and 4352. The [model grid](../../user/reference/collect-jobs.md#model-grid)
omits the axis elsewhere. The 320 rounds require a 1920-token output budget,
with 16384 tokens used to force the filtered graph at the two short prefixes.
The longest unfiltered prefix is 14452. The released 0.5.22 measurements used
1280 tokens and a boundary of 15092, so the two sets of coordinates differ.

Both jobs use a 16384-token chunk, an FP8 KV cache and the benchmark acceptance
law. Their `engine_arguments` set `max_running_requests` to 64,
`mem_fraction_static` to 0.8 and `swa_prefix_tails` to 2048. The simulated
servers have their own scheduling limits in each `server.yaml`.

The released SGLang 0.5.21 jobs also omitted the short-prefix filtered graphs,
30 points at TP2 and 24 at TP4. Their runs hold 617 of 641 planned works at TP2
and 573 of 574 at TP4. Other runs of that release hold the 128 prompts
([prompts before the scheduler](../architecture/collector-v41.md#prompts-before-the-scheduler)).

A pass over the works of a part stores no row of a phase of a run point whose forwards fail the
[checks of the Collection](../architecture/collector-v41.md#checks-of-a-run-point): its
reduction refuses that phase. It stores no row either of a run point whose requests the
Engine of the host cannot hold, which is not run. Its run completes all the same, and
says so for each such point. On MI350X the pass at
TP4 stored 609 of its 614 run points and the pass at TP2 658 of 687, 10 of the others
being more than the Engine of two MI350X holds.

## Select the measurements

The runs of a collection are those of the GPU of the host and of the SGLang release of the image. An
official recipe names the GPU and the release of the collections it reads: to predict a
curve from the PerfDB of such a collection, a recipe names the GPU of the host, the release of the image and,
in `perfdb.collected_at`, the minutes these runs started
([from collection to prediction](../../user/collector-guide.md#from-collection-to-prediction)).
A simulation names no run. Its server configuration names the GPU
(`simulation.platform.accelerator.name`) and the SGLang release
(`simulation.scheduler.backend_version`), and it takes its costs from the rows of that
GPU, of that release and of its TP size in the PerfDB it runs on, the directory mounted at
`/perfdb` in the image. The Dashboard uses 0.5.22 costs for Fixed and 0.5.21
for AgentX. Collect each of the three jobs separately on each required release
to supply both studies. The prompt job covers both `sglang_generate` for Fixed
and `sglang_chat` for AgentX.

The released PerfDB holds, with the runs the official recipes name,
[calibration entries](../architecture/perfdb.md#calibration) that offline fits of serving
measurements wrote and no Collection writes. Two kinds change what a recipe predicts: the
fixed PD TTFT parameters of DeepSeek-R1 and Qwen3.5 (`pd_ttft`), from which their curves
take TTFT, and the runtime fit of GLM-5.2-MXFP4 (`runtime_fit`), which scales its decode
steps by 1.21. A PerfDB collected on a host holds neither, and a prediction from it is the
prediction without them.

Collections that name the same PerfDB directory may run at the same time, each in a
container with GPUs of its own
([collections that run at the same time](standard-collection.md#scratch-and-cache-directories)).
Of the three parts, the two passes over the works of the worker, on two and on four
GPUs, take most of the time and fit side by side on a host with eight. Start the collections in
different minutes: a recipe names the runs of a collection by the minute they started.

The rows of the prompts are those of a container bound to the CPUs and the memory
of one NUMA node
([prompts before the scheduler](../architecture/collector-v41.md#prompts-before-the-scheduler)),
and an Engine needs a memory policy on a host with automatic NUMA balancing. Bind the
container of an Engine as well where one node has little memory free, as on a host that
holds the checkpoint in memory: SGLang gives each rank processors of its own, over both
nodes, and on MI350X the rank on such a node had not loaded its weights when the other
gave up on it, after 480 s. For these parts, use the arguments of
[Run a collection](standard-collection.md#a-host-with-automatic-numa-balancing):
`--cap-add SYS_NICE --cpuset-cpus <cpus> --cpuset-mems <node>
-e SGLANG_SET_CPU_AFFINITY=0` for the container, and `numactl --membind=<node>` before
`simopus collector --run`. The container writes as root: give the PerfDB directory back to
the host user afterwards, as the [image guide](../../../docker/README.md#run-a-collection) shows.
