# Collections of the Dashboard curves

The Dashboard curves, which the SimOpus Dashboard draws, are the predictions of the official recipes of five models and the
simulations of the Fixed and AgentX studies of DeepSeek-V4.1-Flash. This runbook says what
their collections cover and what a prediction from a PerfDB collected on a host reads.

[Run a collection](standard-collection.md) has the commands of a collection.

In GitHub Actions, run [Collect Dashboard](../../../.github/workflows/collect-dashboard.yml)
to start the five model workflows and the three Flash workflows in parallel.
For one [Dashboard job](../../../.github/scripts/collection/jobs/), start its model
workflow directly, for example [Collect DeepSeek-R1-0528-MXFP4](../../../.github/workflows/collect-deepseek-r1-0528-mxfp4.yml).
Each publishes its own PerfDB
and manifest identifying the revision and input file used to build its plan.

When all eight succeed, download `perfdb-dashboard-<run_id>-<run_attempt>`
from **Artifacts** on the **Collect Dashboard** run page. It contains the
combined `perfdb.sqlite` and a `manifest.json` mapping each original run ID
to its ID in the combined file. The original artifacts stay on the same page.

The three [daemon controls](../../../.github/scripts/collection/README.md#sites)
apply to every collection using the same daemon. `collection-daemon-pause`
holds dispatch while submitted jobs finish. `collection-daemon-abort` also
stops submitted jobs. `collection-daemon-resume` restarts dispatch and
automatically requeues aborted tasks. Cancelling a GitHub Actions run alone
leaves the daemon's work in place.

The Flash jobs in that directory specify their own grids. TP2 requests 436 prefill
and 235 decode points, TP4 requests 406 prefill and 192 decode points, and
`server_prompt` requests 64 points on each of the two prompt paths. The table
below describes the default family plan. To inspect coverage of a workflow run,
compare its stored works with the grid at the revision in its manifest. Keep every
measured point even when coverage is partial.

The Built-in Estimator predicts the curves of five models from the official recipes of
[`docs/examples/estimator/support-recipes/`](../../examples/estimator/support-recipes/README.md).
To predict a recipe from a PerfDB collected on a host, collect the model of the recipe
over its layout, its batches and its lengths: a prefill forward for every batch and input
length a case predicts, and decode steps at the tokens where its decode sequences start
and end, between which a prediction interpolates. The runs that the recipes name in the
released PerfDB do not all cover their recipes in this way: a prediction from it
extrapolates more cases than the table below counts.

A model entry of Qwen3.5-397B-A17B collects the FP8-block routed experts of the registered
description. Its recipe reads BF16 routed experts: `fused_moe`
[operation entries](../../user/reference/collect-jobs.md#operation-grid) with
`quant: [bfloat16]` collect them, in a second run that belongs to no model.

The planner accepts no forward of more than 65536 tokens. Such a collection leaves out the
prefill forwards of the recipes of DeepSeek-R1-0528-MXFP4 and GLM-5.2-MXFP4 that hold
more, 64 requests of 2048 tokens and 16, 32 and 64 requests of 8192 tokens, and a
prediction extrapolates them.

| Recipe (`docs/examples/estimator/support-recipes/official-support-…`) | Cases whose prefill forward holds more than 65536 tokens |
| --- | --- |
| `deepseek-r1-mi355x-sglang-0.5.17-pd-tp4-ep2-mori` | 0 |
| `deepseek-r1-0528-mxfp4-mi355x-sglang-0.5.12-static-tp8-ep1` | 3 |
| `deepseek-r1-0528-mxfp4-mi355x-sglang-0.5.12-static-tp8-ep1-short` | 1 |
| `glm-5.2-mxfp4-mi355x-sglang-0.5.16-static-tp4-ep1` | 1 |
| `kimi-k3-mi355x-sglang-0.5.19-static-tp8-ep1` | 0 |
| `qwen3.5-397b-a17b-bf16-mi355x-sglang-0.5.22-pd-tp4-ep2-mori` | 0 |

On MI350X the Engine of Kimi-K3 captures decode graphs for 38 requests at most, so the
`trace_decode` step of 64 requests stores no row there, and its run completes all the
same: the five cases of the Kimi-K3 recipe with 64 requests then read the step of 32
requests and are extrapolated.

The SGLang Simulator computes the curves of DeepSeek-V4.1-Flash, the Fixed and AgentX
studies at TP2 and TP4, from the
[plan of its family](../architecture/collector-v41.md#run-points). No grid names that plan:
`generate_collect_plan` derives it. The table lists its parts. The works of the worker of
a size run in the Engine of the runs the curves read, that of the server of the Fixed study
of that size with an FP8 KV cache, under the acceptance law of the benchmark. A job names
that Engine under `engine_arguments`: `chunked_prefill_size` 16384 at both sizes, with
`max_running_requests` 64, `mem_fraction_static` 0.8 and `swa_prefix_tails` 2048 at TP2
(`docs/examples/simulator/first-simulation/server-tp2.json`) and 32, 0.7 and 1024 at TP4
(`docs/examples/simulator/fixed-comparison/server-tp4.json`).

| Part | Collection | Run points | GPUs it needs | It reads of the checkpoint |
| --- | --- | --- | --- | --- |
| Works at TP2 | `deepseek-v4.1-flash/dspark_segments`: the works of the worker at TP2 | 687 | 2 | The weights |
| Works at TP4 | The same Collection: the works of the worker at TP4 | 614 | 4 | The weights |
| Prompts | `deepseek-v4.1-flash/server_prompt`: the prompts of the server | 128 | 1 | The tokenizer |

The DeepSeek-V4.1-Flash runs of SGLang 0.5.21 in the released PerfDB (`perfdb.sqlite`,
published with a SimOpus release and not part of the checkout) are not collections of the
whole of this plan. They were collected from collect jobs of 641 of its 687 run
points at TP2 and of 574 of its 614 at TP4, and hold 617 and
573 works. Other runs of that release hold the 128 prompts
([prompts before the scheduler](../architecture/collector-v41.md#prompts-before-the-scheduler)).

The [DSpark timing diagnostics](../architecture/collector-v41.md#checks-of-a-run-point)
explain variation in the recorded results. When the Engine cannot hold a
point's requests, the run logs that the point was skipped and the PerfDB
retains the measured points of that run. Earlier collection passes on MI350X
stored 609 of 614 TP4 points and 658 of 687 TP2 points under the former timing
thresholds. Ten of the other TP2 points exceeded the Engine's capacity.

The runs of a collection are those of the GPU of the host and of the SGLang release of the image. An
official recipe names the GPU and the release of the collections it reads: to predict a
curve from the PerfDB of such a collection, a recipe names the GPU of the host, the release of the image and,
in `perfdb.collected_at`, the minutes these runs started
([from collection to prediction](../../user/collector-guide.md#from-collection-to-prediction)).
A simulation names no run. Its server configuration names the GPU
(`simulation.platform.accelerator.name`) and the SGLang release
(`simulation.scheduler.backend_version`), and it takes its costs from the rows of that
GPU, of that release and of its TP size in the PerfDB it runs on, the directory mounted at
`/perfdb` in the image. The DeepSeek-V4.1-Flash server examples name 0.5.21: a simulation
that is to read the runs
of a collection made with the SimOpus image names 0.5.22, the release of that image.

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
