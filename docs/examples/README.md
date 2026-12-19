# Examples

Run one workload, read its result, then change the inputs. Start with either
CPU path below, or [watch the recorded walkthrough](#walkthrough).

## First runs

Both paths run on CPU, in the same SimOpus image.

| Task | Prepare the environment | First run |
| --- | --- | --- |
| Estimate model-forward latency and throughput | [Built-in Estimator setup](../user/built-in-estimator-setup.md) | [Estimate one Kimi-K3 workload](estimator/first-prediction/README.md) |
| Simulate serving requests and cache behavior | [SGLang Simulator setup](../user/sglang-simulator-setup.md) | [Run one fixed-length workload](simulator/first-simulation/README.md) |

The Built-in Estimator reads existing GPU measurements. The SGLang Simulator combines SimOpus
costs with SGLang scheduling on a virtual clock, on CPU in the SimOpus image. Neither
first exercise runs model weights or requires GPU devices.

Examples that query measured costs need a separately prepared PerfDB with compatible measurements.
The setup guides show how to obtain the separate data release or use your own
collection. Example paths written as `<path of perfDB>` refer to its directory;
inside the setup container, use `/perfdb`.

Each first run leads to the next exercise of its path:

| Path | Exercises in order |
| --- | --- |
| Built-in Estimator | [First estimation](estimator/first-prediction/README.md) → [read its result](estimator/read-results/README.md) → [batch and input length](estimator/batch-and-length/README.md) → [Pareto plot](estimator/pareto-scan/README.md) |
| SGLang Simulator | [First simulation](simulator/first-simulation/README.md) → [Fixed comparisons](simulator/fixed-comparison/README.md) → [Pareto plot](simulator/pareto-scan/README.md) |

## Choose an example

**Beginner** covers setup and a first run. **Intermediate** changes inputs or
interprets results. **Advanced** collects measurements or extends a model.
Each exercise states GPU, download and long-run requirements separately.

<details>
<summary>Change Built-in Estimator inputs · Intermediate</summary>

| Built-in Estimator exercise | What you learn |
| --- | --- |
| [Batch and input length](estimator/batch-and-length/README.md) | Compare four Kimi workloads |
| [Installation to a Pareto plot](estimator/pareto-scan/README.md) | Scan seven batch sizes and read the throughput trade-off |
| [Static workload scopes](estimator/static-modes/README.md) | Separate one forward, prefill, decode and static E2E |
| [Prefill/decode placement](estimator/pd-placement/README.md) | Configure independent R1 pools and read their rate-matched result |
| [Storage and KV budget](estimator/memory-budget/README.md) | Read an analytical budget with explicit capacity inputs |
| [Prefix reuse and chunking](estimator/prefix-and-chunking/README.md) | Distinguish cached context from new work |

The recipes of the [supported workloads](../user/built-in-estimator-support.md) are in
[estimator/support-recipes/](estimator/support-recipes/README.md). Pass one to
`simopus estimator --run --recipe` to start from a maintained workload.

</details>

<a id="explore-serving-workloads"></a>

<details>
<summary>Explore serving workloads · Intermediate</summary>

| Exercise | What you learn | Model |
| --- | --- | --- |
| [Compare Fixed configurations](simulator/fixed-comparison/README.md) | Compare four supplied configurations. Cache, placement, concurrency and mean tokens per decode step change together, so a comparison does not isolate one parameter | DeepSeek-V4.1-Flash |
| [Setup to a serving Pareto plot](simulator/pareto-scan/README.md) | Run five supplied configurations and plot their conditional serving trade-off | DeepSeek-V4.1-Flash |
| [Choose a serving configuration](simulator/deployment-study/README.md) | Turn five recorded results and explicit mean targets into a candidate for hardware testing, without running a simulation | DeepSeek-V4.1-Flash |
| [Replay AgentX](simulator/agentx-replay/README.md) | Prepare the dataset/cache and run the complete multi-turn workload over its 3,600-second virtual horizon; a 30-second startup exercise is optional | DeepSeek-V4.1-Flash |

Complete the [first Fixed simulation](simulator/first-simulation/README.md) first;
these exercises use the same
[SimOpus image](../user/sglang-simulator-setup.md). Start with
the Fixed comparisons and use AgentX for the longer replay.

</details>

<details>
<summary>Read results and handle limits · Intermediate</summary>

| Task | Walkthrough |
| --- | --- |
| Follow an estimate to its components and query data | [Read a Built-in Estimator result](estimator/read-results/README.md) |
| Distinguish invalid inputs from missing implementation/data | [Unsupported inputs](estimator/unsupported-inputs/README.md) |
| Export a release and compare matching means | [AIPerf export](estimator/export-results/README.md) |

</details>

<details>
<summary>Collect data and extend a description · Advanced</summary>

| Task | Walkthrough |
| --- | --- |
| Derive model work without running kernels | [CollectPlan requirements](collector/missing-data/README.md) |
| Collect a maintained Kimi TP8 domain on MI350X or MI355X | [Standard collection](collector/kimi-k3-tp8/README.md) |
| Run the MI355X Dashboard predictions or collect their inputs | [Dashboard workloads](dashboard/README.md) |
| Reuse a model family for a local checkpoint description | [Describe a model](estimator/model-description/README.md) |

The first Built-in Estimator examples read MI355X collections, which your PerfDB
directory must already hold. The [collection examples](collector/README.md)
cover planning on CPU and collecting measurements on MI350X or MI355X.

</details>

## Walkthrough

The recording follows a Kimi-K3 estimation and five V4.1-Flash serving runs from
setup to their Pareto plots. It uses an earlier CPU image, and its Simulator
chapter uses `simulator --fixed`. To run the estimation and the five client
concurrencies with the current image, follow the
[Built-in Estimator steps](estimator/pareto-scan/README.md) and the
[`simopus simulator --run` tutorial](simulator/pareto-scan/README.md).

<iframe className="simopus-video-frame" src="/assets/simopus-walkthrough.html" title="SimOpus: from setup to Pareto plots" loading="lazy" allowFullScreen></iframe>

[Open the walkthrough chapters](../assets/simopus-walkthrough.html) ·
[Built-in Estimator steps](estimator/pareto-scan/README.md)

Play the video or choose a chapter to watch here. If your browser needs an AMD sign-in, select the cover to open SharePoint.

<details>
<summary>About the recording</summary>

Source and SQLite downloads use PowerShell; estimation and simulation use Bash
on a Linux CPU host. Both recorded workflows share the same CPU image.
Terminal history continues within each session. Waiting is accelerated and
private connection details are masked; Docker may reuse build layers. Charts
use the original CPU estimates and conditional serving results saved for the
recording. You can explore those five serving results in the
[deployment study](simulator/deployment-study/README.md).

</details>
