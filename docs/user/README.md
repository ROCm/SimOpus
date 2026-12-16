# Choose a workflow

Start with the question you want to answer. Both CPU workflows help compare
deployments before spending time on GPU experiments; they run on CPU in the SimOpus image.
[Concepts and terms](concepts.md) defines the abbreviations and SimOpus names
used in these guides.

| Your question | Workflow | Start here |
| --- | --- | --- |
| How do batch size, input and output lengths, cached prefix length and GPU layout affect model performance? | **Built-in Estimator** composes compatible execution costs with a simplified system model | [Prepare the SimOpus image](built-in-estimator-setup.md) → [estimate one Kimi-K3 workload](../examples/estimator/first-prediction/README.md) |
| How do client concurrency, scheduling and prefix reuse across requests affect serving performance? | **SGLang Simulator**, the current Framework Simulator, runs native SGLang serving logic with SimOpus costs on a virtual clock, which counts simulated serving time | [Prepare the SimOpus image](sglang-simulator-setup.md) → [run one serving simulation](../examples/simulator/first-simulation/README.md) |

A **batch size of 4** means the model processes four requests together.
With **client concurrency of 4**, the client keeps four requests active.
Even when request lengths are fixed, SGLang chooses which requests to batch at each step.

[Watch both CPU workflows](../examples/README.md#walkthrough) before choosing,
or follow the [Built-in Estimator](built-in-estimator-guide.md) and
[SGLang Simulator](sglang-simulator-guide.md) guides for their available operations.

To time a configuration on real hardware, use [Collector](collector-guide.md)
on the target GPU. It stores the rows that prediction reads in the PerfDB,
the SQLite database of measured operation costs, and a recipe names the
collections it reads; see
[from collection to prediction](collector-guide.md#from-collection-to-prediction).

## Select a supported configuration

| Workflow | Current scope |
| --- | --- |
| Built-in Estimator | [Official maintained recipes and experimental paths](built-in-estimator-support.md) |
| SGLang Simulator | [Maintained Fixed/AgentX cases, required inputs and validation limits](sglang-simulator-support.md) |
| GPU collection | [Physically verified collection domains](collector-guide.md#validated-collection-domains) |

Registration, data and support are separate:

| Term | Means | Check it with |
| --- | --- | --- |
| Registration | Collection planning accepts the model on that GPU and SGLang release | `simopus collector --list` |
| Data | Your separately prepared PerfDB holds completed measurements for the model, GPU, framework build and configuration | [Prepare and select data](built-in-estimator-setup.md#perfdb-directory) |
| Support | A row in the tables above names the workload as maintained and states its validation scope | The support row |

A registration or a generated CollectPlan does not supply measurements, and
measurements alone do not make a workload maintained. Choose a maintained
workload from the matching support row.

Built-in Estimator results are model-forward: the time of the model's own
computation for a given batch and lengths. The SGLang Simulator adds request
queues, scheduling and cache state; see
[comparison scope](results.md#comparison-scope-and-accuracy).

## Look something up

Each first run names its next exercise. Use these pages for reference:

| You need | Read |
| --- | --- |
| Every runnable exercise, by level | [Examples](../examples/README.md) |
| Metrics, data sources and comparison scope | [Read results](results.md) |
| A command or a Python call | [CLI reference](reference/cli.md), [public SDK API](reference/api.md) |
| A collect job field or an SGLang Simulator command | [Collect job reference](reference/collect-jobs.md), [SGLang Simulator image and commands](sglang-simulator-cli.md) |
| The performance data that is available | [PerfDB API](reference/api.md#perfdb) |
| The fix for a failure | [Troubleshooting](troubleshooting.md) |
| How to add a model, an operation or a Collection | [SDK developer guide](../developer/sdk.md), [design rules](../developer/design-rules.md) |
