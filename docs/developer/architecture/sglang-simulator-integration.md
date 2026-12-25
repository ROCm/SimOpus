# SGLang Simulator integration

SGLang Simulator runs scheduling and cache behavior. SimOpus returns the latency
of each prepared model forward and, when the predictor configuration names
`prompt_kernel_source` (the Fixed and AgentX server examples do), the time a server needs
for a prompt before its scheduler sees the request (operation `ServerPrompt`,
rows `server_prompt`): the simulated server holds the request for that time. A
server sends the requests of its prompts to the scheduler one after another, and a
row is the time until the last prompt of a batch is sent. Of the prompts that are in
handling together the simulated server therefore sends the `k`-th when the row of `k`
prompts has passed, so the scheduler sees the first of them before the others. The
adapter translates inputs and units between them.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/simopus-simulator-integration-dark.svg">
  <img alt="AgentX Harness supplies requests; SGLang Simulator holds a request for the time its prompt needs, schedules it and advances virtual time by public SDK costs." src="../../assets/simopus-simulator-integration.svg">
</picture>

## Stable boundary

External adapters use `simopus.sdk`. The facade exports the needed request, result,
error and source-policy types; component folders remain internal ownership. SDK
components depend directly on one another's contracts, never on the facade or
Simulator. Internal refactors preserve the public calling and data contract.

SGLang Simulator is the first simulator integration, not a project boundary.
The contract is framework-neutral: a consumer supplies an explicit model/runtime
request and receives costs, units, provenance and unsupported reasons without
depending on a particular scheduler. Every adapter must preserve exact model,
platform, framework, topology and data identities, declare metric scope and
units, fail on unsupported inputs ([failure behavior](#failure-behavior)), and
keep scheduling and request-level simulation outside the model-cost provider
unless the interface explicitly assigns that ownership.

Native source preparation belongs to PerfDB; cost selection belongs beside the
segment operation. The simulator configuration names the selection
(`predictor.repeated_points`), which the adapter passes to the public API; nothing
patches reader/cost methods or inspects private model bindings.

The public adapter has one contract named `simopus-forward-latency`. Users do not select a
contract version or reduction policy. Prefill and decode profiles are separate because eager and
graph realization can differ by phase.

For `EXTEND` and `MIXED`, the boundary carries every request's `extend_len` and `prefix_len` in
scheduler order. For `DECODE`, it carries the sequence length of every request (`seq_lens`: its tokens after the forward). The adapter must never
replace either vector with a mean before calling SimOpus.

## Ownership

Authored server/workload runs use `simopus simulator --run --server-config ...
--workload-config ... --out ...`. `configuration.py` separates native SGLang
arguments from the Simulator's platform/cost JSON and from the environment variables of
the server (`env`). `runtime/session.py` owns the server/client lifetime;
`runtime/harness.py` delegates YAML loading and execution to AgentX Harness. Neither module generates workloads or implements
virtual time.

Modeled parallelism is authored once in `simulation.scheduler`. Client
concurrency, server admission limits and actual forward batch sizes retain
their independent native owners.

The command lives in `simopus.cli.simulator`, above the SDK/provider
boundary. `simopus.cli.router` registers it and `simopus.cli.simulator.parser`
declares its actions with their arguments and binds the handler of each action
by module name, so it is loaded on demand.
The [image and commands page](../../user/sglang-simulator-cli.md) owns deployment inputs
and commands.

`runtime/server.py` translates the `server_args` mapping into CLI arguments using the
installed SGLang parser's field names, option spellings and actions. It starts the
native server and installs the SDK's fallback summary in the parent and spawned workers.

AgentX Harness owns workload generation, arrivals, conversation continuations,
phase limits and client-side virtual waits. Its coordinated transport uses the
Simulator's clock. The `aiperf` package name is the Harness's Python namespace.

SGLang Simulator owns:

- holding an arriving request for the time its prompt needs before the scheduler
  sees it;
- radix/prefix-cache lookup and reuse;
- chunked-prefill admission and batch construction;
- forward-mode selection and simulation-clock advancement.

SimOpus owns:

- exact request/profile validation;
- canonical ragged reduction and UMD binding;
- PerfDB row identity and lookup;
- realization-aware prefill and decode calibration;
- the time a server needs for a prompt before its scheduler has the request
  (`ServerPrompt`, rows `server_prompt`), with its interpolation;
- prediction provenance and stable failure categories.

The adapter owns only translation, unit conversion, identity checks, and call counters.

### Speculation and progress

The same boundary applies to speculative models. Simulator owns proposal/verification
event ordering, peer coordination, random draws from its declared progress model,
accepted-token application, stopping/clipping, request/cache transitions and the clock.
SDK observation readers own source/counter identity and conservation validation; reading
an aggregate does not fit or qualify a progress model. A request-correlated progress
law belongs to the Simulator, separate from SDK cost resolution.

Simulator translates current ordered work into immutable SDK values. Family preparation
selects the matching graph and cost scope; the common SDK executor resolves it through
OpSpec, Operation and PerfDB. No SGLang Scheduler, worker, tensor, mutable cache, callback
or private SimOpus helper crosses this public boundary. Exact source/native facts may
be carried by validated descriptors without importing their cost implementations.

A complete forward and a causal model stage are different execution scopes. A partial
target/proposal graph cannot be labelled a complete forward. One costed execution unit
maps to one SDK call; a staged forward may contain several such calls. Included
communication or child stages are charged once. Overlap follows declared dependencies,
not an unconditional sum or maximum chosen by the adapter.

The adapter commits time and request changes only after that event's cost is resolved
and finite. Earlier simulated outcomes may determine later work; future real outputs
and timings may not. Given mean acceptance is explicit conditional workload input,
with its source and sampling assumption preserved. It is not natural acceptance accuracy.

### Prepared calls

Ordinary forwards and bounded V4.1 prepared paths use the shared SDK. The
[provider reference](../reference/sglang-simulator-provider.md#unified-prepared-forward-target)
describes the request and result fields. Match external adapter tests to the
selected source; an SDK path alone does not establish a working request loop.

A `fixed_length` workload runs through SimOpus's raw-token OFFLINE client
`runtime/fixed_length.py`: it prepares the prefixes, sends the formal waves and reduces the
metrics. It uses the native Ready/Grant coordinator and the timing snapshots of the server;
it supplies no costs and no second clock. Other workloads run through Harness. Replacing a
fixed-length workload with a streaming chat workload would change its prompt/cache and
measurement semantics, so it is not an equivalent replay.

## Delivery and execution owners

The image built from `docker/Dockerfile` holds the wheel built from the
checkout, the SGLang Simulator and the AgentX Harness, each fetched at the commit that
`docker/environment.py` names, and a PerfDB without runs at `/perfdb`;
a PerfDB directory mounted there takes its place, and a DeepSeek-V4.1-Flash run
needs `dspark_segments` rows of its TP size and `server_prompt` rows in it, among the
runs of the GPU and the SGLang release its server configuration names
([run a fixed-length workload](../../user/sglang-simulator-cli.md#run-a-fixed-length-workload)).
`simopus simulator --run` runs a server configuration with a workload configuration in it;
the SDK remains the public boundary for costs and source/data capabilities.
The image also collects on GPUs, and every collection worker inherits its environment, so
`simopus simulator` gives the processes of a simulation their settings itself
([the environment of a simulation](../../../docker/README.md#the-environment-of-a-simulation)).

| Owner | Responsibility |
| --- | --- |
| `src/simopus/cli/simulator/configuration.py` | The server configuration |
| `src/simopus/cli/simulator/runtime/` | The `--run` session, the server entry, the fixed-length client, the native Harness adapter, and process groups with the environment of their processes |
| `docs/examples/simulator/` | The Simulator examples, each with the server and workload configurations it runs |
| `docker/` | The image build, and the environment of the image on a host without Docker |
| `docker/environment.py` | The commit of SGLang whose SGLang Simulator the image holds, and the commit of the AgentX Harness, the client of a simulation |
| `docker/agentx-harness-benchmark-id.patch`, `docker/agentx-harness-dependencies.patch`, `docker/agentx-harness-requirements.txt` | What SimOpus changes in the AgentX Harness, and the packages it runs with |

The SDK never imports these orchestration or repository layers. Source
installs and wheels execute the same CLI implementation. The source revision is
the commit the package was built from or the checkout is at; it is recorded, not
verified. Editing a workload or saving results does not change it.

## Failure behavior

Unsupported forward modes, invalid request facts, topology mismatch, profile mismatch
and out-of-domain calibration are explicit failures. A missing cost is a failure with
`database_mode: SILICON`. With `HYBRID`, which the Fixed and AgentX server examples set, a
worker-segment cost that no stored point answers is priced by the analytic model the
configuration names, recorded with source `sol` and counted in the fallback summary;
no other value is substituted. A failed prediction does not contribute time to the
simulation. No average, sibling-GPU row or alternate contract is chosen.

### Query diagnostics

The Simulator launcher configures the SDK's bounded fallback summary in
each process, including spawned workers. It reports the first event, logarithmic
progress summaries from 1024 events, and a final unreported count on normal
process retirement. A forced kill may omit the final count; earlier progress
remains available. Memory retains counters and at most three truncated examples,
not all query shapes. It uses no timer, no scheduler event and no provider protocol.

Prepared numeric and structured forwards use the same call-local summary when
there is no enclosing process scope. Query fallback records the actual selected
source; constructing a missing-row exception logs only at DEBUG. Fatal errors
propagate. Diagnostics never enter cost-cache identities or
advance simulation time.

PerfDB storage and metadata layout remain SDK-owned. Adapters open the PerfDB
through `sdk.PerfDB` and use public SDK asset/provenance interfaces. They
must not recognize SQLite paths, read PerfDB metadata, or infer a draft graph from
a storage-specific table.

## Evolution rule

Runtime behavior evolves in place as one coordinated interface. If a persisted artifact changes,
its integer `schema_version` may change and migration belongs at the artifact loader. Numbered
Python symbols, configuration keys, filenames, or selectable provider policies are not used to
carry development history into the runtime surface.

Historical validation reports may retain their original experiment labels so evidence remains
reproducible; they are not callable interfaces.
