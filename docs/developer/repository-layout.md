# Repository layout

Use this map to find the owner of a change. Application imports use
`simopus.sdk`; the paths below describe implementation responsibilities.

## Runtime packages

```text
src/simopus/
  cli/
    collector/       the collect command: jobs, complete plans, worker processes and GPU checks
    estimator/       prediction tasks and terminal output
    simulator/       shared source/wheel serving-simulation tasks and the server configuration
      runtime/       shared server entry, process lifecycle, native Harness adapter
                     and the authored-workload session
    perfdb/          database command adapters
  sdk/
    collector/       collection adapters, tasks, timers, records and their reduction
    perfdb/          schema, engine, runs, calibration, CollectPlans and the DSpark rows
    estimator/       model work, cost composition, recipes, results and their diagnostics
    contracts/       shared inputs, identities and records
  utils/             shared functions without component policy
```

The package root holds `__init__.py`, `__main__.py`, `schema.py` and
`source_revision.py`. Schema/errors and source revision are public interfaces.
Generic helpers belong in `utils/`.

CLI parsers and task workflows call the SDK. Components import their owning
contracts directly, not the public facade. The contracts import no SDK component;
the PerfDB imports neither the Collector nor the Estimator. SDK code does not import
CLI or repository scripts. Utilities contain no component workflows or
model/data policy. The [architecture overview](architecture/overview.md)
explains these dependency boundaries.

## Locate a specific change

| Concern | Owner |
| --- | --- |
| Model configurations and source manifest | `src/simopus/sdk/estimator/models/configs/` |
| Family graphs, composition and plan generation | `src/simopus/sdk/estimator/models/umd/` |
| Query costs: the operations, their interpolation, the read policy of a query and the price of an estimate | `src/simopus/sdk/estimator/operations/`, with `interpolation.py`, `query.py` and `work.py` |
| Backend and PD composition | `src/simopus/sdk/estimator/backend/`, `src/simopus/sdk/estimator/disagg/` |
| Analytical storage and memory layouts | `src/simopus/sdk/estimator/resources/` |
| Prediction result records and the value of a cost (`PerformanceResult`) | `src/simopus/sdk/estimator/results/` |
| Diagnostics of a prediction: fallback summaries, decode tracing and the context-range advice | `src/simopus/sdk/estimator/operations/fallback_summary.py`, `src/simopus/sdk/estimator/operations/decode_trace.py`, `src/simopus/sdk/estimator/models/umd/context_range.py` |
| Operation registry and dispatch tables; lookups into them; plan parsing | `src/simopus/sdk/perfdb/schema/registry.py`, `src/simopus/sdk/perfdb/op_registry.py`, `src/simopus/sdk/perfdb/dispatch.py`, `src/simopus/sdk/perfdb/collect_plan.py` |
| Runtime request records | `src/simopus/sdk/contracts/runtime/` |
| The four commands, `--version` and dispatch to the handler of the action the command line names | `src/simopus/cli/router.py` |
| The [version](../user/reference/cli.md#version) of a build and of code that no build made | `scripts/packaging/hatch_build.py`, `__version__` in `src/simopus/__init__.py` |
| A command's actions, their arguments and defaults; its handlers that only adapt arguments | `parser.py` and `commands.py` in the command's directory under `src/simopus/cli/`; the Simulator command has no `commands.py`, its action is in `cli/simulator/runtime/session.py` |
| `Command`, which gives a command its action options (`Command.add_action`), selects the parser of the action the command line names and binds each handler by module and function name so it loads on demand; `UsageError` for options that parse but cannot be combined | `src/simopus/cli/common.py` |
| The collect action (`simopus collector --run`): jobs, complete plans, worker processes and GPU checks | `src/simopus/cli/collector/jobs/` |
| The declaration of a collect job (schema 3): its file format and its command-line options, read without loading a model or inspecting a GPU | `src/simopus/cli/collector/jobs/config.py` |
| Turning a job into the complete plan of the observed platform, and reading a complete plan | `src/simopus/cli/collector/jobs/planning.py` |
| Running the action: observing the platform, assessing every part of the plan, storing the invocation and calling the public Collector SDK | `src/simopus/cli/collector/jobs/workflow.py` |
| Worker processes, GPU checks and the result of each run | `src/simopus/cli/collector/jobs/run.py` |
| The collection flow and its worker process | `src/simopus/sdk/collector/session.py`, `src/simopus/sdk/collector/worker.py` |
| Collection adapter classes, Collections and the catalog | `src/simopus/sdk/collector/adapters/` |
| Tasks and timers | `src/simopus/sdk/collector/tasks/`, `src/simopus/sdk/collector/timers/` |
| Locators and in-process delivery | `src/simopus/sdk/collector/attach/` |
| Builders and fixtures on SGLang | `src/simopus/sdk/collector/sglang/` |
| Stack, device and environment probes; collection assessment | `src/simopus/sdk/collector/execution/`, `src/simopus/sdk/collector/assessment/` |
| The work, scratch and cache directories | `src/simopus/utils/directories.py`; the cache variables of the software a collection starts: `src/simopus/sdk/collector/execution/parallel.py` |
| Row classes and the generated SQL | `src/simopus/sdk/perfdb/schema/` |
| Engine, store functions and the runs a prediction reads | `src/simopus/sdk/perfdb/engine.py`, `src/simopus/sdk/perfdb/store.py`, `src/simopus/sdk/perfdb/database.py` |
| Calibration names and PerfDB initialization | `src/simopus/sdk/perfdb/calibration.py`, `src/simopus/sdk/perfdb/initialization.py` |
| The DSpark worker of DeepSeek V4.1: the segments of a call with the work identity of each; the runtime of its rows and their readers | `src/simopus/sdk/perfdb/dspark_segment.py`, `src/simopus/sdk/perfdb/dspark.py` |

The [collection worker](reference/api.md#collection-worker-internal),
`python -m simopus.sdk.collector.worker`, is outside the `simopus` command tree
and belongs to the SDK: `simopus collector --run` starts it to execute one
Collection of a run in a process of its own, and it is not another public
collection workflow.

The initialization data, `sdk/perfdb/schema/initial_data.sql`, holds the rows a
new PerfDB starts with: the MI325X, MI350X and MI355X hardware descriptions and the
operation registry with its dispatch rows. A process reads them from the `gpu`
and registry tables of the PerfDB it works with. The
readers of the DSpark rows, and the runtime definitions the DeepSeek V4.1 Flash
collection adapter shares with them, live in `sdk/perfdb/dspark.py`. The
[collector implementation map](architecture/collector.md#implementation-map)
lists the collector modules one by one.

### Change a command

1. Update the owning parser and handler, keeping reusable capabilities in the SDK.
2. Update the [public CLI reference](../user/reference/cli.md), which owns
   command names, options, examples and exit behavior, and the active guides,
   examples and automation callers.
3. Run the applicable checks in
   [CONTRIBUTING](../../CONTRIBUTING.md#choose-checks-for-your-change).

## Package and module granularity

Add a directory when it groups several modules of one owner, or when packaging, a
tool or a published path requires it. Add a module when its content has a reason
of its own to change.

- Do not add a package for one module: put the module in the parent package,
  as `cli/simulator/configuration.py` and `sdk/estimator/operations/allreduce.py` are.
  Two packages predate this rule and hold one module each:
  `sdk/collector/sglang/calibration/` and `sdk/collector/sglang/engine/`.
- Operations of one family share a module, as the DeepSeek V4 c4 and c128 attention
  half-layers do in `sdk/estimator/operations/compute/dsv4_attention.py`.
- A re-export, a single constant or a helper with one caller lives with its owner
  or its caller. A CLI command keeps the handlers that only adapt arguments in
  `commands.py`; an action gets a module of its own only for a workflow of its own,
  as `cli/collector/assessment.py` and `cli/simulator/runtime/session.py` are.
- A small module stays when another process or tool loads it by name or path
  (`__main__.py`, `sdk/collector/tasks/server_entry.py`,
  `cli/simulator/runtime/server.py`), when
  many modules import a definition that must stay free of dependencies
  (`sdk/collector/execution/errors.py`, `sdk/estimator/models/families.py`), or
  when it is one unit of an extension point (one collection adapter module per model family, and
  the `inputs.py` of a builder family under `sdk/collector/sglang/`).
  `sdk/collector/tasks/server_site/` is a plain directory with one such
  module, `sitecustomize.py`. A server task copies it beside that server's probe
  specification and puts the copy's directory first on the server's `PYTHONPATH`.
  It has no `__init__.py`, because Python
  imports the module by its name from a directory of `sys.path`.
- The same holds outside the package: an example is one directory under `docs/examples/`. Its `README.md`
  is the walkthrough, and the programs and authored inputs it runs are beside it:
  `docs/examples/estimator/pareto-scan/` holds the walkthrough, the recipe and the plot
  program of the Pareto scan. A file that several examples use belongs to the first of
  them, and the others link to it. The examples of one component share its directory
  (`collector/`, `estimator/`, `simulator/`, `model-support/`).
- A directory of examples, documentation or data is named in kebab-case, as the pages
  of the documentation are. A Python module or package is named in snake_case.

## Source-checkout material

| Path | Role |
| --- | --- |
| `scripts/packaging/` | The package build hook (`hatch_build.py`) |
| `docker/` | The Dockerfile of the SimOpus image, the command that builds the image from a checkout (`build_image.py`), the record of its environment (`environment.json`) with the tool that records it, installs it on a host and names the commits of the SGLang Simulator and of the AgentX Harness that the image fetches (`environment.py`), SimOpus's patches to the software of the image (`*.patch`), and the packages the AgentX Harness runs with (`agentx-harness-requirements.txt`) |
| `docs/` | Reader guides, references, architecture, contribution instructions, and the examples with the programs and inputs they run |
| `.agents/skills/` | Repository automation guidance: one skill per directory, with its helper programs |

These are separate from installed SDK APIs. Start with
[CONTRIBUTING](../../CONTRIBUTING.md) for development checks and
[AGENTS.md](../../AGENTS.md) for automation instructions.

## Configuration

The recipes of the [support matrix](../user/built-in-estimator-support.md) are in
[`docs/examples/estimator/support-recipes/`](../examples/estimator/support-recipes/README.md);
pass one to `simopus estimator --run --recipe`. The wheel does not hold them.

Collect jobs are user tasks and live outside the package; the SimOpus image holds none.
An example that collects keeps its job beside its walkthrough.
A model entry of a job names a model and a grid. UMD
combines these with revisioned model geometry to produce the CollectPlan, and
the collector routes its work to Collections. Operation inputs of a model are
not maintained in a second YAML grid. The
[collect job reference](../user/reference/collect-jobs.md) owns the format.

Operator dispatch is not configuration: its rows are metadata of the PerfDB
([dispatch](reference/coverage.md#dispatch)).

Model resources are revisioned inputs, not editable presets. Use the
[model configuration guide](architecture/model-config.md) to update them.

## Where new material belongs

The [writing guide](documentation.md#put-code-with-its-users) says where code
and examples go, and that raw measurements, logs and
evidence stay outside Git by default. Maintained Simulator orchestration
belongs under `src/simopus/cli/simulator/`. Product-runtime data such as
PerfDB needs an explicit versioned acquisition path.

## Data and versions

A plan is generated for one framework release, and a run records the framework
build it measured. A prediction reads the runs it names, and nothing checks
that they share a release: name runs of one release together. Consult the
[support matrices](../user/README.md), the runs of the released PerfDB (`perfdb.sqlite`,
published with a SimOpus release and not part of the checkout;
[PerfDB design](architecture/perfdb.md#released-data-trial-data-and-test-data)) and the selected runbook together.

Schema fields, source identities, measurements, manifests and profile identifiers keep their spelling and bytes in ordinary changes. Renaming a
stored identifier is a migration: change its producer and every reader together,
rewrite retained data with a tool instead of by hand, publish the rewritten data
and state the change in the PR. Replace a frozen patch with a new pin of its
source; do not edit it. Rename an outer repository directory only after checking
relative-path consumers. See [schemas](reference/schemas.md).

The distributions hold no PerfDB.
