---
name: simopus-develop
description: Change SimOpus code, schemas, configuration, examples or documentation. Covers the development loop, the change-impact matrix, the Collector, PerfDB, Estimator, Simulator and documentation contracts, and final verification before a merge.
---

# Skill: SimOpus developer lens

Use this skill for code, configuration, examples and documentation changes.
Read [AGENTS.md](../../../AGENTS.md) and the [router](../simopus/SKILL.md); use
[Architecture](../simopus-architecture/SKILL.md) for ownership changes and
[Silicon ops](../simopus-silicon-ops/SKILL.md) for remote execution.

## Development loop

1. Trace the public entry point through its owner and consumers. Read the relevant
   contract below and inspect concurrent work. Preserve unrelated changes; isolate
   the task when the active checkout belongs to other work. Push
   [temporary branches](../../../CONTRIBUTING.md#start-a-branch) to `ROCm/SimOpus` only for PRs.
2. State the behavior, write scope, affected consumers and required evidence.
   A cross-component change needs agreed boundaries before dependent edits;
   a contained fix does not need a new framework or plan document.
3. Change one owner and update affected callers, examples and documentation in
   the same slice. Fix the defect where it belongs, following the repository's
   rules on one implementation, validation boundaries and unused mechanisms.
4. Verify public behavior and failure paths on CPU first. Run numerical or GPU
   work when the changed behavior requires it. Keep generated evidence outside
   reusable code and teaching examples.
5. Re-read the complete call path and diff, including installed entry points,
   lazy imports, serialization and cleanup. Complete
   [final verification](#final-verification-and-evidence) before merging.

### Cohesion and interface choices

- Put behavior with its state, lifecycle and validation owner. Follow
  [module granularity](../../../docs/developer/repository-layout.md#package-and-module-granularity);
  do not add a package for one module or a module for a re-export or lone constant.
- External consumers use `simopus.sdk`. SDK implementations import their domain
  owners, not the facade, CLI or repository tools. Adapters translate
  requests; they do not inspect private bindings or patch cost/read methods.
- Preserve defaults, units, errors and persisted identities in refactors. For a
  rename/removal, trace SDK exports, CLI/help, readers, examples and installed
  consumers. Exercise the replacement and intended failure of the removed path.
- Keep caches and diagnostics with their owner and lifetime. Include inputs that
  change behavior; restore state on failure. A faster preparation path must not
  skip source, execution-mode or generation checks already required by that path.
- Scope temporary lookup policies through `query_mode_scope()` and read
  `effective_query_mode()`; do not mutate a shared database default to answer one
  query. A read override grants no new source qualification.

## Change-impact matrix

Read the owner for the actual change; do not load every reference for every task.

| Change | Design and implementation owner | Verification focus |
| --- | --- | --- |
| Model/family or UMD | [SDK integration](../../../docs/developer/sdk.md#adding-a-new-static-model), [UMD](../../../docs/developer/architecture/umd.md) | Geometry, graph, authored plan, runtime binding and both Estimator/Simulator consumers |
| Operation, stored row or dispatch | [SDK operation guide](../../../docs/developer/sdk.md#adding-a-new-operation-and-its-perfdb-rows), [PerfDB](../../../docs/developer/architecture/perfdb.md) | Registry fields, collection/lookup realization, positive and unsupported queries |
| Collector | [Collector architecture](../../../docs/developer/architecture/collector.md), [development constraints](../../../docs/developer/native-implementation-details.md) | Planning/assessment agreement, tasks, timing, reduction, source/device isolation and rows |
| Memory/KV calculation | [Resource model](../../../docs/developer/architecture/resource-model.md), [resource reference](../../../docs/developer/reference/resource-budget.md) | Independent tensor ledger, placement, units, capacity boundaries and import isolation |
| Simulator/provider or native inputs | [Integration](../../../docs/developer/architecture/sglang-simulator-integration.md), [provider contract](../../../docs/developer/reference/sglang-simulator-provider.md), [maintenance](../../../docs/developer/runbooks/simulator-maintenance.md) | Installed public SDK, native workloads, scheduling/clock boundary and the virtual metrics of the affected cases before and after the change |
| Shared costs or accuracy | [Accuracy and generalization](../../../docs/developer/design-rules.md#accuracy-changes-and-generalization) | Full affected maintained-model/case inventory, matched measurements and before/after errors |
| CLI/API or packaging | [CLI](../../../docs/user/reference/cli.md), [public API](../../../docs/user/reference/api.md), [Contributing](../../../CONTRIBUTING.md#before-you-push) | Help, installed caller, public defaults/errors, base wheel and sdist where affected |
| Documentation or examples | [Writing/publication](../../../docs/developer/documentation.md), [example index](../../../docs/examples/README.md) | Runnable instructions, local links, publication boundary and rendered pages when changed |

The [repository map](../../../docs/developer/repository-layout.md) owns file
locations. The [runbook index](../../../docs/developer/runbooks/README.md) routes
operating procedures; consult it instead of restoring retired helpers or copying
historical campaign instructions.

## Collector

Keep one collection adapter class per model, plus `generic`, in the decision
layer. Tasks, timers, locators, the session and shared reduction helpers are
model/operation-independent mechanisms. A Collection declares what it supplies,
how it runs and how records become rows. The session does not choose a model's
reduction or a prediction's cost policy.

Read the [development constraints](../../../docs/developer/native-implementation-details.md)
before changing measurement code. In particular:

- SDK planning, CLI job expansion and assessment describe the same work. Authored
  grids add no unrelated defaults. Use the existing model-config owner and public
  planner; do not recreate per-model shape allowlists or independent scan entries.
- A dry run shares pre-write assessment with collection. It starts no target,
  loads no weights, registers no run and stores no row; SimOpus itself writes
  only an explicitly requested plan file. Known blockers stop collection;
  unknown allocations remain visible. Use the resource owner for storage
  arithmetic, not checkpoint sizes.
- Prepare outside the measured region. Preserve warmup, capture, replay and rank
  reduction boundaries. A failed CUDA-graph capture never becomes an eager row
  labeled as graph execution. Logical work and padded tensors remain distinct.
- Source settings can be read at native import time. Source-isolated tasks bind
  one kernel source and logical device before native imports, also through the
  SDK with one worker. Keep worker tuning files private while retaining the native
  cache/lock owner. Every worker process takes its private directory in
  the scratch directory and names the cache directories of the software it runs
  before native imports (`worker_directories`), whatever the environment named for
  them: in the cache directory only for a cache that collections can share, in the
  run directory or the private directory for the others; a unit in the process of the session changes nothing of
  that process. AITER keeps its compiled modules in its own
  installation, and the Collector sets no `AITER_JIT_DIR`; do not transplant JIT
  binaries or patch framework globals.
- Preserve native framework startup and real process groups. Use installed
  signatures and existing initialization helpers; do not invent rank handles,
  suppress bootstrap failures or infer execution from requested flags.
- A collection that ends early leaves no process on a GPU. A task stops what
  it started, also when interrupted, with `simopus.utils.processes.stop`, and
  what it starts writes to `CollectionContext.streams()`: the session finds a
  process a killed worker left by those streams. Do not redirect them, and do
  not replace the stop of workers by a kill
  ([ending early](../../../docs/developer/architecture/collector.md#ending-early)).
- Rank workers use the same seeded inputs and genuine model geometry/precision.
  Keep observed rank, phase and Graph realization in reductions. A complete
  native module/forward cannot be replaced by an isolated operator probe.
- Route process output through `simopus.utils.streams` and
  `CollectionContext.streams()`. Keep whole lines, original failures and exit
  status even when the output reader closes. Do not enable `PYTHONUNBUFFERED`
  across shared rank streams or introduce a second stream buffer owner.
- Every invocation adds new runs. Successful workers' rows and failure logs
  retain their run; failed runs are not prediction inputs. Preserve the final
  one-line JSON stdout result after worker output, and progress on stderr.
- Keep measurements that a Collection can express in its row statistic.
  Timing diagnostics and exact-plan coverage do not control storage, delivery
  or retries. Preserve provenance checks and execution failures.

Use the [measurement catalog](../../../docs/developer/reference/collector-measurements.md)
for a Collection's statistic and data requirements, and the
[standard runbook](../../../docs/developer/runbooks/standard-collection.md) for
jobs, logs, GPU observations and the
[scratch and cache directories](../../../docs/developer/runbooks/standard-collection.md#scratch-and-cache-directories).
Model-specific native decisions
belong with their collection adapter; shared tasks do not branch on case names.

## PerfDB

The schema, engine, registry, dispatch and store live in `sdk/perfdb/`.
The [PerfDB design](../../../docs/developer/architecture/perfdb.md) owns the
procedures for changing them and the
[names](../../../docs/developer/architecture/perfdb.md#names-of-tables-and-columns) of tables
and columns. Preserve these boundaries:

- `initial_data.sql` is the one authored source of hardware descriptions, the
  operation registry and dispatch rows. Update an existing database through the
  store; do not add a second YAML/JSON/Python registry or compare duplicate copies.
  Cite vendor specifications for hardware peaks, store whole bytes and rates as
  JSON integers, and state link direction and peer count. No build packages a
  separate hardware descriptor.
- A Collection returns row objects, stored through `collection_<row>` views.
  Reuse the row of an existing measured shape rather than creating a model table.
  A prediction reads named completed runs with `read_rows`/`model_rows` and
  calibration entries; interpolation and fallback stay with cost operations.
- The process has one active engine; obtain its session where needed. Do not
  pass connections through business layers or add another SQLite reader outside
  PerfDB. Readers do not import operation implementations or clear their caches.
- A recipe names collection UTC minutes; `open_runs` uses primary run IDs.
  Among selected runs the last-ended run supplies a shared point. Preserve stored
  rows; experiments use a separate writable directory.
- Calibration is a named JSON entry belonging to a run. It does not require a
  new table per parameter. Supplied `pd_ttft` entries follow the
  [fixed-parameter contract](../../../docs/developer/architecture/perfdb.md#fixed-pd-serving-ttft-parameters),
  with no coefficient-training API or overwrite of an existing set.
- Follow the [content rule](../../../docs/developer/architecture/perfdb.md#released-data-trial-data-and-test-data)
  before collecting into a PerfDB that predictions read: trial, diagnostic and test data
  go to a separate PerfDB directory. A schema restructuring and experimental measurements
  are different changes. Ask when the requested data disposition is unclear.

For a check that reads measured data, name a PerfDB directory with the released PerfDB
(`perfdb.sqlite`, published with a SimOpus release and not part of the checkout).
A missing PerfDB file
is a missing dependency, not a reason to invent measurements or change
model support. Follow
[AGENTS.md](../../../AGENTS.md#perfdb-initialization) for database initialization;
it is never a repair for a failed collection or prediction.

## Estimator, resources and integration

A new model follows the existing family, UMD operation, CollectPlan, collection
adapter, PerfDB and executor flow. The [SDK guide](../../../docs/developer/sdk.md)
owns the implementation sequence. A template or local checkpoint description
alone does not establish supported performance. Keep ordered ragged work and
runtime-dependent profiles; do not restore retired study catalogs or SDK aliases.

Numeric and structured estimates share preparation and composition. Preserve
phase-specific query scopes, requested/resolved identities, substitutions and
evidence sampling. Declarative constants are empirical, not measured operations.
Refactors retain the existing numerical values; cost corrections follow the full
accuracy contract rather than fitting a residual to one reference case.

Keep resource analysis independent of PerfDB and GPU runtime imports. Automatic
Estimator advisories use the selected configuration and declared capacity; they
are storage lower bounds, not OOM predictions. Explicit state/layout requirements
remain unchecked or unsupported when absent. Derive expected bytes independently of the
implementation ([validation](../../../docs/developer/reference/resource-budget.md#validation));
measured parameters and held-out validation follow the
[resource model](../../../docs/developer/architecture/resource-model.md#measurements-improve-formulas-and-system-parameters).

Simulator orchestration stays under `simopus.cli.simulator`. Server configuration
and native Harness workload configuration remain separate. Reuse shared startup,
readiness, logs and teardown without changing Fixed request waves or AgentX
causality. When changing the SGLang Simulator, commit the change to the branch of its
SGLang pull request and name the commit in `docker/environment.py`. That branch is public
and belongs to the owner of a fork.
Upstream draft PRs remain drafts unless their owners request otherwise.

Use [Simulator maintenance](../../../docs/developer/runbooks/simulator-maintenance.md)
for current scopes and commands. Do not recreate the retired
campaign, custody, promotion or manual-input interfaces. Source preparation and
numerical comparisons do not establish hardware accuracy or promote a dependency image.

## Documentation, examples and projections

Keep English public pages focused on reader tasks. Use the
[writing guide](../../../docs/developer/documentation.md) for navigation, shared
terminology, page-specific structure and limits. Preserve the three home reading
cards and Quick start; Examples owns runnable tasks and Blog owns articles.
Runtime logs, execution-date tables, delivery status and pending qualification
records belong in PRs or local storage, not published pages.

Examples show real inputs through the public CLI/SDK. They do not own reusable
product logic or introduce opaque case-name wrappers. Keep optional plotting in
the example's plotting step, not required for ordinary estimation. Videos remain
in external media storage; Git, LFS and site builds contain no video payloads.
Public API references group inputs/results by task and link complete walkthroughs.
Publish website documentation from the release tree; local previews use the
checkout under review.

AIPerf exports are projections of their accepted source data. Preserve native
metric definitions, exact comparison identity, original source bytes and
release scope.

## Final verification and evidence

Choose checks from [Contributing](../../../CONTRIBUTING.md#choose-checks-for-your-change)
for the actual diff. Follow its documentation-only path for skills and prose;
inspect changed public pages as rendered. For code, run `ruff check`, `ruff format --check $(git ls-files '*.py')`
and `mypy` (Ruff, formatting of the tracked Python files, the configured Mypy
slice). Exercise changed CLI help, installed callers, shell syntax or package
builds where affected.

For a cost, model or data change, explain the changed inputs or formulas and the
before/after values ([Measurements](../../../CONTRIBUTING.md#measurements)), and report
unrun GPU work explicitly. Shared measurement changes require matching new measurements
and the full affected comparison; a lower aggregate error alone proves neither accuracy
nor generalization.

Review the full diff and leave no generated results, private identities or
credentials in the commit. Update the owning contracts and this skill when
their durable instructions change.

Before merging, GitHub must be able to merge the PR into `main` without
conflicts; a conflict-free branch need not be updated after `main` advances
([pull requests](../../../CONTRIBUTING.md#pull-requests)).

When a PR merges or closes, verify [branch cleanup](../../../CONTRIBUTING.md#review-and-merge).
Flag leftover branches for confirmation before deleting them.

Finish with what changed, why, checks actually run, known limitations, the PR
and owned-resource cleanup. Another contributor should be able to review the
change without private chat history.
