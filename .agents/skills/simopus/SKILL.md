---
name: simopus
description: SimOpus product vocabulary, task routing and the invariants every SimOpus task shares. Read it before any other SimOpus skill, and use it to choose the skill that matches a task.
---

# Skill: SimOpus router

SimOpus models, predicts and simulates LLM system performance, with particular
attention to agentic applications. Its current inference paths use measurements
from real ROCm execution on AMD GPUs. The
[project purpose and direction](../../../docs/roadmap/product-direction.md)
guides product, implementation and communication decisions; the support matrices
describe what users can use today.

Read [AGENTS.md](../../../AGENTS.md) first, and the
[rules of every change](../../../CONTRIBUTING.md#rules-of-every-change) before changing
anything.
Run repository commands from the root containing `pyproject.toml`.

## Choose a lens

Read only the lens and linked procedure needed for the task.

| Task | Read |
| --- | --- |
| Set up, estimate performance, simulate serving, calculate memory budgets, inspect results or collect data | [Operate](../simopus-operate/SKILL.md#choose-a-workflow) |
| Change implementation, configuration, examples or documentation | [Develop](../simopus-develop/SKILL.md#development-loop) |
| Add or review a `collect-` workflow, its job file or the Dashboard merge | [Collection workflow](../simopus-collection-workflow/SKILL.md) alongside Develop |
| Review boundaries, dependencies, model integration or future architecture | [Architecture](../simopus-architecture/SKILL.md) alongside Develop when changing code |
| Name a PerfDB table, view, index or column, or write about PerfDB initialization | [PerfDB](../simopus-perfdb/SKILL.md) alongside Develop |
| Work on a remote host, shared container or GPU allocation | [Silicon ops](../simopus-silicon-ops/SKILL.md) alongside the relevant usage or development procedure |

For a first use, follow the [example index](../../../docs/examples/README.md).
It separates Beginner, Intermediate and Advanced tasks from their GPU, download
and long-run requirements. Detailed maintenance procedures are in the
[runbook index](../../../docs/developer/runbooks/README.md).

## Vocabulary and sources of truth

Use **Built-in Estimator**, **Framework Simulator** for the product category,
and **SGLang Simulator** for the implemented integration. Use **Estimator** for
the SDK component. **PerfDB** is one word. The
[writing guide](../../../docs/developer/documentation.md#keep-one-useful-explanation)
owns terminology and the [concepts page](../../../docs/user/concepts.md) explains it.

A **collection adapter** (`CollectionAdapter`) describes how one model is
collected; `generic` supplies model-independent operations. Its **Collections**
describe measurement procedures. A collect command is an **invocation**; its
parts become **runs**, whose rows, calibration entries and worker records are
stored in PerfDB. A **Prediction** is estimation work, not an SDK class.
The [Collector architecture](../../../docs/developer/architecture/collector.md#entities)
and [PerfDB architecture](../../../docs/developer/architecture/perfdb.md) own the details.

| Question | Owner |
| --- | --- |
| What is maintained? | [Built-in Estimator support](../../../docs/user/built-in-estimator-support.md), [SGLang Simulator support](../../../docs/user/sglang-simulator-support.md) |
| What was actually validated? | [Validation scope and sources](../../../docs/developer/validation.md#sources-and-retained-material) |
| Which command or Python call should I use? | [CLI](../../../docs/user/reference/cli.md), [public API](../../../docs/user/reference/api.md) |
| Which component owns the behavior? | [Architecture overview](../../../docs/developer/architecture/overview.md) |
| How do I change or compare costs? | [Design rules](../../../docs/developer/design-rules.md) |
| How do I contribute and merge? | [Contributing](../../../CONTRIBUTING.md) |

## Shared invariants

1. **Collect covers predict.** UMD-derived plans and prediction queries use the same
   operation identities and shape fields. A plan covers its authored grid; it is
   not expanded with unrelated cases or reduced to points missing from PerfDB.
2. **Collect equals serve.** The native realization, stack, precision, phase and
   execution mode must match the work being priced. Existing rows alone do not
   prove this. Never relabel a measurement or borrow a nearby framework release.
3. **Keep one owner.** UMD owns model work; Collector owns measurement; PerfDB owns
   stored runs, metadata and rows; Estimator owns cost lookup and composition.
   CLI and adapters call the public SDK and do not duplicate its policy.
4. **Keep data attributable.** A recipe selects completed runs by
   `perfdb.collected_at`; the SDK opens them by `run_id` with `open_runs`.
   Among selected runs, the one that ended last answers a shared point.
   Never fabricate, edit or delete measured rows; collect a new run.
5. **State the actual cost source.** Measured, interpolated, extrapolated,
   substituted and analytical answers have different meanings. Inspect query
   evidence; a database mode or successful command is not an accuracy claim.
6. **Keep scopes separate.** Model-forward costs, serving metrics and analytical
   memory budgets answer different questions. Registration, planning, execution,
   numerical repeatability and hardware accuracy are separate results.
7. **Fix shared costs through shared mechanisms.** Follow the
   [accuracy rules](../../../docs/developer/design-rules.md#accuracy-changes-and-generalization)
   for every affected maintained model and consumer. The separate supplied
   [PD TTFT parameters](../../../docs/developer/architecture/overview.md#empirical-pd-serving-ttft)
   change reported mean serving TTFT and derived E2E metrics, not Forward or
   Simulator costs; agreement on their references is not independent validation.

Update the owning document and affected skill together when a durable procedure
or boundary changes. Keep facts in their owners rather than copying tables,
implementation maps or historical execution records into every skill.
