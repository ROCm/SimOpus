# AGENTS.md — SimOpus

This file is the canonical entry point for repository automation guidance. Tool-specific wrappers
must stay thin and defer to it.

## Sources of truth

- The [project purpose and direction](docs/roadmap/product-direction.md) guides all project work,
  including planning, architecture, implementation, refactoring, validation and communication.
- [`docs/README.md`](docs/README.md) routes human documentation.
- The [Built-in Estimator](docs/user/built-in-estimator-support.md) and [SGLang Simulator](docs/user/sglang-simulator-support.md)
  support matrices record maintained capability; [validation reports](docs/developer/validation.md#sources-and-retained-material)
  record evidence.
- [`docs/developer/architecture/overview.md`](docs/developer/architecture/overview.md) owns product-wide boundaries.
- The [design rules](docs/developer/design-rules.md) own the rules for accuracy changes,
  cohesion and model integration.
- [`docs/roadmap/README.md`](docs/roadmap/README.md) summarizes future development directions;
  individual delivery plans belong in issues and PRs.
- [`CONTRIBUTING.md`](CONTRIBUTING.md) owns contribution and review requirements.
  Follow its [branch rules](CONTRIBUTING.md#start-a-branch) and leave
  [release decisions](CONTRIBUTING.md#releases) to maintainers.
- The [writing guide](docs/developer/documentation.md) owns writing, publication and data
  placement. SimOpus design and user documentation are English-only.

## Rules of every change

[CONTRIBUTING.md](CONTRIBUTING.md#rules-of-every-change) owns the rules that every change
follows, in code, schemas, automation and documentation. Read them before a change:
they apply to every contributor and assistant session.

- [Additions](CONTRIBUTING.md#additions), among its rules: fix a defect in the code that
  owns it, keep one implementation of a behavior, add nothing for a use the change does not
  have, check a value where it enters SimOpus, and name an environment variable after its
  module.

## PerfDB initialization

`simopus perfdb --init` (`init_perfdb` in the SDK) is a destructive operation;
[`perfdb --init`](docs/user/reference/cli.md#perfdb---init) in the CLI reference says what
it destroys. These rules apply to every task.

- Do not run it unless it is absolutely necessary and the user asked for exactly that.
  Back up `perfdb.sqlite` first.
- It is not a step of collection or prediction, and it is not a troubleshooting measure.
  Never run or suggest it to get past a failure.
