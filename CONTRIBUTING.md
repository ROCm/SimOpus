# Contributing to SimOpus

The [project purpose and direction](docs/roadmap/product-direction.md) guides
planning, design, implementation and validation. Use it to frame the user value
and technical tradeoffs of a proposal; support matrices describe current capability.

For a first contribution, the
[developer entrance](docs/developer/README.md#make-a-first-contribution) lists the steps
and the page that owns each kind of change. The
[design rules](docs/developer/design-rules.md) apply when a change touches shared costs,
moves behavior between components or integrates a model.

## Start a branch

If you have write access, clone [ROCm/SimOpus](https://github.com/ROCm/SimOpus).
Otherwise, fork the repository on GitHub and clone your fork. If you already
have a fork, sync its `main` branch with `ROCm/SimOpus:main` first. In both
cases, `origin` points to the repository you cloned.

Start each change from an up-to-date `main`. Here is an example for a fix.

```bash
git fetch origin
git switch -c fix/prediction-output origin/main
```

Keep experiments local or in a fork. Push a temporary branch to `ROCm/SimOpus`
only to open a pull request.

Use one branch per change. Choose a prefix for the work and a short,
lowercase description with words separated by hyphens. The same rules apply
to people and automated assistants. Keep tool and assistant names out of
branch names.

| Change | Example |
| --- | --- |
| Feature | `feature/batch-report` |
| Bug fix | `fix/prediction-output` |
| Documentation | `docs/quickstart` |
| Refactoring | `refactor/recipe-loader` |
| Continuous integration | `ci/basic-checks` |

Only `main` and [`release/*`](#releases) are permanent. For a
[backport](#backport-a-change-to-a-release-branch), branch from the target
release and use `backport/<version>-<description>`.

Submit changes to `main` through a [pull request](#pull-requests). Direct
pushes, force pushes and deletion are blocked on `main` and `release/*`.

## Set up

SimOpus supports Python 3.12, and the commands below use it and Bash. SimOpus also installs
on Python 3.10 and 3.11. From a source checkout:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
simopus --help
```

The wheel and source checkout omit `perfdb.sqlite`. For work that needs
measurements, use a compatible local PerfDB or extract the matching archive
from [Releases](https://github.com/ROCm/SimOpus/releases) when available.
In each shell, point `SIMOPUS_PERFDB_DIR` at the directory containing
`perfdb.sqlite`.

```bash
export SIMOPUS_PERFDB_DIR=/path/to/perfdb-dir
```

Documentation-only work needs no PerfDB. See the [repository map](docs/developer/repository-layout.md)
and [SDK guide](docs/developer/sdk.md) to find the code for a change.

## Rules of every change

These rules apply to every change, in code, schemas, automation and documentation,
and to every contributor and assistant session.

### Additions

- Fix a defect in the code that owns it. Do not add a fallback, a retry, a special case,
  a wrapper or a switch around it.
- Keep one implementation of a behavior. A change that replaces something deletes what it
  replaces: no alias, no compatibility branch, no second reader of a former format.
- Add nothing for a use this change does not have: no parameter, option, hook, registry,
  base class or configuration key.
- Check a value where it enters SimOpus: user input, and files and services outside the
  repository. Code does not check again what SimOpus code produced.
- An environment variable that SimOpus defines is named `SIMOPUS_<MODULE>_<NAME>`, after the
  module it belongs to; a variable that a script takes an input from is one too. The
  [directories](docs/developer/reference/environment-variables.md#directories) that every
  module shares are named `SIMOPUS_<NAME>_DIR`. List each variable in the
  [environment variable reference](docs/developer/reference/environment-variables.md), and
  list there too a variable of other software that a program reads. Product code reads its
  variables through `simopus.utils.environment.getenv`.
- Turn a lesson from a session into a linter rule when one can express it. Write the
  others in the owning document, and extend a sentence that already covers the subject
  before adding a paragraph.

## Choose checks for your change

| Change | Local checks |
| --- | --- |
| Documentation only | Follow [Documentation](#documentation); no PerfDB or prediction run |
| Python code | Run the [code checks and unit tests](#before-you-push) |

When changing public behavior, run the affected caller examples and update the owning
API/CLI page.

## Documentation

Start with the [documentation map](docs/README.md) and edit the existing owner.
A documentation-only change uses this path instead of the code checks below.
Inspect the rendered page, navigation and diagrams.

Follow the [writing and publication guide](docs/developer/documentation.md): it owns how pages are written, what they
may hold, where run output and evidence are kept, and what is removed before
publication. Write in English and update the existing design, reference or
procedure instead of adding another account of the same behavior.

## Before you push

For code changes, run the following from the repository root after
[setting up the development environment](#set-up).

```bash
ruff check
git ls-files -z '*.py' | xargs -0 ruff format --check
mypy
python -m pytest -q tests/unit
```

For a feature, add a test of the public behavior. For a bug fix, include a
case that fails before the fix. Put it in `tests/unit/<module>/test_*.py`
alongside related tests. The suite runs on CPU without network access,
model downloads or a measured PerfDB. Use small, local inputs.

For a packaging change, also build the distributions with the `build` and `hatchling` of
the `dev` extra, and install the wheel in a new environment outside the checkout.
`simopus --version` there names the commit of the build
([version](docs/user/reference/cli.md#version)).

```bash
python -m build --no-isolation --outdir <directory>
```

## Measurements

An intentional estimate change must explain the changed inputs/formulas and before/after
values in the PR.

Never fabricate timings, stack metadata or qualification decisions. Collection,
prediction and comparison use the same GPU, framework and framework release: the
measurements of a similar GPU or a nearby release are not reused.
See [PerfDB](docs/developer/architecture/perfdb.md) and
[dispatch](docs/developer/reference/coverage.md).

## Working on silicon

Read the [safety rules](docs/developer/runbooks/silicon-reproducibility-amd.md#safety-rules)
of the silicon runbook before using a remote GPU host. Check that the selected GPUs are
idle, use an isolated checkout/container, and remove only resources created by your run.
The [collection guide](docs/user/collector-guide.md) covers the container workflow.
Record GPU, framework, source, image, model and workload identities with results.

## Pull requests

### Open a pull request

Use an issue for work that needs design, coordination or follow-up. State the
change, affected interfaces, acceptance checks and dependencies. Keep each
pull request (PR) focused on one change. After committing your work, push
your branch to `origin`.

```bash
git push -u origin HEAD
```

On GitHub, open a PR against `main` in `ROCm/SimOpus`. If you used a fork, select
your fork and branch as the source. Fill in the [PR template](.github/PULL_REQUEST_TEMPLATE.md).
Explain what changed and why, list the commands you ran and their results, and
note any checks you skipped and why.

List changes to APIs, schemas, dispatch or boundaries between layers under
**Contracts touched**. Complete design review before merging or starting dependent
work. Update the [support matrices](docs/user/README.md#select-a-supported-configuration)
only when implementation or measured results change.

Keep assignments, blockers and progress in issues and PRs. Updating a
conflict-free PR branch after `main` advances is optional.

### Review and merge

1. Mark the PR ready for review. GitHub requests reviews from the relevant
   [code owners](.github/CODEOWNERS). Any reviewer with write access other
   than the author can provide the required approval.
2. Address feedback on the same branch and resolve all review conversations.
   Changes to the diff invalidate previous approvals. Request a fresh review
   after making changes.
3. Check for conflicts and review the local verification results. On PRs to
   `main`, including documentation changes, wait for `required` to pass on
   the latest revision. It runs the [code checks and unit tests](#before-you-push),
   builds the wheel from the source distribution and checks the installed CLI
   in a clean environment. Pushing another commit cancels the previous run
   for that PR.
4. Use **Squash and merge** to add one commit to the target branch. Explain
   what changed and why, and preserve contributor credit.

After a PR merges or closes without merging, delete its temporary remote
branch once no open PR uses it. Preserve any work you still need first.

By default, merging requires one approval. On `main` only, designated
administrators may waive that approval when merging their own or another
contributor's PR. They must still use a PR, resolve all conversations and
satisfy any required checks.

### Backport a change to a release branch

Land the change on `main` first. If a maintained version needs the fix,
start a branch from that version and apply the squash commit from `main`.
For example, in a clone of
`ROCm/SimOpus`, set `MAIN_COMMIT` to that commit's SHA and run the following.

```bash
git fetch origin
git switch -c backport/0.1.0-prediction-output origin/release/0.1.0
git cherry-pick -x "${MAIN_COMMIT:?Set MAIN_COMMIT to the squash commit SHA}"
git push -u origin HEAD
```

Verify the change against the release branch. Open a PR targeting
`release/0.1.0` and link the original PR. Release branches require an
independent approval even when an administrator merges the PR. A backport
leaves existing version tags in place.

## Releases

Maintainers decide when to cut a release branch such as `release/0.1.0`
from a milestone on `main`. Continue development on `main`. Backport only
necessary fixes, each in its own PR. Several backports can ship together
in one patch release, such as `v0.1.1` from `release/0.1.0`.

For each code release, check the version in [pyproject.toml](pyproject.toml),
verify a clean install and run the relevant tests on the candidate commit.
Tag that commit as `vX.Y.Z`. Keep published tags fixed.

Version PerfDB independently. In the release notes, identify the compatible
code tag or commit. Verify the SQLite archive against `SHA256SUMS` and attach
both files to the draft. Create the `perfdb-vX.Y.Z` tag when publishing.

## License and support

Contributions use the [Apache License 2.0](LICENSE). Submit only code and data
you are authorized to distribute. See [SUPPORT.md](SUPPORT.md),
[SECURITY.md](SECURITY.md) and the [code of conduct](CODE_OF_CONDUCT.md) for
questions, private vulnerability reports and community expectations.
