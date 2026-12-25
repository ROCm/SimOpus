---
name: simopus-collection-workflow
description: Use when adding, changing or reviewing SimOpus collect- workflows in GitHub Actions, their job inputs or Dashboard membership. Covers calls to collect.yml, artifact merging and offline checks.
---

# Author SimOpus collection workflows

Read the [SimOpus entry point](../simopus/SKILL.md), the
[development loop](../simopus-develop/SKILL.md#development-loop) and the
[workflow reference](../../../.github/scripts/collection/README.md#workflows-and-environment).
Work at the repository root with Python 3.12 and the development dependencies.

1. Identify the measurements, points and model files the job needs. Start with
   the closest [job configuration](../../../.github/config/collector/)
   and its caller. Keep a new workflow independent unless it belongs in the Dashboard.
2. Follow [GEMM](../../../.github/workflows/collect-gemm.yml). Name the file
   `collect-<job>.yml` and the workflow `collect-<job>`. Allow `workflow_dispatch`
   and `contents: read`. Call [`./.github/workflows/collect.yml`](../../../.github/workflows/collect.yml)
   at job level. Pass exactly one repository-relative path to a tracked file
   via `config` (job YAML) or `plan` (complete JSON plan).
3. Leave placement, task splitting and model preparation to the daemon and
   site. Let the shared workflow upload results. Keep credentials, host paths
   and site scheduler commands out of workflows. Never filter measurements,
   edit results or start a collection directly on a host.
4. For a [Dashboard member](../../../.github/workflows/collect-deepseek-r1.yml),
   expose `workflow_call` and return `jobs.collect.outputs.artifact_id`.
   In the [parent](../../../.github/workflows/collect-dashboard.yml), match each
   job name to its configuration stem. Check the calls, `merge.needs`, download
   IDs, separate input directories and merged artifact paths together. Keep release
   writes in the hosted publish job, which takes the merge artifact ID. If the
   manifest changes, check the [prediction inputs](../../../.github/scripts/prediction/dashboard_recipes.py)
   and [snapshot verification](../../../.github/scripts/prediction/action.yml).
5. Update the [caller and input tests](../../../.github/scripts/collection/tests/test_collect_workflow.py).
   Check that the inputs exist in the revision being collected. Run the offline
   checks and review the diff for unrelated changes.

```sh
PYTHONPATH="$PWD/.github/scripts/collection" python -m pytest -q \
  .github/scripts/collection/tests/test_collect_workflow.py \
  .github/scripts/collection/tests/test_merge_perfdb.py
python -m pytest -q tests/unit/cli/test_prediction_workflows.py
actionlint .github/workflows/collect*.yml .github/workflows/predict*.yml
git diff --check
```

Report workflow and input paths, Dashboard membership, checks and remaining gaps.
For authorized live verification, use GitHub Actions on the designated runner and
follow the [hardware operations guide](../simopus-silicon-ops/SKILL.md).
Claim end-to-end success only after checking the successful run, artifacts and
manifests. Include the run link.
