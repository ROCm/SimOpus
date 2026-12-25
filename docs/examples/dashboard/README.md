# Run the Dashboard workloads

**Advanced** · Start with [one estimate](../estimator/first-prediction/README.md)
or [one simulation](../simulator/first-simulation/README.md).

Find one of the 307 MI355X cases in the [Estimator index](../../../.github/config/estimator/cases.csv)
or [Simulator index](../../../.github/config/simulator/cases.csv), then run its
YAML recipe. For GitHub Actions, collection coverage and measurement selection,
see the [Dashboard runbook](https://github.com/ROCm/SimOpus/blob/main/docs/developer/runbooks/dashboard-collections.md).

Run the predictions on CPU from [`.github/config/`](../../../.github/config/)
in the [SimOpus image](../../user/sglang-simulator-setup.md). Mount the recipes
and extracted [PerfDB v0.1.0](https://github.com/ROCm/SimOpus/releases/tag/perfdb-v0.1.0)
read-only, with the database at `/perfdb/perfdb.sqlite`. Use a fresh output
directory under a writable `/runs` for each run.

## Run a Built-in Estimator recipe

Run all 35 Kimi-K3 cases, or append `--case-id case-000000` for just the first.

```bash
simopus estimator --run --recipe estimator/kimi-k3.yaml \
  --perfdb-dir /perfdb --output /runs/estimator
```

For the Dashboard's token rate per GPU, multiply `request_throughput_per_second`
in `summary.csv` by `(isl + osl) / required_gpu_count`.
[Check which measurements supplied the costs](../../user/results.md#check-which-configuration-supplied-the-costs).

## Run a DeepSeek V4.1 Flash simulation

Use `--dry-run` to preview the [recipe grid](../../user/reference/cli.md#simulator-recipe-grids).
The image provides the model configuration and tokenizer at `/work/model`.

### Fixed

The [Fixed recipe](../../../.github/config/simulator/fixed.yaml) runs 18 workload
shapes across nine deployments. Read `formal` in each `case-*/result/result.json`.

```bash
simopus simulator --run --recipe simulator/fixed.yaml --dry-run
simopus simulator --run --recipe simulator/fixed.yaml \
  --perfdb-dir /perfdb --out /runs/fixed
```

### AgentX

[Prepare the caches](../simulator/agentx-replay/README.md#first-run-download-and-keep-the-caches)
for the first online run (about 10 GB). Each of the nine
[AgentX replays](../../../.github/config/simulator/agentx.yaml) writes
`result/profile_export_aiperf.json` and `result/profile_export.jsonl`.

```bash
simopus simulator --run --recipe simulator/agentx.yaml --dry-run
simopus simulator --run --recipe simulator/agentx.yaml \
  --perfdb-dir /perfdb --out /runs/agentx
```

### Select two deployments

In a copy of either recipe, add the following line alongside `variants` in the
second grid group for Fixed or the first for AgentX. Use `--recipe` with the
copy and `--dry-run` to preview 36 Fixed cases or two AgentX replays.

```yaml
select: [tp2_c32, tp4_c1]
```

## Collect new measurements

For a [TP2 collection](../../../.github/config/collector/deepseek-v4.1-flash-tp2.yaml),
follow the [collection guide](../../user/collector-guide.md) on two GPUs.
Mount the Hub cache at `/models/hub` and a separate writable PerfDB at
`/collection`. Check the dry run before starting collection.

```bash
simopus collector --run --config collector/deepseek-v4.1-flash-tp2.yaml \
  --perfdb-dir /collection --dry-run
simopus collector --run --config collector/deepseek-v4.1-flash-tp2.yaml \
  --perfdb-dir /collection
```
