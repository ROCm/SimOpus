# Run the Dashboard workloads

**Advanced** · Start with [one estimate](../estimator/first-prediction/README.md)
or [one simulation](../simulator/first-simulation/README.md).

Use the [Estimator index](../../../.github/config/estimator/cases.csv) to find a recipe and case ID,
or the [Simulator index](../../../.github/config/simulator/cases.csv) to find a recipe and output directory.
The 307 MI355X cases run directly from YAML. The CSV files are for lookup only.

For the latest collection, run [predict-dashboard](../../../.github/workflows/predict-dashboard.yml)
in GitHub Actions. It runs the Estimator, Fixed and AgentX in parallel on CPU.
The [workflow guide](https://github.com/ROCm/SimOpus/blob/main/docs/developer/runbooks/dashboard-collections.md#run-predictions-in-github-actions)
explains the inputs and where to find the results. The commands below reproduce
the selections for PerfDB v0.1.0.

Run the commands from [`.github/config/`](../../../.github/config/) in the
[SimOpus image](../../user/sglang-simulator-setup.md) with the inputs mounted
read-only, a writable `/runs` directory and the extracted
[PerfDB v0.1.0](https://github.com/ROCm/SimOpus/releases/tag/perfdb-v0.1.0)
at `/perfdb/perfdb.sqlite`. Predictions run on CPU. Collecting new measurements
requires the target hardware and software.

## Run a Built-in Estimator recipe

```bash
simopus estimator --run --recipe estimator/kimi-k3.yaml \
  --perfdb-dir /perfdb --output /runs/estimator
```

The command runs all 35 Kimi-K3 cases, including seven at 8192 input and
1024 output tokens. Add `--case-id` with an ID from the same recipe to run
one case. The six prediction-only recipes select measurements by GPU,
SGLang release and UTC collection start minute.

| Recipe | SGLang | Cases | Collection job |
| --- | --- | ---: | --- |
| [DeepSeek-R1 MXFP4 short](../../../.github/config/estimator/r1-mxfp4-short.yaml) | 0.5.12 | 24 | [R1 MXFP4](../../../.github/config/collector/deepseek-r1-0528-mxfp4.yaml) |
| [DeepSeek-R1 MXFP4 8K/1K](../../../.github/config/estimator/r1-mxfp4-8k.yaml) | 0.5.12 | 5 | [R1 MXFP4](../../../.github/config/collector/deepseek-r1-0528-mxfp4.yaml) |
| [DeepSeek-R1 FP8](../../../.github/config/estimator/r1-fp8-short.yaml) | 0.5.17 | 24 | [R1 FP8](../../../.github/config/collector/deepseek-r1.yaml) |
| [GLM-5.2 MXFP4](../../../.github/config/estimator/glm52-mxfp4-short.yaml) | 0.5.16 | 24 | [GLM-5.2](../../../.github/config/collector/glm-5.2-mxfp4.yaml) |
| [Kimi-K3](../../../.github/config/estimator/kimi-k3.yaml) | 0.5.19 | 35 | [Kimi-K3](../../../.github/config/collector/kimi-k3.yaml) |
| [Qwen3.5-397B-A17B BF16](../../../.github/config/estimator/qwen35-bf16.yaml) | 0.5.22 | 24 | [Qwen3.5](../../../.github/config/collector/qwen3.5-397b-a17b.yaml) |

Read `summary.csv` and the [lookup evidence](../../user/results.md#check-which-configuration-supplied-the-costs).
For the Dashboard's total token rate per GPU, multiply
`request_throughput_per_second` by `(isl + osl) / required_gpu_count`.

## Run a DeepSeek V4.1 Flash simulation

Each [Simulator recipe](../../user/reference/cli.md#simulator-recipe-grids)
defines the server, workload and parameter ranges. Preview the combinations
with `--dry-run`. Use a new output directory for each invocation. The image
provides the model configuration and tokenizer at `/work/model`.

### Fixed

```bash
simopus simulator --run --recipe simulator/fixed.yaml --dry-run
simopus simulator --run --recipe simulator/fixed.yaml \
  --perfdb-dir /perfdb --out /runs/fixed
```

The [Fixed recipe](../../../.github/config/simulator/fixed.yaml) combines
18 input, output and prefix settings with nine deployments using SGLang
0.5.22 costs. The 36 cold cases disable radix caching. For the 126 cached
cases, the input length includes the prefix. The `per_case` table matches
each measured `mean_acceptance` by input, output and prefix lengths, TP and
concurrency. To run only two deployments per shape, add
`select: [tp2_c4, tp2_c1]` alongside the second group's `variants`.
The case directories follow the selection order. The CSV index describes
the full default order. Find the ten formal waves under `formal` in each
`case-*/result/result.json`.

### AgentX

Follow the [AgentX cache setup](../simulator/agentx-replay/README.md#first-run-download-and-keep-the-caches)
for the first online run. The dataset, tokenizer and client caches need about
10 GB. Each replay covers 3600 virtual seconds and can take substantial host time.

```bash
simopus simulator --run --recipe simulator/agentx.yaml --dry-run
simopus simulator --run --recipe simulator/agentx.yaml \
  --perfdb-dir /perfdb --out /runs/agentx
```

The nine attention-DP1 cases use SGLang 0.5.21 costs. Each AgentX case ID
in the index matches a variant in the [AgentX recipe](../../../.github/config/simulator/agentx.yaml).
For example, add `select: [tp2_c32, tp4_c1]` alongside `variants` to run
TP2 at concurrency 32 and TP4 at concurrency 1. Each variant keeps its
benchmark ID, server limits and graph sizes.
Read `result/profile_export_aiperf.json` and `result/profile_export.jsonl`
under each case directory.

## Collect new measurements

Follow the [collection guide](../../user/collector-guide.md) with a separate
writable PerfDB at `/collection`. The Kimi-K3, TP2 and TP4 jobs name their
trained checkpoints as [Hub snapshots](../../user/reference/collect-jobs.md#checkpoint-resolution)
under `/models/hub`, so mount the whole Hub cache there. The shared prompt
job reads the model configuration and tokenizer at `/models/DeepSeek-V4.1-Flash`.
For example, on two allocated GPUs, assess the TP2 job before running it.

```bash
simopus collector --run --config collector/deepseek-v4.1-flash-tp2.yaml \
  --perfdb-dir /collection --dry-run
simopus collector --run --config collector/deepseek-v4.1-flash-tp2.yaml \
  --perfdb-dir /collection
```

For each SGLang release used in simulation, run the [TP2 job](../../../.github/config/collector/deepseek-v4.1-flash-tp2.yaml),
the [TP4 job](../../../.github/config/collector/deepseek-v4.1-flash-tp4.yaml) and the
[shared prompt job](../../../.github/config/collector/deepseek-v4.1-flash-server-prompt.yaml).
Each job measures the installed release. The eight jobs plan 2291 points on
MI355X when counted once each. Check the completed runs for skipped points.

## Scope and limits

The [Dashboard collection runbook](https://github.com/ROCm/SimOpus/blob/main/docs/developer/runbooks/dashboard-collections.md)
explains the decode budgets, omitted interpolation checks, prefill limits
and offline calibrations. Fresh collections can give different predictions.
To use them, select their actual GPU and release in copies of the prediction
files and set the recipes' `perfdb.collected_at` to the completed runs'
UTC start minutes. Point the prediction commands at that PerfDB.
