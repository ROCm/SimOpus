# Run the Dashboard workloads

**Advanced** · Start with [one estimate](../estimator/first-prediction/README.md)
or [one simulation](../simulator/first-simulation/README.md).

Use the [Estimator index](../../../.github/config/estimator/cases.csv) to find a recipe and case ID,
or the [Simulator index](../../../.github/config/simulator/cases.csv) to find a server and workload pair.
The 307 MI355X cases run directly from YAML. The CSV files are for lookup only.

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

Pass the `server_config` and `workload_config` paths from the same row of
[the Simulator index](../../../.github/config/simulator/cases.csv).
Paths are relative to `.github/config/`. Use a new output path for each run.
The image provides the model configuration and tokenizer at `/work/model`.

### Fixed

```bash
simopus simulator --run \
  --server-config simulator/fixed/servers/tp2-cached/mean-2.05.yaml \
  --workload-config simulator/fixed/workloads/128k-1k/extend-512/c4.yaml \
  --perfdb-dir /perfdb \
  --out /runs/fixed-128k-1k-extend-512-tp2-c4
```

The 162 Fixed cases use SGLang 0.5.22 costs. The 36 cold cases disable radix
caching. For the 126 cached cases, the input length includes the prefix
(131072 + 512 tokens in this example). Cases with the same TP size, cache mode
and measured `mean_acceptance` share a server file. TP2 and TP4 can share a
workload when the lengths and concurrency match. The 162 cases use 136 server
files and 108 workloads. Read the ten formal waves under `formal` in
`result/result.json`.

### AgentX

Follow the [AgentX cache setup](../simulator/agentx-replay/README.md#first-run-download-and-keep-the-caches)
for the first online run. The dataset, tokenizer and client caches need about
10 GB. Each replay covers 3600 virtual seconds and can take substantial host time.

```bash
point=simulator/agentx/C01-tp2-c1
simopus simulator --run --server-config "$point/server.yaml" \
  --workload-config "$point/workload.yaml" --perfdb-dir /perfdb \
  --out /runs/agentx-C01
```

The nine attention-DP1 cases (C01–C05 and C07–C10) use SGLang 0.5.21 costs.
Each pair sets the benchmark ID, concurrency, server limits and graph sizes.
Read `result/profile_export_aiperf.json` and `result/profile_export.jsonl`.

## Collect new measurements

Follow the [collection guide](../../user/collector-guide.md) with a separate
writable PerfDB at `/collection`. Mount the trained checkpoints at
`/models/Kimi-K3` and `/models/DeepSeek-V4.1-Flash` for jobs that use them.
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
