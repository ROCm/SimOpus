<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.png">
    <img src="docs/assets/logo-light.png" alt="SimOpus" width="480">
  </picture>
</p>

<p align="center">
  <strong>Performance modeling, prediction and simulation for LLM systems.</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License: Apache 2.0"></a>
  <a href="CONTRIBUTING.md#set-up"><img src="https://img.shields.io/badge/python-3.12-blue.svg" alt="Python: 3.12"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/version-0.1.0%20%28pre--release%29-yellow.svg" alt="Version: 0.1.0 (pre-release)"></a>
  <a href="https://simopus.github.io/dashboard"><img src="https://img.shields.io/badge/Performance-Dashboard-D08700.svg" alt="Dashboard"></a>
</p>

SimOpus is a performance modeling, prediction, and simulation platform for large
language model systems, with a focus on **agentic and other complex workloads**.
It combines measurements from AMD GPUs with modeling and simulation to explore
how models, workload dynamics, inference engines, deployment configurations,
and hardware shape system performance. By enabling large-scale performance
exploration without direct access to the target GPUs, SimOpus helps teams make
informed hardware selection and infrastructure planning decisions, identify
optimization opportunities, and reduce the time and cost of experimentation.

<a id="quick-start"></a>

## 🚀 Quick start

Choose a [workflow](docs/user/README.md) to try on CPU.

- **Simulate concurrent requests and prefix reuse.**
  [Set up the SGLang Simulator](docs/user/sglang-simulator-setup.md),
  then follow the [first serving simulation](docs/examples/simulator/first-simulation/README.md)
  to get request timings and serving throughput.
- **Estimate performance for a given batch size.**
  [Set up the Built-in Estimator](docs/user/built-in-estimator-setup.md),
  then run the [Kimi-K3 example](docs/examples/estimator/first-prediction/README.md)
  to estimate model-forward latency and throughput.

Both examples run in the SimOpus image with compatible PerfDB measurements supplied
separately. Follow [reading results](docs/user/results.md) to interpret the latency
and throughput metrics.

<a id="what-you-can-do"></a>

## 🎯 What you can do

- **Compare deployment configurations.** Use the Built-in Estimator to estimate
  latency and throughput across batch sizes, input/output lengths and parallel layouts.
- **Simulate serving and agentic workloads.** Explore how request arrivals,
  concurrency, scheduling, prefix reuse and dependent calls affect serving performance
  with a [Framework Simulator](docs/user/sglang-simulator-cli.md).
- **Understand performance costs.** Inspect component breakdowns and the data sources
  behind an estimate to identify promising optimization directions.
- **Estimate memory requirements.** Check model storage and KV-cache capacity under
  the selected configuration and assumptions.
- **Extend performance coverage.** Generate collection plans from model descriptions,
  measure execution costs on AMD GPUs and reuse those measurements through PerfDB.

See [supported configurations](docs/user/README.md#select-a-supported-configuration)
for maintained models, workloads, hardware and software combinations.

<a id="results"></a>

## 📊 Results

<a href="https://simopus.github.io/dashboard">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/dashboard-preview-dark.jpg">
    <img alt="DeepSeek-V4.1-Flash agentic performance curves on MI355X in the SimOpus Dashboard." src="docs/assets/dashboard-preview.jpg">
  </picture>
</a>

DeepSeek-V4.1-Flash agentic workloads on MI355X: simulated and measured serving performance.
Farther right means a higher per-user output token rate; higher means more total
token throughput per GPU.
See the [agentic study](docs/blog/introducing-simopus.md#agentic-study-completion-dependent-arrivals)
for the workload and comparison scope.

Explore more curves in the [Dashboard](https://simopus.github.io/dashboard),
[plot your own scan](docs/examples/estimator/pareto-scan/README.md), or
[watch the walkthrough](docs/examples/README.md#walkthrough).

<a id="how-it-works"></a>

## ⚙️ How it works

The [Unified Model Description (UMD)](docs/developer/architecture/umd.md) describes
model work. Collector measures it on the target GPU and software stack; PerfDB
stores the execution costs; Estimator uses compatible costs to model performance
on CPU.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/simopus-architecture-dark.svg">
  <img alt="SimOpus architecture: Collector, PerfDB and Estimator share the public SDK; its costs support the Built-in Estimator and the Framework Simulator." src="docs/assets/simopus-architecture.svg">
</picture>

- **Built-in Estimator** combines execution costs with simplified system models to
  compare explicit deployment configurations.
- **Framework Simulator** combines those costs with an inference engine's native
  scheduling, cache and request-management logic to study serving behavior.

[Full-size diagram](docs/assets/simopus-architecture.svg) ·
[Architecture guide and interactive walkthrough](docs/developer/architecture/overview.md#system-at-a-glance)

<a id="documentation"></a>

## 📚 Documentation

| Task | Read |
| --- | --- |
| Follow a workflow or try an example | [User guides](docs/user/README.md) · [Examples](docs/examples/README.md) |
| Find a command or Python call | [CLI reference](docs/user/reference/cli.md) · [Python API](docs/user/reference/api.md) |
| Understand components and terminology | [Architecture](docs/developer/architecture/overview.md) · [Concepts](docs/user/concepts.md) |
| Understand the project and its goals | [Project introduction](docs/blog/introducing-simopus.md) · [Purpose and direction](docs/roadmap/product-direction.md) |

See the [documentation map](docs/README.md) for all guides and references.

<a id="roadmap"></a>

## 🧭 Roadmap

The [roadmap](docs/roadmap/README.md) sets out five priorities: broader coverage
of models, inference frameworks and complex agentic workloads; interfaces for
optimization agents; distributed inference at scale; guidance for new AMD platforms;
and system optimization.

<a id="contributing"></a>

## 🤝 Contributing

Contributions to models, collection, integrations, validation and documentation
are welcome. Start with the [contribution guide](CONTRIBUTING.md) and
[developer docs](docs/developer/README.md).

Use the [support guide](SUPPORT.md) for questions and bug reports, follow the
[code of conduct](CODE_OF_CONDUCT.md), and report vulnerabilities through the
[security policy](SECURITY.md).

<a id="license"></a>

## ⚖️ License

SimOpus is available under the [Apache License 2.0](LICENSE).
