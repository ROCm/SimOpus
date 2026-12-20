# Environment variables

This page lists the environment variables that SimOpus defines. Variables of
other software, such as SGLang, AITER, PyTorch and Hugging Face, keep
their own names; [the last section](#variables-of-other-software) lists those that
SimOpus programs read and says where SimOpus sets them.

## Names

A variable that SimOpus defines is named `SIMOPUS_<MODULE>_<NAME>`, where `<MODULE>` is
the module the variable belongs to:

| `<MODULE>` | Module |
| --- | --- |
| `PERFDB` | [PerfDB](#perfdb) |
| `ESTIMATOR` | [Estimator](#estimator), with the model configurations |
| `IMAGE` | [The build of the SimOpus image](#image), `docker/` |
| `COLLECTION` | [The Collection Daemon](#collection-daemon), `.github/scripts/collection/` |

The [directories](#directories) that every module shares belong to no module, and are
named `SIMOPUS_<NAME>_DIR`.

Product code reads a variable through `simopus.utils.environment.getenv`, which refuses a
name without the `SIMOPUS_` prefix.
Every variable of that prefix that a tracked file names has one of these modules or is
one of these directories, and is on this page. The
[last section](#variables-of-other-software) lists variables of other software that
programs read. A [retired name](#retired-names) that a program still refuses is listed too.

## Directories

Besides the PerfDB and the results a command names, SimOpus and the software it starts
write in two directories, which `simopus.utils.directories` resolves:

| Variable | Meaning | Default |
| --- | --- | --- |
| `SIMOPUS_WORK_DIR` | The work directory: the default place of the two directories below. In the SimOpus image and in [the same environment on a host](../../../docker/README.md#the-same-environment-on-a-host) it also holds what `simopus simulator` needs beside the package, the AgentX client (`agentx/venv`, where `--client-python` looks for its interpreter) and the model files (`model`); when the variable is set, the processes `simopus simulator` starts get the defaults of that layout, such as offline Hugging Face access ([the environment of a simulation](../../../docker/README.md#the-environment-of-a-simulation)) | `work/` in the current directory; the SimOpus image: `/work` |
| `SIMOPUS_SCRATCH_DIR` | The scratch directory: what a collection and every program it starts write while the collection executes. Nothing reads it once the collection has ended, and it can be deleted then. Every run writes in a directory of its own, `run-<run_id>/`, so collections that share the directory and the PerfDB can execute at the same time ([logs and run files](../runbooks/standard-collection.md#logs-and-run-files)) | `scratch/` in the work directory; the SimOpus image: `/work/scratch` |
| `SIMOPUS_CACHE_DIR` | The cache directory: what a later collection or prediction uses again, and collections can share, such as the device code a collection compiles and downloaded datasets. Every component keeps its files in a subdirectory of its own name, such as `comgr/` or `huggingface/` ([the caches](../runbooks/standard-collection.md#scratch-and-cache-directories)) | `cache/` in the work directory; the SimOpus image: `/perfdb/cache` |

## PerfDB

The image's `/perfdb` is the mount point for your prepared database; its
initialized seed has no measured runs.

| Variable | Meaning | Default |
| --- | --- | --- |
| `SIMOPUS_PERFDB_DIR` | The directory that holds `perfdb.sqlite`. A command reads `--perfdb-dir`, then this variable ([PerfDB directory](../../user/built-in-estimator-setup.md#perfdb-directory)). `simopus simulator` sets it for the server it starts | The SimOpus image: `/perfdb` |

## Estimator

| Variable | Meaning | Default |
| --- | --- | --- |
| `SIMOPUS_ESTIMATOR_MODEL_CONFIGS_DIR` | The directory of the model configurations, `<stem>_config.json`, that a lookup reads when it names no `config_dir=` or `path=`. Planning and prediction read a configuration that the package does not bundle through it, such as that of a new model or a precision override ([load a configuration](../architecture/model-config.md#load-a-configuration)) | The configurations bundled in the package |
| `SIMOPUS_ESTIMATOR_DECODE_TRACE` | `1`, `true`, `yes`, `on`, `full`, `all` or `verbose`: a prediction logs every GEMM, attention and all-reduce row it picks for decode, through the logger `simopus.sdk.log.diagnostics.decode_trace` ([diagnostics](../../user/reference/api.md#diagnostics)) | Off |

## Image

| Docker build argument | Meaning | Default |
| --- | --- | --- |
| `SIMOPUS_IMAGE_SOURCE_COMMIT` | `docker/build_image.py` passes the full Git commit ID from `git rev-parse HEAD`. The wheel records it as `source_revision` and uses its first eight characters in the development [package version](../../user/reference/cli.md#version). Collection records the full ID in `invocation.source_revision`. | A direct Docker build that omits this argument records no commit. |
| `SIMOPUS_IMAGE_WHEELS` | An argument of `docker/Dockerfile.inferencex`: the image that holds the `simopus` wheel in `/dist`, which [the InferenceX image](../../../docker/README.md#the-inferencex-image) installs. `docker/build_image.py --runtime inferencex` builds the stage `wheel` of `docker/Dockerfile` under the name `<tag>-wheel` and passes that name. | None: the Dockerfile requires the argument. |

## Collection Daemon

The client uses the socket and request settings below. The
[collection workflows](../../../.github/scripts/collection/README.md#workflows-and-environment),
site launcher, isolation commands and offline tests set the remaining variables
for their own steps or child processes.

| Variable | Meaning | Default |
| --- | --- | --- |
| `SIMOPUS_COLLECTION_SOCKET` | Unix socket for the daemon client. `--socket` takes precedence. Setting this variable routes [`simopus collector --run`](../../user/reference/cli.md#collection-through-a-collection-daemon) through the daemon | Unset. The collector runs locally and the daemon client uses `/run/collection-daemon/daemon.sock` |
| `SIMOPUS_COLLECTION_SITE` | Site alias for a `collector-run` request | The daemon chooses |
| `SIMOPUS_COLLECTION_GPU` | GPU model to measure | Site GPU model |
| `SIMOPUS_COLLECTION_FRAMEWORK` | Framework version to measure | Site framework version |
| `SIMOPUS_COLLECTION_IMAGE` | Container image to use for measurement | Site image |
| `SIMOPUS_COLLECTION_CPUS` | CPUs requested per site task | Site setting |
| `SIMOPUS_COLLECTION_MEM` | Memory requested per site job | Site setting |
| `SIMOPUS_COLLECTION_MINUTES` | Time limit in minutes for each site job | Site setting |
| `SIMOPUS_COLLECTION_RETRIES` | Automatic retries per task | Daemon setting, initially 1 |
| `SIMOPUS_COLLECTION_WAIT_SECONDS` | How long `collector-run` waits before returning exit code 75 while the daemon continues | No deadline. `collect.yml` sets 428400 seconds |
| `SIMOPUS_COLLECTION_IN_CONFIG` | Repository-relative job configuration path passed to the workflow steps | `collect.yml` input `config`, empty for a plan |
| `SIMOPUS_COLLECTION_IN_PLAN` | Repository-relative path to a complete JSON plan | `collect.yml` input `plan`, empty for a configuration |
| `SIMOPUS_COLLECTION_IN_RUNNER` | Runner label included in the workflow artifact identity | `collect.yml` input `runner`, normally `collection-wait` |
| `SIMOPUS_COLLECTION_RESULT` | Working directory for the collection result or Dashboard merge | Fresh directory created by the workflow |
| `SIMOPUS_COLLECTION_ARTIFACT` | Name of the uploaded collection artifact for the run summary | Set by `collect.yml` |
| `SIMOPUS_COLLECTION_ARTIFACT_URL` | Download link for the collection or merged Dashboard artifact in the run summary | Set by the upload step |
| `SIMOPUS_COLLECTION_DEVICES` | Comma-separated device paths allocated to the Slurm worker | Empty unless the site launcher supplies them |
| `SIMOPUS_COLLECTION_MODEL_HASH_WORKERS` | Number of workers hashing model files, from 1 to 32 and limited by CPU affinity | 1 |
| `SIMOPUS_COLLECTION_TIMEOUT` | Isolation deadline in seconds passed to the offline builder and merger | 1800 |
| `SIMOPUS_COLLECTION_SOURCE` | Full Git checkout used by the offline integration tests to build a pinned revision | Unset |
| `SIMOPUS_COLLECTION_TEST_DEVICES` | Simulated GPU count for split jobs in the CPU test fixture | Requested count with a minimum of 1 for split jobs, otherwise unset |
| `SIMOPUS_COLLECTION_TEST_FRAMEWORK` | Framework version reported by the CPU test fixture | Version from the test bundle |
| `SIMOPUS_COLLECTION_TEST_SAMPLE_MS` | Simulated sample duration in milliseconds. The test value `partial` marks one point unsupported | 1 |

## Retired names

A program names a retired variable only to refuse it, where ignoring the variable would do
harm. This section lists every such variable with what replaces it and the program that
refuses it. No program refuses a retired variable.

## Variables of other software

SimOpus programs read these variables of other software. A variable that a SimOpus program
reads and no other software defines is named `SIMOPUS_<MODULE>_<NAME>`.

| Software | Variables |
| --- | --- |
| The operating system and Python | `PATH`, `PYTHONPATH` |
| PyTorch | `RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `MASTER_ADDR` and `MASTER_PORT`, which `torchrun` sets |
| ROCm | `HIP_VISIBLE_DEVICES` |
| SGLang | `SGLANG_USE_AITER`, `SGLANG_DEFAULT_THINKING`, `SGLANG_DSV41_REASONING_EFFORT` |
| AITER | `AITER_JIT_DIR` |

A local collection that [needs trained weights](../../user/reference/collect-jobs.md#checkpoint-resolution)
uses the Hugging Face Hub client's cache and saved credentials. A daemon
site can use its own isolated client. Keep credentials out of job inputs.

SimOpus sets variables of other software in these places; each owner lists them:

- The SimOpus image sets defaults for every container process, such as `SGLANG_USE_AITER`
  and three caches in the work directory for a process that is no worker of a collection,
  whose values a collection worker replaces
  ([why the two differ](../../../docker/README.md#cache-variables-of-the-container-and-of-a-collection-worker)):
  `docker/Dockerfile` explains them, `docker/environment.json`
  records all of them, and
  [the environment of a simulation](../../../docker/README.md#the-environment-of-a-simulation)
  says which ones `simopus simulator` adds.
- Every worker process of a collection names the temporary directory
  (`TMPDIR`, `ROCPROF_TMPDIR`) and the cache directories of the software it runs, in the
  scratch and cache directories, before it imports that software, whatever its
  environment named for them
  ([scratch and cache directories](../runbooks/standard-collection.md#scratch-and-cache-directories)).
  `simopus simulator` names the directories of what a simulation downloads, Hugging Face
  files and the dataset files of the AgentX client, in the cache directory, for the
  processes it starts, where `SIMOPUS_WORK_DIR` or `SIMOPUS_CACHE_DIR` is set; a
  variable already in its environment keeps its value.
- A worker that measures one kernel source starts with the settings of that source,
  the column `env` of the PerfDB table `kernel_source`
  ([one process per kernel source](../architecture/collector.md#one-process-per-kernel-source)).
  A collection adapter declares the settings that every worker of a run of its model
  holds, and a Collection those of the target its task starts, such as the Engine of
  DeepSeek V4.1 Flash ([the Engine task](../architecture/collector-v41.md#the-engine-task)).
  A collect job names no variable. A worker keeps the other variables of its collect
  command, which the container or the process that calls the command gives: the release
  case of the DeepSeek-V4.1-Flash family gives its collect commands the environment of the
  InferenceX launch that way
  ([the InferenceX image](../../../docker/README.md#the-inferencex-image)).
- `simopus simulator` starts the simulated server with the CPU bootstrap of the SGLang
  Simulator and the `env` of the server configuration
  ([`simulator --run`](../../user/reference/cli.md#simulator---run)).
- Before it starts a new process group, the Collector removes the variables of an outer
  launcher, such as `RANK`, `WORLD_SIZE` and `MASTER_PORT`.
