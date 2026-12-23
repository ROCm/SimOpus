# SGLang Simulator setup

Prepare the SimOpus image for serving simulation on CPU. You need Docker, source
code and a [PerfDB directory](built-in-estimator-setup.md#perfdb-directory), the
directory that holds the SQLite PerfDB `perfdb.sqlite`, with the collection runs your
simulations read. The released PerfDB (`perfdb.sqlite`, published with a SimOpus release
and not part of the checkout) holds the runs that the DeepSeek-V4.1-Flash server examples
read: keep the file in a directory of your own, which is then your PerfDB directory. A
[collection](collector-guide.md#from-collection-to-prediction) on the target GPU stores
runs of the SGLang release of its image, which a simulation reads when its server
configuration names that GPU and that release. A simulation needs no GPU, model weights
or host Python environment.
The Built-in Estimator runs in the same image; its
[setup page](built-in-estimator-setup.md) shows how to enter it.

For available workflows, see [Use SGLang Simulator](sglang-simulator-guide.md).

## 1. Prepare a CPU host

| Requirement | Value |
| --- | --- |
| System | Linux x86-64; no GPU |
| Docker | A reachable daemon with BuildKit |
| Network | Needed to build the image and for the first AgentX run; simulations themselves run with `--network none` |
| Memory | The Dashboard Fixed cases fit in 14 GiB per job. Allow at least 40 GiB for a single AgentX `tp2_c32` cold start with parallel workers. |
| Disk | About 75 GB for the image, and about 100 GB while it is built; about 10 GB for the AgentX dataset and client cache; a full AgentX server log reaches several hundred MB |

AgentX memory depends on the number of workers, the dataset cache and the
number of simultaneous replays. One Dashboard `tp2_c32` replay reached 36.3 GiB
including file cache while preparing the dataset. Size a host for all the
replays it will run at once.

Check the daemon:

```bash
docker version --format '{{.Server.Version}}'
docker buildx version
```

## 2. Get the code

Use Bash. Replace `<repository-url>` with the clone URL from the repository's
**Code** menu. If you already have a checkout, enter its root and skip cloning:

```bash
git clone <repository-url> SimOpus
cd SimOpus
```

Prepare a compatible PerfDB from the separate
[data release](https://github.com/ROCm/SimOpus/releases) or your own collection.
The checkout and image do not provide ready-to-use measurements.
Set its absolute host directory:

```bash
PERFDB_DIR="<path of perfDB>"
```

A simulation mounts this directory at `/perfdb`. The
[command reference](sglang-simulator-cli.md#run-a-fixed-length-workload) lists the
measurement rows the V4.1-Flash integration needs. The model
configuration and tokenizer are in the image. A run mounts its server and
workload files from the checkout, such as those of the fixed-length and AgentX
workloads of the Simulator examples under `docs/examples/simulator/`.

AgentX also needs its trace dataset and a client cache. The first AgentX run
downloads and builds them; choose one directory per machine and reuse it. The
[AgentX example](../examples/simulator/agentx-replay/README.md) shows the first online
run and later offline replays.

## 3. Build the image

From the repository root:

```bash
docker build -f docker/Dockerfile -t simopus \
  --build-arg SIMOPUS_IMAGE_SOURCE_COMMIT=$(git rev-parse HEAD) .
```

The build installs the SimOpus wheel of this checkout and the SGLang Simulator on the
pinned SGLang ROCm image and fetches public inputs. See the
[image reference](sglang-simulator-cli.md#build-the-image) for what it fetches.

## 4. Run a workload

Continue with [the first fixed-length simulation](../examples/simulator/first-simulation/README.md).
It mounts the PerfDB prepared here and keeps the output in a host directory.

A run prints the location of its results. What the workload wrote is under `result/`
of the output directory.
[Results and validation](results.md) explains virtual serving metrics, CPU wall
time and comparison scope.
