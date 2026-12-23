# Collect a Kimi-K3 TP8 workload

**Level: Advanced**

Run the job of the [Kimi-K3 collection requirements](../missing-data/README.md)
once on eight MI350X or MI355X GPUs and read the rows it stores.
For a first collection, start with the
[one-GPU DeepSeek-R1 job](../../../user/collector-guide.md#first-collection),
which needs no checkpoint.

## Prepare the host and inputs

Use a Linux host with eight allocated MI350X or MI355X GPUs, Docker and the
AMD driver. If another job uses the GPUs, choose another allocated node or
wait for the owner.

The [job](kimi-k3-tp8.yaml) beside this page collects
Kimi-K3 at TP8/EP1 for batch 1, prefill input 4096 and decode history 4096.
It names no GPU and no framework version: the command observes the GPU model
of the visible devices and the SGLang build of the image, and plans the job for
that GPU and the release of the build, 0.5.22, with the same run points on
both GPUs. Its
kernels run on the real devices. The `trace_decode` Collection loads the
trained Kimi-K3 checkpoint twice, once to time its decode steps and once to
trace them; the attention and LatentMoE module Collections use
dummy or synthetic weights.

The trace needs a complete checkpoint: configuration, weight index and every
weight shard referenced by that index, not only the model configuration files.

Collection runs inside [the SimOpus image](../../../../docker/README.md):
the SGLang 0.5.22 ROCm runtime with SimOpus installed from your checkout.
From a source checkout on this host:

```bash
docker build -f docker/Dockerfile -t simopus \
  --build-arg SIMOPUS_IMAGE_SOURCE_COMMIT=$(git rev-parse HEAD) .
JOB_DIR="$PWD/docs/examples/collector/kimi-k3-tp8"
JOB=/jobs/kimi-k3-tp8.yaml
GPUS=0,1,2,3,4,5,6,7
MODEL_ROOT=/data/hub/models--moonshotai--Kimi-K3
MODEL_DIR="$MODEL_ROOT/snapshots/<revision>"
```

Replace the values with those of your host:

| Variable | Value |
| --- | --- |
| `GPUS` | The indices of the eight allocated GPUs, as `HIP_VISIBLE_DEVICES` takes them |
| `JOB_DIR`, `JOB` | The directory of this example, which the commands mount read-only at `/jobs` in the container, and the path of its job there |
| `MODEL_DIR` | The checkpoint directory that holds `config.json` and the weight shards; the commands give it to the job as the `checkpoint` of its entry `model` |
| `MODEL_ROOT` | The directory to mount for the checkpoint. A Hugging Face cache snapshot links into its sibling `blobs/` directory, so name the model's whole cache directory. For a plain checkpoint directory, use the same path as `MODEL_DIR` |

Check the checkpoint files, cache size and available disk space on the host:

```bash
ls -lh "$MODEL_DIR"
du -sh "$MODEL_ROOT"
df -h "$MODEL_ROOT"
```

The host needs no SimOpus, SGLang or Torch: every `simopus` command of this
page runs in a container of the image. The first
build downloads the SGLang runtime image. Rebuild the image after changing
SimOpus code.

## Choose the PerfDB

Collection appends to an existing PerfDB and never creates one. Name the
host directory that holds the `perfdb.sqlite` this exercise collects into;
[the collection guide](../../../user/collector-guide.md#2-choose-the-perfdb) says
how a new directory gets its PerfDB:

```bash
PERFDB_DIR="<path of perfDB>"
```

The run of the job is added to that file.

## Before collecting

List the runs of your PerfDB before collecting, in a container of
the image without GPUs, with the checkout and the PerfDB directory mounted:

```bash
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$PWD":/workspace -w /workspace -v "$PERFDB_DIR":/perfdb:ro \
  simopus \
  simopus perfdb --list --perfdb-dir /perfdb
```

`/perfdb` is the place of `$PERFDB_DIR` in the container. A new PerfDB prints
the header only: it holds no run. A PerfDB that
holds other collections lists them. The first Kimi estimation reads
collections on MI355X with SGLang 0.5.19; this job collects on the GPU of your
host with SGLang 0.5.22.

## Dry run of the job

A dry run does what the job does before it registers its run, and stores no
row. Run it in a container of the image, with the mounts and the GPUs of
the collection:

```bash
docker run --rm --device /dev/kfd --device /dev/dri --shm-size 16g \
  -e HIP_VISIBLE_DEVICES="$GPUS" \
  -v "$MODEL_ROOT":"$MODEL_ROOT":ro \
  -v "$PERFDB_DIR":/perfdb -v "$JOB_DIR":/jobs:ro \
  simopus \
  simopus collector --run --config "$JOB" \
    --collect "{\"model\": {\"checkpoint\": \"$MODEL_DIR\"}}" --dry-run
```

`--collect` gives the entry `model` of the job its
[`checkpoint`](../../../user/reference/collect-jobs.md#entries), the directory
`trace_decode` loads the weights from; it is mounted at its host path, so the
path is the same in the container. The image looks for the PerfDB at
`/perfdb`. The command plans the
[CollectPlan](../missing-data/README.md) of the model and grid of the job for the
observed GPU and framework release, and routes every operation of the plan to
the Collection that supplies it. The report lists the Collections of the run:

| Operation of the plan | Collection | Run points | Row it stores |
| --- | --- | --- | --- |
| `gemm` | `generic/gemm` | 8 | `gemm` |
| `ffn_block` | `generic/ffn_block` | 2 | `ffn_block` |
| `fused_moe` | `generic/fused_moe` | 2 | `fused_moe` |
| `allreduce` | `generic/allreduce` | 2 | `allreduce` |
| `predictor_calibration`, a companion operation | `generic/calibration` | 1 | None; calibration entries when it measures |
| `mla_prefill_module` | `kimi-k3/mla_prefill` | 2 | `mla_module` |
| `mla_decode_module` | `kimi-k3/mla_decode` | 2 | `mla_module` |
| `kda_prefill_module` | `kimi-k3/kda_prefill` | 2 | `kda_module` |
| `kda_decode_module` | `kimi-k3/kda_decode` | 2 | `kda_module` |
| `kimik3_latent_moe_prefill_module` | `kimi-k3/latent_moe` | 1 | `moe_module` |
| `kimik3_decode_component` | `kimi-k3/trace_decode` | 1 | `trace_decode`, one per component: eight rows |

These are eleven Collections with twenty-five run points. GEMM and fused-MoE points
include both eager and CUDA Graph modes because the grid of the job names
neither `prefill_exec_mode` nor `decode_exec_mode`. The [measurement reference](../../../developer/reference/collector-measurements.md#catalog)
lists the task and timer of each Collection and what it times.

The job covers prefill and decode. Keep the whole job for this exercise: TP1
run points, a GEMM-only plan or a subset of the Collections do not cover the
TP8 workload.

The report starts with the status of the assessment and one line per
Collection, for example:

```text
[collection] generic/allreduce: 2 run point(s)
[collection] generic/ffn_block: 2 run point(s)
```

The findings follow. A job without a `checkpoint` is refused before the
report, naming the model and `trace_decode`. A `blocked` finding names what
would stop the job before it registers its run, for example a checkpoint
without its indexed shards or fewer than eight visible GPUs for the TP8
Collections; the
[collection guide](../../../user/collector-guide.md#3-assess-the-job-with-a-dry-run)
explains the three results. A dry run registers no run and stores no row, so
the PerfDB lists the same runs as before.

## Run the job once

Start a container of the image and run the job in it:

```bash
docker run --rm --device /dev/kfd --device /dev/dri --shm-size 16g \
  -e HIP_VISIBLE_DEVICES="$GPUS" \
  -v "$MODEL_ROOT":"$MODEL_ROOT":ro \
  -v "$PERFDB_DIR":/perfdb -v "$JOB_DIR":/jobs:ro \
  simopus \
  simopus collector --run --config "$JOB" \
    --collect "{\"model\": {\"checkpoint\": \"$MODEL_DIR\"}}"
```

The container receives the GPU device nodes, the eight GPUs the TP8 job uses,
the checkpoint mounted read-only at its host path, the PerfDB directory
mounted writable at `/perfdb` and the job at `/jobs`.

The command is stored as one row of the table `invocation`, and the job, which
names one model, is one collection run. Each Collection executes in a worker
process of its own: its samples are reduced to rows and the rows are stored
under the run, which ends `completed` when every Collection completed. Each
row names a point that prediction queries: operation, shape, kernel source and
execution mode. See
[from collection to prediction](../../../user/collector-guide.md#from-collection-to-prediction).

Without a `checkpoint`, a local `trace_decode` collection checks the Hub
cache and can [download Kimi-K3](../../../user/reference/collect-jobs.md#checkpoint-resolution).
The dry run only checks local files.

## Read the collected data

While it runs, the job passes on what its workers write, on its standard
output and on stderr. A successful job then prints its result as the last line
of standard output: one JSON object with `status: collection_complete`, the
`database`, the `invocation_id` and its `runs`: here one run. The run names
its `run_id`, its `model`, the `collections` it executed, its `status` and the
number of `rows` it stored. The `database` path starts with
`/perfdb`, the place of `$PERFDB_DIR` inside the container. On stderr the job
prints the run and the UTC minute its collection started:

```text
run_id=1 collected_at=2026-11-27T09:14Z
```

Keep both values: the Python API reads the run by its id, and a recipe names
it by that minute. The job leaves:

| Location | Contents |
| --- | --- |
| `$PERFDB_DIR/perfdb.sqlite` | One row of the `invocation` table, one row for the run in the `run` table with [what its workers wrote](../../../user/collector-guide.md#output-and-gpu-checks), its GPU checks in the `run_gpu_check` table, what its workers were given to execute in the `run_worker` table, the rows of the run and its calibration entries |
| `$PERFDB_DIR/cache/` | The device code and the SGLang kernels that the software of the collection compiled, which a later collection into this directory uses again. It can be deleted |

The [working files](../../../user/collector-guide.md#run-files) of the tasks
of the run, kernel traces included, are in the scratch directory of the
container, `/work/scratch/run-<run_id>/`, and are gone with it. The PerfDB
stores none of them and nothing reads them again.

The run stores the rows that the [table of the dry run](#dry-run-of-the-job)
names; [what a run stores](../../../user/collector-guide.md#what-a-run-stores)
describes each row. `generic/calibration` stores calibration entries in the
`calibration` table: `layer_overhead/<run_id>/moonshotai/Kimi-K3`
and `pipeline_bubble/<run_id>`.

Each Collection reduces its samples with its own statistic, and the PerfDB does not
keep the samples themselves. The
[measurement reference](../../../developer/reference/collector-measurements.md#kimi-k3)
states every statistic and names the regions of every Collection.

Query the data with any SQLite client. The view `collection_<row>` shows the
rows as the run stored them:

```bash
sqlite3 "$PERFDB_DIR/perfdb.sqlite" \
  "SELECT run_id, gpu, status, started_at, ended_at FROM run;"
sqlite3 "$PERFDB_DIR/perfdb.sqlite" \
  "SELECT run_id, phase, exec_mode, count(*), min(latency_ms), max(latency_ms)
   FROM collection_mla_module GROUP BY run_id, phase, exec_mode;"
sqlite3 "$PERFDB_DIR/perfdb.sqlite" \
  "SELECT model_path, kernel_source, exec_mode, num_heads, batch_size, prefix_len, latency_ms
   FROM collection_mla_module WHERE phase = 'decode';"
sqlite3 "$PERFDB_DIR/perfdb.sqlite" \
  "SELECT component, batch_size, latency_ms
   FROM collection_trace_decode ORDER BY component;"
sqlite3 "$PERFDB_DIR/perfdb.sqlite" "SELECT name FROM calibration;"
```

After this job, the first query lists its run, `completed`. It
holds 31 rows when every run point executed: the `rows` value of the run in
the JSON result. A run point reported as unsupported adds no row, even when
the run completes.

The rows of the attention and LatentMoE module Collections come from dummy or
synthetic weights and do not establish trained-weight timing, and one
collection does not establish the accuracy of a prediction that reads it.
Compare such a prediction with a matched measurement before relying on it.

The collector writes the PerfDB directory as the container's user, root. To
write the directory from the host afterwards, give it back to your user:

```bash
docker run --rm -v "$PERFDB_DIR":/perfdb simopus \
  chown -R "$(id -u):$(id -g)" /perfdb
```

A job stops at the first Collection that fails: the run ends `failed` and is
never read, and the remaining Collections are not started. The error names the worker
that failed and its run; read
[what the worker wrote](../../../user/troubleshooting.md#a-run-failed-or-was-interrupted),
fix the cause and run the command again with the same PerfDB directory. See
[repeated collection and failures](../../../user/collector-guide.md#repeated-collection-and-failures).

## Collect one Collection again

List the Collection under
[`collections`](../../../user/reference/collect-jobs.md#entries) of the model
entry, by the name after the slash. On the command line, in the container of
[the job](#run-the-job-once):

```bash
simopus collector --run --config "$JOB" \
  --collect "{\"model\": {\"checkpoint\": \"$MODEL_DIR\", \"collections\": [\"trace_decode\"]}}"
```

The grid of the entry stays as the file has it. The command creates a new
run that executes `kimi-k3/trace_decode` alone; earlier runs stay as they
are. A prediction that names both runs reads the new rows together with those
of the first run. A point that both hold is answered by the run that
ended last.
