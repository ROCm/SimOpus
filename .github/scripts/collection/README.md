# Collection daemon

[简体中文](README.zh-CN.md)

Run `collection-daemon` on the machine hosting the GitHub Actions runners.
The runners share the daemon through a private Unix socket. It pins a SimOpus
revision, prepares a bundle, schedules tasks and keeps each PerfDB until delivery.

The daemon deploys and invokes `collection-agent` at each collection site.
The agent submits and monitors Slurm jobs or starts direct workers. Workers
prepare models and run the collector on the assigned machines.

## Trust and access

The socket's filesystem permissions are the only access control. A job
that can open the socket can perform every operation on every request,
including fetching results, cancelling someone else's collection and
pausing dispatch or aborting work across all sites.
Keep the socket in a private directory. The `trusted_repositories` check
is advisory because the client supplies the repository ID and run metadata.

The daemon accepts any branch or tag of the configured source repository.
It checks that a full commit ID is reachable from the specified ref.
Commits found only on a fork or a pull request ref cannot be collected.
Review which branches can run code and who can download the resulting
artifacts.

A published result contains the verified PerfDB files and a manifest with
the source revision, input identity, software and hardware versions, workflow
origin when present, and checksums. Each task and merge input identifies its
site by alias and its attempt by ID. The manifest omits the compute node,
scheduler job ID and host log paths. On the daemon host, run
`collection-daemon status REQUEST --json` to look up the placement.

Under `GITHUB_ACTIONS=true`, the client keeps node names, scheduler job IDs,
log paths and free-form site diagnostics out of progress, JSON output and
step summaries. Run `collection-daemon failures REQUEST` on the daemon
host for the full diagnostics. This display policy cannot prevent a job
with socket access from requesting operator details itself.

Runner labels select machines. Anyone who can run a workflow targeting a
label can use the corresponding socket. A public repository relies on the
approval of workflows from outside contributors. Inspect the proposed
workflow and every action it invokes before approving it. Use a fresh
isolated environment per job and keep the runner registration keys out of
the job's reach.

## Install

Use a dedicated non-root account on a Linux x86-64 runner host with Python
3.12, Git, OpenSSH, Docker CLI 20.10 or later, a Docker daemon, systemd user
services and loginctl. The account needs Docker access from user services.
Authenticate `gh` with runner administration access or pass a private
short-lived registration token with `--token-file FILE`. Keep secrets and
the private configuration outside the checkout.

From the reviewed repository root, run the [installer](host/install.py).
The counts below are the defaults. Rerun the command to upgrade or resize
either pool. A count of zero drains that pool.

```sh
.github/scripts/collection/host/install.py \
  --config "$HOME/.config/collection-daemon/daemon.json" \
  --wait-runners 10 --short-runners 1
```

The installer checks user lingering for startup at boot, verifies the runner
archive and prepares a Docker environment for jobs and offline tools.
It registers missing listeners without replacing names owned by other
hosts. It starts the daemon, checks the socket from a job container and
waits for runner readiness. Registration credentials stay in the listener.
Each workflow job gets a fresh container without host GPUs or the Docker
socket. Upgrade the pinned runner release as GitHub requires.

Use a private JSON file (mode `0600`) with the [daemon settings](#daemon-settings)
and `owner/repository` as `source_id`. The installer puts releases under
`~/.local/share/collection-daemon`. Unless explicitly set, `data` and
`socket` use `data/` and `run/daemon.sock` under that directory. The table
below lists the defaults for a manually started service. The installer
prints the client and socket paths.

### Automatic site deployment

Define each site in the private `sites` map. For a remote site, provide a
dedicated SSH identity with a verified host key and permission to run Python.
Use a separate private, executable `root` per site. Slurm login and compute
hosts must see that directory at the same path. Provide GNU `env` and
Python 3.12 as `python3` on those hosts. Keep site credentials in the site
account's credential stores. The daemon requires strict SSH host key checks
and disables forwarding.

On contact, the daemon checks the agent application, launcher, device helper
and site policy from its own release. It stages missing or damaged files,
checks startup and publishes the verified directory at `root/agents/<digest>`.
A matching release needs no upload. Keep old releases while attempts still
use them. A site needs no checkout, preinstalled agent or deployment service.
An SSH key forced to run an old agent cannot bootstrap a site.

## Daemon settings

Run `collection-daemon serve --config /etc/collection-daemon/daemon.json`
under a service manager. Use absolute paths in JSON settings. Each site
entry contains its [site settings](#site-settings) and the SSH route when remote.

| Name | Default | Meaning |
| --- | --- | --- |
| `data` | `/var/lib/collection-daemon` | Persistent scheduler database, bundles, results and backups |
| `socket` | `/run/collection-daemon/daemon.sock` | Private Unix socket |
| `source`, `source_id` | Required | Git source URL and stable identifier recorded with the revision |
| `sites`, `default_site` | Required | Map of site aliases to entries and the alias of the site a request without a site is offered to first |
| `profiles` | No daemon allowlist | Map of approved profile names to placement and recipe policies |
| `profiles.*.sites` | All sites | Sites permitted for a profile |
| `profiles.*.routes` | Empty | Task-to-site map, overridden by explicit request routes |
| `profiles.*.recipe` | Preinstalled bundle | Recipe digest from `collection-daemon recipe` for an isolated build |
| `defaults` | Empty except retries | Fallbacks for requests |
| `defaults.gpu`, `defaults.framework`, `defaults.image` | Unset | Direct input conditions when absent from the request, the plan and the entry of the site. Sites require an approved image |
| `defaults.retries` | 1 | Automatic retries per task, from 0 to 5 |
| `interval` | 30 seconds | Time between daemon rounds unless woken earlier |
| `backup` | Enabled | Automatic scheduler database copies under the data directory |
| `backup.interval`, `backup.keep` | 3600 seconds, 48 copies | Backup frequency and number of recent copies retained |
| `retention_days` | Keep indefinitely | Remove delivered results this many days after the last confirmation. Keep the request record |
| `trusted_repositories` | Unrestricted | List of numeric repository IDs as strings for the advisory origin check |
| `isolation` | Unconfigured | Commands for building and merging tested code |
| `isolation.builder`, `isolation.merger` | Unset | Argument arrays for the two offline commands |
| `isolation.timeout` | 1800 seconds | Per-command deadline, an integer greater than 60 |

### Each entry in sites

| Name | Default | Meaning |
| --- | --- | --- |
| `ssh` | Local site | SSH alias for the site login host |
| `ssh_config` | OpenSSH defaults | Absolute path to the daemon's client configuration with a dedicated deployment key and known host |
| `transfer_timeout` | 300 seconds | SSH bundle upload or result download timeout |
| `nodes` | No named placement | Permitted explicit node requests and placement inventory |
| `gpu` | Required for measurement | GPU model the site measures. The daemon keeps requests and tasks for other models away from the site |
| `framework`, `image` | `defaults` | Framework version and container image the site measures with. A direct input takes them, and the `gpu`, where the request and the plan name none. State all three for a site that measures another GPU model than `defaults` name |
| `features` | Empty | List of supported request features |
| `direct`, `resources` | Disabled | Feature names for submitted configs or plans and batch resource overrides |
| `placement` | Disabled | Slurm feature for live resource queries, cache preferences and node controls. Requires a `nodes` inventory and Slurm capacity queries |
| `max_in_flight` | Unlimited | Maximum active attempts at this site |
| `interval` | Every round | Minimum seconds between site reconciliation passes |

### Builder and merger

The daemon launches the builder and merger on the runner host. Each accepts
a binary request on standard input and returns its reply on standard output.
Keep each invocation in a fresh writable root and discard it on exit.
Isolate the builder and merger from each other, credentials, network,
service state, home directories and the runtime socket. Both need the
wheel's runtime dependencies offline. The builder also needs Git, uv and
Hatchling.

For the supplied Docker sandbox, use
`["collection-daemon", "sandbox", "/etc/collection-daemon/sandbox.json", "builder"]`
and replace the last argument with `merger` for the other command. The
sandbox uses a new tmpfs each time and stops before the daemon deadline.

| Name in sandbox settings | Default | Meaning |
| --- | --- | --- |
| `runtime` | `docker` | The example supports Docker only |
| `image` | Required | Digest-pinned image with Git and GNU timeout |
| `environment` | Required | Read-only directory with `bin/python`, `bin/uv`, dependencies and `builder.json` |
| `model_mounts` | Empty | Model directory of a job, or a directory above it, to the local directory a build reads there |
| `limits` | No limits | CPU, memory, process and temporary storage caps |

| Name in builder or merger settings | Default | Meaning |
| --- | --- | --- |
| `root` | Required | Private writable directory inside the sandbox |
| `inputs` | Disabled | Enable direct inputs in the builder |
| `inputs.models` | Empty | Approved model directories as a job names them, or directories above them |
| `profiles` | None | Builder map from profile to fixed inputs, GPU, framework, image and declared model paths |

A job names a model by the path of its directory in the measuring
container. List that path, or a directory above it, under `inputs.models`
of `builder.json`, and name it in the `model_mounts` of the sites that
hold the model. With `{"root":"/tmp/work","inputs":{"models":[]}}` a
build accepts model-independent inputs only.

A build records the content identity of a model it is shown: mount the
model in the sandbox with `model_mounts`. Every site then reads its own
replica before it accepts a submission, before the measurement and after
it, and refuses other content. That takes a replica with the same files on
the build host, on the host of the site gateway and on every node. A
model the build is not shown is named by its path alone. Nothing reads it
then until the assigned node prepares it for the collector.

A link in a model directory is read as the file or folder it names. A
snapshot of a Hugging Face cache links into folders beside it. Name the
root of the cache in `model_mounts`, so that the links lead to their
files inside the container too. A job then names the snapshot below that
root. A site refuses a replica with a recorded identity whose links lead
out of the directory it mounts: the collector would read another file
there, or none.

## Site settings

The container runtime uses `--pull=missing` for each approved, digest-pinned
image. On a cold node the host needs registry access and space in its local
image store. The builder, merger, collector and verifier still run with
`--network=none`. A pull failure cannot select a different image or tag.

Put these settings directly in the site's entry in the daemon configuration.
The daemon generates the site's private settings file during
[deployment](#automatic-site-deployment). Slurm runs its spooled launcher
in the selected release directory. Both backends write the worker log in
the attempt directory.

| Name | Default | Meaning |
| --- | --- | --- |
| `backend` | Required | `direct` or `slurm` |
| `root`, `scratch` | Required | Canonical absolute site directory owned by the account with no group or other write access, and writable attempt workspace |
| `worker` | Deployed launcher | Only a co-located site can specify an absolute custom launcher and use the in-process site adapter |
| `nodes` | No named placement | Allowlist for named placements and inventory for the daemon when `placement` is enabled |
| `gpu`, `gpu_count` | Required GPU class, no Slurm capacity check | GPU product and available count. Direct sites require both |
| `images` | Empty | Approved execution images pinned by digest |
| `runtime` | `podman` | Site container runtime, `podman` or `docker` |
| `verification_runtime` | Site runtime | Container runtime used during recovery |
| `profiles` | No automatic profiles | Approved names. If omitted, preinstalled profiles remain available |
| `direct_inputs` | False | Allow submitted configs and plans |
| `model_mounts` | Empty | Model directory of a bundle, or a directory above it, to the local directory mounted read-only there. Absolute paths, none inside another |
| `model_nodes` | Empty | Initial Slurm cache hints from model ID to a node in `nodes`. A worker observation for the same Hub revision supersedes the hint |
| `model_downloads` | Disabled | An absolute `python` executable, a `snapshots` mapping from approved model IDs to full Hub commit IDs and an optional `private_cache` for nodes with read-only caches |
| `scratch_lifetime` | Persistent | Use `allocation` when scratch disappears at job end. Missing staged data then requires attention |
| `python_overlay` | None | Canonical directory mounted read-only at `/collection-agent/python` and added to Python's search path |
| `engine_env` | Empty | Allowed measurement engine overrides listed below |
| `group_add` | Empty | Additional measurement groups. Podman's `keep-groups` must stand alone |

For a read-only SGLang ROCm image with prebuilt AITER extensions under
`/sgl-workspace/aiter/aiter/jit`, set `AITER_JIT_DIR` in `engine_env` to
`/tmp/pc/c/aiter`. AITER then builds and loads missing extensions in that
container's private temporary directory. The launcher also puts the
image's prebuilt modules on the measurement process's Python search path.
Without an explicit directory, a non-root process can build an extension
under its home directory and then look for it only in the installation.

For automatic downloads install a reviewed SimOpus release and
`huggingface_hub` in the site interpreter. Keep its packages and the account's
saved Hugging Face token outside all mounts. For example, a site can set
`model_downloads` to the following object.

```json
{
  "python": "/opt/collection/hub/bin/python",
  "snapshots": {
    "deepseek-ai/DeepSeek-V4.1-Flash": "314113f8a7dadb388215396ba5fbee2c610a04d6"
  }
}
```

Mount the Hub cache root with `model_mounts`. Only a task that reads trained
weights can prepare a snapshot below that root. The model ID, snapshot path
and commit must match site policy. The isolated client reuses local files,
then fetches missing weights on the allocated node. A model whose content
the builder recorded still requires an identical preinstalled replica.
The container receives read-only mounts and remains offline. Keep
configuration files and tokenizers for tasks that read no weights on their
eligible nodes.

For nodes with a read-only Hub cache, set `private_cache` to an absolute
node-local directory under an existing private parent. The worker checks the
shared snapshot first. Only a missing trained checkpoint needs the private
directory, which the worker creates with mode 0700. Concurrent shards share
one download per repository. The worker mounts that repository read-only at
its original container path. When the Hub stores blobs across repositories,
the worker also mounts the cache's sibling `blobs` directory read-only so
that both steps of each relative link resolve inside the container.
Both caches contribute to the scheduler's hints.

### Direct sites

| Name | Default | Meaning |
| --- | --- | --- |
| `isolated` | Required | True on a dedicated machine, false on a machine shared with other users |
| `direct_node`, `devices` | Required on both | Local node identifier and list of assigned device paths |
| `idle_check` | Deployed device helper on shared direct sites | Optional absolute path to a site executable that receives the selected device paths |
| `minutes` | No limit | Wall time of one collection. Verification has a two-minute cap |

A shared site requires Docker for measurement and recovery, `/dev/kfd`
and one render device for each of its `gpu_count` GPUs. A measurement gets
as many of them as it needs and sees no other. The detached worker
chooses them under the slot lock just before measurement: the first
devices of the list for which the idle check exits 0. Exit 1 means busy
and other exit codes indicate an error. While too few devices are idle,
or a scan times out, the same attempt waits until idle or cancelled. The
site still measures one attempt at a time.

The supplied `allocated-devices.py` samples the selected GPUs three times
when passed device paths. It checks engine activity, KFD queues, per-process
VRAM and at least 1 GiB of unexplained VRAM. A scan cannot reserve a GPU.

### Slurm sites

| Name | Default | Meaning |
| --- | --- | --- |
| `account`, `partition`, `qos`, `reservation` | Scheduler defaults | Allocation account, GPU partition, service class and reservation |
| `minutes`, `mem`, `cpus_per_task` | Scheduler defaults | Wall time, memory size and CPU count for GPU work |
| `mem_per_gpu`, `cpus_per_gpu` | Unset | Memory size and CPU count for each GPU of a job, in place of `mem` and `cpus_per_task`. A measurement of several GPUs gets its multiple. A request that names memory or CPUs replaces the one it names |
| `gpu_gres_type` | Untyped | GPU type passed with the requested count |
| `placeholder_job` | Disabled | Exact Slurm job name the site guarantees will yield its allocation on submission. The agent credits only confirmed single-node allocations, leaving real jobs and unhealthy nodes unchanged |
| `whole_node` | False | Require a full GPU load matching capacity and request exclusive use |
| `overrides` | None | Allowed partition and reservation lists and upper bounds for minutes, memory and CPUs |
| `scontrol_status` | False | Consult the controller for missing accounting records while it still retains the job |
| `inherit_slurm_cgroup` | False | Keep rootless Podman in the allocation and verify cgroup identity |
| `verify_rocm_devices` | False | Verify KFD and the exact number of allocated render devices |

### Host measurements

| Name | Default | Meaning |
| --- | --- | --- |
| `host_measurement`, `host_gpu_visible` | False | Both must be true for CPU measurements with GPU visibility |
| `host_cpus`, `host_numa` | Unset | Fixed CPU list and NUMA node for host measurements |
| `host_cpu_count` | Fixed placement | Select this many CPUs dynamically in one NUMA node. Requires Slurm, Podman and inherited cgroups |
| `host_cpus_per_task` | `host_cpu_count` | CPU allocation covering dynamic placement |
| `host_partition` | Required on Slurm for host work | Partition for CPU measurements |
| `host_gpus` | None requested | Set to 1 to allocate one visible GPU for host work |

### Container limits

| Name | Default | Meaning |
| --- | --- | --- |
| `limits.tmpfs` | Runtime default | Bound writable `/tmp` on the read-only root. A runtime gives it half of the host memory |
| `limits.cpus`, `limits.pids` | No limit | CPU and process limits for direct sites and Docker sandboxes |
| `limits.memory` | No limit | Memory limit for direct sites and Docker sandboxes |
| `shm_size` | `8g` | Site container shared memory size. Null leaves it to the runtime. Podman gets it as a writable mount of its own, which its read-only root would not have |

Nothing is limited unless a setting names a limit. A memory limit of a
direct site also covers the pages used in the temporary filesystem and in
the shared memory mount, and the pages of weights the collector has read.
On Slurm, use scheduler CPU and memory limits. Only `limits.tmpfs`
applies there.

## Commands

Run `collection-daemon COMMAND --help` for arguments. A submission
takes one config, full plan or approved profile and a source revision.

| Command | Default | Meaning |
| --- | --- | --- |
| `serve` | `/etc/collection-daemon/daemon.json` | Start the daemon using the selected configuration |
| `submit` | Explicit request ID | Admit a collection or recognize an identical submission |
| `collect` | Derived ID, 30-second polling | Submit, wait and fetch to the output directory |
| `collector-run` | Derived ID, 30-second grace | Collect what a `simopus collector --run` command asks for |
| `status` | All requests | Show progress. Use `--json` for detail |
| `wait` | 30-second polling, no deadline | Follow a request until a terminal state or client timeout |
| `failures` | All requests | Show failures and operator diagnostics |
| `fetch` | New output directory | Download and verify files by size and digest |
| `confirm` | Explicit artifact | Record delivery after saving the result |
| `retry` | Current site | Give request, task and previous attempt ID. Choose a node or change sites |
| `reroute` | All eligible tasks | Move work that has yet to start to the named site |
| `cancel` | Entire request | Cancel the request or give both task and attempt |
| `sites` | All sites | Show which sites are paused and their active and queued work |
| `nodes` | Named site | Show node exclusions, scheduler capacity and cache hints. Use `--json` for revisions and timestamps |
| `exclude`, `include` | Site and one or more nodes | Disable or enable nodes for new placements in a single operation |
| `pause` | All sites | Hold new dispatches from Queue B and finish submitted work |
| `resume` | All sites | Reopen dispatch and automatically requeue aborted tasks |
| `abort` | All sites, 480-second wait | Pause dispatch and stop queued and running jobs |
| `backup` | Same config as serve | Copy the scheduler database consistently to a new file |
| `dashboard` | `127.0.0.1:8765` | Serve a read-only HTTP status page for Queue A and Queue B directly from `scheduler.sqlite` without touching the Daemon socket |
| `recipe` | Named profile | Compute the builder's recipe digest |
| `builder`, `merger` | One invocation | Build a bundle or merge databases inside isolation |
| `sandbox` | Explicit role | Launch the supplied offline Docker builder or merger |

Run `./collection-agent COMMAND --help` in the site release directory for
operator commands. Use its adjacent `site.json` as the settings argument.
The agent works independently of the daemon socket.

| Site command | Scope | Meaning |
| --- | --- | --- |
| `collection-agent serve` | One request | Handle one daemon request on standard input and output |
| `collection-agent work` | Named attempt | Execute the site's assigned work under the launcher |
| `collection-agent prime-models` | All configured mounts | Hash reviewed replicas before a job |
| `collection-agent attest` | Explicit decision and evidence | Record verified non-submission or loss after checking the scheduler and scratch |

| Client exit status | Meaning |
| --- | --- |
| `0` | Success, including a wait ending ready or delivered |
| `1` | Refusal, local error or collection requiring attention |
| `2` | Cancelled request or invalid argument syntax |
| `3` | `collector-run` found no daemon. The calling command collects by itself |
| `69` | Daemon unreachable |
| `75` | The wait or abort deadline elapsed. The daemon keeps tracking the work |

If planning fails before any tasks exist, run `collection-daemon failures REQUEST`
on the daemon host. Three consecutive isolated build failures move the request
from `PLANNING` to `NEEDS_ATTENTION` and end the workflow wait. Missing source
packs and profiles awaiting staging stay in `PLANNING` until available.

After fixing the build environment or source, start a new workflow run or use
`submit` or `collect` with a new `--request` ID. **Re-run jobs** keeps the
original request for the same inputs. The `retry` command requires a task.

## Read-only queue dashboard

Run the dashboard on the daemon host with access to the scheduler database
and its SQLite sidecar files. The dashboard reads the data directory and
site metadata from the daemon configuration. Use `--db PATH` to inspect a
specific scheduler database, including a backup.

```bash
collection-daemon dashboard --config /etc/collection-daemon/daemon.json
```

The server listens on `127.0.0.1:8765` by default. Use `--port` to change
the port. It exposes internal node names, job IDs and diagnostics to local
users without authentication. Keep it on loopback. For remote access, run
`ssh -N -L 8765:127.0.0.1:8765 DAEMON_HOST` on your workstation and open
<http://127.0.0.1:8765/>.

Each collapsed Queue A entry represents a submitted collection. Expand it to
see its Queue B tasks, or use the flat view to search across requests. The
page refreshes once a minute and shows times in Beijing time. The page and
API show the latest 100 requests in admission order, newest first, with
their tasks and attempts. Site, node and GPU usage counts cover only these
requests. Pause and exclusion settings reflect all current controls.
Each refresh reads one SQLite snapshot without contacting the daemon or sites.
Wait explanations are inferred from this snapshot and site settings. A
candidate node is a possible placement until the site reports the actual host.

`GET /healthz` checks scheduler database access. `GET /api/status` returns
the snapshot as JSON. Each task has a recorded `status` and a display stage
in `submission_stage`.

| Display stage | Meaning |
| --- | --- |
| `NOT_SUBMITTED` | The task awaits dispatch |
| `DISPATCHING` | The daemon recorded an attempt and may have sent it |
| `SITE_WAITING` | The site is waiting for an execution slot |
| `SLURM_QUEUED` | Slurm has the job and has yet to start it |
| `RUNNING` | The site reports execution |
| `FINALIZING` | Results await sealing or retrieval |
| `COMPLETED` | The daemon accepted the task result |
| `ATTENTION` | The task needs investigation |
| `ABORTING` | The daemon has requested a stop and is waiting for the site to confirm it |
| `ABORTED` | The attempt ended abnormally. Its task waits for dispatch to resume |
| `CANCELLED` | The task was cancelled |

## Tasks

The daemon divides a submitted job or plan into tasks, and its sites
measure as many of them side by side as they hold GPUs for. A task is one
site job. The division follows these rules:

1. The work of a job is first divided by the number of GPUs it needs:
   the GPUs, not the tensor-parallel size and not the Collection. Work
   for the same number of GPUs is one task, which starts its processes,
   Engines and servers one after the other.
2. The work of eight GPUs and the work of one GPU is not divided further.
3. Neither is the work of four GPUs or of two that is expected to end
   within ten minutes.
4. Other work of four GPUs becomes two tasks of nearly equal work. Where
   it cannot be two such tasks, it becomes three.
5. Other work of two GPUs becomes four tasks of nearly equal work. Where
   it cannot be four such tasks, it becomes five, six or seven.
6. A job becomes ten tasks at most.
7. Tasks go out in the order of the GPUs they need: those of eight GPUs
   first, then those of four, of two and of one.

Two tasks of four GPUs and four tasks of two each fill a node of eight
GPUs and end at about the same time. Work for another number of GPUs is
one task, and so is work of two or four GPUs that has fewer run points
than tasks to become, or for whose tasks rule 6 leaves no room: work of
more GPUs is divided first.

Work that is divided further is cut where it stands: each task takes the
run points that follow those of the task before, in the order a start
measures them. The prefixes of an Engine's run points grow in that order
and a request keeps its prompt from run point to run point, so an Engine
prefills the longest prefix of its own run points only. Every task loads
the model for itself. One Engine has one tensor-parallel size: a job of
two sizes is measured as tasks only, and the Engine of a task has the
size of its run points.

What work is expected to take is an estimate from what collections took:
330 seconds until an Engine or a server measures its first run point and
12 seconds a run point, 30 seconds and one second for other work, and
one second for every 40000 tokens an Engine prefills. Tasks are of nearly
equal work while the longest is expected to take at most a quarter more
than the shortest. Where no number of tasks of rule 4 or 5 gives such
tasks, the work becomes the number that comes nearest. The estimate
orders work and limits nothing. The bundle of a job states it for each
task as `seconds`, beside its `gpus` and run `points`. The name of a task
says what it holds: `02-2gpu-1of4-deepseek-v4-1-flash-dspark_segments` is
the third task of its job, the first of four that share the work of two
GPUs.

The division is checked against the whole plan. The tasks together list
the input's full grid, each under the same launch apart from the size of
its Engine. An input that fails the check is one task. An input that is
one task is measured as it was submitted. A task whose invocation completes
is sealed once its provenance and database integrity are verified. A task
may record only some points or no rows, for example when its stack cannot
execute its inputs. Its database is still delivered with the other tasks'
PerfDBs. Coverage and timing warnings leave the task status and retry budget
alone. Set
`max_in_flight` of a site entry to bound how many attempts the site holds
at a time.

A request that names a site, a node or routes is measured there. Any other
direct input is offered to the default site first and then to the other
sites in the order of the settings, as far as they are set up for it and
measure the GPU model that the request or its plan names. Each site is
asked with what it measures with: the `gpu`, `framework` and `image` of
its entry. The first of them for which the pinned SimOpus plans the input
takes the request and all its tasks, so a model that the GPU of the
default site does not support is collected at the site that supports it.
When no site can plan the input, the request waits for a person and says
what each site refused. The site scheduler allocates GPUs. It also chooses
the node unless the request names one or the daemon uses live placement.

### Slurm node placement

Add `placement` to the daemon site's `features` and list the site's permitted
nodes in the site entry. Leave node exclusions out of the launcher.
The gateway reads Slurm state, GPU, CPU, memory and partition membership. It
sizes each task with the same policy that generates its submission flags,
including overrides and the GPU used to give a host timer device visibility.
The daemon budgets named placements against that snapshot. If the inventory
is unavailable the task stays pending for the next round. Slurm can queue a
named placement if another job takes the resources before allocation.

When no enabled node has room, the daemon can let Slurm queue the job on
any enabled node large enough to run it. This lets Slurm see a whole-node
request even when smaller jobs keep taking each GPU as it becomes free.
The site verifies that its active, fixed-node reservation covers exactly
the configured inventory, both when reporting capacity and before accepting
the job. It passes the daemon's exclusions to Slurm and checks the assigned
node again before starting the worker. Slurm enforces node health while
the job waits. Without a verified pool, or with an explicit node or
reservation override, the daemon waits for a matching free node.

For a task loading trained weights, the daemon prefers an available node
holding the requested snapshot. A busy cache holder never blocks placement
on a free node. When needed, that node prepares its own approved snapshot.
Each worker reports the local availability of approved revisions before
measurement. These observations and the initial `model_nodes` entries are
advisory. The collector checks the actual files on each use. A task reading
only local configuration or tokenizer files can prefer those files and
never fetches a model. Tasks reading neither have no model affinity.

On the daemon host, use the private socket to inspect or change the policy.
For example, to take two nodes out of service and later restore one, run

```sh
collection-daemon nodes cluster
collection-daemon exclude cluster node4 node5
collection-daemon include cluster node4
collection-daemon nodes cluster --json
```

Changes persist across daemon restarts. The daemon checks exclusions when
recording an intent and again before sending it. Work already submitted to
Slurm continues. An explicitly requested node stays pinned and waits while
excluded. Excluding every node holds new work until a node is enabled.
These commands are for the operator client. As with other administrative
commands, restrict access to the socket.

## Sites

Run these commands on a host with access to the daemon socket. Each command
applies to all sites by default. An optional site alias limits the command to
one site. The daemon stores the controls in `scheduler.sqlite` across restarts.

| Command | Effect |
| --- | --- |
| `collection-daemon pause [SITE]` | Stop dispatch from Queue B. Already submitted jobs, including jobs queued in Slurm, can run to completion. The daemon continues polling, recovering, retrieving and merging results. |
| `collection-daemon abort [SITE] [--timeout SECONDS]` | Pause dispatch and request a stop for every queued or running job belonging to this daemon in the selected scope. Wait for stop confirmations. |
| `collection-daemon resume [SITE]` | Reopen dispatch for the selected scope. Return eligible `ABORTED` tasks to `PENDING` automatically. Each gets a fresh attempt without spending a retry. |
| `collection-daemon sites --json` | Inspect the global pause, outstanding stop counts and the effective pause at each site. |

A global pause covers sites added later. A site-specific resume cannot override
it. A global resume leaves independent site pauses and node exclusions intact.
New requests can still enter Queue A while dispatch is paused. Tasks that
never left Queue B remain eligible for dispatch.

An abort records the pause and all stop requests in one transaction. The
daemon checks each Slurm job against its attempt before calling `scancel`.
A direct worker checks its cancellation file during checkpoint preparation,
while waiting for an idle GPU and during collection. The daemon also withdraws
attempts waiting for a direct slot. Completed measurements continue through
sealing and delivery.

Queue B shows `ABORTING` while the outcome is uncertain. If the site is
unreachable, the daemon keeps checking. The abort client exits 75 if stops
are still pending after the timeout. Use `--timeout 0` to register the abort
and check once. A confirmed stop records `ABORTED` in the attempt history.
The request stays active so a waiting workflow can continue. If dispatch
already resumed, the daemon requeues the task as soon as the old attempt
ends. Repeated resumes cannot start a second copy. A separate `cancel` of a
request or attempt prevents automatic recovery of that work.

## Collecting through `simopus collector --run`

Where `SIMOPUS_COLLECTION_SOCKET` names the socket and this directory is
on `PATH`, `simopus collector --run` calls `collector-run` and the daemon
collects in place of the calling machine. The command names the job with
`--config` or `--plan` and the result with `--perfdb-dir` or
`SIMOPUS_PERFDB_DIR`. The client refuses every other option by name and
exits 2. Put job parameters into the job file. The sites decide how a job
runs. A dry run and `--help` stay on the calling machine. In the job's
name, the daemon sees `-` for every character other than a letter, a
digit, `_` or `-`.

The request pins the commit of the calling SimOpus code. In a workflow run
the commit must be on the branch or tag the run uses, elsewhere on `main`.
The request is named after the workflow run and everything the command
asks for. A re-run of the job therefore continues its request, and two
jobs of one run that ask for exactly the same share one request.
Interrupting the command stops it and leaves the request with the
daemon. A request that was cancelled, or that waits for an operator, ends
the command the same way on every re-run. After an operator's `retry`,
re-run the job. After a cancellation, start a new workflow run.

The result takes the place of the directory's PerfDB, which must hold no
runs, and adds `manifest.json`. Where the daemon could not merge the
tasks' databases, the directory gets `tasks/*.sqlite` in place of one
PerfDB. A directory that holds runs or another result is refused before
any site measures. The last line of standard output is one JSON object
with `status`, `request`, `files` and, for one PerfDB, `database`. The
request is then recorded as delivered to that directory. Saving the
result from there, for example as a workflow artifact, is the caller's
step. The standalone workflow also uploads a local PerfDB when its collection
step fails after writing it. The workflow retains the failed step status.
The daemon keeps a delivered result until `retention_days` have
passed, or for good without that setting, so the same command can fetch
it again after a failed upload.

If no daemon answers within the grace period, `collector-run` exits 3 and
the calling command collects on its own machine. Keep GPUs out of a job
that reaches the socket. With the daemon down, the command would
otherwise measure on GPUs that the sites' own jobs may be using.

## Workflows and environment

Each model workflow `collect-<job>.yml` runs the matching
`.github/config/collector/<job>.yaml`. Start it directly or run
**collect-dashboard** (`collect-dashboard.yml`) to call all eight in parallel.
Each model workflow calls `collect.yml` on a `collection-wait` runner, requests the
`cluster` site and returns the ID of its own artifact. A failed job leaves
the others running.

After all eight jobs succeed, the parent downloads those exact artifacts
into separate directories on a `collection-short` runner. It checks their workflow
run, source revision, configuration and file digests, then merges every
listed PerfDB, including any separate task files. The parent uploads
`perfdb-dashboard-<run_id>-<run_attempt>` with `perfdb.sqlite` and a
`manifest.json` that maps each input file's run IDs to the merged run IDs.
Only the subsequent publish job has `contents: write`. It runs on GitHub-hosted
Ubuntu and uploads those two files to the rolling
[`dashboard-data-latest` prerelease](https://github.com/ROCm/SimOpus/releases/tag/dashboard-data-latest).
The [prediction workflows](../../../docs/developer/runbooks/dashboard-collections.md#run-predictions-in-github-actions)
verify the database digest in that manifest before running on CPU.
The eight original artifacts remain available even if the merge fails.
The merge takes its job list from `merge.needs` in `collect-dashboard.yml`,
so independent jobs such as GEMM can share the same configuration directory.

[merge_perfdb.py](merge_perfdb.py) also accepts any number of closed PerfDB
files and unpacked daemon artifacts, including mixed inputs. Use a new
output directory. The generic mode retains failed and SDK runs as well
as completed collections. The parent workflow supplies `--workflow` to
require the exact set of completed contributions from that run.

```sh
PYTHONPATH="$PWD/src" python3 .github/scripts/collection/merge_perfdb.py \
  --output ./combined ./first/perfdb.sqlite ./second-artifact
```

The Flash `server_prompt` job reads just `config.json`, `tokenizer.json`
and `tokenizer_config.json` at `/models/DeepSeek-V4.1-Flash`. Mount those
files from the Flash revision used by the TP2 and TP4 jobs on shared storage
so any node can time prompts without a weight download. Optionally mount the same
directory in the builder to pin its contents. The installer approves model
paths without mounting or reading the model files on the runner host.
Keep the trained Flash and Kimi snapshots under the node-local `/models/hub`
mount and approve their revisions in `model_downloads`.

`collect.yml` checks out the commit, runs `simopus collector --run` and
uploads the PerfDB with its manifest. A standalone runner creates a fresh
empty database. A daemon supplies its own seed and delivers the result into
a fresh directory. The SimOpus CLI selects the daemon client when a socket
is configured. A standalone runner needs the collector runtime. A run can
hold one collection for each combination of inputs. Its `site`,
`gpu`, `framework`, `image`, `cpus`, `mem`, `minutes` and `retries` inputs
apply only when a daemon handles the request. The job runs the SimOpus CLI
of the checked-out commit with `python3`, so its environment needs Python,
Git and the Python packages SimOpus depends on. With a daemon it needs no
GPU and no framework.

The three manual controls run the installed client without inputs. Install
the matching client and daemon release on the runner host. The daemon
deploys the corresponding agent before starting new workers.

| Workflow | Installed command |
| --- | --- |
| [collection-daemon-abort](../../workflows/collection-daemon-abort.yml) | `collection-daemon abort` |
| [collection-daemon-pause](../../workflows/collection-daemon-pause.yml) | `collection-daemon pause` |
| [collection-daemon-resume](../../workflows/collection-daemon-resume.yml) | `collection-daemon resume` |

See [Sites](#sites) for the effect on running jobs and recovery. Use the
`cancel` CLI command to withdraw one request or one active attempt.

`collect-gemm.yml` calls `collect.yml` once with
`.github/config/collector/gemm.yaml`. The daemon decides how to divide the
job into tasks and which site, framework and image to use.

GitHub logs step environments. Treat inputs as public and use site
aliases. Keep node, partition and reservation choices in site settings or
the operator CLI. A `collection-wait` job holds its runner until the collection ends.
The three controls and the Dashboard merge share the `collection-short`
pool. Restrict access to both pools.

| Variable | Default | Meaning |
| --- | --- | --- |
| `SIMOPUS_COLLECTION_SOCKET` | Unset. The collector runs locally and the daemon client uses `/run/collection-daemon/daemon.sock` | Unix socket for the daemon client. `--socket` takes precedence. Setting this variable routes [`simopus collector --run`](../../../docs/user/reference/cli.md#collection-through-a-collection-daemon) through the daemon |
| `SIMOPUS_COLLECTION_SITE` | The daemon chooses | Site alias for a `collector-run` request |
| `SIMOPUS_COLLECTION_GPU` | Site GPU model | GPU model to measure |
| `SIMOPUS_COLLECTION_FRAMEWORK` | Site framework version | Framework version to measure |
| `SIMOPUS_COLLECTION_IMAGE` | Site image | Container image to use for measurement |
| `SIMOPUS_COLLECTION_CPUS` | Site setting | CPUs requested per site task |
| `SIMOPUS_COLLECTION_MEM` | Site setting | Memory requested per site job |
| `SIMOPUS_COLLECTION_MINUTES` | Site setting | Time limit in minutes for each site job |
| `SIMOPUS_COLLECTION_RETRIES` | Daemon setting, initially 1 | Automatic retries per task |
| `SIMOPUS_COLLECTION_WAIT_SECONDS` | No deadline. `collect.yml` sets 428400 seconds | How long `collector-run` waits before returning exit code 75 while the daemon continues |
| `SIMOPUS_COLLECTION_IN_CONFIG` | `collect.yml` input `config`, empty for a plan | Repository-relative job configuration path passed to the workflow steps |
| `SIMOPUS_COLLECTION_IN_PLAN` | `collect.yml` input `plan`, empty for a configuration | Repository-relative path to a complete JSON plan |
| `SIMOPUS_COLLECTION_IN_RUNNER` | `collect.yml` input `runner`, normally `collection-wait` | Runner label included in the workflow artifact identity |
| `SIMOPUS_COLLECTION_RESULT` | Fresh directory created by the workflow | Working directory for the collection result or Dashboard merge |
| `SIMOPUS_COLLECTION_ARTIFACT` | Set by `collect.yml` | Name of the uploaded collection artifact for the run summary |
| `SIMOPUS_COLLECTION_ARTIFACT_URL` | Set by the upload step | Download link for the collection or merged Dashboard artifact in the run summary |
| `SIMOPUS_COLLECTION_DEVICES` | Empty unless the site launcher supplies them | Comma-separated device paths allocated to the Slurm worker |
| `SIMOPUS_COLLECTION_MODEL_HASH_WORKERS` | 1 | Number of workers hashing model files, from 1 to 32 and limited by CPU affinity |
| `SIMOPUS_COLLECTION_TIMEOUT` | 1800 | Isolation deadline in seconds passed to the offline builder and merger |
| `SIMOPUS_COLLECTION_SOURCE` | Unset | Full Git checkout used by the offline integration tests to build a pinned revision |
| `SIMOPUS_COLLECTION_TEST_DEVICES` | Requested count with a minimum of 1 for split jobs, otherwise unset | Simulated GPU count for split jobs in the CPU test fixture |
| `SIMOPUS_COLLECTION_TEST_FRAMEWORK` | Version from the test bundle | Framework version reported by the CPU test fixture |
| `SIMOPUS_COLLECTION_TEST_SAMPLE_MS` | 1 | Simulated sample duration in milliseconds. The test value `partial` marks one point unsupported |
| `SIMOPUS_PERFDB_DIR` | `/collection-agent/work` in the worker | Attempt database directory. Builder and merger use the bundle root. `collector-run` delivers there when its command names no directory |
| `SIMOPUS_SCRATCH_DIR`, `SIMOPUS_CACHE_DIR` | `/tmp/pc/s`, `/tmp/pc/c` | Worker scratch and cache directories |
| `PATH`, `HOME`, `USER`, `LOGNAME` | Host values if present | Detached worker search path and account context |
| `XDG_RUNTIME_DIR`, `TMPDIR` | Host values if present | Runtime session and temporary directory for the worker |
| `DOCKER_HOST`, `CONTAINER_HOST` | Runtime defaults | Host-side Docker and Podman endpoints |
| `SLURMD_NODENAME` | Slurm node name | Identifies the allocated node for the cache report |
| `SLURM_JOB_ID` | Unset | Allocation identity used by the launcher, worker and cgroup checks |
| `SLURM_JOB_GPUS`, `SLURM_STEP_GPUS` | Unset | Physical job and step GPU ordinals from Slurm |
| `ROCR_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES` | Unset | Runtime visibility masks checked against the allocation |
| `SGLANG_SET_CPU_AFFINITY` | No override | Engine override allowing `0` |
| `AITER_JIT_DIR` | No override | Site override allowing `/tmp/pc/c/aiter` for a read-only SGLang image |
| `GLOO_SOCKET_IFNAME`, `NCCL_SOCKET_IFNAME` | No override | Engine interface overrides allowing `lo` |
| `MAX_JOBS` | No override | Engine build concurrency override from 1 to 32 |
| `NOTIFY_SOCKET` | Set by systemd | Local notification socket used by the runner service to signal readiness |
| `ACTIONS_RUNNER_INPUT_TOKEN` | Set only during registration | Short-lived token passed to the GitHub runner configurator inside a disposable container |
| `GITHUB_ACTIONS` | Unset | The value `true` selects workflow output and origin reporting |
| `GITHUB_REPOSITORY`, `GITHUB_REPOSITORY_ID` | Unset | Repository name and numeric origin ID |
| `GITHUB_RUN_ID`, `GITHUB_RUN_ATTEMPT` | Unset | Workflow execution and attempt used for submission and delivery |
| `GITHUB_REF`, `GITHUB_SHA` | Unset | Workflow ref and commit |
| `GITHUB_ACTOR`, `GITHUB_WORKFLOW` | Unset | Originating actor and workflow name |
| `GITHUB_OUTPUT`, `GITHUB_STEP_SUMMARY` | Unset | Files receiving wait status and the public step summary |
