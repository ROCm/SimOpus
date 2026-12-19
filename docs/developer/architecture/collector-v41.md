# DeepSeek V4.1 Flash collection

DeepSeek V4.1 Flash serves through a speculative (DSpark) worker. Its costs
cannot be reproduced by a module called in isolation, so its `dspark_segments`
Collection runs the real SGLang Engine and marks the worker's own code. Its
`server_prompt` Collection times what a server does with a prompt before its
scheduler sees the request, and needs no Engine. The
[collector architecture](collector.md) owns the shared entities and flow; the
[model architecture](deepseek-v41.md) owns cost composition.

## Collections

The collection adapter is `deepseek-v4.1-flash`
(`src/simopus/sdk/collector/adapters/deepseek_v41_flash.py`). What the `dspark_segments`
Collection requires of its run points, observes and stores is in
`src/simopus/sdk/collector/adapters/deepseek_v41_dspark.py`.

| Collection | Operations | Task | Clock | What is timed |
| --- | --- | --- | --- | --- |
| `dspark_segments` | `dsv41_dspark_segment_module` | Engine, one attention-DP group at the selected TP size | `cuda_event` | Disjoint segments of one speculative worker call, and the whole call |
| `server_prompt` | `server_prompt` | Simple, no GPU | `perf_counter` | What the server does with the prompts of a batch before its scheduler sees their requests |

The run points of `dspark_segments` come from the plan of a grid
([run points](#run-points)).
[Prompts before the scheduler](#prompts-before-the-scheduler) describes
`server_prompt`; the sections before it describe `dspark_segments`.
[Stored data](#stored-data) lists what the
Collections store and which rows prediction reads.

## The Engine task

The Engine is built once when the task starts and serves every run point.
Nothing is restarted between points.

| Input | Source |
| --- | --- |
| `ServerArgs` fields | The Collection's arguments: `tp_size` 2, `attn_dp_size` 1, `dp_size` 1, `pp_size` 1, `ep_size` 1, `page_size` 256, `speculative_algorithm` `DSPARK`, `speculative_dspark_block_size` 5, `enable_decoder_swa_bounded_replay`, `max_running_requests` 64, `fp8_gemm_runner_backend` `aiter`, `enforce_shared_experts_fusion` |
| Single field overrides | The job parameter `engine_arguments` replaces individual fields. An overridden `tp_size` sets how many GPUs a run point occupies. The target uses `load_format` and the draft inherits it unless `speculative_draft_load_format` is set |
| Model paths | The target loads the model entry's `checkpoint`. A bundled draft shares that directory. An explicit `speculative_draft_model_path` selects the draft's directory. `EngineTask.checkpoints(options)` reports which directories need weight shards |
| Process environment | The Collection's environment, in which the variables its `option_environment` returns for the value of the job option it names (`acceptance_law`) replace the declared ones (`EngineTask.engine_environment(context)`), then the `environment` of the `CollectConfig`, which a job leaves empty |
| Seconds one pass may take | The job parameter `timeout`; 600 by default. It covers a pass only: the task sets no limit on the start of the Engine |

The task sets the process environment before the Engine is constructed, so the
settings reach every process the Engine spawns. A variable that held another
value is replaced and the replacement is logged:

```text
engine environment: SGLANG_USE_AITER=1 (was '0')
```

The function of `dspark_segments` returns the variables of the acceptance law
the job parameter `acceptance_law` names, which it reads as the option
`acceptance_law`: the variables the law has in the installed SGLang release
(`acceptance_environment` in `deepseek_v41_dspark.py`). The installed release
is that of the installed SGLang distribution, which `--framework-build` does
not change; an SGLang that has no distribution metadata counts as 0.5.22 or
later.

| `acceptance_law` | `SGLANG_SIMULATE_ACC_LEN` | `SGLANG_SIMULATE_ACC_METHOD` | `SGLANG_SIMULATE_ACC_TOKEN_MODE` | `SGLANG_SIMULATE_ACC_GREEDY` |
| --- | --- | --- | --- | --- |
| `dspark_match_expected_351_v1`, and a job that names none | 3.51 | `match-expected` | `real-draft-token` | 0 from SGLang 0.5.22 on; unset before |
| `natural` | 0 | Unset | Unset | Unset |

`dspark_match_expected_351_v1` is the law of the AgentX benchmark: a decode
step accepts 3.51 tokens on average, the same number for every request of the
batch, and commits the tokens of the draft. A `natural` server accepts by
comparing the draft with the target and runs other decode steps: on MI350X at
TP2 its steady step is 13% to 18% slower from 8 requests on. The rows of a run
are those of its law. The law of the benchmark is the condition of the
benchmark the Simulator is compared with; the Simulator supplies the accepted
length as the progress of a request, and no cost depends on it. Under both
laws the environment sets `SGLANG_DEFAULT_THINKING` 1 and
`SGLANG_DSV41_REASONING_EFFORT` `high`: the server of the benchmark renders a
chat message with thinking on, and the prompts of the decode run points are
rendered the same way.

The variables of the law of the benchmark differ between releases in
`SGLANG_SIMULATE_ACC_GREEDY` alone. SGLang reads the unset variable as off from
0.5.22 on, which is the 0 the law names there. A release before 0.5.22 reads it
as on: under the law its server drafts and accepts greedily and samples the
bonus token only. The benchmark's server of that release ran so, and the Engine
of such a release leaves the variable unset as that server did.
Every rank recognizes a law by its variables in the installed release
([facts of the run](#facts-of-the-run)).

The arguments `fp8_gemm_runner_backend` and `enforce_shared_experts_fusion`
are the kernel selection of the same benchmark's server. With them the steady
decode step under the law of the benchmark is 14% to 23% faster from 4 to 16
requests on MI350X at TP2, and a prefill forward 3% to 7%. In the InferenceX
image the collections of the Dashboard curves follow the launch of
the InferenceX server of the model for 32 clients, through the
`engine_arguments` of their Engine and the environment of their collect command
([the InferenceX image](../../../docker/README.md#the-inferencex-image)).

The environment is restored when the Engine stops. The task writes its working
files in the directory `engine/` of its
[working directory](collector.md#working-files): `points.json`, written when
the Engine is ready and the first pass begins, and the records of the ranks
of every pass under `records/`. The files stay when the Engine has stopped.

The Engine and its scheduler processes write to the standard output and
standard error of the process that runs the task. Under
`simopus collector --run` that process is a worker process, whose output the
run stores (`run.stdout`, `run.stderr`). SGLang's Engine logs errors only
unless `engine_arguments` sets `log_level`, so that output holds no
timestamped stage line of the start.

## Worker-entry delivery

The task binds the adapter name, Collection name and `engine/` working
directory to the collector's scheduler entry
(`src/simopus/sdk/collector/tasks/engine_worker.py`). SGLang passes that
callable to each scheduler process it starts. In each process the entry:

1. looks up the named Collection in the catalog;
2. opens the timer's marker and wraps every method the regions and
   observations locate, before the framework builds anything in that process;
3. adds one collection request, `simopus_collect`, to the scheduler;
4. continues with the native scheduler entry.

Step 2 happens before the framework captures its graphs, which the
`graph_event` clock needs.

The task then drives the Engine by RPC: one collection request per pass,
executed on every rank inside the scheduler. A request needs the Engine to be
idle. For every run point it runs the pass's warmups and repetitions:

1. **Restore.** The previous requests are released and new ones are built
   for the run point. Their prefixes are prefilled through native
   EXTEND chunks, untimed.
2. **Step.** The measured forwards run through the scheduler's own
   `run_batch`, with the marks armed for a repetition and not for a warmup.
3. **Resolve.** Marks are resolved into samples after the step, outside the
   forwards. A warmup leaves no record.

Nothing is snapshotted or rewound, and no tensor is written from outside: the
state a forward starts from is produced by native prefill. A step records the
facts `preparation` (the requests, their cached prefix lengths and the wall
time of the restore) and `step` (request ids and forward numbers).

Each rank writes its records to
`records/pass-<sequence>-rank-<rank>.jsonl` and, only when the pass ended
without an error, a `.done` marker beside it. The reply to the request comes
from one rank, so the task requires the marker of every rank: a rank that did
not finish the pass is an error. The task reads the files when the request
returns; they stay in `records/`.

A Collection may give its task a function that describes the run
(`EngineTask.facts`). The first collection request of a scheduler process
calls it once with the scheduler, before anything is restored or measured, and
records every fact it returns for that rank with no run point. The mechanism
names no model; the `dspark_segments` Collection uses it for the
[facts of its run](#facts-of-the-run).

## Regions of the worker call

The `dspark_segments` Collection marks edges at these methods of
`sglang.srt.speculative.dspark_components` and of the target worker:

| Name below | Method |
| --- | --- |
| Worker call | `DSparkWorkerV2.forward_batch_generation` |
| Target forward | `TpModelWorker.forward_batch_generation`, in a prefill call |
| KV injection | `TargetHiddenKvInjector.inject_prefill` from SGLang 0.5.22 on, `TargetHiddenKvInjector.inject_target_hidden` before; in a prefill call |
| Segment | The context manager `DsparkStepObservers.segment` returns, for the segments `draft` and `target_verify` |
| Observer | `DsparkStepObservers.observe_verify_step` |

The worker changes the mode of its batch while it runs, so the phase of a call
is noted at its entry and every later edge asks for that. A worker that does
not host the draft only forwards to the target; its calls are not treated as
prefill or decode calls.

| Region | Start edge | End edge |
| --- | --- | --- |
| `forward` | Worker call entry | Worker call exit |
| `prefill_preamble` | Worker call entry, prefill | Target forward entry |
| `prefill_target` | Target forward entry | Target forward exit |
| `prefill_draft_kv` | Target forward exit | KV injection exit |
| `prefill_tail` | KV injection exit | Worker call exit |
| `decode_preamble` | Worker call entry, decode | `draft` segment entry |
| `decode_proposal` | `draft` segment entry | `draft` segment exit |
| `decode_target` | `draft` segment exit | `target_verify` segment exit |
| `decode_accept_commit` | `target_verify` segment exit | Observer entry |
| `observer` | Observer entry | Observer exit |
| `decode_tail` | Observer exit | Worker call exit |
| `accept_and_finalize` | `TargetVerifyExecutor.accept_and_finalize` entry | Its exit |
| `commit_hidden` | `TargetVerifyExecutor.commit_hidden` entry | Its exit |
| `decode_round` | Entry of one decode round of the Engine session (`EngineSession._decode_round`) | Its exit |

The four prefill regions are consecutive and cover a prefill call. The method
that ends the injection of the draft KV, and what the two regions around the
target forward hold, follow the worker of the installed SGLang release
(`before_sglang_0522` in `deepseek_v41_dspark.py`); the four regions cover the
call under either worker:

| Installed SGLang | The worker places the draft KV | KV injection | `prefill_preamble` holds | `prefill_draft_kv` holds |
| --- | --- | --- | --- | --- |
| 0.5.22 and later | Before it calls the target (`TargetHiddenKvInjector.place_prefill`) | `inject_prefill` | The bookkeeping of the host and the placement | The sync of the ranks, the publication and the injection |
| Before 0.5.22 | After the target returns, at the KV locations its result holds | `inject_target_hidden`, which the commit of a decode step calls too | The bookkeeping of the host alone | The sync of the ranks, the publication, the placement and the injection |

A row is the segment as the worker of its run ran it. The rows of
[native runs](perfdb.md#deepseek-v41-native-runs) of SGLang 0.5.21 divide a prefill
call as the second row says. So do the
rows of the SGLang 0.5.22 collections of the
[validation record](../validation.md#v41-worker-segment-rows): they were collected
with `0.5.22.dev20261021+g2815eed49c`, a
build of 0.5.22 earlier than that of the SimOpus image
(`0.5.22.dev20261029+g1ab008f5b0`), whose worker placed the draft KV after the
target.

The decode regions from `decode_preamble` to `decode_tail` are consecutive and
cover a decode call; `observer` is the framework's own bookkeeping of the step.
`decode_round` encloses the worker call of a decode round with what the session
does around it in the order of the scheduler's event loop: it prepares the batch
of the round, launches the forward, processes the result of the forward before
it and launches the sampling. With native overlap the rounds of one step follow
each other on the GPU stream, so the time between the starts of two rounds is
one decode step as the stream sees it.

Three observations record CPU-side facts for every Engine Collection:

| Fact | Read at | Content |
| --- | --- | --- |
| `batch` | Worker call entry | Forward number, mode, request ids, whether the global batch holds an EXTEND, sequence lengths, global token counts and, for an EXTEND, prefix and extend lengths |
| `result` | Worker call exit | `can_run_cuda_graph`: whether a CUDA graph could run |
| `accepted` | Exit of `SchedulerBatchResultProcessor._resolve_spec_v2_tokens` | `forward_ct`, `rids` and `accepted_drafts`, the accepted draft tokens per request |

The worker call does not return the accepted draft tokens. The scheduler
derives them when it processes the result, which is where they are read.
Only values that already live on the host are read. A device tensor is never
read, because that would wait for the GPU inside the measured call.

### What identifies the work of a forward

The `dspark_segments` Collection also observes what decides the cost of a worker call.
Its rows are named by these observations, not by the run point a job wrote, except for
the prefix of a decode row ([latency of a row](#latency-of-a-row)).

| Fact | Read at | Content |
| --- | --- | --- |
| `work` | Worker call entry, before the marks of that edge | `forward_ct`, `phase` (`prefill` or `decode`), `sampling` and `requests`; for a decode also `plan_seq_lens` and `buffer` |
| `graph_selection` | Entry of `Dsv41CandidateGraphVariants.select`, inside a decode call | `forward_ct`, `max_seq_len` and `request_bound` |
| `graph_replay` | Entry of `FullCudaGraphBackend.replay`, inside a decode call | `forward_ct`, `draft` (the runner is the draft worker's) and the graph `key`: `size`, `stream_idx`, `variant_label`, `attention_variant` |

| Field of `work` | Source |
| --- | --- |
| `sampling` | Every field of each request's `sampling_params`, the framework's `SamplingParams` after the scheduler normalized it. A set of stop tokens is recorded sorted. `watermark` is recorded as none where the `SamplingParams` of the release has no such field, as before SGLang 0.5.22 |
| `requests`, prefill | `prefix_len` and `extend_len` of every request, from the batch's `prefix_lens` and `extend_lens` |
| `requests`, decode | `prefix_len` is the request's entry of the host mirror `seq_lens_cpu`; without a mirror it is the length the request has committed to the KV cache (`req.kv.kv_committed_len`). `extend_len` is the worker's verify width, `verify_num_draft_tokens` |
| `plan_seq_lens` | The lengths the worker hands to its verify planner: the host mirror, else `spec_info.nxt_kv_lens_cpu`, else none |
| `buffer` | The proposal buffer the step finds (`_proposer._draft_block_ids_buf`): its row capacity and whether it is on the device of the batch. None before the first proposal allocated it |

`graph_selection` records what the target graph selector reads: the longest
sequence of the forward batch's host mirror (`max_seq_len`) and, for a batch
without a mirror, the bound the verify input carries for its requests
(`request_bound`, `spec_info.candidate_max_seq_len_upper_bound`). A decode
step may select more than once.

A worker call that is neither a prefill nor a decode step, or that runs on a
rank that does not host the draft, records none of the three. The entry of the
worker call notes the forward number for the selections and replays inside it;
its exit forgets it. Selections and replays happen inside the regions
`decode_proposal` and `decode_target`; their observations read host
attributes only.

### Facts of the run

`dspark_segments` records the fact `engine` once per rank, with no run point, before
the first pass:

| Field | Source |
| --- | --- |
| `tp_size` | The scheduler's `tp_size` |
| `sglang_version` | `sglang.__version__` |
| `graphs` | One entry for the target model runner and one for the draft model runner the worker hosts: `draft`, `request_pool_size` (`req_to_token_pool.size`) and, from the runner's decode graph runner, `capture_batches` (`capture_bs`), `padding_disabled` (`disable_padding`) and the `keys` of the graphs its backend holds |
| `sampler_capacity` | `max_bs` of the draft sampler attached to the proposer; none without a sampler |
| `needs_cpu_seq_lens` | `future_map.needs_cpu_seq_lens`: whether the scheduler mirrors sequence lengths on the host |
| `acceptance_law` | The law whose variables in the installed SGLang release ([the Engine task](#the-engine-task)) are the four acceptance variables of the process (`os.environ`); variables of no law are recorded as the process has them |
| `server_arguments` | The resolved `ServerArgs` fields source work depends on: `enable_pdmux`, `pdmux_config_path`, `enable_single_batch_overlap`, `enable_two_batch_overlap`, `speculative_algorithm`, `speculative_adaptive`, `speculative_adaptive_config`, `speculative_use_block_verification`, `speculative_use_rejection_sampling`, `enable_custom_logit_processor`, `enable_return_hidden_states`, `lora_paths`, `enable_lora` |
| `helpers_loaded` | For each helper module of the source-work call graph, whether the process has loaded it |

## Passes

`dspark_segments` runs one pass, `B`, with 8 warmups and 32 repetitions; a run
point of the phase `decode` runs 1 warmup and 2 repetitions. It marks
every region and records every observation. Its rows are reduced from that
pass.

## Run points

A job entry for the `dspark_segments` Collection names the model, the Collection and a
grid, as an entry of every Collection does
([collect jobs](../../user/reference/collect-jobs.md)):

```yaml
schema_version: 3
engine_arguments: {tp_size: 2}
collect:
  dspark_segments:
    model: deepseek-ai/DeepSeek-V4.1-Flash
    collections: [dspark_segments]
    grid:
      batch_size: [1, 2, 4]
      prefill_prefix_len: [0, 4096]
      prefill_extend_len: [256, 1024]
      decode_prefix_len: [4352]
      target_attention_variant: [candidate_unfiltered, candidate_filtered]
      tp_size: [2]
    checkpoint: /models/DeepSeek-V4.1-Flash
```

The plan of a grid lists, for every point, the segments of the worker call of
its phase, each with the
[coordinates of its work](../reference/native-segment-costs.md#coordinates-of-a-work-and-the-lookup):
the nodes of the [family graph](deepseek-v41.md#integration-rules). The
segments of one call are one run point (`segment_point`):

| Work of the plan | Run point |
| --- | --- |
| A prefill call: `batch_size`, `prefill_prefix_len`, `prefill_extend_len` | A forward of `batch_size` equal requests. `prefill_prefix_len` tokens of each are prefilled untimed and the forward adds `prefill_extend_len` |
| A decode call with `batch_size`, `decode_prefix_len` and optional `target_attention_variant` | The steady decode step of `batch_size` requests whose prompt has `decode_prefix_len` tokens. The prompt is prefilled, its last 256 tokens (a shorter prompt whole) by the forward before the decode, and 320 decode rounds run. The rounds from the 161st on give the decode rows |

A request of a prefill run point has a prompt of its own, drawn at random from
the vocabulary, and is greedy: `temperature` 0.0 and `ignore_eos` true, with an
output budget (`max_new_tokens`) of 1024.

A decode step costs what its requests generate. A prompt of random token ids
decoded greedily runs into a loop, and its steady step is 3% (one request) to
13% (8 requests) shorter than the step of requests that answer a text (MI350X,
TP2). So a request of a decode run point is what the chat endpoint of the
benchmark's server sends to the scheduler for one user message: a window of the
packaged text `src/simopus/sdk/collector/sglang/engine/chat_text.txt` (the
Introduction and the fourteen chapters of Charles Darwin's *On the Origin of
Species*, first edition of 1859, a work in the public domain; a window that
reaches the end goes on at the start) followed by a question about it, encoded
by SGLang's own chat encoding with thinking on (`chat_frame`, `ChatText`). Every request
has a window and a question of its own, and the window is cut so that the
prompt has `decode_prefix_len` tokens. The request names `ignore_eos` and its
output budget and no sampling parameter, as the requests of the benchmark do,
so the server samples from every token; under the law of the benchmark a
release before SGLang 0.5.22 samples the bonus token of a step alone
([the Engine task](#the-engine-task)). The minimum budget is 1920 tokens, the most
320 rounds can commit (a verify width of 6 tokens each), which lets every
request generate through all rounds under either acceptance law. The rows
depend on the packaged text as they depend on the acceptance law. The SGLang 0.5.22
collections of the [validation record](../validation.md#v41-worker-segment-rows), of
2026-11-29 to 2026-12-01, were collected with
another text, which the package held before this one.

`tp_size` of the grid is the size of the Engine. The Engine starts once, with
the size the job names under `engine_arguments` (2 by default), and a run point
of another size is refused before it starts. A work at a size other than 1, 2, 4
or 8 is refused when the job is planned: the segments of a worker call have a native
identity, which names their rows, at those four sizes only, and the reduction
could store no row of it.

The target graph of a decode step has one of two attention variants: it is
unfiltered while the longest request of the batch can end within the candidate
span of 16384 tokens (prompt, output budget and two verify widths), and
filtered otherwise. When the grid omits `target_attention_variant`, the model
derives one graph per prefix for a request that can end with this step.
The example selects both graphs at 4352 tokens because a batch containing
one long request can replay the filtered graph even at a short prefix.
Each batch size gets two decode run points and the same prefill points.
The Collection chooses an output budget of 1920 tokens, or 16384 to force
the filtered graph at a short prefix. It refuses a graph that neither budget
can produce. The longest prompt for 320 unfiltered rounds has 14452 tokens.

The default plan of the family holds the works of the worker at TP2,
TP4 and TP8 (`get_worker_scan_points` in
`src/simopus/sdk/estimator/models/umd/scan_grids.py`): 687, 614 and 687 run points.
TP8, at which the benchmark serves no configuration, has the works of TP2.
A grid may also name TP1, the layout of a GPU that holds the whole model; the
plan of the family has no works at TP1.
Prefill forwards of 16 to 16384 new tokens in batches of 1 to 32 (16 at TP4)
after 0 to 1015808 cached tokens, with batches between the powers of two and
points off the grid; decode steps of 1 to 32 requests (16 at TP4) after prompts
of 128 to 1016064 tokens, and both attention variants below the candidate span.

Run points come by growing prefix, the decode steps of a prefix first.

The collector generates the requests in the scheduler process, the same on
every rank (`run_point_requests`). Request `i` draws its tokens from a stream of
its own, or starts its window at a paragraph of its own; the first `prefix_len`
tokens are its prefix, so the run
points of one run share what the prefix cache holds of a request. The requests
of a batch share no token of their prefix: requests that have one prompt and
one cache salt read the same KV, and their decode step is faster than the step
of the requests a server receives (MI350X, 8 requests after 131072 tokens,
first rounds: 16.2 to 17.1 ms against 18.5 to 18.7 ms). Every repetition gives
its requests new request ids.

The measured prefill forward must fit one native chunk. A single request with
more tokens left after its prepared prefix than `chunked_prefill_size` is
refused, as is a batch whose requests together have more.

The [runbook](../runbooks/standard-collection.md) shows the commands.

## Rows of the dspark_segments Collection

The `dspark_segments` Collection stores `DsparkSegmentPrefill` and `DsparkSegmentDecode` rows
(`reduce_dspark_segments` in `src/simopus/sdk/collector/adapters/deepseek_v41_dspark.py`):
one row per segment and distinct work of its run. A prediction names no run and
reads the rows of every run it reads.

### Work of a row

A row is named by its segment (`segment_kind`) and by the work of its forward. For
every measured forward the reduction builds the query prediction builds for
the same work: a `NativeForwardInput` from the observed phase, requests,
sampling and length bound, and `NativeSegmentQuery.from_graph_work` from that
input and the observed decode inputs. Forwards whose queries name the same
work share one row, and the columns of the row are taken from that query
(`work_columns`), so a stored row answers exactly the query prediction builds.

| Input of the query | Observed value |
| --- | --- |
| Phase, requests, sampling | `work`; the `prefix_len` of the requests of a decode row is the prompt length of its run point |
| `target_seq_len_upper_bound` | `max_seq_len` of the step's graph selections, else their `request_bound` |
| `buffer_capacity`, `buffer_device_matches` | `buffer` of `work`; 0 and false when the step finds no buffer |
| `draft_capture_key`, `target_capture_key` | The keys of the draft graph and the target graph the step replayed |
| `verify_plan_cpu_max_seq_len` | The longest of `plan_seq_lens`; none when the scheduler keeps no host copy of the sequence lengths |
| `tp_size` | `engine` |

A prefill has no decode input. A prefill forward gives `DsparkSegmentPrefill`
rows and a decode forward gives `DsparkSegmentDecode` rows:

| Column | Row class | Value |
| --- | --- | --- |
| `point` | Both | The number of the distinct work in the run, in the order it was first measured |
| `requests` | Both | `[[prefix_len, extend_len, max_new_tokens], ...]`, one entry per request of the forward |
| `segment_kind` | Both | The segment: `prefill_preamble`, `prefill_target`, `prefill_draft_kv`, `prefill_tail` for a prefill; `decode_preamble`, `decode_proposal`, `decode_target`, `decode_accept_commit`, `decode_tail` for a decode |
| `latency_ms` | Both | See [latency of a row](#latency-of-a-row) |
| `target_seq_len_upper_bound`, `buffer_capacity`, `buffer_device_matches`, `verify_plan_cpu_max_seq_len` | Decode | The decode inputs of the query; `buffer_device_matches` is 0 or 1, and `verify_plan_cpu_max_seq_len` is NULL without planned lengths |
| `capture_size` | Decode | The batch size of the replayed draft and target graphs |
| `target_attention_variant` | Decode | The attention variant of the replayed target graph |

The regions `forward`, `observer`, `accept_and_finalize`, `commit_hidden` and
`decode_round` give no row.

The row classes have a column for `max_new_tokens` only among the sampling
parameters, and for the size and the attention variant only among the fields
of a graph key. Every other sampling parameter of a request is the setting of
its phase, `segments_sampling` in
`src/simopus/sdk/perfdb/dspark.py`: what SGLang makes of the requests
the [run points](#run-points) send. For the greedy requests of a prefill,
`temperature` 0.0 has become `temperature` 1.0 with `top_k` 1; for the requests
of a decode step, which name no sampling parameter, `top_k` is every token. The
reduction refuses work whose observed
sampling differs from that setting in another field, or whose replayed graph
key holds more.

### Latency of a row

The forwards of the pass `B` are grouped by segment and work over the whole
run. Per forward, the time of a segment is that of the slowest tensor-parallel
rank; `latency_ms` is the median over the forwards of the group, unrounded, so
one stalled forward does not move a row.

A prefill forward is the work its requests name, and prefill forwards of
different run points with the same work share one row.

A decode row is the steady decode step. The decode step of a server changes
over the first rounds after a prefill and then stays: for requests that answer
a text it rises by 3% to 6% over about 200 forwards to a level it keeps
(MI350X, TP2, 32 requests: 26.5 ms in the first forwards, 27.7 ms up to forward
160, 28.2 and 28.0 ms after; 28.0 ms from forward 293 to 1163). Of the decode
rounds of a step, the forwards from
round 161 on are therefore the forwards of the rows; a step with 160 rounds or
fewer gives no decode row. Those forwards of a run point that share batch,
sampling parameters, proposal buffer and replayed graphs are one group. They
differ in the lengths of their requests, by the tokens generated between
them. The `prefix_len` of the requests of the row is the prompt length of the
run point (`prefix_len` and `extend_len` of its inputs together): a decode row
is the steady step after a prompt of that length. Its selector and planner
bounds are those of the middle forward in the order of the lengths. A run
point of 320 rounds and 2 repetitions gives 320 forwards to a decode row.

### Checks of a run point

A run point stores the rows of a phase when the forwards of that phase that
would become rows pass two checks:

- On every rank, the medians of the segments over the forwards add up to the
  median of the whole worker call (the region `forward`) within 1%. This is
  what the rows store against what they should add up to: a region the
  segments leave out shows in every forward, and one stalled call moves no
  median. Two grids on MI355X, at TP2 and TP4, are within 0.7% forward by
  forward.
- The whole call, on the slowest rank, scatters over the forwards by no more
  than 8%, as (p90 - p10) / median. In those two grids 2 of 484 run points
  exceed it, both with small prefill forwards at TP4; a host that moves memory
  between NUMA nodes under the Engine gave 8% to 18% in a quarter of its
  points. For the decode steps of a `natural` run the limit is 15%: a server
  that accepts naturally runs decode steps that differ from one another (12 of
  75 points scattered by 8% to 14% on MI350X at TP2, none by more).

A point that fails a check stores no row of that phase. The log names the
point, its phase and both values, and the run completes: a second collection
of the points fills the hole. The checks do not find a point that is slowed
evenly over all its forwards; comparing two collections does.

A run point whose requests the Engine cannot hold is not run. Its requests may
hold `batch_size` times the prompt and the output budget; the Engine holds what
its KV pool has room for, which depends on the GPU and the tensor-parallel
size (33246976 tokens on MI355X at TP2, 14738176 on MI350X with the same
arguments). The Engine session compares the two before it generates the
requests, the log names the point and both numbers, and the run goes on with
the next point. The plan of the family asks for up to 16846848 tokens at TP2 and
16287744 at TP4.

### Columns of the run

Every row of a run repeats the engine set-up of the run; the PerfDB stores it
once per run and refuses a row whose set-up differs from the run's. In the
same way the requests and decode inputs are stored once per `point`, and a
row that repeats them differently is refused.

| Column | Value |
| --- | --- |
| `model_path` | The model of the collection adapter |
| `tp_size` | `tp_size` of `engine` |
| `request_pool_capacity` | The smallest `request_pool_size` of the graph inventories |
| `sampler_capacity` | The smallest `sampler_capacity` |
| `padding_disabled` | `padding_disabled` of the graph inventories, 0 or 1 |
| `has_cpu_seq_lens` | `needs_cpu_seq_lens`, 0 or 1 |
| `acceptance_law` | `acceptance_law` of `engine`: `dspark_match_expected_351_v1` or `natural` |
| `supports_source_work` | 1 when the run meets the source-work conditions below, else 0 |
| `capture_sizes` | `capture_batches` of the graph inventories, sorted |

`supports_source_work` is 1 when the framework release is in `>=0.5.22,<0.6`, every
rank ran with the expected `server_arguments` and every rank loaded every
helper module. A run of an earlier release stores 0, as a collection of
worker segments of SGLang 0.5.21 does.

Of these columns a prediction reads `tp_size`, `acceptance_law` and `has_cpu_seq_lens`
([native runs](perfdb.md#deepseek-v41-native-runs)); the others are stored and not
read by a prediction. The rows of a run that stores `supports_source_work` 0 are
therefore read as those of any other run: a prediction reads the rows of a
stack of SGLang at a release in `>=0.5.21,<0.6`.

### What the reduction refuses

The Collection stores no row and its run ends `failed` when:

- a rank recorded no `engine` fact, a run column has no observed value, or
  the ranks or worker roles disagree on a value one column holds;
- the acceptance variables of the Engine are those of no law;
- a rank has no captured decode graph for the target or for the draft;
- a rank captured graphs other than one draft graph per captured batch size
  and one target graph per captured batch size and attention variant
  (`candidate_filtered`, `candidate_unfiltered`), which is what
  `capture_sizes` stands for;
- a rank did not observe a forward of the pass `B`, or the ranks observed
  different work for it;
- a region of the forward's phase has no sample, or more than one, on a rank
  in that repetition;
- the graph selections of a decode step read different lengths, or the step
  did not replay exactly one draft graph and one target graph;
- the contract cannot name the observed work, or the row classes have no
  column for it;
- the median of a row is not positive.

Nothing else is checked: the reduction compares no source or digest and
refuses no SGLang release. In the reduction the release of a run counts for
its `supports_source_work` and for nothing else.

## Prompts before the scheduler

A server works on a prompt before its scheduler sees the request. The
`server_prompt` Collection times that work in the application of the HTTP server
of the installed SGLang, with the tokenizer of the checkpoint. It starts no
Engine and no server process, loads no weights and uses no GPU: its task is a
`simple` task, whose worker process the session gives no device. The run names the GPU of its node, as every run does. The assessment
before a run counts one device for a `simple` task and has no description of
its memory, so it reports the Collection as unknown.

`kernel_source` says how a prompt reaches the server:

| Kernel source | Request body | Timed for one prompt |
| --- | --- | --- |
| `sglang_chat` | A chat completion request with the text of one user message, for `/v1/chat/completions` | The application decodes the body into `ChatCompletionRequest` and gives it to the serving object of the route. Then, in a thread of the default executor of the event loop, where `OpenAIServingBase.handle_request` converts a chat request: the chat encoding SGLang selects for the model renders the message to the prompt token ids, as the server of the installed release does. From SGLang 0.5.22 on that is deepseek-recipe (`DeepSeekRecipeChatEncodingAdapter.encode_messages`); a release before it renders the text of the prompt (`encoding_dsv41.encode_messages`) and has the tokenizer encode it (`tokenizer.encode`). Then what `sglang_generate` times |
| `sglang_generate` | A request with the token ids of the prompt, for `/generate` | The application decodes the body, converts it to `GenerateReqInput` and checks it against the contract of the route (`generate_contract_error`), which reads every id again, and gives it to the tokenizer manager. Then, on the event loop, where `TokenizerManager` makes and sends a request: the tokenized request is constructed (`TokenizedGenerateReqInput`, its token ids as an `array`), its fields are wrapped (`wrap_pickle_fields`) and SGLang serializes it for the scheduler (`sock_send`, which pickles it unless `SGLANG_USE_PICKLE_IPC` is off) |

The `sglang_chat` rows of SGLang 0.5.21 are of a server that converts a chat
request differently: it renders the text of the prompt
(`encoding_dsv41.encode_messages`) and has the tokenizer encode it
(`tokenizer.encode`).

The tokenizer and the model configuration that selects the chat encoding are
loaded from the `checkpoint` of the job's entry as a server loads them
(`get_tokenizer`, `get_config`). A prompt is built as the prompt of a decode
[run point](#run-points) is: request `i` of a batch is one user message about a
window of the packaged text of its own, and its prompt has `seq_len` tokens. The
message is rendered with the thinking mode and the reasoning effort the
environment of the worker names.

The application is the ASGI application of SGLang's `http_server.py` itself, so
the routes, their middleware and their checks are those of the installed
release, and the event loop is uvloop, the policy that module sets. The
Collection calls it with the bytes of a request body, as the HTTP server calls
it once it has read a request. The serving object of the chat route and the
tokenizer manager are stand-ins that convert, make and send as the table says.

The request bodies of a batch are given to the application at once, as requests
that arrive together. The application decodes them one after the other on the
loop, the conversions of a chat batch run side by side in the threads of the
executor and the sends one after the other on the loop, as in a server. A sample
is the time from that moment until the last request of the batch is sent; the
application ends the answers of the requests after it, outside the sample.

The row starts when the application has the bytes of the request bodies. For a
request of token ids, whose body is the list of ids, decoding and checking the
body is most of what the server spends before the scheduler. Reading the
request from the network, which the HTTP server does before it calls the
application, is not in the row. The row also leaves out the sampling
parameters, the length check and the bookkeeping of the request in the tokenizer
manager, and the write of the serialized request to the ZMQ socket. The time
holds no forward and nothing of the admission of the scheduler.

The rows of a collection of these prompts made from 2026-12-11 on start there. The
rows of an earlier collection start where the server has the decoded request
([the released data](perfdb.md#released-data-trial-data-and-test-data)).

The Collection is run in a container bound to the CPUs and the memory of one
NUMA node (`--cpuset-cpus`, `--cpuset-mems`); unbound, two collections of a
two-socket node differ by up to 50%. A server whose threads run on another
socket than the memory of its tokenizer converts a prompt 23% to 38% slower:
the row is the bound state, and the Simulator does not model the other.

A grid names prompts with its prefill points: `batch_size` prompts of
`prefill_prefix_len + prefill_extend_len` tokens, on both kernel sources. The
prompts of the plan of the family are the batch sizes 1, 2, 4, 8, 16 and 32 by
the lengths 128, 1024, 4096, 16384, 65536, 131072, 262144, 393216, 524288,
786432 and 1015808, without 32 prompts of the two longest lengths: the plan
holds no 32 requests of those lengths, and its prefill works have no batch of
32 at those prefixes. That is 64 prompts by the two kernel sources: 128 run
points (`get_prompt_scan_points` in `scan_grids.py`). The operation is no node
of the family graph, because no forward pays for it, and has no dispatch row:
its plan names the kernel source of every shape.

The pass `main` runs 2 warmups and 10 repetitions, and the reduction stores one
`ServerPrompt` row per run point with the median of its samples
([row](../reference/collector-measurements.md#deepseek-v41-flash)).

## Stored data

| Collection | It stores | Read it through |
| --- | --- | --- |
| `dspark_segments` | `DsparkSegmentPrefill` and `DsparkSegmentDecode` rows, each with the engine set-up of the run | `collection_dspark_segment_prefill`, `collection_dspark_segment_decode` |
| `server_prompt` | `ServerPrompt` rows | `collection_server_prompt` |

A prediction reads every `dspark_segments` row of the runs it reads; the
worker-segment operation applies the latest-run rule to the
[coordinates of a work](../reference/native-segment-costs.md#coordinates-of-a-work-and-the-lookup).
The operation `ServerPrompt` of the Estimator reads the `ServerPrompt` rows of
the model of a prompt
([lookup](../reference/api.md#the-cost-of-a-prompt)); no forward of a
prediction holds it.
Facts are not stored. The run points, with their inputs, are part of the
specification of the worker that executed them (`run_worker.spec`).
