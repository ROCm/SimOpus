# Simulator maintenance

The [user guide](../../user/sglang-simulator-guide.md) runs fixed-length and
AgentX workloads with the installed `simopus simulator --run` command.
Use [the comparison](#compare-retained-workloads) to check the retained
AgentX configurations after a change.

## Reconstruct the runtime

Build with `docker/Dockerfile`. Its [build reference](../../../docker/README.md)
explains the pinned SGLang base image, the SGLang Simulator source, the AgentX Harness
source and the dependency environment. The build applies `docker/sglang-http-listen-fd.patch`
to the HTTP server in the base image, puts the SGLang Simulator of an SGLang commit in
place of the one of the base image and installs the Harness from a commit of its fork.
`docker/environment.py` names both commits, so the SimOpus revision of a result
identifies those sources. `docker/environment.py install` builds the same runtime on a
host without Docker.

Use the current SDK through `simopus.sdk`. Preserve original model, data and
profile identities; an adapter rename does not justify relabeling measured rows.
The native provider validates the cost domain. CLI orchestration does not add a
second source-compatibility registry or a benchmark-membership gate.

## Update the SGLang Simulator

The image holds `tools/sglang-simulator` of the SGLang commit that `SIMULATOR_COMMIT` of
`docker/environment.py` names, in place of that directory of the base image and as the
commit has it. The commit is one of
[SGLang PR #49245](https://github.com/sgl-project/sglang/pull/49245) (P9), whose branch is
`codex/review-layer-p9` of the fork `Jeff010101/sglang`; the simulator originated in
[SGLang PR #33824](https://github.com/sgl-project/sglang/pull/33824). Both distribute the
simulator under Apache-2.0, with SGLang's `LICENSE` at the top of the SGLang checkout.

The simulator of that commit works with the SDK of this checkout and with the SGLang of
the base image, not with the SGLang of its own branch. SimOpus keeps no copy of it, and
no patch of it for the SimOpus image: to change the simulator, add to that branch a commit that changes
`tools/sglang-simulator`, and name the commit in `SIMULATOR_COMMIT`. A pull request whose
SDK change needs a simulator change names the commit that holds it. The build fetches the
commit by its ID from `sgl-project/sglang`, which serves the commits of its pull requests:
after the branch is rewritten, name a commit of the new branch.

Then build the image and run the comparisons below. A simulator change that changes
results states the values before and after it
([measurements](../../../CONTRIBUTING.md#measurements)).

[The InferenceX image](../../../docker/README.md#the-inferencex-image) holds the simulator
of the same commit for the SGLang 0.5.21 of its base image, with
`docker/inferencex-sglang-simulator.patch`: the two places where the simulator expects
what SGLang 0.5.22 has and 0.5.21 has otherwise. The patch marks each file it changes on
its first line. After naming another commit, build that image too
(`python docker/build_image.py --tag <name> --runtime inferencex`): the build stops where
the patch no longer applies. Write the patch again from the files of the new commit, and
run a Fixed and an AgentX workload in the image with a server configuration whose
`backend_version` names 0.5.21.

## Update the AgentX Harness

The image installs the AgentX Harness from the commit of the fork
`Jeff010101/agentx-harness` that `HARNESS_COMMIT` of `docker/environment.py` names; the
[image page](../../../docker/README.md#the-agentx-harness-source) says what the build
takes of it. The build writes `src/aiperf/_build_info.py`, which names that commit:
`aiperf.__commit_sha__` reads it. SimOpus leaves
the fork as it is and changes the fetched source with
`docker/agentx-harness-benchmark-id.patch`: a workload configuration of one run names the
ID of that run with `benchmark_id`
([other configurations of the AgentX replay](../../examples/simulator/agentx-replay/README.md#other-configurations)).
The Simulator transport identifies each request by that run ID, its phase and its credit number.
The Harness is distributed under Apache-2.0: the installed Harness keeps its `LICENSE` and
`ATTRIBUTIONS.md`, and the patch marks each file SimOpus changes with a prominent comment
on its first line, `# Modified by SimOpus.`

`HARNESS_COMMIT` names the head of
[pull request 71](https://github.com/SemiAnalysisAI/agentx-harness/pull/71) of
`SemiAnalysisAI/agentx-harness`, which the fork was made from and which serves the commit
too: if the fork is removed, name that repository in `HARNESS` and in the `git fetch`
below. To install another commit of the fork, name it in `HARNESS_COMMIT`.

To change what SimOpus changes, edit a patched copy of the source and write the patch
again, from the repository root. Written again without an edit, the patch keeps its
bytes; a `git fetch` or a `git apply` that fails leaves it as it is:

```bash
harness=$(mktemp -d) \
  && commit=$(sed -n 's/^HARNESS_COMMIT = "\(.*\)"$/\1/p' docker/environment.py) \
  && git init -q --bare "$harness/git" \
  && git --git-dir "$harness/git" fetch -q --depth 1 https://github.com/Jeff010101/agentx-harness.git "$commit" \
  && git --git-dir "$harness/git" archive -o "$harness/src.tar" FETCH_HEAD src \
  && mkdir "$harness/a" "$harness/b" \
  && tar -x -f "$harness/src.tar" -C "$harness/a" \
  && tar -x -f "$harness/src.tar" -C "$harness/b" \
  && git -C "$harness/b" apply "$PWD/docker/agentx-harness-benchmark-id.patch"
# Edit and mark files under "$harness/b/src", then:
(cd "$harness" && LC_ALL=C diff -ru a b) \
  | sed -e '/^diff -ru /d' -e 's/^\(--- [^\t]*\)\t.*/\1/' -e 's/^\(+++ [^\t]*\)\t.*/\1/' -e 's/^ $//' \
  > "$harness/patch" \
  && test -s "$harness/patch" && mv "$harness/patch" docker/agentx-harness-benchmark-id.patch
```

[The InferenceX image](../../../docker/README.md#the-inferencex-image) applies
`docker/inferencex-agentx-harness.patch` after that patch: SGLang 0.5.21 reports the
details of a prompt only when the prompt reused cached tokens, and the Harness takes
their absence as no cached token. Its build stops where the patch no longer applies to
the source of another commit or to a changed first patch: write it again the same way,
with both `a` and `b` holding the first patch.

`docker/agentx-harness-requirements.txt` pins every package the Harness runs with. The
image build installs them without resolving dependencies and checks them with
`uv pip check`. The [dependency patch](../../../docker/agentx-harness-dependencies.patch)
updates the fetched `pyproject.toml` for the pinned aiohttp and Pillow releases.
When changing a pin, verify a fresh install and a real replay. If the Harness
changes its supported versions, update or remove the corresponding patch hunk.

## Compare retained workloads

Run the AgentX configurations, which the
[AgentX example](../../examples/simulator/agentx-replay/README.md#other-configurations)
lists, with `simopus simulator --run`, in the image, which needs Linux and Docker, or, on a host
without Docker, in the environment of the image that
[`docker/environment.py install`](../../../docker/README.md#the-same-environment-on-a-host)
installed, and compare the virtual metrics of each case with those of the same case
before the change. Use a fresh output directory and size the number of cases that run at
once for the memory and disk of the host
([requirements](../../user/sglang-simulator-setup.md#1-prepare-a-cpu-host)). Keep the
original client exports, the inputs and the logs of failed runs outside Git.

The AgentX study has nine configurations, each with the original seed, cache and branch
behavior over the complete 3,600-second virtual horizon. A C01 run of 360 seconds is a
quick check; it does not substitute for the full group.

The first AgentX run on a machine fills the Hugging Face and client caches of the cache
directory: it needs network access and the offline switches that `simopus simulator` sets
cleared
([first run](../../examples/simulator/agentx-replay/README.md#first-run-download-and-keep-the-caches));
later runs reuse the caches offline. Runs at the same time can share the cache directory:
`simopus simulator` keeps the mutable dataset files of a run in `mmap/` of its output
directory.

## Check authored workloads

Concurrency, offered rate and timestamp replay must use native Harness
configuration, generators and timers. Changing an authored configuration must
not require adding a case to package code.

Inspect `result/resolved-workload.json` for actual load settings, `server-args.json` and
`simulation.json` for the server inputs, and `run.json` for the commands. Preserve native exports rather than
recomputing their metrics in the CLI.

## Keep clocks and responsibilities separate

SGLang Simulator owns request/cache state, admission and virtual-clock progress.
Harness owns workload causality and client waits on that clock. The SDK supplies
costs through its public API; it does not schedule client requests.

The retained Fixed OFFLINE adapter owns its existing raw-token workload and
snapshot reductions. Its warmup/prefix/request waves cannot be replaced by a
streaming chat workload without changing the comparison. It shares server
bootstrap, readiness and process retirement with authored execution.

Virtual request latency and host elapsed time answer different questions.
Join AgentX comparisons by phase, trace, conversation and turn where available;
a dispatch ordinal can refer to a different request after a timing change.
Neither a successful build nor a CPU replay establishes new real-GPU accuracy.
