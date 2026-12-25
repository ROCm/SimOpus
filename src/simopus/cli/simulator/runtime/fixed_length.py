"""The fixed-length workload of ``simopus simulator --run``.

A workload file whose top-level key is ``fixed_length`` selects it::

    fixed_length:
      isl: 131584          # input tokens of every request
      osl: 1024            # output tokens of every request, at least 2
      concurrency: 4       # requests in flight
      prefix_len: 131072   # cached tokens of every formal request (default 0)
      waves: 10            # formal requests per unit of concurrency (default 10)
      seed: 0              # seed of the synthetic prompts (default 0)
      sampling_params: {temperature: 1.0, top_k: 1, top_p: 1.0}   # default: none

The workload sends token IDs drawn from the tokenizer of the server, without special
tokens, to ``/generate``. It drives the simulator's coordinator, so every request arrives
at a virtual time. It runs three phases with ``concurrency`` requests in flight; a request
starts when an earlier one finishes:

- warmup: 2 x concurrency requests of one prompt that no other phase uses;
- preparation, when ``prefix_len`` is not 0: one request per cached prefix, with one output
  token, for ``concurrency`` distinct prefixes;
- formal: waves x concurrency requests; request ``i`` reuses prefix ``i mod concurrency``.

It writes every request to ``request-timings.jsonl`` and the summary of each phase to
``result.json``; the formal phase holds the metrics of the run.
"""

from __future__ import annotations

import argparse
import asyncio
from array import array
import json
from pathlib import Path
import random
import statistics
import uuid

from simopus.utils.config_io import load_config_mapping

# Real seconds that one HTTP request or one coordinator round may take.
TIMEOUT = 1800
DEFAULTS = dict(prefix_len=0, waves=10, seed=0, sampling_params={})


def load(path: Path) -> dict | None:
    """The fixed-length workload of a workload file, or None for a Harness workload."""
    return parse(load_config_mapping(path, label="workload configuration"))


def parse(document: dict) -> dict | None:
    if "fixed_length" not in document:
        return None
    if set(document) != {"fixed_length"}:
        raise ValueError("a fixed_length workload file holds only fixed_length")
    if not isinstance(document["fixed_length"], dict):
        raise ValueError("fixed_length must be a mapping")
    workload = {**DEFAULTS, **document["fixed_length"]}
    unknown = sorted(workload.keys() - {"isl", "osl", "concurrency", *DEFAULTS})
    missing = sorted({"isl", "osl", "concurrency"} - workload.keys())
    if unknown or missing:
        raise ValueError(
            f"fixed_length: unknown fields {unknown}, missing fields {missing}"
        )
    if not (
        all(
            type(workload[key]) is int
            for key in ("isl", "osl", "concurrency", "waves", "prefix_len")
        )
        and workload["osl"] >= 2
        and workload["concurrency"] >= 1
        and workload["waves"] >= 1
        and 0 <= workload["prefix_len"] < workload["isl"]
    ):
        raise ValueError(
            "fixed_length needs osl >= 2, concurrency >= 1, waves >= 1 "
            "and 0 <= prefix_len < isl"
        )
    return workload


def synthetic_prompts(tokenizer_path, count, isl, seed, trust_remote_code):
    """``count`` prompts of ``isl`` token IDs drawn from the vocabulary of the tokenizer."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(tokenizer_path), local_files_only=True, trust_remote_code=trust_remote_code
    )
    special = set(tokenizer.all_special_ids)
    vocabulary = sorted(
        {int(value) for value in tokenizer.get_vocab().values()} - special
    )
    rng = random.Random(seed)
    return [array("I", rng.choices(vocabulary, k=isl)) for _ in range(count)]


def with_prefixes(prompts, prefix_len, concurrency):
    """Give formal prompt ``i`` the prefix of prompt ``i mod concurrency``.

    The last prompt, the warmup prompt, keeps its own tokens.
    """
    bank = [array("I", ids[:prefix_len]) for ids in prompts[:concurrency]]
    formal = [
        bank[i % concurrency] + ids[prefix_len:] for i, ids in enumerate(prompts[:-1])
    ]
    return formal + [prompts[-1]]


def summarize(rows, start_ns, end_ns, gpu_count):
    duration = (end_ns - start_ns) / 1e9
    tpots = [
        (row["last_token_ns"] - row["first_token_ns"])
        / 1e9
        / (row["completion_tokens"] - 1)
        for row in rows
    ]
    mean_tpot = statistics.fmean(tpots)
    inputs = sum(row["prompt_tokens"] for row in rows)
    outputs = sum(row["completion_tokens"] for row in rows)
    return {
        "completed_requests": len(rows),
        "failed_requests": 0,
        "measurement_start_ns": start_ns,
        "measurement_end_ns": end_ns,
        "duration_seconds": duration,
        "input_tokens": inputs,
        "output_tokens": outputs,
        "cached_tokens": sum(row["cached_tokens"] for row in rows),
        "mean_tpot_seconds": mean_tpot,
        "mean_interactivity_tokens_per_second_per_user": 1 / mean_tpot,
        "mean_ttft_seconds": statistics.fmean(
            (row["first_token_ns"] - row["arrival_ns"]) / 1e9 for row in rows
        ),
        "mean_e2el_seconds": statistics.fmean(
            (row["last_token_ns"] - row["arrival_ns"]) / 1e9 for row in rows
        ),
        "total_throughput_tokens_per_second": (inputs + outputs) / duration,
        "output_throughput_tokens_per_second": outputs / duration,
        "total_throughput_tokens_per_second_per_gpu": (inputs + outputs)
        / duration
        / gpu_count,
        "gpu_count": gpu_count,
    }


class Driver:
    """Send requests through the coordinator, which grants each round a virtual time."""

    def __init__(self, control, post, Ready, Submit, prompts, *, gpu_count, emit):
        self.control, self.post = control, post
        self.Ready, self.Submit = Ready, Submit
        self.prompts, self.gpu_count, self.emit = prompts, gpu_count, emit
        self.run_id = uuid.uuid4().hex
        self.round = self.now_ns = self.serial = 0
        self.pending = {}

    async def exchange(self, operations, finished=False):
        ready = self.Ready(self.run_id, self.round, operations, finished=finished)
        task = asyncio.create_task(self.control.request(ready))
        try:
            while not task.done():
                active = [
                    entry["task"]
                    for entry in self.pending.values()
                    if not entry["task"].done()
                ]
                done, _ = await asyncio.wait(
                    [task, *active], return_when=asyncio.FIRST_COMPLETED
                )
                for item in done:
                    item.result()  # an HTTP error ends the run
            grant = task.result()
            if grant.status == "ERROR":
                raise RuntimeError(f"the coordinator failed: {grant}")
            self.now_ns = grant.now_ns
            self.round += 1
            return grant
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def phase(self, name, concurrency, count, *, isl, osl, prompt_offset=0):
        start_ns = self.now_ns
        queued = 0
        rows = []
        while queued < count or self.pending:
            operations = []
            while queued < count and len(self.pending) < concurrency:
                index = (
                    len(self.prompts) - 1
                    if name == "warmup"
                    else prompt_offset + queued
                )
                rid = f"{self.run_id}.{self.serial:016x}"
                self.serial += 1
                task = asyncio.create_task(
                    self.post(rid, self.prompts[index][:isl], osl)
                )
                self.pending[rid] = {"task": task, "prompt_index": index}
                operations.append(self.Submit(rid))
                queued += 1
            grant = await self.exchange(operations)
            if grant.status != "CONTINUE":
                raise RuntimeError(f"the coordinator ended the run early: {grant}")
            for terminal in grant.terminals:
                if terminal.kind != "COMPLETED":
                    raise RuntimeError(f"a request did not complete: {terminal}")
                entry = self.pending.pop(terminal.rid)
                response = await entry["task"]
                row = dict(
                    response["meta_info"]["sglang_simulator"],
                    phase=name,
                    concurrency=concurrency,
                    prompt_index=entry["prompt_index"],
                )
                rows.append(row)
                self.emit(row)
        end_ns = max(row["terminal_ns"] for row in rows)
        if osl == 1:
            return dict(
                completed_requests=len(rows),
                measurement_start_ns=start_ns,
                measurement_end_ns=end_ns,
                duration_seconds=(end_ns - start_ns) / 1e9,
            )
        return summarize(rows, start_ns, end_ns, self.gpu_count)

    async def finish(self):
        grant = await self.exchange([], finished=True)
        if grant.status != "FINISHED":
            raise RuntimeError(f"the coordinator did not finish: {grant}")

    async def cancel(self):
        tasks = [entry["task"] for entry in self.pending.values()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self.pending.clear()


async def execute(workload, prompts, *, url, coordinator, gpu_count, output):
    import aiohttp
    from sglang_simulator.simulation.client import AsyncCoordinatorClient
    from sglang_simulator.simulation.coordinator import Ready, Submit

    concurrency, isl, osl = workload["concurrency"], workload["isl"], workload["osl"]
    prefix_len = workload["prefix_len"]
    connector = aiohttp.TCPConnector(limit=0, limit_per_host=0)
    with (output / "request-timings.jsonl").open("x", encoding="utf-8") as ledger:

        def emit(row):
            ledger.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
            ledger.flush()

        async with (
            aiohttp.ClientSession(
                connector=connector, timeout=aiohttp.ClientTimeout(total=TIMEOUT)
            ) as http,
            AsyncCoordinatorClient(coordinator, timeout_s=TIMEOUT) as control,
        ):

            async def post(rid, ids, output_tokens):
                sampling = dict(workload["sampling_params"])
                sampling.update(max_new_tokens=output_tokens, ignore_eos=True)
                payload = {
                    "rid": rid,
                    "input_ids": list(ids),
                    "stream": False,
                    "sampling_params": sampling,
                }
                async with http.post(url + "/generate", json=payload) as response:
                    response.raise_for_status()
                    return await response.json()

            driver = Driver(
                control, post, Ready, Submit, prompts, gpu_count=gpu_count, emit=emit
            )
            try:
                result = dict(
                    warmup=await driver.phase(
                        "warmup", concurrency, 2 * concurrency, isl=isl, osl=osl
                    ),
                    preparation=await driver.phase(
                        "prepare", concurrency, concurrency, isl=prefix_len, osl=1
                    )
                    if prefix_len
                    else None,
                )
                result["formal"] = await driver.phase(
                    "formal",
                    concurrency,
                    workload["waves"] * concurrency,
                    isl=isl,
                    osl=osl,
                )
                await driver.finish()
            finally:
                await driver.cancel()
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workload-config", type=Path, required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--coordinator", required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--gpu-count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    workload = load(args.workload_config)
    concurrency, prefix_len = workload["concurrency"], workload["prefix_len"]
    prompts = synthetic_prompts(
        args.tokenizer,
        workload["waves"] * concurrency + 1,
        workload["isl"],
        workload["seed"],
        args.trust_remote_code,
    )
    if prefix_len:
        prompts = with_prefixes(prompts, prefix_len, concurrency)
    args.output.mkdir(parents=True)
    result = asyncio.run(
        execute(
            workload,
            prompts,
            url=args.url,
            coordinator=args.coordinator,
            gpu_count=args.gpu_count,
            output=args.output,
        )
    )
    with (args.output / "result.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
