#!/usr/bin/env python3
"""Write the collect job of the DeepSeek V4.1 Flash family grid.

    deepseek_v41_flash.py CHECKPOINT > deepseek-v41-flash.yaml

The work SimOpus plans for the family of the model is no product of axes: it
follows from the scan points of the family. This writes those points as the
entries of one collect job, each entry a product that holds family points
only: the speculative worker segments at TP2 and at TP4.

A job has one set of Engine arguments, so both sizes are measured with it:
that of TP2 in `docs/developer/runbooks/dashboard-collections.md`, with an FP8
KV cache. A job cannot name the attention variant of a decode step either: the
decode points for which the family forces one are left out, and the script
says how many on standard error.

CHECKPOINT is where the collecting machine shows the weights.
"""

import sys
from collections import defaultdict

import yaml
from simopus.sdk.estimator.models.umd.scan_grids import get_worker_scan_points

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
FAMILY = "DEEPSEEKV41"
SIZES = (2, 4)
ENGINE = {
    "chunked_prefill_size": 16384,
    "kv_cache_dtype": "fp8_e4m3",
    "max_running_requests": 64,
    "mem_fraction_static": 0.8,
    "swa_prefix_tails": 2048,
}
# Seconds one pass over the run points of an Engine may take.
PASS_SECONDS = 43200
HEAD = """\
# Written by deepseek_v41_flash.py, which says what this job holds. Change the
# script and write the job again.
"""


def products(table):
    """Group ``{row: {column: values}}`` into products of rows, columns and values.

    Columns of a row that hold the same values go together, and so do the rows
    that then name the same columns and values.

    Example:
        ``products({0: {1: {16, 32}, 2: {16, 32}}, 4096: {1: {16, 32}, 2: {16, 32}}})``
        -> ``[((0, 4096), (1, 2), (16, 32))]``
    """
    groups = defaultdict(list)
    for row, columns in table.items():
        shared = defaultdict(list)
        for column, values in columns.items():
            shared[tuple(sorted(values))].append(column)
        for values, found in shared.items():
            groups[tuple(sorted(found)), values].append(row)
    found = [
        (tuple(sorted(rows)), columns, values)
        for (columns, values), rows in groups.items()
    ]
    return sorted(found)


def grids():
    """Return the grid of every entry by name, and the decode points left out."""
    entries, forced = {}, 0
    for size in SIZES:
        prefill = defaultdict(lambda: defaultdict(set))
        for point in get_worker_scan_points(FAMILY, "prefill"):
            if point["tp"] == size:
                prefill[point["P"]][point["B"]].add(point["E"])
        for number, (prefixes, batches, extends) in enumerate(products(prefill)):
            entries[f"tp{size}-prefill-{number:02d}"] = {
                "tp_size": [size],
                "batch_size": list(batches),
                "prefill_prefix_len": list(prefixes),
                "prefill_extend_len": list(extends),
            }
        decode = defaultdict(lambda: defaultdict(set))
        for point in get_worker_scan_points(FAMILY, "decode"):
            if point["tp"] != size:
                continue
            if "target_attention_variant" in point:
                forced += 1
                continue
            # A decode step has one length: the product is of tokens and batches.
            decode[point["G"]][point["B"]].add(0)
        for number, (tokens, batches, _) in enumerate(products(decode)):
            entries[f"tp{size}-decode-{number:02d}"] = {
                "tp_size": [size],
                "batch_size": list(batches),
                "decode_prefix_len": list(tokens),
            }
    return entries, forced


def job(checkpoint):
    """Return the text of the job and the number of decode points it leaves out."""
    entries, forced = grids()
    collect = {
        name: {"model": MODEL, "collections": ["dspark_segments"], "grid": grid}
        for name, grid in entries.items()
    }
    # One entry names the directory of the model for all of them.
    next(iter(collect.values()))["checkpoint"] = checkpoint
    document = {
        "schema_version": 3,
        "description": "DeepSeek V4.1 Flash worker segments of the family grid, "
        "at TP2 and TP4",
        "timeout": PASS_SECONDS,
        "engine_arguments": dict(ENGINE),
        "collect": collect,
    }
    text = yaml.safe_dump(document, sort_keys=False, default_flow_style=None, width=160)
    return HEAD + text, forced


if __name__ == "__main__":
    (given,) = sys.argv[1:]
    written, left = job(given)
    sys.stdout.write(written)
    print(
        f"decode points with a forced attention variant left out: {left}",
        file=sys.stderr,
    )
