"""Store the DSpark segment statistics of recorded forwards in a fixture PerfDB."""

import sqlite3
from contextlib import closing
from types import SimpleNamespace

import pytest

from simopus.sdk import open_runs
from simopus.sdk.collector.adapters.base import Pass
from simopus.sdk.collector.adapters.deepseek_v41_dspark import (
    MEASURED_PASS,
    OP,
    reduce_dspark_segments,
)
from simopus.sdk.collector.records import Fact, Records, RunPoint, Sample
from simopus.sdk.collector.reduce import Collected
from simopus.sdk.perfdb import dspark, store
from simopus.sdk.perfdb.dspark_segment import KINDS
from simopus.sdk.perfdb.engine import use_database
from simopus.sdk.perfdb.schema.ddl import initial_data_sql, schema_sql


@pytest.mark.parametrize(
    ("timings", "whole", "expected", "warning"),
    [
        ((1, 2, 4), (4, 8, 16), 2, "scatters by 150.0%"),
        ((1, 1, 1), (8, 8, 8), 1, "whole-call median by 50.0%"),
        ((0, 0, 0), (0, 0, 0), 0, None),
    ],
)
def test_dspark_persists_measured_segments(
    tmp_path, caplog, timings, whole, expected, warning
):
    path = tmp_path / "perfdb.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.executescript(schema_sql())
        db.executescript(initial_data_sql())

    kinds = KINDS["prefill"]
    point = RunPoint(0, OP, {"prefix_len": 0, "extend_len": 256})
    skipped = RunPoint(1, OP, {"prefix_len": 0, "extend_len": 16384})
    collection = SimpleNamespace(
        passes_for=lambda point: (Pass(MEASURED_PASS, repetitions=3),)
    )
    engine = dict(
        tp_size=2,
        graphs=[
            dict(
                draft=draft,
                keys=[
                    dspark.graph_key(1, variant)
                    for variant in ((None,) if draft else dspark.TARGET_VARIANTS)
                ],
                capture_batches=[1],
                request_pool_size=64,
                padding_disabled=False,
            )
            for draft in (True, False)
        ],
        sampler_capacity=64,
        needs_cpu_seq_lens=False,
        acceptance_law=dspark.GOLDEN_LAW,
        sglang_version="0.5.22",
        server_arguments={},
        helpers_loaded={},
    )
    records = Records()
    for rank in range(2):
        records.facts.append(Fact("engine", engine, rank=rank))
        records.facts.append(
            Fact("not_run", {"kv_tokens": 16384, "engine_kv_tokens": 8192}, 1, rank)
        )
        for repetition, (segment_ms, whole_ms) in enumerate(zip(timings, whole)):
            records.facts.extend(
                [
                    Fact("step", {"forward_ids": [repetition]}, 0, rank),
                    Fact(
                        "work",
                        dict(
                            forward_ct=repetition,
                            phase="prefill",
                            requests=[dict(prefix_len=0, extend_len=256)],
                            sampling=[
                                dspark.segments_sampling("prefill")
                                | {"max_new_tokens": 1024}
                            ],
                        ),
                        0,
                        rank,
                    ),
                ]
            )
            for kind, ms in [
                *((kind, segment_ms) for kind in kinds),
                ("forward", whole_ms),
            ]:
                records.samples.append(
                    Sample(
                        0,
                        MEASURED_PASS,
                        repetition,
                        rank,
                        kind,
                        "perf_counter",
                        ms * 1_000_000,
                    )
                )
    with use_database(path, writable=True):
        run_id = store.start_run("mi355x", model=dspark.MODEL)
        stack = dict.fromkeys(store.STACK_FIELDS, "fixture")
        store.set_run_stack(
            run_id, stack | {"framework": "sglang", "framework_build": "0.5.22"}
        )
        reduction = reduce_dspark_segments(
            Collected(
                collection,
                (point, skipped),
                records,
                "mi355x",
                "sglang",
                run_id=run_id,
                model=dspark.MODEL,
            )
        )
        assert store.insert(reduction.rows) == len(kinds)
        store.finish_run(run_id)

    rows = dspark.read_table(open_runs([run_id], perfdb_dir=tmp_path))
    assert {query.segment_kind: latency for _, query, latency in rows} == dict.fromkeys(
        kinds, expected
    )
    assert {query.to_shape()["num_tokens"] for _, query, _ in rows} == {256}
    if warning is not None:
        assert warning in caplog.text
