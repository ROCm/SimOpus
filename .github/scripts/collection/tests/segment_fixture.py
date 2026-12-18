"""Write synthetic DSpark segments for the plan of a part using the pinned SDK."""

import json
import sys
from pathlib import Path

from simopus.sdk import start_invocation
from simopus.sdk.collector.adapters.deepseek_v41_dspark import segment_point
from simopus.sdk.perfdb import dspark, store
from simopus.sdk.perfdb.schema import DsparkSegmentDecode, DsparkSegmentPrefill


def populate(seed, plan_file, image=None):
    directory = Path.cwd()
    if seed is not None:
        with (directory / "perfdb.sqlite").open("xb") as output:
            output.write(seed.read_bytes())
    plan = json.loads(plan_file.read_bytes())
    [work] = plan["runs"]
    [task] = work["plan"]["tasks"]
    invocation = start_invocation(directory, ["cpu-fixture"], plan=plan, image=image)
    run = store.start_run(
        plan["platform"]["gpu"], model=work["model"], invocation_id=invocation
    )
    stack = {k: "cpu-fixture" for k in store.STACK_FIELDS}
    stack.update(
        framework=plan["platform"]["framework"],
        framework_build=plan["platform"]["framework_build"],
    )
    store.set_run_stack(run, stack)
    rows = []
    points = {}
    for shape in task["shapes"]:
        point = segment_point(shape)
        key = json.dumps(point, sort_keys=True)
        size = shape["batch_size"]
        budget = point["sampling_params"]["max_new_tokens"]
        if shape["phase"] == "prefill":
            row = DsparkSegmentPrefill
            extra = {}
        else:
            row = DsparkSegmentDecode
            extra = dict(
                target_seq_len_upper_bound=shape["prefix_len"]
                + budget
                + dspark.RUNTIME["verify_width"],
                buffer_capacity=64,
                buffer_device_matches=1,
                capture_size=size,
                target_attention_variant=shape["target_attention_variant"],
                verify_plan_cpu_max_seq_len=None,
            )
        rows.append(
            row(
                run_id=run,
                point=points.setdefault(key, len(points)),
                model_path=work["model"],
                tp_size=shape["tp_size"],
                segment_kind=shape["segment_kind"],
                latency_ms=1.0,
                requests=[[shape["prefix_len"], shape["num_tokens"] // size, budget]]
                * size,
                request_pool_capacity=64,
                sampler_capacity=64,
                padding_disabled=0,
                has_cpu_seq_lens=0,
                acceptance_law=dspark.GOLDEN_LAW,
                supports_source_work=0,
                capture_sizes=list(range(1, 65)),
                **extra,
            )
        )
    store.insert(rows)
    store.finish_run(run)
    return dict(
        status="collection_complete",
        invocation_id=invocation,
        runs=[dict(run_id=run, status="completed")],
    )


if __name__ == "__main__":
    if sys.argv[1] == "--prepared":
        # The production worker already copied the seed into a private attempt.
        print(json.dumps(populate(None, Path(sys.argv[2]), sys.argv[3])))
    else:
        populate(*map(Path, sys.argv[1:]))
