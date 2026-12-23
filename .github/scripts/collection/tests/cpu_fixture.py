"""Test-only hardware substitutes for the pinned CLI and its child processes.

The test copies this file to a temporary Python startup directory. The real
CLI owns planning, invocation, workers, reductions, SQLite writes and output.
No fixture is copied into a prepared bundle.
"""

import os
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace


def install():
    from simopus.cli.collector.jobs import workflow
    from simopus.sdk.collector.assessment.contracts import NodeDevice, NodeResources
    from simopus.sdk.collector.execution import host, version
    from simopus.sdk.collector.records import Fact, Records, Sample
    from simopus.sdk.collector.tasks.base import RunningTask
    from simopus.sdk.collector.tasks.simple import SimpleTask

    if Path(__file__).parent != Path(os.environ["SIMOPUS_PERFDB_DIR"]):
        raise RuntimeError("CPU fixture requires a private test attempt")
    timing = os.environ["SIMOPUS_COLLECTION_TEST_SAMPLE_MS"]
    framework = os.environ["SIMOPUS_COLLECTION_TEST_FRAMEWORK"]
    devices = os.getenv("SIMOPUS_COLLECTION_TEST_DEVICES")
    node = NodeResources(
        devices=(NodeDevice("AMD Instinct MI355X", 1 << 38, 1 << 38),)
        * int(devices or 1),
        framework_version=framework,
        hip_version="fixture",
    )
    workflow.observe_collection_node = lambda: node
    workflow.assess_collection = partial(workflow.assess_collection, node=node)
    workflow.collect_runs = partial(
        workflow.collect_runs,
        command_runner=lambda command: (1, "CPU fixture, hardware probe disabled"),
    )
    version.require_framework_runtime_version = lambda *_: framework
    host.observed_operator_libs = lambda *_: {
        name: "cpu-fixture" for name in host.OPERATOR_LIBRARIES
    }
    sys.modules["torch"] = SimpleNamespace(
        cuda=SimpleNamespace(set_device=lambda _: None)
    )

    class Samples(RunningTask):
        def __init__(self, context):
            self.collection = context.collection

        def execute(self, point, pass_):
            if devices:
                [region] = self.collection.regions
                label = region.name
            else:
                label = {"gemm": "kernel", "server_prompt": "prompts"}[point.op]
            if timing == "partial" and point.inputs["m"] == 128:
                return Records(facts=[Fact("unsupported", True, point.index)])
            duration = 1 if timing == "partial" else int(timing)
            [schedule] = self.collection.passes_for(point)
            return Records(
                samples=[
                    Sample(
                        point.index,
                        pass_.label,
                        i,
                        0,
                        label,
                        "stub",
                        duration * 1_000_000,
                    )
                    for i in range(schedule.rounds)
                ]
            )

    SimpleTask.start = lambda self, context: Samples(context)
    if devices:
        from simopus.sdk.collector.tasks.torchrun import TorchrunTask

        TorchrunTask.start = SimpleTask.start


if __name__ == "sitecustomize":
    try:
        install()
    except Exception as exc:
        # Python would otherwise continue after a startup hook import error.
        raise SystemExit("could not install the isolated CPU fixture") from exc
