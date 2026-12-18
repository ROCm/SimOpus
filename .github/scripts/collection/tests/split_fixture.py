"""Test-only CPU substitutes for the Collections that launch splitting separates.

The test copies this file as the Python startup hook of the collector, with
cpu_fixture.py beside it. That fixture supplies one device and the versions.
This one shows as many devices as the test names, lets a stub sample carry the
region of whichever Collection is collected, and stands in for a rank group.
The real CLI still reads the plan, assesses it and decides what one start is.
"""

import os
from dataclasses import replace
from functools import partial


def install():
    import cpu_fixture

    cpu_fixture.install()
    from simopus.cli.collector.jobs import workflow
    from simopus.sdk.collector.records import Records, Sample
    from simopus.sdk.collector.tasks.base import RunningTask
    from simopus.sdk.collector.tasks.simple import SimpleTask
    from simopus.sdk.collector.tasks.torchrun import TorchrunTask

    node = workflow.observe_collection_node()
    node = replace(
        node, devices=node.devices * int(os.environ["SIMOPUS_COLLECTION_TEST_DEVICES"])
    )
    workflow.observe_collection_node = lambda: node
    # cpu_fixture bound its one device to the assessment.
    workflow.assess_collection = partial(workflow.assess_collection.func, node=node)
    duration = int(os.environ["SIMOPUS_COLLECTION_TEST_SAMPLE_MS"]) * 1_000_000

    class Samples(RunningTask):
        def __init__(self, context):
            self.collection = context.collection

        def execute(self, point, pass_):
            [schedule] = self.collection.passes_for(point)
            [region] = self.collection.regions
            return Records(
                samples=[
                    Sample(
                        point.index, pass_.label, i, 0, region.name, "stub", duration
                    )
                    for i in range(schedule.rounds)
                ]
            )

    SimpleTask.start = TorchrunTask.start = lambda self, context: Samples(context)


if __name__ == "sitecustomize":
    try:
        install()
    except Exception as exc:
        # Python would otherwise continue after a startup hook import error.
        raise SystemExit("could not install the isolated CPU fixture") from exc
