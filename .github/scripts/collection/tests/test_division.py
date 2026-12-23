"""The division of a job into tasks, asked of the bundle's planner with made-up work.

A job is divided by the GPUs its work needs. The work of eight GPUs and that of
one is a task each. The work of four GPUs becomes two tasks and that of two
becomes four, of nearly equal work, unless it is expected to end within ten
minutes. A job is ten tasks at most.
"""

import json
import os
from pathlib import Path

import pytest
from conftest import prepare
from test_upstream import run_helper

source = os.getenv("SIMOPUS_COLLECTION_SOURCE")
pytestmark = pytest.mark.skipif(
    not source, reason="set SIMOPUS_COLLECTION_SOURCE to an isolated clean checkout"
)

# Divide work that only states what the planner reads of it: the GPUs of a
# start, the kind of its task and the inputs of its run points.
DIVIDE = """
import json, sys
from dataclasses import dataclass

bundle, works, changes = sys.argv[1:]
sys.path.insert(0, bundle)
import planner

@dataclass
class Point:
    index: int
    inputs: dict

@dataclass
class Task:
    kind: str
    gpus: int

    def devices(self, point, options):
        return self.gpus

    def starts(self, points):
        return [points]

@dataclass
class Collection:
    name: str
    task: Task

@dataclass
class Unit:
    label: str
    collection: Collection
    points: list

@dataclass
class Config:
    options: dict

@dataclass
class Plan:
    launch: dict

for name, value in json.loads(changes).items():
    setattr(planner, name, value)
units = [
    Unit(
        f"work/{number}",
        Collection(f"work{number}", Task(kind, gpus)),
        [Point(index, inputs) for index, inputs in enumerate(points)],
    )
    for number, (gpus, kind, points) in enumerate(json.loads(works))
]
plan, routed = Plan({"parallel_workers": 1}), [(Config({}), units)]
tasks = planner.divide(plan, routed, planner.launches(routed))
print(json.dumps([
    [gpus, share, round(seconds), [[unit.label, len(points)] for _, unit, points in held]]
    for gpus, share, seconds, held in tasks
]))
"""
# A run point of 300 seconds and a start that takes none: work in lumps.
LUMPS = {"OTHER": [0, 300]}


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("division") / "bundle"
    prepare(Path(source), root, config=Path(__file__).with_name("gemm.yaml"))
    return root


@pytest.fixture
def divide(bundle, tmp_path):
    def divided(*works, **changes):
        """Each work is its GPUs, the kind of its task and its run points."""
        listed = [
            (gpus, kind, [{}] * points if type(points) is int else points)
            for gpus, kind, points in works
        ]
        made = run_helper(
            bundle,
            tmp_path,
            "-c",
            DIVIDE,
            bundle,
            json.dumps(listed),
            json.dumps(changes),
        )
        assert made.returncode == 0, made.stderr
        return [tuple(task) for task in json.loads(made.stdout)]

    return divided


def shares(tasks, gpus):
    """Return the run points of the tasks of one GPU count, in their order."""
    return [
        sum(points for _, points in held) for size, _, _, held in tasks if size == gpus
    ]


def test_work_is_one_task_for_each_number_of_gpus_most_first(divide):
    tasks = divide(
        (1, "simple", 5),
        (8, "engine", 3),
        (2, "torchrun", 4),
        (1, "simple", 2),
        (4, "torchrun", 3),
    )
    # A start of an Engine takes 330 seconds and a run point 12, another start
    # 30 and a run point 1. The two works of one GPU are one task of two starts.
    assert tasks == [
        (8, [1, 1], 366, [["work/1", 3]]),
        (4, [1, 1], 33, [["work/4", 3]]),
        (2, [1, 1], 34, [["work/2", 4]]),
        (1, [1, 1], 67, [["work/0", 5], ["work/3", 2]]),
    ]


def test_work_of_eight_gpus_and_of_one_is_never_divided(divide):
    tasks = divide((8, "engine", 500), (1, "engine", 500), (3, "engine", 500))
    assert [(gpus, share) for gpus, share, _, _ in tasks] == [
        (8, [1, 1]),
        (3, [1, 1]),
        (1, [1, 1]),
    ]
    assert {seconds for _, _, seconds, _ in tasks} == {330 + 500 * 12}


@pytest.mark.parametrize("gpus", [4, 2])
def test_work_expected_to_end_within_ten_minutes_stays_one_task(divide, gpus):
    # 330 seconds to start and 22 run points of 12: 594 seconds.
    assert divide((gpus, "engine", 22)) == [(gpus, [1, 1], 594, [["work/0", 22]])]
    # One run point more is 606 seconds, and the work is divided.
    assert len(divide((gpus, "engine", 23))) == {4: 2, 2: 4}[gpus]


def test_four_gpus_become_two_tasks_and_two_gpus_four_of_equal_work(divide):
    tasks = divide((4, "engine", 100), (2, "engine", 100))
    assert tasks == [
        (4, [1, 2], 930, [["work/0", 50]]),
        (4, [2, 2], 930, [["work/0", 50]]),
        (2, [1, 4], 630, [["work/1", 25]]),
        (2, [2, 4], 630, [["work/1", 25]]),
        (2, [3, 4], 630, [["work/1", 25]]),
        (2, [4, 4], 630, [["work/1", 25]]),
    ]


def test_a_task_takes_the_run_points_that_follow_those_of_the_task_before(divide):
    # Two starts of four GPUs: the second task begins within the first start.
    tasks = divide((4, "engine", 30), (4, "engine", 70))
    assert [held for _, _, _, held in tasks] == [
        [["work/0", 30], ["work/1", 6]],
        [["work/1", 64]],
    ]
    # The first task starts twice and the second once, which their work evens out.
    assert [seconds for _, _, seconds, _ in tasks] == [
        2 * 330 + 36 * 12,
        330 + 64 * 12,
    ]


def test_tasks_of_longer_prefixes_hold_fewer_run_points(divide):
    """An Engine prefills what its requests have not cached: 40000 tokens a second."""
    points = [
        {"batch_size": 8, "prefix_len": prefix}
        for prefix in (0, 100000, 200000, 400000, 800000)
        for _ in range(40)
    ]
    tasks = divide((2, "engine", points))
    assert shares(tasks, 2) == [55, 53, 50, 42]
    # Each task prefills the longest prefix of its own run points for 8 requests.
    assert [seconds for _, _, seconds, _ in tasks] == [
        330 + 55 * 12 + 8 * 100000 // 40000,
        330 + 53 * 12 + 8 * 200000 // 40000,
        330 + 50 * 12 + 8 * 400000 // 40000,
        330 + 42 * 12 + 8 * 800000 // 40000,
    ]


@pytest.mark.parametrize(
    "gpus,lumps,found",
    [
        # Three lumps are no two equal tasks: three tasks.
        (4, 3, [1, 1, 1]),
        (4, 4, [2, 2]),
        # Neither two nor three tasks of five lumps are equal: the nearest.
        (4, 5, [3, 2]),
        (4, 6, [3, 3]),
        # Five, six and seven lumps are no four equal tasks.
        (2, 5, [1, 1, 1, 1, 1]),
        (2, 6, [1, 1, 1, 1, 1, 1]),
        (2, 7, [1, 1, 1, 1, 1, 1, 1]),
        (2, 8, [2, 2, 2, 2]),
        # No number of tasks divides nine lumps equally: four, the nearest.
        (2, 9, [2, 2, 2, 3]),
        # Fewer run points than tasks: the work stays whole.
        (2, 3, [3]),
        (4, 1, [1]),
    ],
)
def test_work_that_is_not_divided_equally_becomes_the_next_number_of_tasks(
    divide, gpus, lumps, found
):
    assert shares(divide((gpus, "simple", lumps), **LUMPS), gpus) == found


def test_a_job_is_ten_tasks_at_most(divide):
    # Three tasks of four GPUs and seven of two would be twelve with the others.
    works = [(8, "simple", 1), (4, "simple", 3), (2, "simple", 7), (1, "simple", 1)]
    tasks = divide(*works, **LUMPS)
    assert len(tasks) == 9
    # Work of more GPUs is divided first. Two GPUs keep the four tasks left.
    assert shares(tasks, 4) == [1, 1, 1] and shares(tasks, 2) == [2, 2, 2, 1]
    # With a task for each of seven GPU counts, three more are left: four GPUs
    # take one of them, and no number of tasks for two GPUs fits the other two.
    counts = [(gpus, "simple", 4) for gpus in (8, 6, 5, 4, 3, 2, 1)]
    tasks = divide(*counts, **LUMPS)
    assert len(tasks) == 8
    assert shares(tasks, 4) == [2, 2] and shares(tasks, 2) == [4]
