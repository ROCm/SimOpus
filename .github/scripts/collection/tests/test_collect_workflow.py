"""The collection workflows: what GitHub runs, re-runs and saves.

The workflows cannot run here. These tests read them as text, and run their
shell steps against stand-ins for `python3` and for the Daemon's client.
"""

import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

WORKFLOW = Path(".github/workflows/collect.yml")
DASHBOARD = WORKFLOW.with_name("collect-dashboard.yml")
# Standalone workflows outside Collect Dashboard and their job files.
JOBS = Path(".github/config/collector")
CALLERS = {
    WORKFLOW.with_name("collect-gemm.yml"): JOBS / "gemm.yaml",
}
# Each input that only a Collection Daemon reads, and the variable that carries it.
HINTS = {
    "site": "SIMOPUS_COLLECTION_SITE",
    "gpu": "SIMOPUS_COLLECTION_GPU",
    "framework": "SIMOPUS_COLLECTION_FRAMEWORK",
    "image": "SIMOPUS_COLLECTION_IMAGE",
    "cpus": "SIMOPUS_COLLECTION_CPUS",
    "mem": "SIMOPUS_COLLECTION_MEM",
    "minutes": "SIMOPUS_COLLECTION_MINUTES",
    "retries": "SIMOPUS_COLLECTION_RETRIES",
}
INPUTS = ("config", "plan", "runner", *HINTS)
# What tells apart the collections of one run, in the order the workflow hashes it.
IDENTITY = (
    "SIMOPUS_COLLECTION_IN_CONFIG",
    "SIMOPUS_COLLECTION_IN_PLAN",
    "SIMOPUS_COLLECTION_IN_RUNNER",
    *HINTS.values(),
)
# What a runner sets by itself, as far as the scripts read it.
RUNNER = {
    "GITHUB_WORKSPACE",
    "GITHUB_OUTPUT",
    "GITHUB_STEP_SUMMARY",
    "GITHUB_RUN_ID",
    "GITHUB_RUN_ATTEMPT",
    "RUNNER_TEMP",
    "PYTHONPATH",
    "SIMOPUS_COLLECTION_SOCKET",
}
# Records each call with its search path, then answers as the test asks.
PYTHON = """#!/bin/sh
{ printf '%s\\0' "$PYTHONPATH" "$@"; echo; } >> "$CALLS"
case " $* " in
    *"/seed.py "*) mkdir -p "$(dirname "$2")" && echo empty > "$2" ;;
    *" --list "*) echo "run_id  status" ;;
esac
case " $* " in *" collector "*) exit "${EXIT:-0}" ;; esac
"""
CLIENT = """#!/bin/sh
{ printf '%s\\0' "$@"; echo; } >> "$CALLS"
exit "${EXIT:-0}"
"""
runs_shell = pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("bash"),
    reason="the shell steps are written for the Linux runners",
)


def mapping(block, indent):
    """Split block-style YAML into the keys written at one indentation."""
    out, key = {}, None
    for line in block.splitlines():
        if line.startswith(" " * indent + "#"):
            continue  # A comment between two keys belongs to neither.
        match = re.fullmatch(rf" {{{indent}}}([\w-]+):(?: (.*))?", line)
        if match:
            key = match[1]
            out[key] = [match[2] or ""]
        elif key:
            out[key].append(line)
    return {key: "\n".join(lines) for key, lines in out.items()}


def script(step):
    """The commands of a step as the runner would write them to a file."""
    style, _, body = step["run"].partition("\n")
    assert style == "|"
    lines = []
    for line in body.splitlines():
        if line.strip() and not line.startswith(" " * 10):
            break  # A comment between two steps is not part of the script.
        lines.append(line[10:])
    return "\n".join(lines).rstrip() + "\n"


class Workflow:
    """One workflow file, read as text."""

    def __init__(self, path):
        self.text = path.read_text()
        header, _, body = self.text.partition("\njobs:\n")
        self.header, self.body = header, body
        self.top = mapping(header, 0)
        self.jobs = {name: mapping(job, 4) for name, job in mapping(body, 2).items()}

    def steps(self, job, runs=False):
        """The steps of a job, each as a mapping of its keys."""
        chunks = re.split(r"\n      - ", self.jobs[job]["steps"])[1:]
        found = [mapping(" " * 8 + chunk, 8) for chunk in chunks]
        return [step for step in found if "run" in step] if runs else found

    def declared(self, job, step):
        """What the workflow puts in a step's environment. Expressions are left empty."""
        found = {}
        blocks = (self.top.get("env", ""), self.jobs[job].get("env", ""))
        for block in (*blocks, step.get("env", "")):
            for key, value in re.findall(r"^ +([A-Z][A-Z0-9_]*): (.*)$", block, re.M):
                found[key] = "" if "${{" in value else value.strip("'")
        return found

    def inputs(self, trigger):
        return mapping(mapping(mapping(self.top["on"], 2)[trigger], 4)["inputs"], 6)


COLLECT = Workflow(WORKFLOW)


@pytest.fixture
def run(tmp_path):
    """Run one shell step as a runner does, with the stand-ins on the path."""
    for folder in ("bin", "work", "temp"):
        (tmp_path / folder).mkdir()
    for name, body in (("python3", PYTHON), ("collection-daemon", CLIENT)):
        (tmp_path / "bin" / name).write_text(body)
        (tmp_path / "bin" / name).chmod(0o700)

    def run(workflow, job, number, **given):
        step = workflow.steps(job, runs=True)[number]
        for name in ("output", "summary", "calls"):
            (tmp_path / name).write_text("")
        (tmp_path / "step.sh").write_text(script(step))
        done = subprocess.run(
            ["bash", "--noprofile", "--norc", "-eo", "pipefail", tmp_path / "step.sh"],
            cwd=tmp_path / "work",
            env={
                "PATH": f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}",
                "LANG": "en_US.UTF-8",
                "GITHUB_WORKSPACE": str(tmp_path / "work"),
                "GITHUB_OUTPUT": str(tmp_path / "output"),
                "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
                "RUNNER_TEMP": str(tmp_path / "temp"),
                "GITHUB_RUN_ID": "123",
                "GITHUB_RUN_ATTEMPT": "1",
                "CALLS": str(tmp_path / "calls"),
                **workflow.declared(job, step),
                **given,
            },
            capture_output=True,
            text=True,
        )
        calls = (tmp_path / "calls").read_text().split("\0\n")[:-1]
        done.calls = [call.split("\0") for call in calls]
        done.output = dict(
            line.split("=", 1)
            for line in (tmp_path / "output").read_text().splitlines()
        )
        done.summary = (tmp_path / "summary").read_text()
        return done

    run.root = tmp_path
    return run


# -- the Collect workflow --------------------------------------------------


def test_collect_workflow_takes_the_same_inputs_from_callers_and_the_form():
    assert set(mapping(COLLECT.top["on"], 2)) == {"workflow_call", "workflow_dispatch"}
    call, form = COLLECT.inputs("workflow_call"), COLLECT.inputs("workflow_dispatch")
    assert call == form and tuple(call) == INPUTS
    # A dispatch form takes at most 25 inputs.
    assert len(INPUTS) <= 25
    for key, value in call.items():
        keys = mapping(value, 8)
        # Every input can be left out. The first step decides what is missing.
        assert set(keys) == {"description", "type"} | ({"default"} & set(keys))
        assert keys["type"] == "string" and ("default" in keys) == (key == "runner")
        # A reader can tell which inputs a runner without a Daemon ignores.
        assert keys["description"].startswith("With a Collection Daemon, ") == (
            key in HINTS
        )
    assert mapping(call["runner"], 8)["default"] == "collection-wait"
    for key in ("node", "partition", "reservation", "request", "profile"):
        assert f"      {key}:" not in COLLECT.header


def test_collect_workflow_delegates_placement_to_the_command():
    assert list(COLLECT.jobs) == ["collect"]
    job = COLLECT.jobs["collect"]
    # Any runner with the label collects, whatever serves it.
    assert job["runs-on"] == "${{ inputs.runner || 'collection-wait' }}"
    assert {"if", "needs", "container", "services"}.isdisjoint(job)
    # The Daemon's client is the command's business, never the workflow's.
    code = "".join(map(script, COLLECT.steps("collect", runs=True)))
    assert "collection-daemon" not in code
    assert "--init" not in code
    assert re.findall(r"python3 -m simopus (\S+ \S+)", code) == [
        "collector --run",
        "perfdb --list",
    ]
    collect = COLLECT.steps("collect")[2]
    assert collect["name"] == "Collect"
    for key, variable in HINTS.items():
        assert f"\n      {variable}: ${{{{ inputs.{key} }}}}" in job["env"]
    assert set(re.findall(r"inputs\.(\w+)", COLLECT.body)) == set(INPUTS)


def test_collect_workflow_ends_its_wait_before_the_job_limit():
    job = COLLECT.jobs["collect"]
    # Five days is the most a job may run on a self-hosted runner.
    limit = int(job["timeout-minutes"])
    assert limit == 5 * 1440
    collect = COLLECT.steps("collect")[2]
    patience = int(
        COLLECT.declared("collect", collect)["SIMOPUS_COLLECTION_WAIT_SECONDS"]
    )
    assert 600 <= limit * 60 - patience <= 3600
    # A step limit would stop a collection after six hours.
    assert COLLECT.text.count("timeout-minutes:") == 1


def test_collect_workflow_keeps_values_out_of_scripts_and_pins_actions():
    assert COLLECT.top["permissions"] == "\n  contents: read"
    assert COLLECT.top["defaults"] == "\n  run:\n    shell: bash"
    for word in ("permissions:", "shell:"):
        assert COLLECT.text.count(word) == 1
    for word in ("secrets", "concurrency", "continue-on-error", "always()"):
        assert word not in COLLECT.text
    scripts = COLLECT.steps("collect", runs=True)
    assert len(scripts) == COLLECT.text.count(" run: ") == 3
    for step in scripts:
        commands = script(step)
        # An input is data. It reaches a script only through the environment.
        assert "${{" not in commands
        read = set(re.findall(r"\$\{?([A-Z][A-Z0-9_]*)", commands))
        assert read <= COLLECT.declared("collect", step).keys() | RUNNER
        assert commands.startswith("set -euo pipefail\n")
    uses = re.findall(r"\n +(?:- )?uses: (.*)", COLLECT.text)
    assert len(uses) == COLLECT.text.count("uses:") == 2
    for action in uses:
        assert re.fullmatch(r"actions/[\w-]+@[0-9a-f]{40} # v\d+\.\d+\.\d+", action)
    check, checkout, collect, upload, summary = COLLECT.steps("collect")
    assert checkout["uses"].startswith("actions/checkout@")
    assert checkout["with"] == (
        "\n          ref: ${{ github.sha }}"
        "\n          persist-credentials: false"
        "\n          lfs: false"
    )
    assert check["id"] == "result" and collect["id"] == "collect"
    assert upload["id"] == "upload"
    assert upload["if"] == (
        "${{ !cancelled() && (steps.collect.outcome == 'success' || "
        "steps.collect.outcome == 'failure') }}"
    )
    assert (
        summary["if"]
        == "${{ !cancelled() && steps.upload.outputs.artifact-url != '' }}"
    )
    assert upload["uses"].startswith("actions/upload-artifact@")
    upload = mapping(upload["with"], 10)
    assert upload["name"] == "${{ steps.result.outputs.artifact }}"
    assert upload["if-no-files-found"] == (
        "${{ steps.collect.outcome == 'failure' && 'ignore' || 'error' }}"
    )
    # Only the result leaves the runner, never the caches beside it.
    assert [line.strip() for line in upload["path"].splitlines()[1:]] == [
        "${{ steps.result.outputs.dir }}/" + name
        for name in ("perfdb.sqlite", "manifest.json", "tasks")
    ]


@runs_shell
@pytest.mark.parametrize(
    "given, artifact",
    [
        (dict(SIMOPUS_COLLECTION_IN_CONFIG="jobs/gemm.yaml"), "perfdb-gemm-{}-123-1"),
        (
            dict(SIMOPUS_COLLECTION_IN_PLAN="a b/é plan.v2.json"),
            "perfdb----plan.v2-{}-123-1",
        ),
        (
            dict(SIMOPUS_COLLECTION_IN_CONFIG="gemm.yaml", GITHUB_RUN_ATTEMPT="7"),
            "perfdb-gemm-{}-123-7",
        ),
        (
            dict(SIMOPUS_COLLECTION_IN_CONFIG="..jobs/a..b.yaml"),
            "perfdb-a..b-{}-123-1",
        ),
        (
            dict(
                SIMOPUS_COLLECTION_IN_CONFIG="jobs/gemm.yaml",
                SIMOPUS_COLLECTION_SITE="cluster",
                SIMOPUS_COLLECTION_RETRIES="1",
            ),
            "perfdb-gemm-{}-123-1",
        ),
        (dict(), None),
        (
            dict(
                SIMOPUS_COLLECTION_IN_CONFIG="gemm.yaml",
                SIMOPUS_COLLECTION_IN_PLAN="plan.json",
            ),
            None,
        ),
        (dict(SIMOPUS_COLLECTION_IN_CONFIG="/etc/passwd"), None),
        (dict(SIMOPUS_COLLECTION_IN_CONFIG="../gemm.yaml"), None),
        (dict(SIMOPUS_COLLECTION_IN_PLAN="plans/../../a.json"), None),
        (dict(SIMOPUS_COLLECTION_IN_PLAN="plans/.."), None),
    ],
)
def test_collect_workflow_checks_the_job_file_and_names_the_result(
    run, given, artifact
):
    done = run(COLLECT, "collect", 0, **given)
    assert done.calls == []
    if artifact is None:
        assert (done.returncode, done.output) == (1, {})
        assert done.stdout.count("::error::") == 1
        return
    mark = hashlib.sha256(
        b"".join(given.get(key, "").encode() + b"\0" for key in IDENTITY)
    ).hexdigest()[:8]
    assert done.returncode == 0 and done.output["artifact"] == artifact.format(mark)
    # A new directory of this job, which holds no PerfDB yet.
    result = Path(done.output["dir"])
    assert result.name == "perfdb" and result.parent.parent == run.root / "temp"
    assert result.parent.is_dir() and not result.exists()


@runs_shell
def test_collect_workflow_names_each_collection_of_a_run_differently(run):
    names = set()
    cases = [
        dict(SIMOPUS_COLLECTION_IN_CONFIG="jobs/gemm.yaml"),
        dict(SIMOPUS_COLLECTION_IN_CONFIG="other/gemm.yaml"),
        dict(SIMOPUS_COLLECTION_IN_PLAN="jobs/gemm.json"),
        *(
            dict(SIMOPUS_COLLECTION_IN_CONFIG="jobs/gemm.yaml", **{key: "x"})
            for key in IDENTITY[2:]
        ),
        # Values that only differ in where one ends and the next begins.
        dict(
            SIMOPUS_COLLECTION_IN_CONFIG="jobs/gemm.yaml", SIMOPUS_COLLECTION_SITE="ab"
        ),
        dict(
            SIMOPUS_COLLECTION_IN_CONFIG="jobs/gemm.yaml",
            SIMOPUS_COLLECTION_SITE="a",
            SIMOPUS_COLLECTION_GPU="b",
        ),
    ]
    for given in cases:
        names.add(run(COLLECT, "collect", 0, **given).output["artifact"])
    assert len(names) == len(cases)
    assert all(re.fullmatch(r"perfdb-gemm-[0-9a-f]{8}-123-1", name) for name in names)


@runs_shell
def test_collect_workflow_collects_with_the_code_of_the_checkout(run):
    work = run.root / "work"
    (work / "jobs").mkdir()
    (work / "jobs/gemm.yaml").write_text("job")
    result = run.root / "temp/collect.x/perfdb"
    given = dict(
        SIMOPUS_COLLECTION_RESULT=str(result),
        SIMOPUS_COLLECTION_IN_CONFIG="jobs/gemm.yaml",
    )
    done = run(COLLECT, "collect", 1, **given)
    assert done.returncode == 0, done.stderr
    path = str(work / "src")
    assert done.calls == [
        [
            path,
            ".github/scripts/collection/daemon/helpers/seed.py",
            str(result / "perfdb.sqlite"),
        ],
        [path, "-m", "simopus", "collector", "--run"]
        + ["--config", str(work / "jobs/gemm.yaml"), "--perfdb-dir", str(result)],
    ]
    remote = run(
        COLLECT, "collect", 1, SIMOPUS_COLLECTION_SOCKET="/ipc/socket", **given
    )
    assert remote.returncode == 0 and remote.calls == done.calls[1:]
    # The packages a runner provides stay behind the code of the checkout.
    done = run(COLLECT, "collect", 1, PYTHONPATH="/packages", **given)
    assert {call[0] for call in done.calls} == {path + os.pathsep + "/packages"}
    given = dict(
        SIMOPUS_COLLECTION_RESULT=str(result),
        SIMOPUS_COLLECTION_IN_PLAN="./jobs/gemm.yaml",
    )
    done = run(COLLECT, "collect", 1, **given)
    assert done.calls[1][5:7] == ["--plan", str(work / "jobs/gemm.yaml")]
    # The step ends exactly as the command did, for a wait that ran out too.
    for code in (1, 2, 75, 130):
        assert run(COLLECT, "collect", 1, EXIT=str(code), **given).returncode == code


@runs_shell
def test_collect_workflow_reads_the_job_only_inside_the_checkout(run):
    work = run.root / "work"
    (run.root / "secret.yaml").write_text("outside")
    (work / "jobs").mkdir()
    (work / "jobs/gemm.yaml").write_text("job")
    (work / "jobs/same.yaml").symlink_to("gemm.yaml")
    (work / "jobs/out.yaml").symlink_to(run.root / "secret.yaml")
    (work / "up").symlink_to(run.root)
    (work / "jobs/folder.yaml").mkdir()
    for key, path, ok in [
        ("config", "jobs/gemm.yaml", True),
        ("config", "jobs/same.yaml", True),
        ("config", "jobs/missing.yaml", False),
        ("config", "jobs/out.yaml", False),
        ("plan", "up/secret.yaml", False),
        ("config", "jobs/folder.yaml", False),
        ("config", ".", False),
    ]:
        done = run(
            COLLECT,
            "collect",
            1,
            SIMOPUS_COLLECTION_RESULT=str(run.root / "temp/perfdb"),
            **{f"SIMOPUS_COLLECTION_IN_{key.upper()}": path},
        )
        if ok:
            assert done.returncode == 0 and len(done.calls) == 2
            assert done.calls[1][6] == str(work / "jobs/gemm.yaml")
        else:
            # Nothing is initialized or collected for a file that is not there.
            assert done.returncode == 1 and done.calls == []
            assert done.stdout.count("::error::") == 1


@runs_shell
def test_collect_workflow_summarizes_what_it_saved(run):
    result = run.root / "temp/perfdb"
    names = dict(
        SIMOPUS_COLLECTION_RESULT=str(result),
        SIMOPUS_COLLECTION_ARTIFACT="perfdb-gemm-123-2",
        SIMOPUS_COLLECTION_ARTIFACT_URL="https://x/9",
    )
    # Databases that could not be merged are saved without one PerfDB to list.
    done = run(COLLECT, "collect", 2, **names)
    assert done.returncode == 0 and done.calls == []
    assert "[`perfdb-gemm-123-2`](https://x/9)" in done.summary
    assert "```" not in done.summary
    result.mkdir()
    (result / "perfdb.sqlite").write_text("data")
    done = run(COLLECT, "collect", 2, **names)
    assert done.returncode == 0
    assert [call[1:] for call in done.calls] == [
        ["-m", "simopus", "perfdb", "--list", "--perfdb-dir", str(result)]
    ]
    assert "```text\nrun_id  status\n```" in done.summary


# -- the workflows that only a Daemon can answer ---------------------------


@pytest.mark.parametrize("operation", ["abort", "pause", "resume"])
def test_daemon_workflow_controls_all_sites_on_a_dedicated_runner(operation):
    import yaml

    path = WORKFLOW.with_name(f"collection-daemon-{operation}.yml")
    workflow = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
    assert workflow["name"] == path.stem
    assert workflow["on"] == {"workflow_dispatch": ""}
    assert workflow["permissions"] == {}
    (job,) = workflow["jobs"].values()
    assert job["runs-on"] == ["collection-short"]
    assert job["timeout-minutes"] == "10"
    (step,) = job["steps"]
    assert step["shell"] == "bash" and "uses" not in step
    assert step["run"].splitlines() == [
        "set -euo pipefail",
        f"collection-daemon {operation}",
    ]


@runs_shell
@pytest.mark.parametrize("operation", ["abort", "pause", "resume"])
@pytest.mark.parametrize("exit_code", [0, 1, 75])
def test_control_step_runs_the_bare_command_and_propagates_failure(
    run, operation, exit_code
):
    from daemon.__main__ import parser

    workflow = Workflow(WORKFLOW.with_name(f"collection-daemon-{operation}.yml"))
    done = run(workflow, operation, 0, EXIT=str(exit_code))
    assert done.returncode == exit_code and done.calls == [[operation]]
    parsed = parser().parse_args(done.calls[0])
    assert parsed.command == operation and parsed.site is None


@pytest.mark.parametrize("caller", CALLERS)
def test_collection_of_a_job_file_calls_the_collect_workflow_once_with_the_file(
    caller,
):
    import yaml
    from daemon import client

    config = yaml.load(caller.read_text(), Loader=yaml.BaseLoader)
    assert config["name"] == caller.stem
    # Started by hand, with what the checkout of the called workflow needs. The
    # form offers nothing to choose.
    assert config["on"] == {"workflow_dispatch": ""}
    assert config["permissions"] == {"contents": "read"}
    # One call for the whole job, and the job file is all it passes. Into which
    # tasks the job is divided and where they are measured is not the workflow's
    # to say: a Collection Daemon decides both.
    (job,) = config["jobs"].values()
    assert job.keys() == {"uses", "with"} and job["uses"] == f"./{WORKFLOW}"
    assert job["with"].keys() == {"config"}
    path = Path(job["with"]["config"])
    assert path == CALLERS[caller] and path.is_file() and path.parent == JOBS
    # A Collection Daemon keeps the name of the file.
    assert client.input_name(path, "config") == path.name


@pytest.mark.parametrize("job", CALLERS.values())
def test_job_file_of_a_workflow_is_a_job_the_collect_command_reads(job):
    config = pytest.importorskip("simopus.cli.collector.jobs.config")
    command, _ = config.parse_command(["--config", str(job)])
    assert command.job().collect


def test_collection_ci_runs_offline_suite_on_hosted_pull_requests():
    import yaml

    workflow = Path(".github/workflows/collection-tests.yml")
    config = yaml.load(workflow.read_text(), Loader=yaml.BaseLoader)
    assert {
        ".github/scripts/collection/**",
        f"{JOBS}/**",
        str(WORKFLOW),
        ".github/workflows/collect-*.yml",
        ".github/workflows/collection-daemon-*.yml",
        str(workflow),
    } <= set(config["on"]["pull_request"]["paths"])
    assert config["permissions"] == {"contents": "read"}
    (job,) = config["jobs"].values()
    assert job["runs-on"] == "ubuntu-latest"
    actions = [step for step in job["steps"] if "uses" in step]
    assert all(
        re.fullmatch(r"actions/[a-z-]+@[0-9a-f]{40}", step["uses"]) for step in actions
    )
    (checkout,) = [
        step for step in actions if step["uses"].startswith("actions/checkout@")
    ]
    assert checkout["with"] == {"fetch-depth": "0", "persist-credentials": "false"}
    commands = "\n".join(step.get("run", "") for step in job["steps"])
    assert (
        "SIMOPUS_COLLECTION_SOURCE" in commands
        and "pytest -q .github/scripts/collection/tests" in commands
    )


def test_dashboard_calls_each_independent_collection_and_downloads_its_upload():
    import yaml

    def load(path):
        return yaml.load(path.read_text(), Loader=yaml.BaseLoader)

    workflow = load(DASHBOARD)
    assert workflow["name"] == DASHBOARD.stem
    assert workflow["on"] == {"workflow_call": "", "workflow_dispatch": ""}
    assert workflow["permissions"] == {"contents": "read"}
    jobs = workflow["jobs"]
    merge = jobs.pop("merge")
    publish = jobs.pop("publish")
    assert publish["needs"] == "merge"
    assert publish["permissions"] == {"contents": "write"}
    assert publish["runs-on"] == "ubuntu-latest"
    assert publish["concurrency"] == "dashboard-data-latest"
    assert "if" not in publish and "continue-on-error" not in publish
    assert merge["outputs"]["artifact_id"] == "${{ steps.upload.outputs.artifact-id }}"
    fetch, release = publish["steps"]
    assert fetch["uses"].startswith("actions/download-artifact@")
    assert fetch["with"] == {
        "artifact-ids": "${{ needs.merge.outputs.artifact_id }}",
        "merge-multiple": "true",
        "digest-mismatch": "error",
    }
    assert release["env"] == {
        "GH_TOKEN": "${{ github.token }}",
        "GH_REPO": "${{ github.repository }}",
    }
    assert len(jobs) == len({job["name"] for job in jobs.values()}) == 8
    assert sorted(merge["needs"]) == sorted(jobs)
    assert merge["runs-on"] == "collection-short"
    assert "if" not in merge and "continue-on-error" not in merge
    assert not list(DASHBOARD.parent.glob(f"{DASHBOARD.stem}-*.yml"))
    output = "${{ jobs.collect.outputs.artifact_id }}"
    shared = load(WORKFLOW)
    assert shared["on"]["workflow_call"]["outputs"]["artifact_id"]["value"] == output
    assert shared["jobs"]["collect"]["outputs"]["artifact_id"] == (
        "${{ steps.upload.outputs.artifact-id }}"
    )
    for job in jobs.values():
        config = JOBS / f"{job['name']}.yaml"
        assert config.is_file() and config not in CALLERS.values()
        path = DASHBOARD.with_name(f"collect-{job['name']}.yml")
        assert job == {"name": job["name"], "uses": f"./{path}"}
        child = load(path)
        assert child["name"] == path.stem
        assert child["permissions"] == workflow["permissions"]
        assert child["on"]["workflow_dispatch"] == ""
        call = child["on"]["workflow_call"]
        assert call["outputs"]["artifact_id"]["value"] == output
        assert child["jobs"] == {
            "collect": {
                "uses": f"./{WORKFLOW}",
                "with": {
                    "config": str(config),
                    "site": "cluster",
                },
            }
        }

    checkout, work, download, combine, upload, summary = merge["steps"]
    for step in (checkout, download, upload):
        assert re.fullmatch(r"actions/[a-z-]+@[0-9a-f]{40}", step["uses"])
    assert checkout["with"]["ref"] == "${{ github.sha }}"
    assert checkout["with"]["persist-credentials"] == "false"
    assert "mktemp -d" in work["run"]
    assert download["uses"].startswith("actions/download-artifact@")
    options = download["with"]
    assert (
        options["merge-multiple"] == "false" and options["digest-mismatch"] == "error"
    )
    assert options["path"] == "${{ steps.work.outputs.dir }}/inputs"
    assert sorted(options["artifact-ids"].split(", ")) == sorted(
        "${{ needs." + key + ".outputs.artifact_id }}" for key in jobs
    )
    assert "merge_perfdb.py" in combine["run"]
    assert f"--workflow {DASHBOARD}" in combine["run"]
    assert (
        '--output "$SIMOPUS_COLLECTION_RESULT/result" "$SIMOPUS_COLLECTION_RESULT"/inputs/*'
        in combine["run"]
    )
    assert upload["uses"].startswith("actions/upload-artifact@")
    assert (
        upload["with"]["name"]
        == "perfdb-dashboard-${{ github.run_id }}-${{ github.run_attempt }}"
    )
    assert upload["with"]["path"].splitlines() == [
        "${{ steps.work.outputs.dir }}/result/perfdb.sqlite",
        "${{ steps.work.outputs.dir }}/result/manifest.json",
    ]
    assert upload["with"]["if-no-files-found"] == "error"
    assert "${{ steps.upload.outputs.artifact-url }}" in summary["env"].values()
