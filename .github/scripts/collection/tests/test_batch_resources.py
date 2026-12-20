"""Scheduler allocations must preserve the part's measurement resources."""

import json
from pathlib import Path

import pytest
from collection_agent import batch
from collection_agent.site import Site
from collection_shared.common import read
from conftest import container_site, staged


@pytest.fixture
def prompts(lab):
    _, site, rev, *_ = lab
    container_site(site)
    path = Path(site["root"]) / "builds" / rev / "tiny" / "bundle.json"
    meta = read(path)
    meta["parts"]["prompts"] = dict(meta["parts"]["gemm"], gpus=0)
    path.write_text(json.dumps(meta))


def intent(gpus):
    return {"attempt": "b" * 32, "node": "", "spec": {"gpus": gpus}}


@pytest.mark.parametrize("typed", [False, True])
def test_native_resource_selection(lab, prompts, monkeypatch, typed):
    _, site, *_ = lab
    site.update(
        backend="slurm",
        worker="/worker",
        partition="compute",
        gpu_count=4,
        cpus_per_task=12,
        host_measurement=True,
        host_gpu_visible=True,
        host_cpus="2-4,4-5",
        host_numa=1,
        host_partition="host",
        host_gpus=1,
    )
    prefix = "--gpus="
    if typed:
        site["gpu_gres_type"] = "accelerator"
        prefix += "accelerator:"
    gpu = intent(2)
    flags = batch.batch_options(site, gpu)
    assert "--partition=compute" in flags and "--partition=host" not in flags
    assert [f for f in flags if f.startswith("--cpus-per-task=")] == [
        "--cpus-per-task=12"
    ]
    assert [f for f in flags if f.startswith(("--gpus=", "--gres="))] == [prefix + "2"]

    submitted = []

    def native(args):
        if args[0] in ("sacct", "squeue"):
            return ""
        assert args[0] == "sbatch"
        submitted.append(args[1:-2])
        return "42"

    monkeypatch.setattr(batch, "native", native)
    prompt = staged(lab, part="prompts")
    gateway = Site(site)
    gateway.submit(prompt)
    (flags,) = submitted
    assert "--partition=host" in flags and "--partition=compute" not in flags
    assert [f for f in flags if f.startswith("--cpus-per-task=")] == [
        "--cpus-per-task=4"
    ]
    assert [f for f in flags if f.startswith(("--gpus=", "--gres="))] == [prefix + "1"]
    assert prompt["spec"]["gpus"] == 0
    assert read(gateway.folder(prompt["attempt"]) / "intent.json") == prompt


def test_optional_resource_defaults():
    site = dict(backend="slurm", host_cpus="0-3", host_partition="host")
    gpu = batch.batch_options(site, intent(1))
    assert not any(f.startswith("--cpus-per-task=") for f in gpu)
    host = batch.batch_options(dict(site, cpus_per_task=8), intent(0))
    assert "--cpus-per-task=4" in host
    assert not any(f.startswith(("--gpus=", "--gres=")) for f in host)


@pytest.mark.parametrize(
    "key,gpus,invalid",
    [
        *(("cpus_per_task", 1, v) for v in (True, False, "2", None, -1, 0, 1.0)),
        *(("host_gpus", 0, v) for v in (True, False, "1", None, -1, 0, 1.0, 2)),
        *(("gpu_count", 0, v) for v in (True, "1", 0, -1)),
    ],
)
def test_invalid_resource_settings(key, gpus, invalid):
    site = dict(backend="slurm", host_cpus="1", host_gpus=1, gpu_count=1)
    site[key] = invalid
    with pytest.raises(ValueError):
        batch.batch_options(site, intent(gpus))


@pytest.mark.parametrize(
    "part,key", [("gemm", "cpus_per_task"), ("prompts", "host_gpus")]
)
def test_bad_resource_is_refused_before_scheduler_claim(lab, prompts, part, key):
    _, site, *_ = lab
    site.update(
        backend="slurm",
        worker="/worker",
        host_measurement=True,
        host_gpu_visible=True,
        host_cpus="2-5",
        host_numa=1,
        host_partition="host",
    )
    site[key] = True
    attempt = staged(lab, part=part)
    gateway = Site(site)
    refusal = gateway.request("submit", attempt)
    assert refusal["state"] == "FAILED" and not refusal["retryable"]
    assert key in refusal["reason"]
    assert not (gateway.folder(attempt["attempt"]) / "claimed").exists()


@pytest.mark.parametrize("invalid", [True, False, -1, "0", 1.0, None, 3])
def test_reject_invalid_or_oversized_measurement(invalid):
    with pytest.raises(ValueError):
        batch.batch_options(
            dict(backend="slurm", gpu_count=2, host_cpus="1"), intent(invalid)
        )


def test_whole_node_requires_full_measurement_load():
    site = dict(
        backend="slurm", gpu_count=1, host_cpus="2-5", host_gpus=1, whole_node=True
    )
    with pytest.raises(ValueError, match="whole node"):
        batch.batch_options(site, intent(0))
    site["gpu_count"] = 2
    with pytest.raises(ValueError, match="whole node"):
        batch.batch_options(site, intent(1))
    assert "--exclusive" in batch.batch_options(site, intent(2))
