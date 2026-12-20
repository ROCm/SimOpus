"""Slurm resource requests and the resulting queue flags."""

import json
from pathlib import Path

import pytest
from agent import batch
from agent.site import Site
from conftest import container_site, staged
from shared.common import read


def intent(gpus):
    return {"attempt": "b" * 32, "node": "", "spec": {"gpus": gpus}}


@pytest.mark.parametrize("mem,minutes", [("0", 65), ("384G", 1440), (0, 5)])
def test_native_resource_arguments(monkeypatch, mem, minutes):
    settings = dict(
        backend="slurm",
        worker="/worker",
        mem=mem,
        minutes=minutes,
        gpu_gres_type="accelerator",
    )
    submissions = []

    def native(args):
        assert args[0] == "sbatch"
        submissions.append(args[1:-2])
        return "42"

    monkeypatch.setattr(batch, "native", native)
    assert batch.submit_batch(settings, intent(2), "/worker.log") == "42"
    (options,) = submissions
    assert options.count("--no-requeue") == 1
    assert f"--mem={mem}" in options
    assert f"--time={minutes // 60:02d}:{minutes % 60:02d}:00" in options
    assert ("--gpus=accelerator:2") in options
    assert not any(f in options for f in ("--gres=gpu:2", "--gpus=2"))
    settings.update(host_cpus="1-3", host_partition="host")
    host = batch.batch_options(settings, intent(0))
    assert "--cpus-per-task=3" in host and "--partition=host" in host
    assert not any(f.startswith(("--gpus", "--gres")) for f in host)


@pytest.mark.parametrize(
    "options",
    [
        *(
            {"mem": v}
            for v in (None, True, -1, "01", "1g", "1GB", "8G\n", "0K", "1 --exclusive")
        ),
        *(
            {"gpu_gres_type": v}
            for v in (None, 2, "", "gpu:8", "-type", "gpu\n", "generic/other")
        ),
        *({"minutes": v} for v in (False, 0, -2, "90", 1.5)),
    ],
)
def test_reject_invalid_batch_settings(options):
    with pytest.raises(ValueError):
        batch.batch_options(dict(backend="slurm", **options), intent(2))


def test_native_resource_defaults():
    options = batch.batch_options({"backend": "slurm"}, intent(2))
    assert "--gpus=2" in options
    assert not any(f.startswith(("--mem=", "--time=")) for f in options)


def test_site_sizes_a_job_by_its_gpus_unless_the_request_sizes_it():
    site = dict(
        backend="slurm",
        mem="48G",
        cpus_per_task=8,
        mem_per_gpu="350G",
        cpus_per_gpu=16,
        host_cpus="1-3",
        host_partition="host",
        overrides={"mem": "0", "cpus_per_task": 256, "minutes": 60},
    )

    def sized(intent):
        flags = batch.batch_options(site, intent)
        return sorted(f for f in flags if f.startswith(("--mem", "--cpus")))

    # A measurement of two GPUs gets twice the share of one.
    assert sized(intent(2)) == ["--cpus-per-gpu=16", "--mem-per-gpu=350G"]
    # A host measurement has no GPU to size it by.
    assert sized(intent(0)) == ["--cpus-per-task=3", "--mem=48G"]
    assert sized(dict(intent(2), resources={"mem": "900G"})) == [
        "--cpus-per-gpu=16",
        "--mem=900G",
    ]
    assert sized(dict(intent(2), resources={"cpus_per_task": 64, "minutes": 30})) == [
        "--cpus-per-task=64",
        "--mem-per-gpu=350G",
    ]
    del site["mem_per_gpu"], site["cpus_per_gpu"]
    assert sized(intent(2)) == ["--cpus-per-task=8", "--mem=48G"]


@pytest.mark.parametrize(
    "options",
    [
        *({"mem_per_gpu": v} for v in (None, True, -1, "0", 0, "1g", "8G --mem=0")),
        *({"cpus_per_gpu": v} for v in (None, True, 0, -2, "16", 1.5)),
    ],
)
def test_reject_invalid_shares_of_a_gpu(options):
    with pytest.raises(ValueError):
        batch.batch_options(dict(backend="slurm", **options), intent(2))
    # A host measurement does not read them.
    batch.batch_options(
        dict(backend="slurm", host_cpus="1-3", host_partition="host", **options),
        intent(0),
    )


def test_only_daemon_placement_sets_the_node():
    from shared.settings import check_site_options

    site = dict(backend="slurm", nodes=["n1", "n2"], model_nodes={"a": "n1", "b": "n2"})
    check_site_options(site)
    with pytest.raises(ValueError, match="model_nodes"):
        check_site_options(site | {"nodes": ["n1"]})
    assert not any(
        f.startswith("--nodelist") for f in batch.batch_options(site, intent(2))
    )
    for weights in (False, True):
        spec = {"gpus": 2, "checkpoints": {"a": weights}}
        assert not any(
            f.startswith("--nodelist")
            for f in batch.batch_options(site, intent(2) | {"spec": spec})
        )
        assert "--nodelist=n2" in batch.batch_options(
            site, intent(2) | {"spec": spec, "node": "n2"}
        )
    batch.batch_options(
        site, intent(2) | {"spec": {"gpus": 2, "checkpoints": {"a": True, "b": False}}}
    )


@pytest.fixture
def prompts(lab):
    _, site, rev, *_ = lab
    container_site(site)
    path = Path(site["root"]) / "builds" / rev / "tiny" / "bundle.json"
    meta = read(path)
    meta["parts"]["prompts"] = dict(meta["parts"]["gemm"], gpus=0)
    path.write_text(json.dumps(meta))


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
