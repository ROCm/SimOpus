"""Queue flags are constructed only from typed, reviewed site settings."""

import pytest
from perfctl import batch

INTENT = {"attempt": "b" * 32, "node": "", "spec": {"gpus": 2}}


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
    assert batch.submit_batch(settings, INTENT) == "42"
    (options,) = submissions
    assert options.count("--no-requeue") == 1
    assert f"--mem={mem}" in options
    assert f"--time={minutes // 60:02d}:{minutes % 60:02d}:00" in options
    assert ("--gpus=accelerator:2") in options
    assert not any(f in options for f in ("--gres=gpu:2", "--gpus=2"))
    settings.update(host_cpus="1-3", host_partition="host")
    host = batch.batch_options(settings, dict(INTENT, spec={"gpus": 0}))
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
        batch.batch_options(dict(backend="slurm", **options), INTENT)


def test_native_resource_defaults():
    options = batch.batch_options({"backend": "slurm"}, INTENT)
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
    assert sized(INTENT) == ["--cpus-per-gpu=16", "--mem-per-gpu=350G"]
    # A host measurement has no GPU to size it by.
    assert sized(dict(INTENT, spec={"gpus": 0})) == ["--cpus-per-task=3", "--mem=48G"]
    assert sized(dict(INTENT, resources={"mem": "900G"})) == [
        "--cpus-per-gpu=16",
        "--mem=900G",
    ]
    assert sized(dict(INTENT, resources={"cpus_per_task": 64, "minutes": 30})) == [
        "--cpus-per-task=64",
        "--mem-per-gpu=350G",
    ]
    del site["mem_per_gpu"], site["cpus_per_gpu"]
    assert sized(INTENT) == ["--cpus-per-task=8", "--mem=48G"]


@pytest.mark.parametrize(
    "options",
    [
        *({"mem_per_gpu": v} for v in (None, True, -1, "0", 0, "1g", "8G --mem=0")),
        *({"cpus_per_gpu": v} for v in (None, True, 0, -2, "16", 1.5)),
    ],
)
def test_reject_invalid_shares_of_a_gpu(options):
    with pytest.raises(ValueError):
        batch.batch_options(dict(backend="slurm", **options), INTENT)
    # A host measurement does not read them.
    batch.batch_options(
        dict(backend="slurm", host_cpus="1-3", host_partition="host", **options),
        dict(INTENT, spec={"gpus": 0}),
    )


def test_site_places_local_tokenizers_and_weights_on_their_cache_nodes():
    from perfctl.site import check_site_options

    site = dict(backend="slurm", nodes=["n1", "n2"], model_nodes={"a": "n1", "b": "n2"})
    check_site_options(site)
    with pytest.raises(ValueError, match="model_nodes"):
        check_site_options(site | {"nodes": ["n1"]})
    assert not any(
        f.startswith("--nodelist") for f in batch.batch_options(site, INTENT)
    )
    for weights in (False, True):
        spec = {"gpus": 2, "checkpoints": {"a": weights}}
        assert "--nodelist=n1" in batch.batch_options(site, INTENT | {"spec": spec})
        assert "--nodelist=n2" in batch.batch_options(
            site, INTENT | {"spec": spec, "node": "n2"}
        )
    with pytest.raises(ValueError, match="different nodes"):
        batch.batch_options(
            site, INTENT | {"spec": {"gpus": 2, "checkpoints": {"a": True, "b": False}}}
        )
