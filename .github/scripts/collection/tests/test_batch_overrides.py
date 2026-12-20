"""A controller may replace queue defaults only within the site's own bounds."""

import os

import pytest
from collection_agent import batch
from collection_agent.site import Site
from collection_daemon.gateway import Client
from collection_shared.common import read
from conftest import container_site, executable, gateway, staged

AID = "b" * 32
POLICY = dict(
    partition=["debug", "long"],
    reservation=["maint"],
    minutes=120,
    mem="64G",
    cpus_per_task=16,
)
SITE = dict(
    backend="slurm",
    worker="/worker",
    account="lab",
    partition="compute",
    qos="normal",
    reservation="weekly",
    minutes=60,
    mem="32G",
    cpus_per_task=8,
    host_cpus="2-5",
    host_partition="host",
)
# Recorded from the release without overrides, for SITE and an attempt on node1.
LEADING = [
    "--job-name=pc-" + AID,
    "--comment=collection-agent-" + AID,
    "--nodes=1",
    "--ntasks=1",
    "--nodelist=node1",
    "--account=lab",
]
TRAILING = ["--qos=normal", "--reservation=weekly", "--time=01:00:00", "--mem=32G"]
GPU = [*LEADING, "--partition=compute", *TRAILING, "--cpus-per-task=8"]
HOST = [*LEADING, "--partition=host", *TRAILING, "--cpus-per-task=4"]
BEFORE = {
    2: [*GPU, "--gpus=2"],
    0: HOST,
}
EVERY = dict(
    partition="long", reservation="maint", minutes=90, mem="48G", cpus_per_task=12
)
EVERY_FLAG = (
    "--partition=long",
    "--reservation=maint",
    "--time=01:30:00",
    "--mem=48G",
    "--cpus-per-task=12",
)


def intent(gpus=2, **fields):
    return {"attempt": AID, "node": "node1", "spec": {"gpus": gpus}, **fields}


def replaced(gpus, *flags):
    """The recorded flags with only the named options exchanged in place."""
    new = {flag.split("=")[0]: flag for flag in flags}
    return [new.get(flag.split("=")[0], flag) for flag in BEFORE[gpus]]


@pytest.mark.parametrize("gpus", [2, 0])
@pytest.mark.parametrize(
    "fields",
    [{}, {"resources": {}}, {"resources": None}, {"profile": "tiny", "bundle": "0"}],
)
@pytest.mark.parametrize("policy", ["absent", POLICY, {}, "malformed"])
def test_flags_without_an_override_are_unchanged(gpus, fields, policy):
    site = dict(SITE)
    if policy != "absent":
        site["overrides"] = policy
    assert batch.batch_options(site, intent(gpus, **fields)) == BEFORE[gpus]


@pytest.mark.parametrize(
    "key,value,flag",
    [
        ("partition", "debug", "--partition=debug"),
        ("partition", "long", "--partition=long"),
        ("reservation", "maint", "--reservation=maint"),
        ("minutes", 1, "--time=00:01:00"),
        ("minutes", 120, "--time=02:00:00"),
        ("mem", "48G", "--mem=48G"),
        ("mem", "64G", "--mem=64G"),
        ("mem", "65536", "--mem=65536"),
        ("mem", 512, "--mem=512"),
        ("mem", "1K", "--mem=1K"),
        ("cpus_per_task", 1, "--cpus-per-task=1"),
        ("cpus_per_task", 16, "--cpus-per-task=16"),
    ],
)
def test_allowed_override_replaces_only_its_own_default(key, value, flag):
    site = dict(SITE, overrides=POLICY)
    request = intent(resources={key: value})
    assert batch.batch_options(site, request) == replaced(2, flag)
    # The site keeps its own defaults for the next attempt.
    assert batch.batch_options(site, intent()) == BEFORE[2]


def test_override_needs_no_site_default():
    site = dict(backend="slurm", overrides=POLICY)
    options = batch.batch_options(site, intent(resources=EVERY))
    assert options == [*LEADING[:5], *EVERY_FLAG, "--gpus=2"]


def test_native_submission_carries_the_overrides(monkeypatch):
    site = dict(SITE, overrides=POLICY)
    request = intent(resources=EVERY)
    submissions = []

    def native(args):
        assert args[0] == "sbatch"
        assert args[4].startswith("--chdir=")
        assert args[5] == "--output=/worker.log"
        submissions.append(args[6:-2])
        return "42"

    monkeypatch.setattr(batch, "native", native)
    assert batch.submit_batch(site, request, "/worker.log") == "42"
    # The flags checked before a claim are the flags the scheduler receives.
    assert submissions == [batch.batch_options(site, request)]
    assert submissions == [replaced(2, *EVERY_FLAG)]


@pytest.mark.parametrize("key", list(POLICY))
@pytest.mark.parametrize("policy", ["absent", "other keys", None, [], "partition", 1])
def test_site_must_name_each_overridable_setting(key, policy):
    site = dict(SITE)
    if policy == "other keys":
        site["overrides"] = {k: v for k, v in POLICY.items() if k != key}
    elif policy != "absent":
        site["overrides"] = policy
    with pytest.raises(ValueError, match="site does not allow overriding " + key):
        batch.batch_options(site, intent(resources={key: EVERY[key]}))


@pytest.mark.parametrize(
    "key", ["qos", "account", "gpus", "nodelist", "host_partition", "exclusive", ""]
)
def test_unknown_override_is_refused(key):
    # Not even a site that lists the key can widen the reviewed set.
    site = dict(SITE, overrides={**POLICY, key: ["high"]})
    with pytest.raises(ValueError, match="unknown resource override"):
        batch.batch_options(site, intent(resources={key: "high"}))


@pytest.mark.parametrize("resources", [["partition"], "partition", 5, True])
def test_overrides_are_a_mapping(resources):
    with pytest.raises(ValueError, match="invalid resource overrides"):
        batch.batch_options(dict(SITE, overrides=POLICY), intent(resources=resources))


@pytest.mark.parametrize(
    "key,value",
    [
        *(("partition", v) for v in ("compute", "host", "deb", "Debug", "debug,long")),
        *(("partition", v) for v in ("", None, 5, True, ["debug"], "debug\n")),
        *(("partition", v) for v in ("debug --exclusive", "-debug", "../debug")),
        *(("reservation", v) for v in ("weekly", "debug", "", None, ["maint"])),
        *(("minutes", v) for v in (121, 100000, 0, -5, "90", 1.5, True, None, [90])),
        *(("cpus_per_task", v) for v in (17, 0, -1, "8", 2.0, True, None)),
        *(("mem", v) for v in ("65G", "65537", "67108865K", "1T", 65537)),
        *(("mem", v) for v in ("0", 0)),
        *(("mem", v) for v in ("01", "1g", "8GB", "8G\n", "", "G", "8 --exclusive")),
        *(("mem", v) for v in (-1, True, None, 1.5, ["8G"])),
    ],
)
def test_value_outside_policy_is_refused(key, value):
    site = dict(SITE, overrides=POLICY)
    with pytest.raises(ValueError):
        batch.batch_options(site, intent(resources={key: value}))
    # Valid companions do not carry one bad value through.
    with pytest.raises(ValueError):
        batch.batch_options(site, intent(resources={**EVERY, key: value}))


@pytest.mark.parametrize(
    "key,bound",
    [
        *(("partition", v) for v in ("long", "debug,long", {"long": True}, None, True)),
        *(("reservation", v) for v in ("maint", None)),
        *(("minutes", v) for v in ("120", 120.0, True, None, [120], 0, -1)),
        *(("cpus_per_task", v) for v in ("16", 16.0, True, None, 0)),
        *(("mem", v) for v in ("64g", "64GB", None, True, -1, 64.0, ["64G"])),
    ],
)
def test_malformed_bound_grants_nothing(key, bound):
    site = dict(SITE, overrides={**POLICY, key: bound})
    with pytest.raises(ValueError):
        batch.batch_options(site, intent(resources={key: EVERY[key]}))
    assert batch.batch_options(site, intent()) == BEFORE[2]


@pytest.mark.parametrize(
    "bound,allowed,refused",
    [
        ("1G", ["1G", "1024", "1024M", 1024, "1048576K", "1K"], ["1025", "1048577K"]),
        ("2048", ["2G", "2048M", "2097152K"], ["3G", "2049M", "1T"]),
        (512, ["512M", 512, "524288K"], ["1G", 513]),
        ("1T", ["1024G", "1048576", "1T"], ["1025G", "2T"]),
        ("4096K", ["4", "4M", "4096K"], ["5", "1G"]),
    ],
)
def test_memory_is_compared_in_one_unit(bound, allowed, refused):
    site = dict(SITE, overrides={"mem": bound})
    for value in allowed:
        options = batch.batch_options(site, intent(resources={"mem": value}))
        assert options == replaced(2, f"--mem={value}")
    # Zero asks Slurm for all memory of the node, which no finite bound covers.
    for value in [*refused, "0", 0]:
        with pytest.raises(ValueError, match="mem override outside site policy"):
            batch.batch_options(site, intent(resources={"mem": value}))


@pytest.mark.parametrize("bound", ["0", 0])
@pytest.mark.parametrize("value", ["0", 0, "4T", 1])
def test_all_node_memory_needs_an_unbounded_site(bound, value):
    site = dict(SITE, overrides={"mem": bound})
    options = batch.batch_options(site, intent(resources={"mem": value}))
    assert options == replaced(2, f"--mem={value}")


def test_host_measurement_keeps_site_cpu_placement():
    site = dict(SITE, overrides=POLICY)
    resources = {k: v for k, v in EVERY.items() if k != "cpus_per_task"}
    # The partition request replaces the host partition, never the GPU one.
    options = batch.batch_options(site, intent(0, resources=resources))
    assert options == replaced(0, *EVERY_FLAG[:4])
    for request in ({"cpus_per_task": 4}, EVERY):
        with pytest.raises(ValueError, match="site fixes host CPU placement"):
            batch.batch_options(site, intent(0, resources=request))
    unlisted = dict(SITE, overrides={"partition": ["long"]})
    with pytest.raises(ValueError, match="does not allow overriding cpus_per_task"):
        batch.batch_options(unlisted, intent(0, resources={"cpus_per_task": 4}))


@pytest.fixture
def queue(lab, tmp_path, monkeypatch):
    """A Slurm site whose only native commands are the three recorded here."""
    cfg, site, *_ = lab
    site.update({k: v for k, v in SITE.items() if not k.startswith("host_")})
    container_site(site)
    site["overrides"] = POLICY
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    executable(tmp_path / "sbatch", f'echo "$*" >> {tmp_path}/calls\necho 320')
    executable(tmp_path / "sacct", f'echo "320|collection-agent-{AID}|PENDING"')
    executable(tmp_path / "squeue", "exit 0")
    return cfg, site, tmp_path / "calls"


@pytest.mark.parametrize("ssh", [False, True])
def test_intent_with_overrides_is_claimed_and_observed_verbatim(
    lab, queue, tmp_path, monkeypatch, ssh
):
    cfg, site, calls = queue
    gateway(cfg, site, tmp_path, monkeypatch, ssh)
    client = Client(cfg["sites"]["test"])
    request = staged(lab, resources=EVERY)
    queued = {"state": "QUEUED", "job": "320"}
    assert client.call("submit", request) == queued
    folder = Site(site).folder(AID)
    assert (folder / "claimed").is_dir() and read(folder / "intent.json") == request
    # A lost reply is repeated. The claim answers it without another job.
    assert client.call("submit", request) == client.call("observe", request) == queued
    (sent,) = calls.read_text().splitlines()
    assert sent.split()[3] == "--chdir=/"
    assert sent.split()[4] == f"--output={folder}/worker.log"
    assert sent.split()[5:-2] == replaced(2, *EVERY_FLAG, "--gpus=1")
    # The same attempt with other resources is another intent, not this claim.
    for other in (
        dict(request, resources=dict(EVERY, minutes=91)),
        dict(request, resources={}),
        staged(lab),
    ):
        reply = client.call("observe", other)
        assert reply == {"state": "UNKNOWN", "reason": "invalid site receipt"}
        assert client.call("submit", other)["state"] == "UNKNOWN"
    assert len(calls.read_text().splitlines()) == 1


@pytest.mark.parametrize("ssh", [False, True])
@pytest.mark.parametrize(
    "resources,reason,wider",
    [
        ({"partition": "compute"}, "partition override outside site policy", True),
        ({"reservation": "weekly"}, "reservation override outside site policy", True),
        ({"minutes": 121}, "minutes override outside site policy", True),
        ({"mem": "0"}, "mem override outside site policy", True),
        ({"cpus_per_task": 17}, "cpus_per_task override outside site policy", True),
        ({**EVERY, "minutes": 121}, "minutes override outside site policy", True),
        ({"partition": "debug --exclusive"}, "invalid identifier", False),
        ({"mem": "8GB"}, "invalid batch memory", False),
        ({"qos": "high"}, "unknown resource override", False),
        (["partition"], "invalid resource overrides", False),
    ],
)
def test_refused_override_is_fenced_before_claim_and_scheduler(
    lab, queue, tmp_path, monkeypatch, ssh, resources, reason, wider
):
    cfg, site, calls = queue
    gateway(cfg, site, tmp_path, monkeypatch, ssh)
    client = Client(cfg["sites"]["test"])
    request = staged(lab, resources=resources)
    refusal = client.call("submit", request)
    assert refusal == dict(
        state="FAILED",
        attempt=AID,
        retryable=False,
        reason="site rejected submission: " + reason,
    )
    folder = Site(site).folder(AID)
    assert read(folder / "rejected.json") == dict(intent=request, reply=refusal)
    assert sorted(p.name for p in folder.iterdir()) == [
        "dispatch.lock",
        "rejected.json",
    ]
    assert not calls.exists()
    # A wider policy admits a new attempt. It cannot revive the refused one.
    site["overrides"] = dict(
        partition=["compute", "debug", "long"],
        reservation=["weekly", "maint"],
        minutes=1000,
        mem=0,
        cpus_per_task=64,
    )
    gateway(cfg, site, tmp_path, monkeypatch, ssh)
    assert client.call("submit", request) == client.call("observe", request) == refusal
    assert not (folder / "claimed").exists() and not calls.exists()
    fresh = client.call("submit", dict(request, attempt="c" * 32))
    assert calls.exists() == wider == (fresh.get("job") == "320")


def test_site_without_a_policy_refuses_every_override(lab, queue):
    _, site, calls = queue
    del site["overrides"]
    gate = Site(site)
    for index, (key, value) in enumerate(EVERY.items()):
        request = staged(lab, resources={key: value}, attempt=f"{index:032x}")
        refusal = gate.request("submit", request)
        assert refusal["state"] == "FAILED" and refusal["retryable"] is False
        assert refusal["reason"] == (
            "site rejected submission: site does not allow overriding " + key
        )
        assert not (gate.folder(request["attempt"]) / "claimed").exists()
    assert not calls.exists()
    assert gate.request("submit", staged(lab)) == {"state": "QUEUED", "job": "320"}


@pytest.mark.parametrize("backend", ["manual", "direct"])
@pytest.mark.parametrize("resources", [{"minutes": 30}, EVERY, ["minutes"]])
def test_backend_without_batch_flags_refuses_overrides(
    lab, tmp_path, backend, resources
):
    _, site, *_ = lab
    started = tmp_path / "started"
    program = tmp_path / "program"
    executable(program, f"touch {started}")
    # No policy can make these backends honor a request they never read.
    site["overrides"] = POLICY
    if backend == "direct":
        container_site(site)
        site.update(
            backend="direct",
            worker=str(program),
            gpu_count=1,
            isolated=True,
            direct_node="node1",
        )
    gate = Site(site)
    request = staged(lab, resources=resources)
    refusal = gate.request("submit", request)
    assert refusal == dict(
        state="FAILED",
        attempt=AID,
        retryable=False,
        reason="site rejected submission: resource overrides require a batch scheduler",
    )
    folder = gate.folder(AID)
    assert read(folder / "rejected.json") == dict(intent=request, reply=refusal)
    assert not (folder / "claimed").exists() and not started.exists()
    if backend == "manual":
        # An empty request asks for nothing and keeps the earlier behavior.
        for index, empty in enumerate(({}, None)):
            plain = staged(lab, resources=empty, attempt=f"{index:032x}")
            assert gate.request("submit", plain)["state"] == "QUEUED"
            assert read(gate.folder(plain["attempt"]) / "intent.json") == plain
