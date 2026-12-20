"""A direct input has no profile. The site stores and approves it by content."""

import json
import os
import shutil
import socket
from pathlib import Path

import pytest
from collection_agent import worker
from collection_agent.site import Site
from collection_daemon.config import Paths
from collection_daemon.delivery import pack_bundle
from collection_daemon.gateway import Client
from collection_daemon.reconciler import Reconciler
from collection_shared.bundle import describe_bundle
from collection_shared.common import digest, read
from collection_shared.models import identities
from conftest import executable, fake_bundle, gateway, staged

REVISION = "c" * 40
DIGEST = "5" * 64
IMAGE = "fixture@sha256:" + "a" * 64
OTHER = "fixture@sha256:" + "b" * 64
MOUNT = "/models/example"


def forwarded(tmp_path, revision, **meta):
    """What a controller builds and forwards for a direct input, with its intent."""
    folder = tmp_path / "built"
    fake_bundle(folder, revision)
    manifest = folder / "bundle.json"
    manifest.write_text(json.dumps(dict(read(manifest), recipe="1" * 64, **meta)))
    archive = tmp_path / "package.tar"
    pack_bundle(folder, archive)
    built = describe_bundle(folder)
    intent = dict(
        id="r",
        revision=revision,
        bundle=built["bundle"],
        site="test",
        package=dict(digest=digest(archive), size=archive.stat().st_size),
        recipe=built["recipe"],
        image=built["image"],
        models=built["models"],
        part="gemm",
        spec=built["parts"]["gemm"],
        execution="e" * 32,
        attempt="d" * 32,
        node="",
        submitted="2026-01-01T00:00:00",
    )
    return intent, archive, built


def submit(client, intent, archive):
    paths = Paths(archive.parent)
    paths.create()
    shutil.copyfile(archive, paths.bundle(intent["bundle"]))
    return Reconciler({}, None, paths, None).submit(client, intent)


def refused(intent, reason):
    return dict(
        state="FAILED",
        attempt=intent["attempt"],
        retryable=False,
        reason="site rejected submission: " + reason,
    )


@pytest.fixture
def store(tmp_path):
    return Site(dict(root=str(tmp_path / "root"), backend="manual"))


def test_bundle_folder_by_profile_or_by_content(store):
    builds = store.root / "builds" / REVISION
    profile = dict(revision=REVISION, profile="tiny")
    assert store.bundle(profile) == builds / "tiny"
    # The digest that every intent carries never replaces a profile's folder.
    assert store.bundle(dict(profile, bundle=DIGEST)) == builds / "tiny"
    direct = store.bundle(dict(revision=REVISION, bundle=DIGEST))
    assert direct == builds / "_direct" / DIGEST
    # No profile can be named like the folder that holds the direct inputs.
    with pytest.raises(ValueError, match="invalid identifier"):
        store.bundle(dict(revision=REVISION, profile="_direct"))


@pytest.mark.parametrize(
    "profile", [DIGEST, "0" * 64, "5" * 63, "A" * 64, "5" * 64 + ".v2", "flash"]
)
def test_every_profile_name_stays_available(store, profile):
    """A profile that happens to look like a digest is still a profile."""
    request = dict(revision=REVISION, profile=profile, bundle=DIGEST)
    assert store.bundle(request) == store.root / "builds" / REVISION / profile


@pytest.mark.parametrize(
    "bundle",
    [
        "absent",
        None,
        5,
        "",
        "tiny",
        "5" * 63,
        "5" * 65,
        "A" * 64,
        "g" * 64,
        "5" * 64 + "\n",
        "../" + "5" * 61,
        ["5" * 64],
    ],
)
def test_direct_request_needs_a_content_digest(store, bundle):
    request = {"revision": REVISION}
    if bundle != "absent":
        request["bundle"] = bundle
    with pytest.raises(ValueError, match="invalid bundle digest"):
        store.bundle(request)


@pytest.mark.parametrize("ssh", [False, True])
@pytest.mark.parametrize(
    "setting",
    [
        {},
        {"direct_inputs": False},
        {"direct_inputs": "true"},
        {"direct_inputs": 1},
        {"profiles": ["tiny"]},
    ],
)
def test_site_refuses_direct_input_until_it_opts_in(
    lab, tmp_path, monkeypatch, ssh, setting
):
    cfg, site, revision, *_ = lab
    site.update(setting)
    intent, archive, _ = forwarded(tmp_path, revision)
    gateway(cfg, site, tmp_path, monkeypatch, ssh)
    client = Client(cfg["sites"]["test"])
    gate = Site(site)
    assert client.call("installed", intent) == {"bundle": None, "can_install": False}
    # The controller therefore keeps the package and asks for the definitive answer.
    refusal = submit(client, intent, archive)
    assert refusal == refused(intent, "direct inputs are not enabled at this site")
    # A controller that sends the package regardless gets the same answer.
    eager = dict(intent, attempt="c" * 32)
    assert client.call("submit-bundle", eager, archive) == dict(
        refusal, attempt=eager["attempt"]
    )
    for attempt in (intent, eager):
        folder = gate.folder(attempt["attempt"])
        assert read(folder / "rejected.json")["intent"] == attempt
        assert sorted(p.name for p in folder.iterdir()) == [
            "dispatch.lock",
            "rejected.json",
        ]
    # The gateway cannot stage anything independently of a submission.
    with (
        archive.open("rb") as stream,
        pytest.raises(ValueError, match="invalid site operation"),
    ):
        gate.request("install", intent, stream)
    assert not gate.bundle(intent).exists()
    # Opting in admits new attempts. It cannot revive a refused one.
    site["direct_inputs"] = True
    gateway(cfg, site, tmp_path, monkeypatch, ssh)
    assert client.call("installed", intent) == {"bundle": None}
    assert submit(client, intent, archive) == refusal
    assert client.call("observe", intent) == refusal
    assert not (gate.folder(intent["attempt"]) / "claimed").exists()
    fresh = dict(intent, attempt="f" * 32)
    queued = {"state": "QUEUED", "job": fresh["attempt"]}
    assert submit(client, fresh, archive) == queued


@pytest.mark.parametrize("ssh", [False, True])
def test_direct_input_from_first_transfer_to_retrieval(lab, tmp_path, monkeypatch, ssh):
    cfg, site, revision, *_ = lab
    # The profile list keeps governing profiles. It says nothing about direct inputs.
    site.update(direct_inputs=True, profiles=["other"])
    intent, archive, built = forwarded(tmp_path, revision)
    gateway(cfg, site, tmp_path, monkeypatch, ssh)
    client = Client(cfg["sites"]["test"])
    gate = Site(site)
    aid = intent["attempt"]
    queued = {"state": "QUEUED", "job": aid}
    assert client.call("installed", intent) == {"bundle": None}
    assert submit(client, intent, archive) == queued
    # The bundle sits beside the staged profile, named by its own digest.
    stored = gate.bundle(intent)
    assert stored == gate.root / "builds" / revision / "_direct" / intent["bundle"]
    assert digest(stored / "bundle.json") == intent["bundle"]
    assert {p.name for p in stored.parent.parent.iterdir() if p.is_dir()} == {
        "tiny",
        "_direct",
    }
    folder = gate.folder(aid)
    assert (folder / "claimed").is_dir() and read(folder / "intent.json") == intent
    assert client.call("installed", intent) == {"bundle": intent["bundle"]}
    request = dict(revision=revision, bundle=intent["bundle"])
    assert client.call("describe", request) == built
    assert client.call("describe", dict(request, part="gemm")) == built
    # A lost reply is repeated, with or without the package, on the same claim.
    assert submit(client, intent, archive) == queued
    assert client.call("submit-bundle", intent, archive) == queued
    assert client.call("recover", intent) == queued
    # The scheduler starts the worker with nothing but the attempt.
    sealed = gate.work(aid)
    assert sealed["state"] == "SEALED" and sealed["attempt"] == aid
    assert (sealed["bundle"], sealed["revision"]) == (intent["bundle"], revision)
    assert sealed["part"] == "gemm" and sealed["runs"] == [1]
    # Once the worker ran, every answer also says where the scheduler placed it.
    placed = sealed | {"job": aid, "host": socket.gethostname().split(".")[0]}
    for action in ("observe", "submit", "recover"):
        assert client.call(action, intent) == placed
    fetched = tmp_path / "fetched.sqlite"
    client.call("retrieve", intent, fetched)
    assert digest(fetched) == sealed["digest"]
    assert fetched.stat().st_size == sealed["size"]


@pytest.mark.parametrize("ssh", [False, True])
def test_direct_input_recovers_without_measuring_again(lab, tmp_path, monkeypatch, ssh):
    cfg, site, revision, *_ = lab
    site["direct_inputs"] = True
    intent, archive, _ = forwarded(tmp_path, revision)
    gateway(cfg, site, tmp_path, monkeypatch, ssh)
    client = Client(cfg["sites"]["test"])
    gate = Site(site)
    aid = intent["attempt"]
    assert submit(client, intent, archive)["state"] == "QUEUED"
    publish = worker.publish

    def interrupted(path, value):
        if path.name == "complete.json":
            raise OSError("worker lost its store")
        return publish(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(worker, "publish", interrupted)
        with pytest.raises(OSError, match="lost its store"):
            gate.work(aid)
    host = socket.gethostname().split(".")[0]
    assert client.call("observe", intent) == dict(state="STAGED", job=aid, host=host)
    shutil.rmtree(site["scratch"])
    monkeypatch.setattr(worker, "collect", lambda *args: pytest.fail("measured twice"))
    sealed = client.call("recover", intent)
    assert sealed["state"] == "SEALED" and sealed["bundle"] == intent["bundle"]
    placed = gate.work(aid) | {"job": aid, "host": host}
    assert placed == sealed == client.call("observe", intent)


def test_stored_bundle_answers_only_to_its_own_digest(lab, tmp_path):
    _, site, revision, *_ = lab
    site["direct_inputs"] = True
    intent, archive, _ = forwarded(tmp_path, revision)
    client = Client(site)
    first = dict(intent, attempt="a" * 32)
    assert client.call("submit-bundle", first, archive)["state"] == "QUEUED"
    assert client.call("submit-bundle", first, archive)["job"] == first["attempt"]
    manifest = Site(site).bundle(intent) / "bundle.json"
    manifest.write_bytes(manifest.read_bytes() + b"\n")
    assert client.call("installed", intent)["bundle"] != intent["bundle"]
    assert client.call("submit", intent) == refused(intent, "changed build")
    other = dict(intent, attempt="c" * 32)
    assert client.call("submit-bundle", other, archive) == refused(
        other, "immutable build collision"
    )


def test_opt_in_does_not_widen_profile_policy(lab):
    _, site, *_ = lab
    site.update(direct_inputs=True, profiles=["other"])
    gate = Site(site)
    intent = staged(lab)
    assert gate.request("submit", intent) == refused(intent, "unapproved site profile")
    site["profiles"] = ["tiny"]
    fresh = staged(lab, attempt="c" * 32)
    assert gate.request("submit", fresh) == {"state": "QUEUED", "job": "c" * 32}


@pytest.fixture
def queue(lab, tmp_path, monkeypatch):
    """A Slurm site that admits direct inputs, and one forwarded package for it."""
    cfg, site, revision, *_ = lab
    model = tmp_path / "model"
    model.mkdir()
    (model / "weights").write_bytes(b"fixture")
    intent, archive, _ = forwarded(
        tmp_path,
        revision,
        image=IMAGE,
        model_paths={"target/example": MOUNT},
        models=identities({"target/example": str(model)}),
    )
    site.update(
        backend="slurm",
        worker="/worker",
        direct_inputs=True,
        images=[IMAGE],
        model_mounts={MOUNT: str(model)},
        profiles=["other"],
    )
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    executable(tmp_path / "sbatch", f"echo sent >> {tmp_path}/sent\necho 77")
    executable(
        tmp_path / "sacct", f'echo "77|collection-agent-{intent["attempt"]}|PENDING"'
    )
    executable(tmp_path / "squeue", "exit 0")
    return cfg, site, intent, archive


@pytest.mark.parametrize("ssh", [False, True])
def test_batch_site_claims_direct_input_after_its_own_checks(
    queue, tmp_path, monkeypatch, ssh
):
    cfg, site, intent, archive = queue
    gateway(cfg, site, tmp_path, monkeypatch, ssh)
    client = Client(cfg["sites"]["test"])
    queued = {"state": "QUEUED", "job": "77"}
    assert submit(client, intent, archive) == queued
    gate = Site(site)
    folder = gate.folder(intent["attempt"])
    assert digest(gate.bundle(intent) / "bundle.json") == intent["bundle"]
    assert (folder / "claimed").is_dir() and read(folder / "intent.json") == intent
    # The replica was verified before the claim, as for a profile.
    replica = {"target/example": site["model_mounts"][MOUNT]}
    assert read(folder / "models.json") == identities(replica, hashes=False)
    assert submit(client, intent, archive) == queued
    assert (tmp_path / "sent").read_text().splitlines() == ["sent"]


@pytest.mark.parametrize("ssh", [False, True])
def test_model_of_the_site_alone_is_claimed_without_being_read(
    queue, lab, tmp_path, monkeypatch, ssh
):
    """Only a compute node may hold the weights: the gateway opens none of them."""
    cfg, site, _, _ = queue
    snapshot = "/models/hub/models--lab--tiny/snapshots/01"
    (tmp_path / "built").rename(tmp_path / "first")
    (tmp_path / "package.tar").unlink()
    intent, archive, built = forwarded(
        tmp_path, lab[2], image=IMAGE, model_paths={"target/tiny": snapshot}
    )
    assert built["models"] == intent["models"] == {}
    # The directory the site names is on its compute nodes, not on this host.
    site["model_mounts"] = {"/models/hub": str(tmp_path / "node-local")}
    gateway(cfg, site, tmp_path, monkeypatch, ssh)
    client = Client(cfg["sites"]["test"])
    assert submit(client, intent, archive) == {"state": "QUEUED", "job": "77"}
    folder = Site(site).folder(intent["attempt"])
    assert (folder / "claimed").is_dir() and read(folder / "models.json") == {}


@pytest.mark.parametrize("ssh", [False, True])
@pytest.mark.parametrize(
    "policy,reason",
    [
        ({"direct_inputs": False}, "direct inputs are not enabled at this site"),
        ({"images": []}, "image not staged"),
        ({"images": [OTHER]}, "image not staged"),
        ({"model_mounts": {}}, "unapproved model mount"),
        ({"gpu": "other"}, "wrong site GPU class"),
        ({"gpu_count": 8, "whole_node": True}, "no prepared full load for whole node"),
        ({"overrides": {}}, "site does not allow overriding minutes"),
    ],
)
def test_batch_site_policy_still_guards_direct_input(
    queue, tmp_path, monkeypatch, ssh, policy, reason
):
    cfg, site, intent, archive = queue
    site.update(policy)
    if "overrides" in policy:
        intent["resources"] = {"minutes": 30}
    gateway(cfg, site, tmp_path, monkeypatch, ssh)
    client = Client(cfg["sites"]["test"])
    refusal = submit(client, intent, archive)
    assert refusal == refused(intent, reason)
    folder = Site(site).folder(intent["attempt"])
    assert read(folder / "rejected.json") == dict(intent=intent, reply=refusal)
    assert not (folder / "claimed").exists() and not (tmp_path / "sent").exists()
    assert submit(client, intent, archive) == refusal


@pytest.mark.parametrize(
    "edit,reason",
    [
        ({"image": ""}, "image not staged"),
        ({"image": None}, "image not staged"),
        ({"image": OTHER}, "image not staged"),
        ("image", "image not staged"),
        ("package", "direct inputs require an automatic build"),
    ],
)
def test_direct_intent_declares_its_image_and_package(queue, tmp_path, edit, reason):
    _, site, intent, archive = queue
    if isinstance(edit, dict):
        intent.update(edit)
    else:
        del intent[edit]
    gate = Site(site)
    # Nothing is transferred for an intent the site would refuse anyway.
    assert gate.installed(intent) == {"bundle": None, "can_install": False}
    assert submit(Client(site), intent, archive) == refused(intent, reason)
    assert not gate.bundle(intent).exists() and not (tmp_path / "sent").exists()
    assert not (gate.folder(intent["attempt"]) / "claimed").exists()


@pytest.mark.parametrize(
    "images,reason",
    [([OTHER], "unapproved execution image"), ([IMAGE, OTHER], "changed build")],
)
def test_package_contents_decide_not_the_declared_image(
    queue, tmp_path, images, reason
):
    _, site, intent, archive = queue
    site["images"] = images
    intent["image"] = OTHER
    gate = Site(site)
    assert gate.installed(intent) == {"bundle": None}
    assert submit(Client(site), intent, archive) == refused(intent, reason)
    assert not (gate.folder(intent["attempt"]) / "claimed").exists()
    assert not (tmp_path / "sent").exists()


def test_changed_replica_stops_direct_input_before_claim(queue, tmp_path):
    _, site, intent, archive = queue
    Path(site["model_mounts"][MOUNT], "weights").write_bytes(b"changed")
    gate = Site(site)
    reason = "changed model or draft contents"
    assert submit(Client(site), intent, archive) == refused(intent, reason)
    assert not gate.bundle(intent).exists() and not (tmp_path / "sent").exists()
    assert not (gate.folder(intent["attempt"]) / "claimed").exists()
