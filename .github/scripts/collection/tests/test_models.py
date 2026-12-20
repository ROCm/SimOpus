"""Model content is an input. Mount names alone have no compatibility meaning."""

import errno
import hashlib
import json
import os
import shutil
import struct
from pathlib import Path

import pytest
from collection_agent import checkpoints, worker
from collection_agent.site import Site
from collection_daemon import snapshot
from collection_daemon.delivery import recipe_id
from collection_shared import models
from collection_shared.common import digest, encode, read
from conftest import container_site, staged


def sha_of(value):
    return hashlib.sha256(encode(value)).hexdigest()


def with_models(lab, tmp_path, *, config_file=False):
    cfg, site, rev, *_ = lab
    root = Path(site["root"]) / "builds" / rev / "tiny"
    bundle = root / "bundle.json"
    meta = read(bundle)
    meta.update(models={}, model_paths={})
    for role in ("target/model", "draft"):
        model = tmp_path / role
        model.mkdir(parents=True)
        weights = model / "weights.bin"
        weights.write_bytes(b"fixture")
        entries = [["weights.bin", digest(weights)]]
        if config_file:
            config = model / "config.json"
            config.write_bytes(b"{}")
            entries.insert(0, ["config.json", digest(config)])
        meta["models"][role] = sha_of(entries)
        meta["model_paths"][role] = str(model)
    launch = dict(
        checkpoint={"model": meta["model_paths"]["target/model"]},
        engine_arguments={"speculative_draft_model_path": meta["model_paths"]["draft"]},
    )
    cli = root / "lib/simopus.py"
    cli.write_text(
        cli.read_text().replace("plan=dict(", f"plan=dict(launch={launch!r},")
    )
    meta["files"]["lib/simopus.py"] = digest(cli)
    bundle.write_text(json.dumps(meta))
    return meta


def same_metadata(monkeypatch, weights):
    """Model two equal-size writes within one filesystem clock tick."""
    before = weights.stat()

    def frozen(stat):
        def get(*args, **kwargs):
            info = stat(*args, **kwargs)
            if (info.st_dev, info.st_ino) == (before.st_dev, before.st_ino):
                assert info.st_size == before.st_size
                return before
            return info

        return get

    for key in ("stat", "lstat", "fstat"):
        monkeypatch.setattr(os, key, frozen(getattr(os, key)))


@pytest.mark.parametrize("role", ["target/model", "draft"])
@pytest.mark.parametrize("check", ["proof", "cache", "recipe"])
def test_equal_size_rewrite_invalidates_model_identity(
    lab, tmp_path, role, check, monkeypatch
):
    meta = with_models(lab, tmp_path)
    paths = meta["model_paths"]
    weights = Path(paths[role]) / "weights.bin"
    same_metadata(monkeypatch, weights)
    cache = tmp_path / "verified-models"
    settings = dict(root=str(tmp_path), profiles={"tiny": {"extra_models": paths}})
    approved = recipe_id(settings, "tiny")
    proof = models.verify_models(meta, cache=cache)
    before = digest(weights)
    weights.write_bytes(b"changed")
    assert digest(weights) != before
    if check == "proof":
        with pytest.raises(ValueError, match="model"):
            models.verify_models(meta, proof=proof)
    elif check == "cache":
        actual = models.identities(paths, cache=cache)
        assert actual[role] == sha_of([["weights.bin", digest(weights)]])
        assert actual != meta["models"]
    else:
        assert recipe_id(settings, "tiny") != approved


@pytest.mark.parametrize("role", ["target/model", "draft"])
def test_model_replacement_before_queue_and_after_claim(
    lab, tmp_path, role, monkeypatch
):
    cfg, s, *_ = lab
    meta = with_models(lab, tmp_path)
    a = staged(lab)
    site = Site(s)
    weights = tmp_path / role / "weights.bin"
    same_metadata(monkeypatch, weights)
    s["model_mounts"] = {path: path for path in meta["model_paths"].values()}
    site.prime()
    weights.write_bytes(b"changed")
    with pytest.raises(ValueError, match="model"):
        site.submit(a)
    assert not (site.folder(a["attempt"]) / "claimed").exists()
    weights.write_bytes(b"fixture")
    site.submit(a)
    assert a["models"] == meta["models"]
    assert str(tmp_path) not in str(a)
    weights.write_bytes(b"changed")
    with pytest.raises(ValueError, match="model"):
        site.work(a["attempt"])
    assert not (site.folder(a["attempt"]) / "started").exists()


@pytest.mark.parametrize("role", ["target/model", "draft"])
@pytest.mark.parametrize("when", ["before", "after"])
def test_equal_size_rewrite_at_worker_boundary_cannot_seal(
    lab, tmp_path, role, when, monkeypatch
):
    cfg, s, *_ = lab
    meta = with_models(lab, tmp_path)
    weights = tmp_path / role / "weights.bin"
    same_metadata(monkeypatch, weights)
    s["model_mounts"] = {path: path for path in meta["model_paths"].values()}
    site = Site(s)
    site.prime()
    intent = staged(lab)
    aid = intent["attempt"]
    assert site.submit(intent)["state"] == "QUEUED"
    folder = site.folder(aid)
    if when == "before":
        weights.write_bytes(b"changed")
        with pytest.raises(ValueError, match="model"):
            site.work(aid)
        assert not (folder / "started").exists()
    else:
        collect = worker.collect

        def replace_after_collect(*args):
            code = collect(*args)
            assert code == 0
            weights.write_bytes(b"changed")
            return code

        monkeypatch.setattr(worker, "collect", replace_after_collect)
        assert site.work(aid)["state"] == "FAILED"
        assert (folder / "started").exists()
    failure = read(folder / "failed.json")
    assert "model replica" in failure["reason"] and not failure["retryable"]
    assert not (folder / "complete.json").exists()
    assert Site(lab[1]).observe(intent)["state"] == "FAILED"


def leaf(site, models, key):
    return dict(
        source="upstream",
        revision="b" * 40,
        gpu="mi355x",
        framework="0.5.22",
        image=None,
        request=key,
        part="x",
        attempt=key,
        models=models,
        site=site,
        facts={"models": models},
        size=10,
        digest=key * 64,
    )


def test_snapshot_rejects_mixed_target_or_draft_but_accepts_replicas(lab, tmp_path):
    meta = with_models(lab, tmp_path)
    models = meta["models"]
    a = leaf("test", models, "a")
    b = leaf("host", models, "b")
    snapshot.check([a, b])
    for key in models:
        different = {**models, key: "c" * 64}
        with pytest.raises(ValueError, match="model"):
            snapshot.check([a, dict(b, models=different, facts={"models": different})])
        with pytest.raises(ValueError, match="model"):
            snapshot.check([a, dict(b, facts={"models": different})])
    with pytest.raises(ValueError):
        snapshot.check([a, dict(b, revision="d" * 40)])


def test_checkpoint_digest_tracks_bytes_and_relative_names_only(lab, tmp_path):
    from collection_shared.models import identities

    meta = with_models(lab, tmp_path)
    copy = tmp_path / "elsewhere"
    shutil.copytree(tmp_path / "target/model", copy)
    paths = dict(meta["model_paths"])
    paths["target/model"] = str(copy)
    assert identities(paths) == meta["models"]
    (copy / "weights.bin").rename(copy / "other.bin")
    assert identities(paths) != meta["models"]
    # A link is a file of the tree, with the bytes of the file it names.
    (copy / "other.bin").rename(tmp_path / "blob")
    (copy / "weights.bin").symlink_to(tmp_path / "blob")
    assert identities(paths) == meta["models"]
    (copy / "other.bin").symlink_to("weights.bin")
    assert identities(paths) != meta["models"]


def cached_model(cache):
    """Build a model as a Hugging Face cache keeps it, and return its snapshot."""
    snapshot = cache / "models--lab--tiny/snapshots/0123abcd"
    (snapshot / "encoding").mkdir(parents=True)
    files = {
        "config.json": b"{}",
        "model-00001-of-00002.safetensors": b"first shard",
        "model-00002-of-00002.safetensors": b"second shard",
        "encoding/tokens.json": b"[]",
    }
    for number, (name, content) in enumerate(files.items()):
        # A snapshot links to the blobs of its model, which link to the shared blobs.
        shared = cache / "blobs" / f"{number:02x}" / f"blob{number}"
        shared.parent.mkdir(parents=True, exist_ok=True)
        shared.write_bytes(content)
        own = cache / "models--lab--tiny/blobs" / f"blob{number}"
        own.parent.mkdir(exist_ok=True)
        own.symlink_to(Path("../../blobs") / shared.relative_to(cache / "blobs"))
        link = snapshot / name
        link.symlink_to(Path(os.path.relpath(own, link.parent)))
    return snapshot


def test_cache_snapshot_of_links_is_the_model_its_files_are(tmp_path):
    from collection_shared.models import identities

    snapshot = cached_model(tmp_path / "cache")
    copy = tmp_path / "copy"
    shutil.copytree(snapshot, copy)
    assert not any(file.is_symlink() for file in copy.rglob("*"))
    linked = {"target/tiny": str(snapshot)}
    assert identities(linked) == identities({"target/tiny": str(copy)})
    stamps = identities(linked, hashes=False)
    # Another blob under the same name is another model, and another stamp.
    blob = tmp_path / "cache/blobs/01/blob1"
    blob.rename(blob.with_name("kept"))
    blob.write_bytes(b"other shard")
    assert identities(linked) != identities({"target/tiny": str(copy)})
    assert identities(linked, hashes=False) != stamps


def test_model_folder_link_is_read_as_the_folder_it_names(tmp_path):
    from collection_shared.models import identities

    plain, linked, shared = (tmp_path / name for name in ("plain", "linked", "shared"))
    for root in (plain / "tokenizer", shared, linked):
        root.mkdir(parents=True)
    for folder in (plain / "tokenizer", shared):
        (folder / "vocabulary").write_bytes(b"tokens")
    for root in (plain, linked):
        (root / "config.json").write_bytes(b"{}")
    (linked / "tokenizer").symlink_to(shared, target_is_directory=True)
    paths = {"target/tiny": str(linked)}
    assert identities(paths) == identities({"target/tiny": str(plain)})
    # The directory a job names may be a link itself.
    alias = tmp_path / "alias"
    alias.symlink_to(linked, target_is_directory=True)
    assert identities({"target/tiny": str(alias)}) == identities(paths)
    (shared / "again").symlink_to(linked, target_is_directory=True)
    with pytest.raises(ValueError, match="model folder links to itself"):
        identities(paths)
    (shared / "again").unlink()
    (shared / "gone").symlink_to(tmp_path / "missing")
    with pytest.raises(ValueError, match="unexpected model file"):
        identities(paths)


def test_model_a_build_was_not_shown_is_named_but_never_read(tmp_path, monkeypatch):
    shown, away = tmp_path / "shown", tmp_path / "away"
    shown.mkdir()
    (shown / "weights").write_bytes(b"fixture")
    paths = {"target/tiny": str(shown), "draft": str(away)}
    assert models.held(paths) == {"target/tiny": str(shown)}
    identity = models.identities(models.held(paths))
    meta = dict(model_paths=paths, models=identity, image="fixture")
    stamps = models.verify_models(meta)
    assert stamps.keys() == {"target/tiny"}
    assert models.verify_models(meta, proof=stamps) == stamps
    # A site keeps both elsewhere, and checks the one whose identity is recorded.
    replica = tmp_path / "replica"
    shutil.copytree(shown, replica)
    mounts = {str(shown): str(replica), str(away): str(tmp_path / "node-local")}
    assert models.verify_models(meta, mounts).keys() == {"target/tiny"}
    (replica / "weights").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed model or draft contents"):
        models.verify_models(meta, mounts)
    # Without any recorded identity no file of a model is opened.
    monkeypatch.setattr(models, "manifest", lambda *_, **__: pytest.fail("read"))
    assert models.verify_models(dict(meta, models={}), mounts) == {}
    with pytest.raises(ValueError, match="unbound model identity"):
        models.verify_models(dict(meta, models={"other": "0" * 64}))
    with pytest.raises(ValueError, match="model remapping needs a container"):
        models.verify_models(dict(meta, models={}, image=None), mounts)


MOUNTS = {"/models/hub": "/data/cache", "/weights/own": "/srv/own", "/m": "/w"}


@pytest.mark.parametrize(
    "path,local",
    [
        ("/models/hub", "/data/cache"),
        ("/models/hub/models--lab--tiny/snapshots/01", None),
        ("/weights/own", "/srv/own"),
        ("/weights/own/tiny", "/srv/own/tiny"),
        ("/m", "/w"),
        ("/models/hubs/tiny", "/models/hubs/tiny"),
        ("/models", "/models"),
        ("/elsewhere/models/hub", "/elsewhere/models/hub"),
        # ".." would lead out of the directory a site names: such a path is in none.
        ("/models/hub/../../etc", "/models/hub/../../etc"),
        ("/weights/own/..", "/weights/own/.."),
    ],
)
def test_site_names_a_model_directory_or_one_above_it(path, local):
    if local is None:
        local = "/data/cache/models--lab--tiny/snapshots/01"
    known = local != path
    models.check_mounts(MOUNTS)
    assert models.replica(path, MOUNTS) == local
    assert models.approved([path], MOUNTS) is known
    assert models.approved(["/m", path], list(MOUNTS)) is known
    assert (models.mount(path, MOUNTS) is not None) is known
    assert models.replica(path, None) == models.replica(path, {}) == path
    assert not models.approved([path], [])
    assert models.approved([], MOUNTS) and models.approved([], [])


@pytest.mark.parametrize(
    "mounts,reason",
    [
        # The inner directory would hide what the outer one holds on the host.
        ({"/models": "/cache", "/models/draft": "/new"}, "inside another"),
        ({"/models/hub": "/a", "/models/hub/": "/b"}, "inside another"),
        ({"/models///": "/parent", "/models/x": "/child"}, "inside another"),
        # Docker reads a relative source as the name of a volume.
        ({"/models": "cache"}, "invalid model_mounts"),
        ({"models": "/cache"}, "invalid model_mounts"),
        ({"/models/../etc": "/cache"}, "invalid model_mounts"),
        ({"/models": "/cache/../.."}, "invalid model_mounts"),
        ({"/a:b": "/c"}, "invalid model_mounts"),
        ({"/models": None}, "invalid model_mounts"),
        (["/models"], "invalid model_mounts"),
    ],
)
def test_site_refuses_model_mounts_that_show_other_files(lab, mounts, reason):
    with pytest.raises(ValueError, match=reason):
        models.check_mounts(mounts)
    with pytest.raises(ValueError, match=reason):
        Site(dict(lab[1], model_mounts=mounts))


def test_model_link_out_of_its_mount_is_not_the_file_the_collector_reads(tmp_path):
    """The collector follows a link inside the container, the site on the host."""
    cache, other = tmp_path / "cache", tmp_path / "other"
    for folder in (cache / "target", cache / "draft", other):
        folder.mkdir(parents=True)
    (cache / "draft/weights").write_bytes(b"what the host holds beside the model")
    (other / "weights").write_bytes(b"what another directory holds")
    (cache / "target/config").write_bytes(b"{}")
    target = cache / "target"
    (target / "weights").symlink_to("../draft/weights")
    identity = models.identities({"target/tiny": str(target)})
    meta = dict(
        model_paths={"target/tiny": "/models/target"}, models=identity, image="fixture"
    )
    # Mounted whole, the cache shows the container the same file behind the link.
    assert models.verify_models(meta, {"/models": str(cache)})
    # Mounted alone, the model directory does not hold the file its link names.
    with pytest.raises(ValueError, match="model link leaves its mount"):
        models.verify_models(meta, {"/models/target": str(target)})
    (target / "weights").unlink()
    (target / "weights").symlink_to(other / "weights")
    with pytest.raises(ValueError, match="model link leaves its mount"):
        models.verify_models(meta, {"/models": str(cache)})


def test_worker_mounts_no_model_its_own_settings_do_not_name(lab, tmp_path):
    """What admitted an attempt may have named a mount that this host does not."""
    cfg, s, rev, *_ = lab
    container_site(s)
    bundle = Path(s["root"]) / "builds" / rev / "tiny" / "bundle.json"
    paths = {"target/tiny": "/models/hub/tiny"}
    bundle.write_text(json.dumps(read(bundle) | dict(model_paths=paths, models={})))
    s["model_mounts"] = {"/models/hub": str(tmp_path / "node-local")}
    intent = staged(lab)
    site = Site(s)
    assert site.submit(intent)["state"] == "QUEUED"
    # The compute node, or a later edit, has settings without that mount.
    s["model_mounts"] = {}
    folder = site.folder(intent["attempt"])
    failed = Site(s).work(intent["attempt"])
    assert (failed["state"], failed["retryable"]) == ("FAILED", False)
    assert failed["reason"] == "unapproved site model mount"
    assert not (folder / "started").exists()
    assert not (Path(s["scratch"]) / intent["attempt"]).exists()


def test_profile_of_a_model_that_only_sites_hold_has_a_recipe(lab, tmp_path):
    model = tmp_path / "held"
    model.mkdir()
    (model / "weights").write_bytes(b"fixture")
    settings = {
        "root": str(tmp_path / "builder"),
        "profiles": {"tiny": {"extra_models": {"target/tiny": "/node-local/model"}}},
    }
    away = recipe_id(settings, "tiny")
    settings["profiles"]["tiny"]["extra_models"] = {"target/tiny": str(model)}
    held = recipe_id(settings, "tiny")
    (model / "weights").write_bytes(b"changed")
    assert len({away, held, recipe_id(settings, "tiny")}) == 3


def test_preverified_models_do_not_reread_weights_on_submission(
    lab, tmp_path, monkeypatch
):
    cfg, site, *_ = lab
    meta = with_models(lab, tmp_path, config_file=True)
    site["model_mounts"] = {path: path for path in meta["model_paths"].values()}
    measurements = {
        (Path(p) / "weights.bin").stat().st_ino: bytes([n]) * (32 * n)
        for n, p in enumerate(site["model_mounts"], start=1)
    }

    def measure(fd, command, buf, mutate):
        assert command == 0xC0046686 and mutate
        assert struct.unpack_from("=HH", buf) == (0, 64)
        value = measurements.get(os.fstat(fd).st_ino)
        if value is None:
            raise OSError(errno.ENODATA, "ordinary file")
        struct.pack_into("=HH", buf, 0, len(value) // 32, len(value))
        buf[4 : 4 + len(value)] = value
        return 0

    monkeypatch.setattr(models.fcntl, "ioctl", measure)
    assert sorted(Site(site).prime()) == sorted(meta["models"].values())
    intent = staged(lab)
    stream_digest = models.stream_digest
    reads = []

    def check_read(stream):
        inode = os.fstat(stream.fileno()).st_ino
        assert inode not in measurements, "preverified immutable weights read again"
        reads.append(inode)
        return stream_digest(stream)

    with monkeypatch.context() as patch:
        patch.setattr(models, "stream_digest", check_read)
        assert Site(site).submit(intent)["state"] == "QUEUED"
        assert Site(site).work(intent["attempt"])["state"] == "SEALED"
    # Each ordinary config is read at submission, start and completion.
    for path in site["model_mounts"]:
        assert reads.count((Path(path) / "config.json").stat().st_ino) == 3
    replacement = tmp_path / "new.bin"
    replacement.write_bytes(b"changed")
    measurements[replacement.stat().st_ino] = b"z" * 32
    replacement.replace(tmp_path / "draft/weights.bin")
    with pytest.raises(ValueError, match="model"):
        Site(site).submit(staged(lab, attempt="a" * 32))


def test_invalid_bundle_input_never_reads_a_path_outside_the_bundle(lab):
    from collection_shared.bundle import inspect_bundle

    cfg, s, rev, *_ = lab
    root = Path(s["root"]) / "builds" / rev / "tiny"
    meta = read(root / "bundle.json")
    meta["parts"]["gemm"]["input"] = "../escape"
    (root / "bundle.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="input"):
        inspect_bundle(root)


def test_model_hashing_uses_the_regular_file_reader(tmp_path):
    from collection_shared.common import InvalidReceipt
    from collection_shared.models import content_digest

    path = tmp_path / "weights"
    path.write_bytes(b"data")
    info = path.stat()
    path.unlink()
    path.mkdir()
    with pytest.raises(InvalidReceipt, match="weights"):
        content_digest(path, info, None)


def test_site_only_prepares_trained_targets_in_an_approved_snapshot(
    tmp_path, monkeypatch
):
    repo, revision = "org/model", "1" * 40
    relative = f"models--org--model/snapshots/{revision}"
    role = "target/" + repo
    policy = {"python": "/trusted/python", "snapshots": {repo: revision}}
    spec = {"checkpoints": {repo: True}}
    meta = {
        "mounts": {"/hub": str(tmp_path)},
        "model_paths": {role: "/hub/" + relative},
    }
    calls = []

    def run(cmd, **options):
        calls.append((cmd, options))
        return checkpoints.subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(checkpoints.subprocess, "run", run)
    monkeypatch.setenv("HF_TOKEN", "do-not-pass")
    monkeypatch.setenv("PYTHONPATH", "/bundle")
    checkpoints.prepare_weights(meta, {}, policy)
    checkpoints.prepare_weights(meta, {"checkpoints": {repo: False}}, policy)
    checkpoints.prepare_weights(meta, spec, None)
    checkpoints.prepare_weights(meta | {"models": {role: "f" * 64}}, spec, policy)
    checkpoints.prepare_weights(
        meta | {"model_paths": {role: "/hub/custom"}}, spec, policy
    )
    checkpoints.prepare_weights(meta, spec, policy | {"snapshots": {repo: "2" * 40}})
    assert not calls
    checkpoints.prepare_weights(meta, spec, policy)
    [(cmd, options)] = calls
    assert cmd[:3] == ["/trusted/python", "-IB", "-c"]
    assert cmd[-2:] == [repo, str(tmp_path / relative)]
    assert options["cwd"] == "/"
    assert not {"HF_TOKEN", "PYTHONPATH"} & options["env"].keys()
    assert options["stderr"] == options["stdout"] == checkpoints.subprocess.DEVNULL
    assert "do-not-pass" not in str(calls)
    (tmp_path / "models--org--model").symlink_to(tmp_path.parent)
    with pytest.raises(ValueError, match="links outside"):
        checkpoints.prepare_weights(meta, spec, policy)


@pytest.mark.parametrize(
    "python,repo,revision",
    [
        ("python", "org/model", "1" * 40),
        ("/bin/python", "org/..", "1" * 40),
        ("/bin/python", "org/model", "main"),
    ],
)
def test_site_rejects_unpinned_or_unsafe_downloads(python, repo, revision):
    with pytest.raises(ValueError, match="model_downloads"):
        models.check_downloads({"python": python, "snapshots": {repo: revision}})


@pytest.mark.parametrize("path", ["relative", "/", "/mnt/../tmp", "/tmp:a", None])
def test_private_cache_needs_an_absolute_directory(path):
    with pytest.raises(ValueError, match="private_cache"):
        models.check_downloads(
            dict(python="/bin/python", snapshots={}, private_cache=path)
        )


@pytest.fixture
def private_hub(tmp_path, monkeypatch):
    model, revision = "org/model", "e" * 40
    relative = models.snapshot_path(model, revision)
    primary = tmp_path / "shared"
    primary.mkdir()
    private = tmp_path / "private"
    policy = dict(
        python="/site/python", snapshots={model: revision}, private_cache=str(private)
    )
    meta = dict(
        mounts={"/hub": str(primary)},
        model_paths={"target/" + model: "/hub/" + str(relative)},
    )
    spec = dict(checkpoints={model: True})
    calls = []

    def prepare(cmd, **options):
        assert cmd[:3] == ["/site/python", "-IB", "-c"]
        mode, repo, path = cmd[-3:]
        assert repo == model
        calls.append((mode, Path(path)))
        assert options["stderr"] == options["stdout"] == checkpoints.subprocess.DEVNULL
        if mode == "probe":
            code = 0 if (Path(path) / "model.safetensors").exists() else 3
        else:
            assert mode == "prepare"
            Path(path).mkdir(parents=True, exist_ok=True)
            (Path(path) / "model.safetensors").write_bytes(b"fixture")
            code = 0
        return checkpoints.subprocess.CompletedProcess(cmd, code)

    access = os.access
    monkeypatch.setattr(
        checkpoints.os,
        "access",
        lambda path, mode: path != primary and access(path, mode),
    )
    monkeypatch.setattr(checkpoints.subprocess, "run", prepare)
    return meta, spec, policy, primary, private, relative, calls


def test_read_only_cache_hit_and_tokenizer_need_no_private_directory(private_hub):
    meta, spec, policy, primary, private, relative, calls = private_hub
    assert (
        checkpoints.prepare_weights(meta, {"checkpoints": {"org/model": False}}, policy)
        is None
    )
    assert not calls
    (primary / relative).mkdir(parents=True)
    (primary / relative / "model.safetensors").write_bytes(b"fixture")
    assert checkpoints.prepare_weights(meta, spec, policy) is None
    assert calls == [("probe", primary / relative)]
    assert not private.exists()


def test_private_repository_keeps_other_mounts_and_reports_hits(
    private_hub, tmp_path, monkeypatch
):
    meta, spec, policy, primary, private, relative, calls = private_hub
    meta["model_paths"]["draft"] = "/hub/models--org--draft/snapshots/2"
    meta["models"] = {"draft": "a" * 64}
    meta["mounts"]["/other"] = "/opt/other"
    mounts = checkpoints.prepare_weights(meta, spec, policy)
    assert calls == [("probe", primary / relative), ("prepare", private / relative)]
    assert not list(primary.iterdir())
    assert private.stat().st_mode & 0o777 == 0o700
    assert mounts == {
        "/hub/models--org--model": str(private / "models--org--model"),
        "/hub/models--org--draft": str(primary / "models--org--draft"),
        "/other": "/opt/other",
    }
    assert meta["mounts"]["/hub"] == str(primary)
    models.check_mounts(mounts)
    command, _ = worker.command(
        tmp_path, tmp_path / "work", dict(meta, mounts=mounts, image="fixture"), ["-m"]
    )
    assert f"{private}/models--org--model:/hub/models--org--model:ro" in command
    assert f"{primary}/models--org--draft:/hub/models--org--draft:ro" in command
    assert f"{primary}:/hub:ro" not in command

    def observe(cmd, **options):
        assert str(private / relative) in json.loads(cmd[-1])["org/model"]
        return b'{"org/model": {"weights":true,"files":true}}'

    monkeypatch.setattr(checkpoints.subprocess, "check_output", observe)
    site = dict(
        model_mounts=meta["mounts"],
        model_downloads=policy,
        root=str(tmp_path),
        nodes=["n"],
    )
    checkpoints.report_cache(site, "n")
    assert checkpoints.cache_hints(site, "n")["org/model"]["weights"]


def test_private_cache_cannot_replace_a_verified_input(private_hub):
    meta, spec, policy, *_ = private_hub
    meta["model_paths"]["draft"] = "/hub/models--org--model/snapshots/2"
    meta["models"] = {"draft": "a" * 64}
    with pytest.raises(ValueError, match="verified model"):
        checkpoints.prepare_weights(meta, spec, policy)


@pytest.mark.parametrize("unsafe", ["public", "link", "repository"])
def test_private_cache_must_be_private_and_confined(private_hub, tmp_path, unsafe):
    meta, spec, policy, primary, private, relative, calls = private_hub
    if unsafe == "link":
        private.symlink_to(primary)
    else:
        private.mkdir(mode=0o700)
        if unsafe == "public":
            private.chmod(0o755)
        else:
            (private / relative.parts[0]).symlink_to(tmp_path)
    with pytest.raises(ValueError, match="unsafe private|links outside"):
        checkpoints.prepare_weights(meta, spec, policy)
    assert calls == [("probe", primary / relative)]


def test_worker_uses_prepared_mounts_only_for_the_measurement(
    lab, tmp_path, monkeypatch
):
    _, settings, rev, *_ = lab
    container_site(settings)
    bundle = Path(settings["root"]) / "builds" / rev / "tiny" / "bundle.json"
    primary = str(tmp_path / "primary")
    private = str(tmp_path / "private" / "models--org--model")
    root = "/hub/models--org--model"
    paths = {"target/org/model": root + "/snapshots/" + "f" * 40}
    bundle.write_text(json.dumps(read(bundle) | dict(model_paths=paths, models={})))
    settings["model_mounts"] = {"/hub": primary}
    intent = staged(lab)
    site = Site(settings)
    assert site.submit(intent)["state"] == "QUEUED"
    seen = []

    def capture(cmd, *args):
        seen.append(cmd)
        return 125

    monkeypatch.setattr(worker, "prepare_weights", lambda *args: {root: private})
    monkeypatch.setattr(worker, "collect", capture)
    assert site.work(intent["attempt"])["state"] == "FAILED"
    [command] = seen
    assert f"{private}:{root}:ro" in command and f"{primary}:/hub:ro" not in command
    assert settings["model_mounts"] == {"/hub": primary}


@pytest.mark.parametrize(
    "code,detail", [(1, "org/model$"), (4, "cache permissions"), (103, "Hub HTTP 403")]
)
def test_preparation_errors_only_report_safe_categories(
    tmp_path, monkeypatch, code, detail
):
    def fail(cmd, **options):
        return checkpoints.subprocess.CompletedProcess(cmd, code, stderr=b"secret")

    monkeypatch.setattr(checkpoints.subprocess, "run", fail)
    with pytest.raises(ValueError, match=detail) as error:
        checkpoints.site_snapshot(
            {"python": "/site/python"}, "org/model", tmp_path, Path("snapshot")
        )
    assert "secret" not in str(error.value)


def test_cross_repository_hub_blobs_resolve_in_the_measurement(private_hub, tmp_path):
    meta, spec, policy, _, private, relative, _ = private_hub
    private.mkdir(mode=0o700)
    shared = private / "blobs/ab/abcd"
    shared.parent.mkdir(parents=True)
    shared.write_bytes(b"fixture")
    repo = private / relative.parts[0]
    (repo / "blobs").mkdir(parents=True)
    (repo / "blobs/abcd").symlink_to("../../blobs/ab/abcd")
    mounts = checkpoints.prepare_weights(meta, spec, policy)
    (private / relative / "config.json").symlink_to("../../blobs/abcd")
    command, _ = worker.command(
        tmp_path, tmp_path / "work", dict(meta, mounts=mounts, image="fixture"), ["-m"]
    )
    # Reproduce the two read-only directory mounts in an empty container tree.
    view = tmp_path / "view"
    for flag, bind in zip(command, command[1:]):
        if flag == "-v":
            source, dest, mode = bind.split(":")
            if dest.startswith("/hub/"):
                assert mode == "ro"
                shutil.copytree(source, view / dest.lstrip("/"), symlinks=True)
    assert (view / "hub" / relative / "config.json").read_bytes() == b"fixture"
    assert not (view / "hub/.locks").exists()


def test_private_blob_store_cannot_point_outside_the_cache(private_hub):
    meta, spec, policy, primary, private, relative, calls = private_hub
    private.mkdir(mode=0o700)
    (private / "blobs").symlink_to(primary)
    with pytest.raises(ValueError, match="unsafe private"):
        checkpoints.prepare_weights(meta, spec, policy)
    assert calls == [("probe", primary / relative)]


def test_direct_abort_stops_the_checkpoint_client(tmp_path):
    from conftest import executable

    python = tmp_path / "site-python"
    cancel = tmp_path / "cancel.json"
    pid = tmp_path / "pid"
    executable(python, f'echo $$ > "{pid}"\ntouch "{cancel}"\nexec sleep 10')
    with pytest.raises(ValueError, match="cancelled before measurement"):
        checkpoints.site_snapshot(
            {"python": str(python)},
            "org/model",
            tmp_path,
            Path("snapshot"),
            cancel=cancel,
        )
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid.read_text()), 0)


def test_direct_abort_can_leave_a_shared_download_lock(
    private_hub, monkeypatch, tmp_path
):
    import fcntl

    meta, spec, policy, _, private, relative, _ = private_hub
    private.mkdir(mode=0o700)
    cancel = tmp_path / "cancel.json"

    def probe(*args, **kwargs):
        assert kwargs["probe"] and kwargs["cancel"] == cancel
        cancel.touch()
        return False

    monkeypatch.setattr(checkpoints, "site_snapshot", probe)
    with (private / (relative.parts[0] + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(ValueError, match="cancelled before measurement"):
            checkpoints.prepare_weights(meta, spec, policy, cancel)
