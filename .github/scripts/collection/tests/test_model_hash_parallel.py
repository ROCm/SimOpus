"""Parallel reads must preserve the identity and checks of a serial model scan."""

import errno
import hashlib
import os
from threading import Barrier, Event

import pytest
from collection_shared import models
from collection_shared.common import digest, encode
from test_models import same_metadata

WORKERS = "SIMOPUS_COLLECTION_MODEL_HASH_WORKERS"


@pytest.fixture
def tree(tmp_path, monkeypatch):
    root = tmp_path / "model"
    (root / "a").mkdir(parents=True)
    (root / "a/part").write_bytes(b"weights")
    (root / "a.bin").write_bytes(b"weights")
    (root / "config").write_bytes(b"{}")
    monkeypatch.setenv(WORKERS, "32")
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {5, 9}, raising=False)
    return root


@pytest.mark.parametrize("value", ["", "0", "01", "33", "+2", " 2", "2\n", "２"])
def test_invalid_worker_setting_rejected(tree, monkeypatch, value):
    monkeypatch.setenv(WORKERS, value)
    with pytest.raises(ValueError, match=WORKERS):
        models.manifest(tree, hashes=True)


def test_serial_default_and_cpu_limits(tree, monkeypatch):
    def unexpected_pool(**kwargs):
        pytest.fail("unexpected hashing thread")

    monkeypatch.setattr(models, "ThreadPoolExecutor", unexpected_pool)
    models.manifest(tree, hashes=False)
    monkeypatch.delenv(WORKERS)
    expected = models.manifest(tree, hashes=True)
    monkeypatch.setenv(WORKERS, "1")
    assert models.manifest(tree, hashes=True) == expected
    monkeypatch.setenv(WORKERS, "8")
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {9})
    assert models.manifest(tree, hashes=True) == expected
    monkeypatch.delattr(os, "sched_getaffinity")
    assert models.manifest(tree, hashes=True) == expected


def test_concurrent_completion_preserves_sorted_manifest(tree, monkeypatch):
    # Path components sort differently from the flattened relative names.
    (tree / "a/part").write_bytes(b"first shard")
    names = ["a/part", "a.bin", "config"]
    entries = [[name, digest(tree / name)] for name in names]
    expected = hashlib.sha256(encode(entries)).hexdigest()
    assert models.hash_workers() == 2
    second = Event()
    original = models.content_digest

    def delayed(file, observed, cache):
        if file == tree / "a/part":
            assert second.wait(timeout=5)
        value = original(file, observed, cache)
        if file == tree / "a.bin":
            second.set()
        return value

    monkeypatch.setattr(models, "content_digest", delayed)
    assert models.manifest(tree, hashes=True) == expected


def test_worker_error_propagates_unchanged(tree, monkeypatch):
    failure = OSError(errno.EIO, "unreadable shard")
    original = models.content_digest

    def unreadable(file, observed, cache):
        if file == tree / "a.bin":
            raise failure
        return original(file, observed, cache)

    monkeypatch.setattr(models, "content_digest", unreadable)
    with pytest.raises(OSError) as caught:
        models.identities({"target": tree})
    assert caught.value is failure


@pytest.mark.parametrize("symlink", [True, False])
def test_replacement_between_stat_and_open_fails(tree, monkeypatch, symlink):
    replacement = tree.parent / "replacement"
    replacement.write_bytes(b"weights")
    original = models.content_digest

    def swap(file, observed, cache):
        if file == tree / "a.bin":
            if symlink:
                file.unlink()
                file.symlink_to(replacement)
            else:
                replacement.replace(file)
        return original(file, observed, cache)

    monkeypatch.setattr(models, "content_digest", swap)
    # A link is read as the file it names, which is another file than the listed one.
    with pytest.raises(ValueError, match="model file changed before hashing"):
        models.manifest(tree, hashes=True)


def test_directory_change_during_parallel_hash_fails(tree, monkeypatch):
    original = models.content_digest

    def add_file(file, observed, cache):
        if file == tree / "a.bin":
            (tree / "late").touch()
        return original(file, observed, cache)

    monkeypatch.setattr(models, "content_digest", add_file)
    with pytest.raises(ValueError, match="model changed while hashing"):
        models.identities({"target": tree})


def test_concurrent_verity_publication_and_ordinary_recheck(tree, monkeypatch):
    cache = tree.parent / "cache"
    config = tree / "config"
    ordinary = config.stat().st_ino
    paths = {"target": tree}
    meta = dict(model_paths=paths, models=models.identities(paths))
    pair = Barrier(2, timeout=5)
    original = models.stream_digest

    def measure(fd):
        if os.fstat(fd).st_ino != ordinary:
            return 1, "a" * 64

    def read(stream):
        if os.fstat(stream.fileno()).st_ino != ordinary:
            # Both identical immutable shards missed the same cache entry.
            pair.wait()
        return original(stream)

    monkeypatch.setattr(models, "verity_measurement", measure)
    monkeypatch.setattr(models, "stream_digest", read)
    proof = models.verify_models(meta, cache=cache)
    assert len(list((cache / "fs-verity-v1").iterdir())) == 1

    def only_ordinary(stream):
        assert os.fstat(stream.fileno()).st_ino == ordinary
        return original(stream)

    monkeypatch.setattr(models, "stream_digest", only_ordinary)
    same_metadata(monkeypatch, config)
    config.write_bytes(b"[]")
    with pytest.raises(ValueError, match="changed model or draft contents"):
        models.verify_models(meta, cache=cache, proof=proof)
