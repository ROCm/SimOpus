"""Checkpoint preparation uses local files and a stand-in for the Hub client."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from simopus.sdk.collector.checkpoints import (
    ensure_weights,
    has_weights,
    indexed_shards,
)

MODEL = "org/model"
REVISION = "a" * 40


def snapshot(cache):
    return cache / "models--org--model" / "snapshots" / REVISION


def checkpoint(root):
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text("{}")
    (root / "model.safetensors").write_bytes(b"local")
    return root


@pytest.fixture
def hub(tmp_path, monkeypatch):
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        if "local_dir" in kwargs:
            return str(checkpoint(Path(kwargs["local_dir"])))
        return str(checkpoint(snapshot(Path(kwargs.get("cache_dir", tmp_path)))))

    client = SimpleNamespace(
        snapshot_download=download, try_to_load_from_cache=lambda *_, **kwargs: None
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", client)
    return calls, client


def test_complete_target_never_needs_a_hub_client(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    assert ensure_weights(MODEL, checkpoint(tmp_path)) == tmp_path


def test_default_uses_cached_revision_without_network(tmp_path, hub):
    calls, client = hub
    root = checkpoint(snapshot(tmp_path))
    client.try_to_load_from_cache = lambda *_: str(root / "config.json")
    assert ensure_weights(MODEL, None) == root
    assert calls == []


@pytest.mark.parametrize(
    "where", ["unspecified", "missing", "empty", "pinned", "partial"]
)
def test_fetch_missing_weights_only_once(tmp_path, hub, where):
    calls, _ = hub
    root = tmp_path / "custom"
    expected = {"repo_id": MODEL}
    if where == "unspecified":
        root = None
    elif where in {"pinned", "partial"}:
        root = snapshot(tmp_path)
        expected.update(cache_dir=str(tmp_path), revision=REVISION)
        if where == "partial":
            root.mkdir(parents=True)
            (root / "config.json").write_text("{}")
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"a": "model.safetensors"}})
            )
            (root / "model.safetensors").touch()
    else:
        if where == "empty":
            root.mkdir()
        expected["local_dir"] = str(root)
    result = ensure_weights(MODEL, root)
    assert result == (root or snapshot(tmp_path))
    assert ensure_weights(MODEL, result) == result
    assert calls == [expected]


def test_custom_directory_with_metadata_only_keeps_its_files(tmp_path, hub):
    calls, client = hub
    (tmp_path / "config.json").write_text("original")
    target = ensure_weights(MODEL, tmp_path)
    assert target == snapshot(tmp_path)
    assert calls == [{"repo_id": MODEL, "cache_dir": str(tmp_path)}]
    assert (tmp_path / "config.json").read_text() == "original"
    assert (target / "config.json").read_text() == "{}"

    def local(repo, name, *, cache_dir):
        assert repo == MODEL and cache_dir == str(tmp_path)
        return str(target / name)

    client.try_to_load_from_cache = local
    assert ensure_weights(MODEL, tmp_path) == target
    assert len(calls) == 1


def test_never_switch_a_pinned_repo(tmp_path, hub):
    calls, _ = hub
    with pytest.raises(ValueError, match="invalid Hub snapshot"):
        ensure_weights("another/repo", snapshot(tmp_path))
    assert not calls


def test_partial_shards_before_the_index_is_available(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model-00001-of-00002.safetensors").write_bytes(b"first")
    assert not has_weights(tmp_path)
    last = tmp_path / "model-00002-of-00002.safetensors"
    last.touch()
    assert not has_weights(tmp_path)
    last.write_bytes(b"last")
    assert has_weights(tmp_path)


@pytest.mark.parametrize(
    "empty", ["config.json", "model.safetensors.index.json", "part-2.safetensors"]
)
def test_hub_cache_hit_on_empty_file_repairs_only_that_file(tmp_path, hub, empty):
    calls, client = hub
    root = snapshot(tmp_path)
    root.mkdir(parents=True)
    files = {
        "config.json": b"{}",
        "model.safetensors.index.json": json.dumps(
            {"weight_map": {"a": "part-1.safetensors", "b": "part-2.safetensors"}}
        ).encode(),
        "part-1.safetensors": b"first",
        "part-2.safetensors": b"second",
    }
    for name, data in files.items():
        (root / name).write_bytes(b"" if name == empty else data)
    (root / "unrelated.safetensors").touch()
    client.snapshot_download = lambda **kwargs: str(root)

    def fetch(**kwargs):
        calls.append(kwargs)
        (root / kwargs["filename"]).write_bytes(files[kwargs["filename"]])

    client.hf_hub_download = fetch
    assert not has_weights(root)
    assert ensure_weights(MODEL, root) == root
    assert has_weights(root)
    assert (root / empty).read_bytes() == files[empty]
    assert calls == [
        dict(
            repo_id=MODEL,
            filename=empty,
            revision=REVISION,
            cache_dir=str(tmp_path),
            force_download=True,
        )
    ]


def test_failed_download_has_no_signed_url_or_token(hub):
    _, client = hub

    def failed(**kwargs):
        raise OSError("https://example.test/?token=private")

    client.snapshot_download = failed
    with pytest.raises(ValueError, match="could not download") as result:
        ensure_weights(MODEL, None)
    assert "private" not in str(result.value)
    assert result.value.__suppress_context__


def test_incomplete_download_is_not_used(tmp_path, hub):
    _, client = hub
    client.snapshot_download = lambda **kwargs: str(tmp_path)
    with pytest.raises(ValueError, match="incomplete"):
        ensure_weights(MODEL, tmp_path)


def test_indexed_shards_accepts_same_directory_dot_slash_prefix(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "part-1.safetensors").write_bytes(b"first")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "a": "./part-1.safetensors",
                    "b": "part-1.safetensors",
                    "c": "./part-2.safetensors",
                }
            }
        )
    )
    assert indexed_shards(tmp_path) == (2, ["part-2.safetensors"])
    assert not has_weights(tmp_path)

    (tmp_path / "part-2.safetensors").write_bytes(b"second")
    assert indexed_shards(tmp_path) == (2, [])
    assert has_weights(tmp_path)


@pytest.mark.parametrize(
    "bad_entry",
    [
        "",
        ".",
        "..",
        "./",
        "./.",
        "./..",
        "../part.safetensors",
        "sub/part.safetensors",
        "/part.safetensors",
        "part.safetensors/",
    ],
)
def test_indexed_shards_rejects_entries_outside_checkpoint_root(tmp_path, bad_entry):
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": bad_entry}})
    )
    with pytest.raises(ValueError, match="empty or invalid weight_map"):
        indexed_shards(tmp_path)
