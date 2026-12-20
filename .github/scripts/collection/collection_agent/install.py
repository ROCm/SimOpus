"""Install an authenticated bundle atomically at the site."""

import fcntl
import os
import tarfile
import tempfile
from pathlib import Path

from collection_shared.bundle import describe_bundle, inspect_bundle
from collection_shared.common import require, sync
from collection_shared.models import approved, verify_models
from collection_shared.transfer import extract, receive


class BundleTransferError(ValueError):
    """The archive could not be authenticated. No placement decision is possible."""


def unpack_bundle(temporary, incoming, intent):
    archive = temporary / "bundle.tar"
    receive(incoming, intent["package"], archive)
    candidate = temporary / "bundle"
    extract(archive, candidate, intent["package"]["size"])
    check = describe_bundle(candidate)
    require(
        all(check[k] == intent[k] for k in ("bundle", "revision", "recipe", "models")),
        "wrong bundle contents",
    )
    meta = inspect_bundle(candidate)
    return candidate, check, meta


def check_installation(meta, settings, mounts):
    require(
        meta["image"] in settings.get("images", []) and meta["image"],
        "unapproved execution image",
    )
    require(
        approved(meta["model_paths"].values(), mounts),
        "unapproved model mount",
    )


def install(folder, intent, incoming, settings):
    """Materialize verified plain files in a private sibling, then publish once."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        try:
            candidate, check, meta = unpack_bundle(Path(tmp), incoming, intent)
        except (ValueError, TypeError, KeyError, EOFError, tarfile.TarError) as exc:
            raise BundleTransferError("unverified bundle transfer") from exc
        mounts = settings.get("model_mounts", {})
        check_installation(meta, settings, mounts)
        verify_models(meta, mounts, cache=Path(settings["root"]) / "verified-models")
        for root, _, _ in os.walk(candidate, topdown=False):
            sync(root)
        with (folder.parent / ".install.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if folder.exists():
                require(describe_bundle(folder) == check, "immutable build collision")
            else:
                candidate.rename(folder)
                sync(folder.parent)
        return {"bundle": check["bundle"]}
