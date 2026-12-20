"""Distinguish a site refusing a new placement from an ambiguous submission."""

import fcntl

from collection_agent.site import Site
from collection_daemon.gateway import Client
from conftest import staged


def test_stale_submitter_cannot_revive_a_refused_intent(lab):
    cfg, site, *_ = lab
    intent = staged(lab)
    site["profiles"] = []
    failed = Client(site).call("submit", intent)
    assert failed == dict(
        state="FAILED",
        attempt=intent["attempt"],
        retryable=False,
        reason="site rejected submission: unapproved site profile",
    )
    # The policy changes again before the first controller saves the reply.
    site["profiles"] = ["tiny"]
    assert Client(site).call("submit", intent) == failed
    assert Client(site).call("observe", intent) == failed
    assert not (Site(site).folder(intent["attempt"]) / "claimed").exists()


def test_concurrent_dispatch_or_existing_claim_prevents_refusal(lab):
    cfg, settings, *_ = lab
    intent = staged(lab)
    site = Site(settings)
    folder = site.folder(intent["attempt"])
    folder.mkdir(parents=True)
    settings["profiles"] = []
    with (folder / "dispatch.lock").open("a") as busy:
        fcntl.flock(busy, fcntl.LOCK_EX)
        assert Client(settings).call("submit", intent)["state"] == "UNKNOWN"
    settings["profiles"] = ["tiny"]
    assert site.submit(intent)["state"] == "QUEUED"
    settings["profiles"] = []
    assert Client(settings).call("submit", intent)["state"] == "UNKNOWN"
    assert site.observe(intent)["state"] == "QUEUED"
    assert not (folder / "rejected.json").exists()
