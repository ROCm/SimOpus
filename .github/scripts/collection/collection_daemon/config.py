"""Daemon settings: where its files live, which sites exist and which is the default.

The daemon deploys each site's private policy alongside the trusted agent.
"""

import re
from pathlib import Path

from collection_shared.common import name, read, require
from collection_shared.settings import check_site_options

from . import deployment
from .gateway import Client
from .isolated import CLEANUP_SECONDS

CONFIG = "/etc/collection-daemon/daemon.json"
DATA = "/var/lib/collection-daemon"
SOCKET = "/run/collection-daemon/daemon.sock"
# What a site must be known to support before the Daemon sends it such an intent.
# An older site would silently ignore an override or look for a profile name.
FEATURES = {"direct", "resources", "placement"}
KEYS = {
    "data",
    "socket",
    "source",
    "source_id",
    "default_site",
    "sites",
    "profiles",
    "defaults",
    "isolation",
    "interval",
    "backup",
    "retention_days",
    "trusted_repositories",
}


def positive(value, reason, *, kinds=(int,)):
    require(type(value) in kinds and value > 0, reason)
    return value


def load(path):
    cfg = read(path)
    require(isinstance(cfg, dict) and cfg.keys() <= KEYS, "unknown daemon setting")
    for key in ("source", "source_id"):
        require(isinstance(cfg.get(key), str) and cfg[key], f"missing {key}")
    sites = cfg.get("sites")
    require(isinstance(sites, dict) and sites, "configure at least one site")
    for alias, site in sites.items():
        name(alias)
        require(isinstance(site, dict), "invalid site entry")
        check_site_options(site)
        if deployment.managed(site):
            deployment.check_policy(site)
        features = site.get("features", [])
        require(
            isinstance(features, list) and set(features) <= FEATURES,
            "unknown site feature",
        )
        if "max_in_flight" in site:
            positive(site["max_in_flight"], "invalid max_in_flight")
        for key in ("framework", "image"):
            require(
                key not in site or (isinstance(site[key], str) and site[key]),
                f"invalid site {key}",
            )
        if "interval" in site:
            positive(site["interval"], "invalid site interval", kinds=(int, float))
        if "nodes" in site:
            require(
                isinstance(site["nodes"], list) and all(map(name, site["nodes"])),
                "invalid site nodes",
            )
        if "placement" in features:
            require(
                site.get("nodes")
                and len(site["nodes"]) == len(set(site["nodes"]))
                and site.get("backend") == "slurm",
                "placement requires a Slurm site with a node inventory",
            )
    require(cfg.get("default_site") in sites, "default_site is not a configured site")
    profiles = cfg.get("profiles")
    if profiles is not None:
        require(isinstance(profiles, dict), "invalid profiles")
        for profile, policy in profiles.items():
            name(profile)
            require(isinstance(policy, dict), "invalid profile policy")
            for alias in [*policy.get("sites", []), *policy.get("routes", {}).values()]:
                require(alias in sites, "profile names an unknown site")
            if "recipe" in policy:
                require(
                    isinstance(policy["recipe"], str)
                    and re.fullmatch("[0-9a-f]{64}", policy["recipe"]),
                    "invalid build recipe",
                )
    defaults = cfg.setdefault("defaults", {})
    require(
        isinstance(defaults, dict)
        and defaults.keys() <= {"gpu", "framework", "image", "retries"},
        "unknown default",
    )
    retries = defaults.setdefault("retries", 1)
    require(type(retries) is int and 0 <= retries <= 5, "invalid default retries")
    positive(cfg.setdefault("interval", 30), "invalid interval", kinds=(int, float))
    backup = cfg.setdefault("backup", {})
    require(
        isinstance(backup, dict) and backup.keys() <= {"interval", "keep"},
        "unknown backup setting",
    )
    positive(backup.setdefault("interval", 3600), "invalid backup interval")
    positive(backup.setdefault("keep", 48), "invalid backup count")
    if cfg.get("retention_days") is not None:
        positive(cfg["retention_days"], "invalid retention_days")
    trusted = cfg.get("trusted_repositories")
    if trusted is not None:
        require(
            isinstance(trusted, list)
            and all(
                isinstance(i, str) and re.fullmatch("[1-9][0-9]*", i) for i in trusted
            ),
            "trusted_repositories lists numeric repository IDs",
        )
    isolation = cfg.get("isolation")
    if isolation is not None:
        require(isinstance(isolation, dict), "invalid isolation")
        require(
            isolation.keys() <= {"builder", "merger", "timeout"},
            "unknown isolation setting",
        )
        if "timeout" in isolation:
            timeout = isolation["timeout"]
            require(
                type(timeout) is int and timeout > CLEANUP_SECONDS,
                f"isolation.timeout must be an integer greater than {CLEANUP_SECONDS}",
            )
        for entry in ("builder", "merger"):
            command = isolation.get(entry)
            require(
                command is None
                or (
                    isinstance(command, list)
                    and command
                    and all(isinstance(arg, str) for arg in command)
                ),
                f"isolation.{entry} is an argument list",
            )
    cfg.setdefault("data", DATA)
    cfg.setdefault("socket", SOCKET)
    for key in ("data", "socket"):
        require(Path(cfg[key]).is_absolute(), f"{key} must be an absolute path")
    return cfg


class Paths:
    """Everything a migration has to carry lives under one data directory."""

    def __init__(self, data):
        self.data = Path(data)
        self.database = self.data / "scheduler.sqlite"
        self.bundles = self.data / "bundles"
        self.results = self.data / "results"
        self.backups = self.data / "backups"
        self.lock = self.data / "daemon.lock"

    def create(self):
        for folder in (self.data, self.bundles, self.results, self.backups):
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)

    def bundle(self, digest):
        """Bundle archives are named by the digest of their bundle.json."""
        require(re.fullmatch("[0-9a-f]{64}", digest), "invalid bundle digest")
        return self.bundles / (digest + ".tar")

    def pack(self, digest):
        require(re.fullmatch("[0-9a-f]{64}", digest), "invalid source digest")
        return self.bundles / (digest + ".pack")

    def request(self, request_id):
        return self.results / name(request_id)

    def task(self, request_id, task):
        return self.request(request_id) / "tasks" / (name(task) + ".sqlite")


class Sites:
    """Select a private site policy by alias and keep daemon controls local."""

    def __init__(self, cfg):
        self.cfg = cfg

    def settings(self, alias):
        return self.cfg["sites"][name(alias)]

    def client(self, alias):
        settings = dict(self.settings(alias))
        # What only the Daemon reads of an entry.
        for key in ("features", "max_in_flight", "interval", "framework", "image"):
            settings.pop(key, None)
        return Client(settings)

    def supports(self, alias, feature):
        return feature in self.settings(alias).get("features", [])

    def interval(self, alias):
        return self.settings(alias).get("interval", 0)
