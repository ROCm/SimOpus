"""Site policy accepted at both ends of the gateway."""

from .common import name, require
from .models import check_downloads, check_mounts

RUNTIMES = ("podman", "docker")
BACKENDS = ("direct", "slurm")


def check_site_options(config):
    if "verification_runtime" in config:
        require(
            config["verification_runtime"] in RUNTIMES, "invalid verification_runtime"
        )
    if "backend" in config:
        require(config["backend"] in BACKENDS, "unknown scheduler")
    if "placeholder_job" in config:
        require(
            config.get("backend") == "slurm" and name(config["placeholder_job"]),
            "placeholder_job requires Slurm",
        )
    if "model_mounts" in config:
        check_mounts(config["model_mounts"])
    if "model_downloads" in config:
        check_downloads(config["model_downloads"])
    if "model_nodes" in config:
        nodes = config["model_nodes"]
        require(
            config.get("backend") == "slurm"
            and isinstance(nodes, dict)
            and all(
                isinstance(model, str) and name(node) in config.get("nodes", [])
                for model, node in nodes.items()
            ),
            "invalid model_nodes",
        )
    if "idle_check" in config:
        require(
            config.get("backend") == "direct" and config.get("isolated") is False,
            "idle_check requires a shared direct site",
        )
    for key in ("slurm_gateway", "spur_adapter", "no_requeue"):
        require(key not in config, f"unsupported site setting: {key}")
