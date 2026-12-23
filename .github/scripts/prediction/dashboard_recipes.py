"""Prepare Dashboard recipes for the measurements in one collect-dashboard merge."""

import argparse
import json
from pathlib import Path
import re
import shutil

import yaml

from simopus import sdk
from simopus.cli.simulator.configuration import expand_recipe
from simopus.utils.config_io import load_config_mapping


def collection_runs(data, manifest):
    """Keep each job's model and operation-only runs together, even across files."""
    runs = {run["run_id"]: run for run in sdk.list_runs(data)}
    return [
        [runs[number] for db in job["databases"] for number in db["runs"].values()]
        for job in manifest["inputs"]
    ]


def bind(recipe, groups, data, revision):
    server = recipe.get("server")
    if server:
        simulation = server["simulation"]
        model = simulation["predictor"]["model_id"]
        framework = simulation["scheduler"]["backend_name"]
    else:
        model = recipe["model"]["id"]
        framework = recipe["framework"]["name"]

    # Qwen's BF16 fused_moe samples have no model name. Flash spans three jobs.
    selected = [
        run
        for group in groups
        if any(model in item["models"] for item in group)
        for run in group
    ]
    if not selected:
        raise ValueError(f"No Dashboard collection for {model}")
    releases = {
        (run["framework"], sdk.framework_release_version(run["framework_build"]))
        for run in selected
    }
    if len(releases) != 1 or next(iter(releases))[0] != framework:
        raise ValueError(
            f"Expected one {framework} release for {model}, got {releases}"
        )
    db = sdk.open_runs([run["run_id"] for run in selected], perfdb_dir=data)
    if server:
        simulation["scheduler"]["backend_version"] = db.framework_version
        accelerator = simulation["platform"]["accelerator"]
        accelerator["name"] = db.system
        accelerator["hbm_capacity_gb"] = (
            db.system_spec.get("gpu", "hbm_capacity_bytes") // 2**30
        )
    else:
        recipe["platform"]["gpu"] = db.system
        recipe["framework"]["version"] = db.framework_version
        recipe["perfdb"]["release_id"] = sdk.perfdb_release_id(revision)
        recipe["perfdb"]["collected_at"] = sorted(
            {run["started_at"][:16] + "Z" for run in selected}
        )


def prepare(data, output, sources, model_dir=None):
    manifest = json.loads((data / "manifest.json").read_text())
    groups = collection_runs(data, manifest)
    recipes = output / "recipes"
    recipes.mkdir(parents=True)
    shutil.copyfile(data / "manifest.json", output / "manifest.json")
    for source in sources:
        recipe = load_config_mapping(source, label="Dashboard recipe")
        bind(recipe, groups, data, manifest["origin"]["sha"])
        if "server" not in recipe:
            (recipes / source.name).write_text(yaml.safe_dump(recipe, sort_keys=False))
            continue

        # Validate the full grid before splitting it. This catches duplicate
        # selections that would otherwise overwrite a recipe with the same name.
        expand_recipe(source)
        args = recipe["server"]["server_args"]
        for key in ("model_path", "tokenizer_path", "speculative_draft_model_path"):
            if model_dir is not None and args.get(key) == "/work/model":
                args[key] = str(model_dir)
        # A Fixed shape retains all deployments and its per-case acceptance table.
        # Each AgentX variant gets its own process and full replay horizon.
        group = recipe["grid"][0]
        variants = list(group.get("select", group["variants"]))
        for name in variants:
            if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
                raise ValueError(f"Invalid Dashboard variant name {name!r}")
            group["select"] = [name]
            (recipes / f"{name}.yaml").write_text(
                yaml.safe_dump(recipe, sort_keys=False)
            )
        print(json.dumps(variants))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("--model-dir", type=Path)
    prepare(**vars(parser.parse_args()))
