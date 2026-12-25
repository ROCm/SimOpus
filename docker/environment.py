"""The environment of the SimOpus image, and the same environment on a host without Docker.

docker/environment.json records what an image built from docker/Dockerfile holds: its
Python version, the distributions of its Python environment /opt/venv other than SimOpus,
and its environment variables. `lock` reads them from an image:

    python docker/environment.py lock --image simopus          # write environment.json
    python docker/environment.py lock --image simopus --check  # compare the image with it

`install` builds in a new directory of a host the environment that the image gives
`simopus simulator`, from environment.json and this checkout; `run` runs a command in it:

    python docker/environment.py install --prefix DIR
    python docker/environment.py run --prefix DIR -- simopus simulator --run ...

The host has the Python of the image and every distribution of the image at its version,
with these differences:
- SGLang is the checkout the image has, installed the way the image installs it. Its
  kernels package, sglang-kernel, is the Python of that checkout: the simulator never
  loads its compiled operations.
- PyTorch and Triton are the CPU builds of the releases that the image holds as ROCm
  builds. A simulation runs no GPU code, and the CPU bootstrap of the SGLang Simulator
  hides the HIP build of PyTorch.
- The distributions of NOT_INSTALLED are missing: the image builds them for the GPU from
  local sources, and a simulation runs none of them.
- A distribution the image installed from a Git commit is built from that commit, with
  the version the image gives it.
`add`, which the Dockerfile runs as well, puts in both what SimOpus adds to the runtime:
the Rust extensions of the runtime, which it compiles, the AgentX client, the model files
and the SGLang Simulator, and the line that PyTorch 2.11 lacks to log the metrics of a
compilation. It downloads the Harness, the tokenizer, the simulator and the installer of
rustup from the addresses below; rustup, Cargo and uv download the Rust toolchain, the
crates and the packages of the client. DIR/work takes the place of the image's work
directory /work, with the cache directory in it, and DIR/perfdb that of its PerfDB
directory /perfdb. Pass `install --no-perfdb` to omit the new, empty PerfDB when a
prediction will use an existing collection. `run` gives a command the variables
of the image with the paths of DIR in place of the image's.

`describe` prints what environment.json records, for the Python that runs it: `lock` runs
it in the image.

docker/Dockerfile.inferencex runs `add --runtime inferencex` in the SGLang 0.5.21 runtime
of the InferenceX image: the same AgentX client, model files and SGLang Simulator, with
the patches that runtime needs (PATCHES) and without what it cannot use (`add`).
environment.json, `lock`, `install` and `run` describe the image of docker/Dockerfile alone.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import difflib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit

REPOSITORY = Path(__file__).resolve().parents[1]
LOCK = REPOSITORY / "docker/environment.json"
# SimOpus comes from the checkout, in the image as on a host.
SIMOPUS = "simopus"
# The variables Docker gives every container, whatever the image.
CONTAINER = ("HOME", "HOSTNAME")
# The image builds these from local sources for the GPU, and no index holds those builds.
# A simulation runs none of them: the CPU bootstrap of the SGLang Simulator hides AITER,
# and the others are either never imported or only probed by an import that may fail.
NOT_INSTALLED = (
    "amd-aiter",
    "amd-mori",
    "amdsmi",
    "apex",
    "fast-hadamard-transform",
    "nixl-cu12",
    "sgl-amd-mono",
    "sglang-router",
    "tilelang",
    "triton-kernels",
)
# The ROCm builds of the image, with the index of the CPU build of the same release (None:
# the default index).
TORCH_CPU = "https://download.pytorch.org/whl/cpu"
CPU_BUILDS = {
    "torch": TORCH_CPU,
    "torchaudio": TORCH_CPU,
    "torchvision": TORCH_CPU,
    "triton": None,
}
# Where the image keeps what a host keeps under DIR. A host keeps the cache directory, which
# the image has in its PerfDB directory, in its work directory: a path is in the first
# place that holds it.
PLACES = {
    "/work": "work",
    "/opt/venv": "venv",
    "/sgl-workspace/sglang": "sglang",
    "/perfdb/cache": "work/cache",
    "/perfdb": "perfdb",
}
# Variables that name programs and files of the image alone: a host keeps its own PATH,
# with the environment's interpreter first, and has no ROCm libraries or pip constraints.
IMAGE_ONLY = ("PATH", "LD_LIBRARY_PATH", "PIP_CONSTRAINT")
# The model files that are not in the repository: the tokenizer, from Hugging Face.
MODEL_ID = "deepseek-ai/DeepSeek-V4.1-Flash"
MODEL_FILES = (
    "LICENSE",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
)
MODEL_CONFIG = "src/simopus/sdk/estimator/models/configs/deepseek-ai--DeepSeek-V4.1-Flash_config.json"
# Directories of the work directory that any user may write: the directory itself, where a
# command starts, and its scratch and cache directories.
WRITABLE = (".", "scratch", "cache")
# The SGLang Simulator: tools/sglang-simulator of this commit of SGLang pull request
# 49245, the simulator that works with the SGLang of the base image.
SIMULATOR = "https://github.com/sgl-project/sglang.git"
SIMULATOR_COMMIT = "40b5aff3865df298699c759893ebd0104fc325a2"
# The AgentX Harness, a fork of AIPerf: this commit of the fork, and the files of it that
# make its distribution.
HARNESS = "https://github.com/Jeff010101/agentx-harness.git"
HARNESS_COMMIT = "17e9d67709b0f3913dfbe3bfad38bdd7fccfee9b"
HARNESS_FILES = ("src", "pyproject.toml", "README.md", "LICENSE", "ATTRIBUTIONS.md")
# The installer of rustup, which installs the Rust toolchain that the runtime pins.
RUSTUP_INIT = (
    "https://static.rust-lang.org/rustup/archive/1.29.3/"
    "x86_64-unknown-linux-gnu/rustup-init"
)
# The crates of the Rust extensions that the runtime loads, in rust/ of its checkout.
RUST_CRATES = ("sglang-radix-tree", "sglang-mm")
# The module of each of these extensions, with the statements that load it. Where
# SGLANG_RUST_BUILD_MODE is `auto`, the runtime compiles an extension that its cache does
# not hold; where it is `never`, it takes the one that its package holds.
RUST_EXTENSIONS = {
    "sglang.srt.mem_cache.rust_tree_core.mem_cache": """
import sglang.srt.mem_cache.rust_tree_core.extension
""",
    "sglang.srt.rust_extensions._multimodal": """
from sglang.srt.rust_extensions import load_rust_extension
load_rust_extension("sglang.srt.rust_extensions._multimodal")
""",
}
# The runtimes `add` knows: that of docker/Dockerfile, SGLang 0.5.22, and that of
# docker/Dockerfile.inferencex, SGLang 0.5.21 with Python 3.10 and PyTorch 2.9.1.
RUNTIMES = ("simopus", "inferencex")
# What SimOpus changes in the sources of each runtime, as patches of docker/: in the SGLang
# checkout, in the SGLang Simulator once it is in that checkout, and in the AgentX Harness.
# The simulator and the Harness of a commit are those of SGLang 0.5.22. For SGLang 0.5.21:
# - its HTTP server has other lines around the same change (the bound socket);
# - it records a stream for a CPU tensor in the overlap schedule of a speculative decode
#   step, which PyTorch refuses: the simulated server would stop at its first decode step.
#   The patch is the guard SGLang 0.5.22 has on that line;
# - its scheduler decides the deferral of a prefill without the running batch, and its
#   sampling parameters have no watermark: the simulator expects both as 0.5.21 has them;
# - it reports the details of a prompt only when the prompt reused cached tokens: the
#   Harness takes their absence as no cached token.
HARNESS_PATCHES = (
    "agentx-harness-benchmark-id.patch",
    "agentx-harness-dependencies.patch",
)
PATCHES = {
    "simopus": {
        "sglang": ("sglang-http-listen-fd.patch",),
        "simulator": (),
        "harness": HARNESS_PATCHES,
    },
    "inferencex": {
        "sglang": (
            "inferencex-sglang-http-listen-fd.patch",
            "inferencex-sglang-cpu-overlap.patch",
        ),
        "simulator": ("inferencex-sglang-simulator.patch",),
        "harness": (*HARNESS_PATCHES, "inferencex-agentx-harness.patch"),
    },
}
# The Python of the AgentX client where the runtime's is older than the Harness needs
# (3.11): the Python of the image of docker/Dockerfile, for which
# docker/agentx-harness-requirements.txt pins the packages of the client.
CLIENT_PYTHON = "3.12.3"
# Copies a loaded extension to the directory of its package, where the runtime looks for
# the extensions that its package holds.
BUNDLE_RUST_EXTENSION = """
import importlib, shutil, sys
package = importlib.import_module(sys.argv[1].rpartition(".")[0])
shutil.copy(sys.modules[sys.argv[1]].__file__, package.__path__[0])
"""


def run(
    *command: str | Path, env: dict[str, str] | None = None, cwd: Path | None = None
) -> None:
    subprocess.run([str(word) for word in command], check=True, env=env, cwd=cwd)


def output(
    *command: str | Path, env: dict[str, str] | None = None, cwd: Path | None = None
) -> str:
    return subprocess.run(
        [str(word) for word in command],
        check=True,
        capture_output=True,
        text=True,
        env=env,
        cwd=cwd,
    ).stdout.strip()


def attempt(
    *command: str | Path, env: dict[str, str] | None = None, cwd: Path | None = None
) -> None:
    """Run a command that reads a server of the network, which sometimes refuses a
    request: up to five times, 30 seconds apart."""
    for remaining in reversed(range(5)):
        try:
            return run(*command, env=env, cwd=cwd)
        except subprocess.CalledProcessError:
            if not remaining:
                raise
            time.sleep(30)


def download(url: str, path: Path) -> None:
    attempt(
        sys.executable, "-c",
        "import sys, urllib.request; urllib.request.urlretrieve(*sys.argv[1:])",
        url, path,
    )  # fmt: skip


def fetch(
    repository: str, commit: str, files: tuple[str, ...], directory: Path
) -> None:
    """Put `files` of a commit of a Git repository in `directory`.

    A directory that exists there keeps its mode.
    """
    with tempfile.TemporaryDirectory() as clone:
        git = ("git", "--git-dir", clone)
        run(*git, "init", "-q", "--bare")
        attempt(*git, "fetch", "-q", "--depth", "1", repository, commit)
        archive = Path(clone, "files.tar")
        run(*git, "archive", "-o", archive, "FETCH_HEAD", *files)
        run(
            "tar", "-x", "--no-same-owner", "--no-same-permissions",
            "--no-overwrite-dir", "-f", archive, "-C", directory,
        )  # fmt: skip


def pip(python: Path, *requirements: str | Path, **options: str) -> None:
    """Install requirements without their dependencies into the environment of `python`.

    `options` are variables of the build; `uv` is installed with the Python running this.
    """
    attempt(
        sys.executable, "-m", "uv", "pip", "install", "--python", python, "--no-deps",
        *requirements, env=dict(os.environ, **options),
    )  # fmt: skip


def canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def source(distribution: importlib.metadata.Distribution) -> str | None:
    """Where a distribution was installed from other than an index: a commit or a file.

    A directory of a Git checkout is named by the repository and commit of the checkout.
    """
    recorded = distribution.read_text("direct_url.json")
    if not recorded:
        return None
    url = json.loads(recorded)
    if "vcs_info" in url:
        return f"git+{url['url']}@{url['vcs_info']['commit_id']}"
    path = Path(urlsplit(url["url"]).path)
    if "dir_info" not in url:
        return url["url"]
    try:
        top = Path(output("git", "-C", path, "rev-parse", "--show-toplevel"))
        origin = output("git", "-C", top, "remote", "get-url", "origin")
        commit = output("git", "-C", top, "rev-parse", "HEAD")
    except subprocess.CalledProcessError:
        return url["url"]
    directory = path.relative_to(top).as_posix()
    return f"git+{origin}@{commit}" + (
        f"#subdirectory={directory}" if directory != "." else ""
    )


def describe() -> dict:
    """The Python version, distributions and variables of the environment this runs in."""
    distributions: dict[str, str | dict[str, str]] = {}
    for distribution in importlib.metadata.distributions():
        name = canonical(distribution.metadata["Name"])
        # Of two copies, Python imports the first.
        if name == SIMOPUS or name in distributions:
            continue
        origin = source(distribution)
        distributions[name] = (
            {"version": distribution.version, "source": origin}
            if origin
            else distribution.version
        )
    return {
        "python": platform.python_version(),
        "distributions": dict(sorted(distributions.items())),
        "environment": {
            name: value
            for name, value in sorted(os.environ.items())
            if name not in CONTAINER
        },
    }


def text(description: dict) -> str:
    return json.dumps(description, indent=1, sort_keys=True) + "\n"


def lock(image: str, check: bool) -> int:
    """Write environment.json from an image, or show how the image differs from it."""
    found = text(
        json.loads(
            output(
                "docker",
                "run",
                "--rm",
                "--network",
                "none",
                "--volume",
                f"{Path(__file__).resolve()}:/tmp/environment.py:ro",
                image,
                "python",
                "/tmp/environment.py",
                "describe",
            )  # fmt: skip
        )
    )
    if not check:
        LOCK.write_text(found, encoding="utf-8")
        return 0
    recorded = LOCK.read_text(encoding="utf-8")
    if found == recorded:
        return 0
    name = str(LOCK.relative_to(REPOSITORY))
    sys.stdout.writelines(
        difflib.unified_diff(
            recorded.splitlines(keepends=True),
            found.splitlines(keepends=True),
            name,
            image,
        )
    )
    print(f"{image} differs from {name}; `lock` without --check writes the image's.")
    return 1


def purelib(python: Path) -> Path:
    return Path(
        output(
            python, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"
        )
    )


def notices(workspace: Path, registry: Path, rust: dict[str, str]) -> str:
    """The crates that the Rust extensions link, with their licenses and license files.

    `registry` holds the sources of the crates that Cargo downloaded for the build.
    """
    crates = {}
    for crate in RUST_CRATES:
        # The normal dependencies of the crate, with the features the runtime compiles
        # it with.
        manifest = workspace / crate / "Cargo.toml"
        described = output(
            "cargo", "metadata", "--format-version=1", "--no-deps", "--locked",
            "--manifest-path", manifest, env=rust, cwd=workspace,
        )  # fmt: skip
        (package,) = (
            package
            for package in json.loads(described)["packages"]
            if package["name"] == crate
        )
        features = package["metadata"]["sglang"]["features"]
        tree = output(
            "cargo", "tree", "--color", "never", "--locked", "--manifest-path", manifest,
            "--features", ",".join(f"{crate}/{feature}" for feature in features),
            "--package", crate, "--edges", "normal", "--prefix", "none",
            "--format", "{p}\t{l}", env=rust, cwd=workspace,
        )  # fmt: skip
        for line in tree.splitlines():
            # ` (*)` ends the line of a crate that the tree has shown before. Cargo writes
            # it without colour here, whatever the caller has it colour.
            described, _, license = line.removesuffix(" (*)").partition("\t")
            name, version = described.split()[:2]
            directory = registry / f"{name}-{version[1:]}"
            if directory.is_dir():  # not a crate of the checkout
                crates[name, version[1:]] = (directory, license)

    # Their licenses and license files: each text once, after the files that hold it, and
    # the terms of the Apache License 2.0 in full only the first time.
    names = re.compile(
        r"(LICEN[CS]E|COPYING|COPYRIGHT|NOTICE|UNLICENSE)", re.IGNORECASE
    )
    terms = re.compile(
        r"TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION.*?"
        r"END OF TERMS AND CONDITIONS",
        re.DOTALL,
    )
    listed = [
        "The crates that SGLang's Rust extensions sglang-radix-tree and sglang-mm link, "
        "with their licenses,\nand the license files that the crates ship: each text "
        "once, after the files that hold it.\n\n"
    ]
    texts: dict[str, tuple[str, list[str]]] = {}
    apache = None
    for (name, version), (directory, license) in sorted(crates.items()):
        files = sorted(
            path
            for path in directory.rglob("*")
            if names.match(path.name) and path.is_file()
        )
        missing = "" if files else ", no license file"
        listed.append(f"{name} {version}: {license}{missing}\n")
        for path in files:
            lines = path.read_text(encoding="utf-8").splitlines()
            text = "\n".join(line.rstrip() for line in lines).strip("\n")
            holder = f"{name} {version}: {path.relative_to(directory)}"
            texts.setdefault(" ".join(text.split()), (text, []))[1].append(holder)
    for text, holders in texts.values():
        if match := terms.search(text):
            if apache is None:
                apache = (" ".join(match.group().split()), holders[0])
            elif " ".join(match.group().split()) == apache[0]:
                pointer = "[The terms and conditions of the Apache License 2.0 in "
                text = text.replace(match.group(), pointer + apache[1] + "]")
        listed.append(
            "\n" + "=" * 100 + "\n" + "\n".join(holders) + "\n\n" + text + "\n"
        )
    return "".join(listed)


def rust_extensions(sglang: Path, python: Path) -> None:
    """Compile the Rust extensions of the runtime and put them in its package.

    The runtime's own loader compiles them for the PyTorch of `python`, with the sources,
    the build settings and the Rust toolchain that the checkout pins. The toolchain, the
    crates and the build files are in a directory that is removed afterwards.
    """
    workspace = sglang / "rust"
    with tempfile.TemporaryDirectory() as directory:
        build = Path(directory)
        rust = dict(
            os.environ,
            # What rustup, Cargo and the loader download and build stays in `build`:
            # the toolchain, the crates, the loader's build files and compiled modules,
            # and what Cargo learns of the compiler.
            RUSTUP_HOME=str(build / "rustup"),
            CARGO_HOME=str(build / "cargo"),
            PATH=f"{build / 'cargo/bin'}{os.pathsep}{os.environ['PATH']}",
            SGLANG_CACHE_DIR=str(build / "cache"),
            CARGO_TARGET_DIR=str(build / "target"),
            # The loader compiles, whatever the package holds: the base image has an
            # `_multimodal` of another toolchain there.
            SGLANG_RUST_BUILD_MODE="auto",
            # A module records where the sources of its crates were. It records the
            # directory that the base image gives Cargo, so that its bytes do not depend
            # on the name of `build`.
            RUSTFLAGS=f"--remap-path-prefix={build / 'cargo'}=/root/.cargo",
            # rustup-init reports another Rust on PATH as an error and then goes on.
            RUSTUP_INIT_SKIP_PATH_CHECK="yes",
            # The interpreter leaves no bytecode in the runtime.
            PYTHONDONTWRITEBYTECODE="1",
        )
        # Neither takes the place of what the checkout pins and this step sets: a
        # toolchain the caller selects, and flags that Cargo prefers to RUSTFLAGS.
        for name in ("RUSTUP_TOOLCHAIN", "CARGO_ENCODED_RUSTFLAGS"):
            rust.pop(name, None)
        installer = build / "rustup-init"
        download(RUSTUP_INIT, installer)
        installer.chmod(0o755)
        run(
            installer, "-y", "-q", "--no-modify-path", "--profile", "minimal",
            "--default-toolchain", "none", env=rust,
        )  # fmt: skip
        # rustup takes the toolchain of rust/rust-toolchain.toml in the directory it runs
        # in, as the loader runs Cargo there.
        toolchain = ("rustup", "toolchain", "install", "--no-self-update")
        attempt(*toolchain, env=rust, cwd=workspace)
        # A process of its own compiles each extension, both at the same time: neither
        # uses a build file of the other. They do not run in `attempt`: Cargo repeats a
        # download that fails, and an interrupt ends both at once.
        with ThreadPoolExecutor() as pool:
            compiling = [
                pool.submit(
                    run, python, "-c", load + BUNDLE_RUST_EXTENSION, name, env=rust
                )
                for name, load in RUST_EXTENSIONS.items()
            ]
            for compiled in compiling:
                compiled.result()

        # The notices of what the extensions link, next to `_multimodal`: the crates of
        # crates.io, and the Rust standard library, whose notice the toolchain holds.
        package = sglang / "python/sglang/srt/rust_extensions"
        (registry,) = (build / "cargo/registry/src").iterdir()
        crates = package / "THIRD_PARTY_NOTICES"
        crates.write_text(notices(workspace, registry, rust), encoding="utf-8")
        sysroot = Path(output("rustc", "--print", "sysroot", env=rust, cwd=workspace))
        library = package / "COPYRIGHT-library.html"
        shutil.copyfile(sysroot / "share/doc/rust" / library.name, library)
        for notice in (crates, library):
            notice.chmod(0o644)


def add(sglang: Path, python: Path, work: Path, runtime: str = RUNTIMES[0]) -> None:
    """Put what SimOpus adds in the runtime of SGLang checkout `sglang` and `python`.

    `work` is SIMOPUS_WORK_DIR. The Dockerfile mounts the files of the checkout that this
    reads in a directory of the same layout. `runtime` is one of RUNTIMES: the SGLang 0.5.21
    runtime of docker/Dockerfile.inferencex gets no Rust extension and no PyTorch patch,
    a Python of its own for the AgentX client, and its patches (PATCHES).
    """
    patches = PATCHES[runtime]
    inferencex = runtime == "inferencex"
    # The SGLang 0.5.21 runtime holds sglang-mm compiled for its Python, and its PyTorch
    # 2.9.1 is older than the Rust TreeCore of sglang-radix-tree supports: its prefix cache
    # runs the Python TreeCore, as in the InferenceX run.
    if not inferencex:
        rust_extensions(sglang, python)

    # The AgentX client: the AgentX Harness in an environment of its own, on the Python
    # the runtime's environment was made from, with the packages
    # docker/agentx-harness-requirements.txt pins. The Harness is the commit of the fork
    # with SimOpus's patches and the file by which the fork's releases name their commit.
    # The environment holds a copy of the Harness with its license: its source is not kept.
    venv = work / "agentx/venv"
    venv.parent.mkdir(parents=True)
    if inferencex:
        # The runtime has Python 3.10 and the Harness needs 3.11 or newer: uv installs
        # the client's Python beside its environment, where every user can read it.
        managed = dict(
            os.environ,
            UV_PYTHON_INSTALL_DIR=str(work / "agentx/python"),
            UV_PYTHON_PREFERENCE="only-managed",
        )
        attempt(
            sys.executable, "-m", "uv", "venv", "--python", CLIENT_PYTHON, venv,
            env=managed,
        )  # fmt: skip
    else:
        base = output(python, "-c", "import sys; print(sys._base_executable)")
        run(sys.executable, "-m", "uv", "venv", "--python", base, venv)
    pinned = REPOSITORY / "docker/agentx-harness-requirements.txt"
    pip(venv / "bin/python", "-r", pinned)
    with tempfile.TemporaryDirectory() as client:
        fetch(HARNESS, HARNESS_COMMIT, HARNESS_FILES, Path(client))
        for name in patches["harness"]:
            run("git", "-C", client, "apply", REPOSITORY / "docker" / name)
        Path(client, "src/aiperf/_build_info.py").write_text(
            f'COMMIT_SHA = "{HARNESS_COMMIT}"\n'
        )
        pip(venv / "bin/python", client)
    run(sys.executable, "-m", "uv", "pip", "check", "--python", venv / "bin/python")

    # The model files: the tokenizer from Hugging Face and the configuration the SDK
    # ships.
    model = work / "model"
    model.mkdir()
    revision = json.loads((REPOSITORY / "docker/model_revisions.json").read_text())[
        MODEL_ID
    ]
    model_url = f"https://huggingface.co/{MODEL_ID}/resolve/{revision}/"
    for name in MODEL_FILES:
        download(model_url + name, model / name)
    shutil.copyfile(REPOSITORY / MODEL_CONFIG, model / "config.json")

    # The SGLang Simulator takes the place of tools/sglang-simulator of the checkout, and
    # SGLang's HTTP server learns to serve on the socket `simopus simulator --run` binds.
    # Every user can read the result. The .pth file puts the simulator on the path of the
    # server interpreter (the AgentX environment does not see it); it imports nothing.
    for name in patches["sglang"]:
        run("git", "-C", sglang, "apply", REPOSITORY / "docker" / name)
    simulator = sglang / "tools/sglang-simulator"
    shutil.rmtree(simulator)
    fetch(SIMULATOR, SIMULATOR_COMMIT, ("tools/sglang-simulator",), sglang)
    for name in patches["simulator"]:
        run("git", "-C", sglang, "apply", REPOSITORY / "docker" / name)
    run("chmod", "-R", "a+rX", simulator)
    site = purelib(python)
    (site / "sglang-simulator.pth").write_text(f"{simulator / 'src'}\n")

    # PyTorch 2.11 cannot log the metrics of a compilation while its Dynamo configuration
    # names logging functions to ignore, and AITER names some when it is imported: every
    # compilation of a process that runs AITER then writes a traceback in place of its
    # metrics. The patch is the line that PyTorch 2.12 adds, which leaves that setting out
    # of the configuration it logs. The PyTorch 2.9.1 of the SGLang 0.5.21 runtime stays
    # as that runtime has it.
    if not inferencex:
        patch = REPOSITORY / "docker/torch-dynamo-config-logging.patch"
        run("git", "-C", site, "apply", patch)

    for name in WRITABLE:
        directory = work / name
        directory.mkdir(parents=True, exist_ok=True)
        directory.chmod(0o1777)


def install(prefix: Path, *, new_perfdb: bool = True) -> None:
    """Build in `prefix` the environment environment.json records, with what SimOpus adds."""
    recorded = json.loads(LOCK.read_text(encoding="utf-8"))
    distributions = dict(recorded["distributions"])
    venv, sglang = prefix / "venv", prefix / "sglang"
    prefix.mkdir(parents=True)
    run(sys.executable, "-m", "uv", "venv", "--python", recorded["python"], venv)
    python = venv / "bin/python"

    # SGLang: the checkout of the image, installed for editing from its
    # pyproject_other.toml as the image installs it, with the version the image gives it.
    # It compiles no Rust extension: `add` does, once PyTorch is installed.
    entry = distributions.pop("sglang")
    url, _, reference = entry["source"].removeprefix("git+").rpartition("@")
    commit, _, directory = reference.partition("#subdirectory=")
    sglang.mkdir()
    run("git", "-C", sglang, "init", "-q")
    attempt("git", "-C", sglang, "fetch", "-q", "--depth", "1", url, commit)
    run("git", "-C", sglang, "checkout", "-q", "FETCH_HEAD")
    project = sglang / directory
    shutil.copyfile(project / "pyproject_other.toml", project / "pyproject.toml")
    pip(
        python, "-e", project,
        SETUPTOOLS_SCM_PRETEND_VERSION=entry["version"], SGLANG_BUILD_RUST_EXTS="none",
    )  # fmt: skip

    # sglang-kernel: the image builds the kernels package of that checkout into an egg.
    version = distributions.pop("sglang-kernel")
    kernels = project / "sglang/kernels/aot/python/sgl_kernel"
    if f'__version__ = "{version}"' not in (kernels / "version.py").read_text():
        raise ValueError(f"{kernels} is not sglang-kernel {version}")
    site = purelib(python)
    shutil.copytree(kernels, site / "sgl_kernel")
    metadata = site / f"sglang_kernel-{version}.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: sglang-kernel\nVersion: {version}\n"
    )
    (metadata / "RECORD").write_text("")

    # Every other distribution at the version of the image.
    indexed, cpu, built = requirements(distributions)
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as listed:
        listed.write("\n".join(indexed) + "\n")
        listed.flush()
        pip(python, "-r", listed.name)
    pip(python, "--index-url", TORCH_CPU, *cpu)
    for requirement, version in built:
        pip(python, requirement, SETUPTOOLS_SCM_PRETEND_VERSION=version)

    add(sglang, python, prefix / "work")
    # SimOpus from this checkout, as the image installs its wheel: without dependencies.
    pip(python, REPOSITORY)
    variables = environment(prefix, [])
    if new_perfdb:
        perfdb = variables["SIMOPUS_PERFDB_DIR"]
        run(
            venv / "bin/simopus",
            "perfdb",
            "--init",
            "--perfdb-dir",
            perfdb,
            env=variables,
        )
    # Without its compiled Rust extensions, SGLang uses Python in their place and does not
    # fail: the runtime has to load them on this host.
    load = "".join(RUST_EXTENSIONS.values())
    subprocess.run([python, "-c", load], check=True, env=variables)


def requirements(
    distributions: dict[str, str | dict[str, str]],
) -> tuple[list[str], list[str], list[tuple[str, str]]]:
    """What a host installs for distributions of the image other than SGLang's own.

    Requirements of the default index, requirements of the PyTorch CPU index, and Git
    requirements with the version the image gives each.
    """
    indexed, cpu, built = [], [], []
    for name, entry in distributions.items():
        if name in NOT_INSTALLED:
            continue
        if isinstance(entry, dict):
            if not entry["source"].startswith("git+"):
                raise ValueError(f"{name} comes from {entry['source']}: no host has it")
            built.append((f"{name} @ {entry['source']}", entry["version"]))
        elif name in CPU_BUILDS:
            release = entry.partition("+")[0]
            if CPU_BUILDS[name]:
                cpu.append(f"{name}=={release}+cpu")
            else:
                indexed.append(f"{name}=={release}")
        elif "+" in entry:
            raise ValueError(f"{name} {entry} is a local build that no index holds")
        else:
            indexed.append(f"{name}=={entry}")
    return indexed, cpu, built


def environment(prefix: Path, assigned: list[str]) -> dict[str, str]:
    """The variables of a command in the host environment in `prefix`.

    The variables of the image, with the paths of the environment in place of the image's,
    take the place of the host's, and `assigned`, NAME=VALUE as `docker run --env` takes
    them, take precedence over both.
    """
    recorded = json.loads(LOCK.read_text(encoding="utf-8"))["environment"]
    places = {image: str(prefix / name) for image, name in PLACES.items()}
    variables = dict(os.environ)
    for name, value in recorded.items():
        if name in IMAGE_ONLY:
            continue
        # The first place that holds the path: the cache directory before the PerfDB
        # directory, which holds it in the image.
        for image, host in places.items():
            if value == image or value.startswith(image + "/"):
                value = host + value[len(image) :]
                break
        variables[name] = value
    variables["PATH"] = f"{prefix / 'venv/bin'}{os.pathsep}{os.environ['PATH']}"
    for assignment in assigned:
        name, _, value = assignment.partition("=")
        variables[name] = value
    return variables


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("describe", help="print what environment.json records")
    locking = commands.add_parser("lock", help="write environment.json from an image")
    locking.add_argument("--image", required=True)
    locking.add_argument("--check", action="store_true", help="compare, do not write")
    adding = commands.add_parser("add", help="add SimOpus's files to an SGLang runtime")
    adding.add_argument("--sglang", type=Path, required=True, help="SGLang checkout")
    adding.add_argument("--python", type=Path, required=True, help="its interpreter")
    adding.add_argument("--work", type=Path, required=True, help="SIMOPUS_WORK_DIR")
    adding.add_argument(
        "--runtime",
        choices=RUNTIMES,
        default=RUNTIMES[0],
        help="the runtime: that of docker/Dockerfile (simopus), or that of "
        "docker/Dockerfile.<runtime> (default: %(default)s)",
    )
    installing = commands.add_parser("install", help="build the host environment")
    installing.add_argument("--prefix", type=Path, required=True, help="new directory")
    installing.add_argument(
        "--no-perfdb", action="store_true", help="omit the empty PerfDB"
    )
    running = commands.add_parser("run", help="run a command in the host environment")
    running.add_argument("--prefix", type=Path, required=True)
    running.add_argument(
        "--env", action="append", default=[], metavar="NAME=VALUE", help="repeatable"
    )
    running.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.command == "describe":
        sys.stdout.write(text(describe()))
    elif args.command == "lock":
        return lock(args.image, args.check)
    elif args.command == "add":
        add(args.sglang, args.python, args.work, args.runtime)
    elif args.command == "install":
        install(args.prefix.resolve(), new_perfdb=not args.no_perfdb)
    else:
        command = args.command[1:] if args.command[:1] == ["--"] else args.command
        os.execvpe(command[0], command, environment(args.prefix.resolve(), args.env))
    return 0


if __name__ == "__main__":
    sys.exit(main())
