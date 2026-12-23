"""Reviewed runtime and engine settings for measurement and verification containers."""

import json
import os
from pathlib import Path

import pytest
from agent import worker
from agent.site import Site
from conftest import FIXTURE_IMAGE as IMAGE
from conftest import executable, staged
from shared.common import read


@pytest.mark.parametrize(
    "runtime,options,flags",
    [
        # Podman gets a writable shared memory mount of its own in a read-only root.
        ("podman", {}, ["--tmpfs=/dev/shm:rw,nosuid,nodev,size=8g,mode=1777"]),
        (
            "podman",
            {"group_add": ["keep-groups"], "shm_size": None},
            ["--tmpfs=/dev/shm:rw,nosuid,nodev,mode=1777", "--group-add=keep-groups"],
        ),
        (
            "podman",
            {"group_add": ["video", "1234"], "shm_size": "512M"},
            [
                "--tmpfs=/dev/shm:rw,nosuid,nodev,size=512M,mode=1777",
                "--group-add=video",
                "--group-add=1234",
            ],
        ),
        (
            "docker",
            {"group_add": ["video", "render"], "shm_size": "128g"},
            ["--shm-size=128g", "--group-add=video", "--group-add=render"],
        ),
        (
            "docker",
            {"group_add": ["999"], "shm_size": "8192"},
            ["--shm-size=8192", "--group-add=999"],
        ),
    ],
)
def test_measurement_options_reach_worker_but_recovery_needs_no_groups(
    lab, tmp_path, monkeypatch, runtime, options, flags
):
    cfg, s, rev, *_ = lab
    bundle = Path(s["root"]) / "builds" / rev / "tiny" / "bundle.json"
    bundle.write_text(json.dumps(dict(read(bundle), image=IMAGE)))
    s.update(
        backend="slurm", worker="/worker", images=[IMAGE], runtime=runtime, **options
    )
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("SIMOPUS_COLLECTION_DEVICES", "/dev/kfd,/dev/dri/renderD128")
    executable(tmp_path / "sbatch", "echo 41")
    executable(tmp_path / "sacct", "exit 0")
    executable(tmp_path / "squeue", "exit 0")
    intent = staged(lab)
    aid = intent["attempt"]
    Site(lab[1]).submit(intent)
    recorded = []

    def runtime_call(cmd, env, *args):
        recorded.append(cmd)
        (args[0] / "stderr").write_text("runtime launch error\n")
        return 125

    monkeypatch.setattr(worker, "collect", runtime_call)
    assert Site(s).work(aid)["state"] == "FAILED"
    assert (Site(s).folder(aid) / "stderr").read_text() == "runtime launch error\n"
    (cmd,) = recorded
    assert cmd[0] == runtime and cmd.count("--device") == 2
    assert ("--userns=keep-id" in cmd) == (runtime == "podman")
    assert "--user" in cmd and f"{os.getuid()}:{os.getgid()}" in cmd
    shared = ("--shm-size", "--tmpfs=/dev/shm")
    assert [f for f in cmd if f.startswith((*shared, "--group-add"))] == flags
    assert "--read-only" in cmd and any(f.startswith("--tmpfs=/tmp:") for f in cmd)
    meta = dict(s, image=IMAGE)
    verify, _ = worker.command(tmp_path, tmp_path / "scratch", meta, ["bridge.py"])
    assert "--device" not in verify and not any(
        x.startswith("--group-add") for x in verify
    )
    assert [f for f in verify if f.startswith(shared)] == [
        f for f in flags if f.startswith(shared)
    ]


@pytest.mark.parametrize(
    "invalid",
    [
        *(
            {"shm_size": v}
            for v in (
                "",
                0,
                False,
                "0g",
                "-1m",
                " 8g",
                "8GB",
                "8g\n",
                "8g --privileged",
            )
        ),
        *(
            {"group_add": v}
            for v in (
                None,
                "render",
                [True],
                [44],
                [""],
                ["-root"],
                ["group:44"],
                ["render\n"],
                ["a,b"],
                ["4294967295"],
                ["render", "render"],
                ["keep-groups", "video"],
            )
        ),
        {"runtime": "docker", "group_add": ["keep-groups"]},
        {"runtime": "unknown"},
    ],
)
def test_bad_runtime_policy_stops_before_a_claim(tmp_path, invalid):
    s = dict(
        root=str(tmp_path),
        backend="slurm",
        worker="/worker",
        gpu="mi355x",
        images=[IMAGE],
        **invalid,
    )
    meta = dict(image=IMAGE, gpu="mi355x", parts={"gemm": {"gpus": 1}})
    with pytest.raises(ValueError, match="runtime|shm_size|group"):
        Site(s).check_placement(meta, "gemm")
    with pytest.raises(ValueError, match="runtime|shm_size|group"):
        worker.command(
            tmp_path, tmp_path / "work", dict(meta, **invalid), ["-m", "simopus"]
        )


def test_nonroot_container_env_aiter_dir_and_python_overlay(lab, tmp_path, monkeypatch):
    cfg, s, rev, *_ = lab
    bundle = Path(s["root"]) / "builds" / rev / "tiny" / "bundle.json"
    bundle.write_text(json.dumps(dict(read(bundle), image=IMAGE)))
    overlay = tmp_path / "site-deps"
    overlay.mkdir()
    s.update(
        backend="slurm",
        worker="/worker",
        images=[IMAGE],
        runtime="docker",
        group_add=["992"],
        python_overlay=str(overlay),
    )
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("SIMOPUS_COLLECTION_DEVICES", "/dev/kfd,/dev/dri/renderD128")
    monkeypatch.setenv("SLURM_JOB_ID", "424")
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "4")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "4")
    executable(tmp_path / "sbatch", "echo 424")
    executable(tmp_path / "sacct", "exit 0")
    executable(tmp_path / "squeue", "exit 0")
    intent = staged(lab)
    aid = intent["attempt"]
    Site(lab[1]).submit(intent)
    seen = {}

    def fake_collect(cmd, env, work, dest, direct):
        seen["cmd"] = cmd
        seen["aiter"] = (work / ".aiter/jit/build").is_dir()
        (work / "stderr").write_bytes(b"")
        return 1

    monkeypatch.setattr(worker, "collect", fake_collect)
    Site(s).work(aid)
    cmd = seen["cmd"]
    assert seen["aiter"] is True
    assert f"{overlay}:/collection-agent/python:ro" in cmd
    assert "USERNAME=collection-agent" in cmd
    assert not any(
        a.startswith(
            ("ROCR_VISIBLE_DEVICES=", "HIP_VISIBLE_DEVICES=", "CUDA_VISIBLE_DEVICES=")
        )
        for a in cmd
    )
    assert "SIMOPUS_SCRATCH_DIR=/tmp/pc/s" in cmd
    assert "SIMOPUS_CACHE_DIR=/tmp/pc/c" in cmd
    assert "TORCHINDUCTOR_CACHE_DIR=/tmp/pc/c/ind" in cmd
    assert "TRITON_CACHE_DIR=/tmp/pc/c/triton" in cmd
    assert "FLYDSL_RUNTIME_CACHE_DIR=/tmp/pc/c/flydsl" in cmd
    pypath = [a for a in cmd if a.startswith("PYTHONPATH=")]
    assert pypath == [
        "PYTHONPATH=/collection-agent/bundle/lib:/collection-agent/python"
    ]
    assert (
        "HOME=/collection-agent/work" in cmd
        and "SIMOPUS_PERFDB_DIR=/collection-agent/work" in cmd
    )
    assert cmd[cmd.index("--config") + 1] == "/collection-agent/bundle/job.yaml"
    assert cmd[cmd.index("--perfdb-dir") + 1] == "/collection-agent/work"
    assert not any(str(tmp_path) in arg for arg in cmd[cmd.index("--entrypoint") :])


@pytest.mark.parametrize("bad", ["relative/deps", "/tmp/a:b", "/tmp/../bad", "/"])
def test_invalid_python_overlay_rejected_before_claim(lab, tmp_path, bad):
    cfg, s, rev, *_ = lab
    bundle = Path(s["root"]) / "builds" / rev / "tiny" / "bundle.json"
    bundle.write_text(json.dumps(dict(read(bundle), image=IMAGE)))
    s.update(
        backend="slurm",
        worker="/worker",
        images=[IMAGE],
        python_overlay=bad,
    )
    intent = staged(lab)
    site = Site(s)
    with pytest.raises(ValueError, match="python_overlay"):
        site.submit(intent)
    assert not (site.folder(intent["attempt"]) / "claimed").exists()


@pytest.mark.parametrize(
    "case", ["root", "double", "dot", "trailing", "parent-link", "link", "file", "gone"]
)
def test_overlay_must_be_a_canonical_directory_at_both_boundaries(tmp_path, case):
    real = tmp_path / "real"
    overlay = real / "deps"
    overlay.mkdir(parents=True)
    alias = tmp_path / "alias"
    alias.symlink_to(real, target_is_directory=True)
    link = tmp_path / "linked-deps"
    link.symlink_to(overlay, target_is_directory=True)
    file = tmp_path / "file"
    file.touch()
    value = {
        "root": "//",
        "double": f"{real}//deps",
        "dot": f"{real}/./deps",
        "trailing": f"{overlay}/",
        "parent-link": str(alias / "deps"),
        "link": str(link),
        "file": str(file),
        "gone": str(tmp_path / "absent"),
    }[case]
    site = Site(dict(root=str(tmp_path), backend="manual", python_overlay=value))
    meta = dict(image=IMAGE, python_overlay=value)
    with pytest.raises(ValueError, match="python_overlay"):
        site.check_placement(meta, "gemm")
    with pytest.raises(ValueError, match="python_overlay"):
        worker.command(tmp_path, tmp_path / "work", meta, ["bridge.py"])


@pytest.mark.parametrize("replacement", ["missing", "file", "link", "parent-link"])
def test_overlay_rechecked_after_queue_admission(
    lab, tmp_path, monkeypatch, replacement
):
    cfg, s, rev, *_ = lab
    bundle = Path(s["root"]) / "builds" / rev / "tiny" / "bundle.json"
    bundle.write_text(json.dumps(dict(read(bundle), image=IMAGE)))
    parent = tmp_path / "runtime"
    overlay = parent / "deps"
    overlay.mkdir(parents=True)
    s.update(
        backend="slurm",
        worker="/worker",
        images=[IMAGE],
        runtime="podman",
        group_add=["keep-groups"],
        python_overlay=str(overlay),
    )
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("SIMOPUS_COLLECTION_DEVICES", "/dev/kfd,/dev/dri/renderD128")
    for tool, script in (
        ("sbatch", "echo 51"),
        ("sacct", "exit 0"),
        ("squeue", "exit 0"),
    ):
        executable(tmp_path / tool, script)
    intent = staged(lab)
    aid = intent["attempt"]
    Site(lab[1]).submit(intent)
    site = Site(s)
    assert (site.folder(aid) / "claimed").is_dir()
    meta = dict(s, image=IMAGE)
    verify, _ = worker.command(tmp_path, tmp_path / "work", meta, ["bridge.py"])
    assert (
        f"{overlay}:/collection-agent/python:ro" in verify and "--device" not in verify
    )
    if replacement == "parent-link":
        parent.symlink_to(parent.rename(tmp_path / "moved"), target_is_directory=True)
    else:
        overlay.rmdir()
        if replacement == "link":
            overlay.symlink_to(tmp_path, target_is_directory=True)
        elif replacement == "file":
            overlay.touch()
    monkeypatch.setattr(
        worker, "collect", lambda *args: pytest.fail("unexpected launch")
    )
    reply = site.work(aid)
    assert reply["state"] == "FAILED" and not reply["retryable"]
    assert "python_overlay" in reply["reason"]
    assert not (site.folder(aid) / "started").exists()
    assert Site(lab[1]).observe(intent)["state"] == "FAILED"
    with pytest.raises(ValueError, match="python_overlay"):
        worker.command(tmp_path, tmp_path / "work", meta, ["bridge.py"])


@pytest.mark.parametrize("runtime", ["docker", "podman"])
@pytest.mark.parametrize("args", [["-m", "simopus"], ["bridge.py"]])
def test_site_containers_cannot_gain_privileges(tmp_path, runtime, args):
    cmd, _ = worker.command(
        tmp_path, tmp_path / "work", dict(runtime=runtime, image=IMAGE), args
    )
    flags = cmd[: cmd.index(IMAGE)]
    assert "--cap-drop=ALL" in flags and "--security-opt=no-new-privileges" in flags


@pytest.mark.parametrize("value", ["other", "", None, 1])
def test_invalid_recovery_runtime_is_rejected_when_loading_the_site(station, value):
    start, site, *_ = station
    settings = dict(site, verification_runtime=value)
    with pytest.raises(ValueError, match="verification_runtime"):
        start(sites={"test": settings})
    with pytest.raises(ValueError, match="verification_runtime"):
        Site(settings)


ENGINE = {
    "AITER_JIT_DIR": "/tmp/pc/c/aiter",
    "SGLANG_SET_CPU_AFFINITY": "0",
    "GLOO_SOCKET_IFNAME": "lo",
    "NCCL_SOCKET_IFNAME": "lo",
    "MAX_JOBS": "8",
}


def engine_flags(cmd):
    return sorted(
        cmd[i + 1]
        for i, flag in enumerate(cmd)
        if flag == "-e" and cmd[i + 1].partition("=")[0] in ENGINE
    )


@pytest.mark.parametrize("runtime", ["docker", "podman"])
@pytest.mark.parametrize("policy", [{}, ENGINE, {"MAX_JOBS": "1"}, {"MAX_JOBS": "32"}])
def test_only_measurement_containers_receive_site_settings(
    tmp_path, monkeypatch, runtime, policy
):
    for key in ENGINE:
        monkeypatch.setenv(key, "host-value")
    meta = dict(runtime=runtime, image=IMAGE, engine_env=policy)
    work = tmp_path / "work"
    cmd, _ = worker.command(tmp_path, work, meta, ["-m", "simopus"])
    assert "--network=none" in cmd
    assert engine_flags(cmd) == sorted(f"{k}={v}" for k, v in policy.items())
    path = "PYTHONPATH=/collection-agent/bundle/lib"
    if "AITER_JIT_DIR" in policy:
        path += ":/sgl-workspace/aiter/aiter/jit"
    assert [arg for arg in cmd if arg.startswith("PYTHONPATH=")] == [path]
    verify, _ = worker.command(tmp_path, work, meta, ["bridge.py"])
    assert not engine_flags(verify)
    assert "PYTHONPATH=/collection-agent/bundle/lib" in verify
    _, env = worker.command(
        tmp_path, work, dict(meta, image=None, backend="manual"), ["-m", "simopus"]
    )
    assert ENGINE.keys().isdisjoint(env)


@pytest.mark.parametrize(
    "invalid",
    [
        None,
        [],
        False,
        "",
        "MAX_JOBS=1",
        {"AITER_JIT_DIR": "/collection-agent/work/.aiter/jit"},
        {"AITER_JIT_DIR": "/tmp/pc/c/aiter:/other"},
        {"SGLANG_SET_CPU_AFFINITY": "1"},
        {"SGLANG_SET_CPU_AFFINITY": 0},
        {"GLOO_SOCKET_IFNAME": "eth0"},
        {"NCCL_SOCKET_IFNAME": "lo\n"},
        {"NCCL_SOCKET_IFNAME": ["lo"]},
        {**ENGINE, "LD_PRELOAD": "library"},
        {"max_jobs": "4"},
        *(
            {"MAX_JOBS": v}
            for v in (None, 4, True, {}, "", "0", "01", "+1", " 1", "1\n", "３", "33")
        ),
    ],
)
def test_reject_invalid_settings_at_admission_and_launch(tmp_path, invalid):
    site = Site(dict(backend="manual", root=str(tmp_path), engine_env=invalid))
    meta = dict(image=IMAGE)
    with pytest.raises(ValueError, match="engine_env"):
        site.check_placement(meta, "gemm")
    with pytest.raises(ValueError, match="engine_env"):
        worker.command(
            tmp_path, tmp_path / "work", dict(meta, engine_env=invalid), ["-m"]
        )


@pytest.mark.parametrize("site_policy", [{}, {"engine_env": ENGINE}])
def test_request_bundle_and_host_cannot_set_site_policy(lab, monkeypatch, site_policy):
    cfg, settings, revision, *_ = lab
    settings.update(site_policy)
    bundle = Path(settings["root"]) / "builds" / revision / "tiny" / "bundle.json"
    meta = dict(read(bundle), image=IMAGE, engine_env={"MAX_JOBS": "2"})
    bundle.write_text(json.dumps(meta))
    intent = staged(lab)
    intent["engine_env"] = {"MAX_JOBS": "3"}
    monkeypatch.setenv("MAX_JOBS", "4")
    site = Site(settings)
    site.submit(intent)
    commands = []

    def capture(cmd, *args):
        commands.append(cmd)
        return 125

    monkeypatch.setattr(worker, "collect", capture)
    site.work(intent["attempt"])
    (cmd,) = commands
    expected = site_policy.get("engine_env", {})
    assert engine_flags(cmd) == sorted(f"{k}={v}" for k, v in expected.items())
    assert (
        Path(settings["scratch"]) / intent["attempt"] / ".aiter/jit/build"
    ).is_dir() == ("AITER_JIT_DIR" not in expected)


def test_invalid_policy_after_admission_stops_before_launch(lab, monkeypatch):
    cfg, settings, revision, *_ = lab
    bundle = Path(settings["root"]) / "builds" / revision / "tiny" / "bundle.json"
    bundle.write_text(json.dumps(dict(read(bundle), image=IMAGE)))
    intent = staged(lab)
    site = Site(settings)
    site.submit(intent)
    settings["engine_env"] = {"MAX_JOBS": "0"}
    monkeypatch.setattr(
        worker, "collect", lambda *args: pytest.fail("unexpected launch")
    )
    aid = intent["attempt"]
    receipt = site.work(aid)
    assert receipt["state"] == "FAILED" and receipt["retryable"] is False
    assert "engine_env" in receipt["reason"]
    assert not (site.folder(aid) / "started").exists()
    assert site.work(aid) == receipt
