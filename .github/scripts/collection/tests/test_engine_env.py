"""Only reviewed site settings may tune the measurement container's engine."""

import json
from pathlib import Path

import pytest
from collection_agent import worker
from collection_agent.site import Site
from collection_shared.common import read
from conftest import staged

IMAGE = "fixture@sha256:" + "a" * 64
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
