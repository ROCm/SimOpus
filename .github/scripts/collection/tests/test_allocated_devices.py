"""Exercise the reference helper only on private, simulated sysfs and dev roots."""

import errno
import importlib.util
import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from collection_agent import worker
from collection_agent.site import Site
from collection_shared.common import read
from conftest import executable, staged
from device_fixture import simulated
from test_backends import native_site

FIXTURE = Path(__file__).with_name("device_fixture.py")
HELPER = Path(__file__).resolve().parents[1] / "allocated-devices.py"
MASKS = (
    "ROCR_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "SLURM_STEP_GPUS",
    "SLURM_JOB_GPUS",
)


def make_topology(tmp_path, hardware):
    root = tmp_path / "fixture"
    nodes = root / "sys/class/kfd/kfd/topology/nodes"
    dev = root / "dev"
    (dev / "dri").mkdir(parents=True)
    (dev / "kfd").touch()
    for index, (gpu, minor) in enumerate(hardware):
        node = nodes / str(index)
        node.mkdir(parents=True)
        (node / "gpu_id").write_text(f"{gpu}\n")
        (node / "properties").write_text(f"simd_count 123\ndrm_render_minor {minor}\n")
        if gpu:
            (dev / f"dri/renderD{minor}").touch()
    return root, nodes, dev


@pytest.fixture
def topology(tmp_path):
    # CPU topology nodes do not consume GPU indices. Minor numbers need not
    # be consecutive or in the same order as the topology directories.
    return make_topology(tmp_path, [(0, -1), (11, 132), (0, -1), (23, 128), (37, 141)])


@pytest.fixture
def helper(monkeypatch):
    spec = importlib.util.spec_from_file_location("allocated_devices", HELPER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for key in MASKS:
        monkeypatch.delenv(key, raising=False)
    return module


def deny_reads(monkeypatch, blocked, code=errno.EPERM):
    read = Path.read_text

    def restricted(path, *args, **kwargs):
        if path in blocked:
            raise PermissionError(code, "simulated restricted KFD attribute")
        return read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", restricted)


def invoke(root, **masks):
    return subprocess.run(
        [sys.executable, "-IB", FIXTURE, root],
        text=True,
        capture_output=True,
        env=masks,
        timeout=5,
    )


def rejected(result):
    assert result.returncode == 1
    assert not result.stdout
    assert (
        result.stderr.startswith("allocated-devices")
        and "Traceback" not in result.stderr
    )


@pytest.mark.parametrize("key", MASKS)
def test_indices_follow_gpu_topology_and_preserve_order(topology, key):
    root, _, _ = topology
    result = invoke(root, **{key: "2,0"})
    assert result.returncode == 0, result.stderr
    assert result.stdout == "/dev/kfd,/dev/dri/renderD141,/dev/dri/renderD132\n"
    assert not result.stderr


def test_agreeing_masks_can_narrow_job_to_its_step(topology):
    root, _, _ = topology
    r = invoke(
        root,
        SLURM_JOB_GPUS="0,1,2",
        SLURM_STEP_GPUS="1",
        ROCR_VISIBLE_DEVICES="1",
        HIP_VISIBLE_DEVICES="1",
    )
    assert r.returncode == 0 and r.stdout == "/dev/kfd,/dev/dri/renderD128\n"


def test_kfd_class_link_can_point_to_devices_inside_sysfs(topology):
    root, nodes, _ = topology
    devices = root / "sys/devices/virtual/kfd"
    devices.mkdir(parents=True)
    entry = nodes.parent.parent
    entry.symlink_to(entry.rename(devices / "kfd"))
    result = invoke(root, ROCR_VISIBLE_DEVICES="0")
    assert result.returncode == 0 and result.stdout == "/dev/kfd,/dev/dri/renderD132\n"


def test_production_device_numbers_and_stable_topology(monkeypatch, helper):
    # Fake both filesystem boundaries. Never inspect this host's device tree.
    monkeypatch.setenv("SLURM_JOB_GPUS", "0")
    monkeypatch.setattr(helper, "topology", lambda path: [(1, 133)])
    observed = {
        "/dev/kfd": SimpleNamespace(st_mode=stat.S_IFCHR),
        "/dev/dri/renderD133": SimpleNamespace(
            st_mode=stat.S_IFCHR, st_rdev=os.makedev(226, 133)
        ),
    }
    monkeypatch.setattr(helper, "plain", lambda path: observed[str(path)])
    assert helper.devices() == "/dev/kfd,/dev/dri/renderD133"
    device = observed["/dev/dri/renderD133"]
    for pair in ((226, 134), (1, 133)):
        device.st_rdev = os.makedev(*pair)
        with pytest.raises(ValueError, match="wrong render device"):
            helper.devices()
    device.st_rdev = os.makedev(226, 133)
    observed["/dev/kfd"].st_mode = stat.S_IFREG
    with pytest.raises(ValueError, match="character device"):
        helper.devices()
    observed["/dev/kfd"].st_mode = stat.S_IFCHR
    view = iter([[(1, 133)], [(2, 133)]])
    monkeypatch.setattr(helper, "topology", lambda path: next(view))
    with pytest.raises(ValueError, match="topology changed"):
        helper.devices()


@pytest.mark.parametrize(
    "masks",
    [
        {},
        *(
            {"SLURM_JOB_GPUS": v}
            for v in (
                "",
                "3",
                "0,3",
                "-1",
                "1,",
                "0,0",
                "01",
                "0-1",
                "1, 2",
                "0\n",
                "GPU-uuid",
                "all",
            )
        ),
        {"SLURM_JOB_GPUS": "0", "HIP_VISIBLE_DEVICES": ""},
        {"SLURM_JOB_GPUS": "2", "ROCR_VISIBLE_DEVICES": "0"},
        {
            "SLURM_JOB_GPUS": "2",
            "ROCR_VISIBLE_DEVICES": "2",
            "HIP_VISIBLE_DEVICES": "0",
        },
        {
            "SLURM_JOB_GPUS": "2,0,1",
            "ROCR_VISIBLE_DEVICES": "2,0,1",
            "HIP_VISIBLE_DEVICES": "0,1,2",
        },
        {"SLURM_JOB_GPUS": "0,3", "SLURM_STEP_GPUS": "0"},
        {"HIP_VISIBLE_DEVICES": "0", "ROCR_VISIBLE_DEVICES": "1"},
        {"SLURM_STEP_GPUS": "1", "SLURM_JOB_GPUS": "0,2"},
    ],
)
def test_incomplete_or_ambiguous_mask_prints_nothing(topology, masks):
    rejected(invoke(topology[0], **masks))


@pytest.mark.parametrize("physical", [(0,), (6,), (1, 6), tuple(range(8))])
@pytest.mark.parametrize(
    "runtime_mode",
    ["relative", "physical"],
)
@pytest.mark.parametrize(
    "attributes,code",
    [
        (("properties",), errno.EPERM),
        (("gpu_id",), errno.EACCES),
        (("gpu_id", "properties"), errno.EPERM),
    ],
)
def test_slurm_visible_ordinals_follow_readable_gpus(
    tmp_path, helper, monkeypatch, physical, runtime_mode, attributes, code
):
    root, nodes, dev = make_topology(
        tmp_path, [(0, -1)] * 2 + [(i + 1, 128 + i) for i in range(8)]
    )
    blocked = set()
    for i in set(range(8)) - set(physical):
        (dev / f"dri/renderD{128 + i}").unlink()
        blocked.update(nodes / str(i + 2) / attr for attr in attributes)
    deny_reads(monkeypatch, blocked, code)
    monkeypatch.setenv("SLURM_JOB_GPUS", ",".join(map(str, physical)))
    runtime_indices = physical if runtime_mode == "physical" else range(len(physical))
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", ",".join(map(str, runtime_indices)))
    assert simulated(helper, root) == "/dev/kfd" + "".join(
        f",/dev/dri/renderD{128 + i}" for i in physical
    )


@pytest.mark.parametrize(
    "scheduler,physical,rocr",
    [
        ({"SLURM_JOB_GPUS": "6"}, (6,), "6"),
        ({"SLURM_JOB_GPUS": "1,6"}, (1, 6), "1,6"),
        ({"SLURM_JOB_GPUS": "0,6"}, (0, 6), "0,6"),
        ({"SLURM_JOB_GPUS": "0,1,6", "SLURM_STEP_GPUS": "6,1"}, (6, 1), "1,0"),
    ],
)
def test_hip_can_number_the_complete_ordered_rocr_selection(
    tmp_path, helper, monkeypatch, scheduler, physical, rocr
):
    root, nodes, _ = make_topology(tmp_path, [(i + 1, 128 + i) for i in range(8)])
    deny_reads(
        monkeypatch,
        {nodes / str(i) / "properties" for i in set(range(8)) - set(physical)},
    )
    for key, mask in scheduler.items():
        monkeypatch.setenv(key, mask)
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", rocr)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", ",".join(map(str, range(len(physical)))))
    assert simulated(helper, root) == "/dev/kfd" + "".join(
        f",/dev/dri/renderD{128 + i}" for i in physical
    )


@pytest.mark.parametrize(
    "masks",
    [
        {"SLURM_JOB_GPUS": "2,0"},
        {"ROCR_VISIBLE_DEVICES": "1,0"},
        {
            "SLURM_JOB_GPUS": "0,1,2",
            "SLURM_STEP_GPUS": "2,0",
            "ROCR_VISIBLE_DEVICES": "1,0",
            "HIP_VISIBLE_DEVICES": "1,0",
        },
    ],
)
def test_restricted_topology_keeps_cpu_nodes_out_of_gpu_order(
    topology, helper, monkeypatch, masks
):
    root, nodes, _ = topology
    deny_reads(
        monkeypatch,
        {nodes / "0/properties", nodes / "2/gpu_id", nodes / "3/properties"},
    )
    for key, mask in masks.items():
        monkeypatch.setenv(key, mask)
    assert simulated(helper, root) == "/dev/kfd,/dev/dri/renderD141,/dev/dri/renderD132"


@pytest.mark.parametrize(
    "masks",
    [
        {},
        {"SLURM_JOB_GPUS": "0"},
        {"ROCR_VISIBLE_DEVICES": "0"},
        {"SLURM_JOB_GPUS": "0,1"},
        {"SLURM_JOB_GPUS": "0,1", "ROCR_VISIBLE_DEVICES": "0,1"},
        {"SLURM_JOB_GPUS": "0,2", "ROCR_VISIBLE_DEVICES": "2,0"},
        {
            "SLURM_JOB_GPUS": "0,2",
            "ROCR_VISIBLE_DEVICES": "0,1",
            "HIP_VISIBLE_DEVICES": "0,2",
        },
        {"SLURM_JOB_GPUS": "0,2", "ROCR_VISIBLE_DEVICES": "1,0"},
        {"SLURM_JOB_GPUS": "0,2", "HIP_VISIBLE_DEVICES": "0"},
        {"SLURM_JOB_GPUS": "0,1", "SLURM_STEP_GPUS": "0,2"},
        {"HIP_VISIBLE_DEVICES": "1,0", "ROCR_VISIBLE_DEVICES": "0,1"},
        {"ROCR_VISIBLE_DEVICES": "0,2", "HIP_VISIBLE_DEVICES": "0,1"},
        *(
            dict(SLURM_JOB_GPUS=job, ROCR_VISIBLE_DEVICES=rocr, HIP_VISIBLE_DEVICES=hip)
            for job, rocr, hip in (
                ("0,2", "0,2", "1,0"),
                ("0,2", "0,2", "0"),
                ("0,2", "0,2", "0,1,2"),
                ("0,2", "0,2", "0,0"),
                ("0,2", "2,0", "0,1"),
                ("0,2", "1,0", "0,1"),
                ("0,2", "2", "0"),
                ("2", "2", "0"),
                ("0,1,2", "0,2", "0,1"),
            )
        ),
    ],
)
def test_restricted_topology_requires_exact_visible_allocation(
    topology, helper, monkeypatch, masks
):
    root, nodes, _ = topology
    # GPU 1 is inaccessible, even though the corresponding device file exists.
    deny_reads(monkeypatch, {nodes / "3/properties"})
    for key, mask in masks.items():
        monkeypatch.setenv(key, mask)
    with pytest.raises(ValueError):
        simulated(helper, root)


@pytest.mark.parametrize(
    "damage", ["all_blocked", "duplicate_gpu", "duplicate_minor", "props_link"]
)
def test_hidden_node_still_requires_trustworthy_topology(
    topology, helper, monkeypatch, damage
):
    root, nodes, _ = topology
    monkeypatch.setenv("SLURM_JOB_GPUS", "0,2")
    props = nodes / "3/properties"
    gpu = nodes / "3/gpu_id"
    blocked = {gpu}
    if damage == "all_blocked":
        blocked.update(nodes.glob("*/properties"))
    elif damage == "duplicate_gpu":
        gpu.write_text("11")
        blocked = {props}
    elif damage == "duplicate_minor":
        props.write_text("drm_render_minor 132")
    else:
        props.unlink()
        props.symlink_to(nodes / "1/properties")
    deny_reads(monkeypatch, blocked)
    with pytest.raises(ValueError):
        simulated(helper, root)


def test_restricted_topology_rechecks_visibility(topology, helper, monkeypatch):
    root, nodes, _ = topology
    monkeypatch.setenv("SLURM_JOB_GPUS", "0,2")
    blocked = {nodes / "3/properties"}
    deny_reads(monkeypatch, blocked)
    discover = helper.topology

    def unmask_after_discovery(path):
        result = discover(path)
        blocked.clear()
        return result

    monkeypatch.setattr(helper, "topology", unmask_after_discovery)
    with pytest.raises(ValueError, match="topology changed"):
        simulated(helper, root)


@pytest.mark.parametrize("failure", ["read", "stat"])
def test_only_attribute_read_access_is_optional(topology, helper, monkeypatch, failure):
    root, nodes, _ = topology
    monkeypatch.setenv("SLURM_JOB_GPUS", "0,2")
    props = nodes / "3/properties"
    if failure == "read":
        deny_reads(monkeypatch, {props}, errno.EIO)
    else:
        plain = helper.plain

        def restricted(path):
            if path == props:
                raise PermissionError(errno.EACCES, "cannot establish link safety")
            return plain(path)

        monkeypatch.setattr(helper, "plain", restricted)
    with pytest.raises(PermissionError):
        simulated(helper, root)


@pytest.mark.parametrize(
    "damage",
    [
        "kfd",
        "render",
        "missing_node",
        "missing_id",
        "cpu_only",
        "duplicate_id",
        "invalid_gpu",
        "no_minor",
        "two_minors",
        "duplicate_minor",
        "invalid_minor",
        "bad_node",
        "node_link",
        "properties_link",
        "device_link",
        "dev_parent_link",
        "sysfs_escape",
        "device_directory",
    ],
)
def test_incomplete_or_escaping_topology_prints_nothing(tmp_path, topology, damage):
    root, nodes, dev = topology
    gpu = nodes / "3" / "gpu_id"
    props = nodes / "3" / "properties"
    render = dev / "dri/renderD128"
    if damage == "kfd":
        (dev / "kfd").unlink()
    elif damage == "render":
        render.unlink()
    elif damage == "missing_node":
        (nodes / "2").rename(tmp_path / "removed")
    elif damage == "missing_id":
        gpu.unlink()
    elif damage == "cpu_only":
        for f in nodes.glob("*/gpu_id"):
            f.write_text("0")
    elif damage == "duplicate_id":
        gpu.write_text("11")
    elif damage == "invalid_gpu":
        gpu.write_text("-1")
    elif damage == "no_minor":
        props.write_text("simd_count 1")
    elif damage == "two_minors":
        props.write_text("drm_render_minor 128\ndrm_render_minor 131\n")
    elif damage == "duplicate_minor":
        props.write_text("drm_render_minor 132")
    elif damage == "invalid_minor":
        props.write_text("drm_render_minor 128 other")
    elif damage == "bad_node":
        (nodes / "not-a-node").mkdir()
    elif damage == "device_directory":
        render.unlink()
        render.mkdir()
    else:
        leaf = {
            "node_link": nodes / "3",
            "properties_link": props,
            "device_link": render,
            "dev_parent_link": dev / "dri",
            "sysfs_escape": nodes.parent.parent,
        }[damage]
        moved = leaf.rename(tmp_path / "outside")
        leaf.symlink_to(moved)
    rejected(invoke(root, SLURM_JOB_GPUS="0,1"))


@pytest.mark.parametrize(
    "mask,requested,strict",
    [
        ("2,0", 1, None),  # Existing custom mappers retain their old contract.
        ("2,0", 1, False),
        ("2,0", 2, True),
        ("2,0", 1, True),
        ("2,0", 4, True),
        ("0,9", 1, None),
        (None, 1, None),
    ],
)
def test_worker_consumes_only_complete_helper_output(
    lab, tmp_path, monkeypatch, topology, mask, requested, strict
):
    cfg, settings, rev = native_site(lab, tmp_path, monkeypatch, "slurm")
    image = "fixture@sha256:" + "b" * 64
    meta = Path(settings["root"]) / "builds" / rev / "tiny" / "bundle.json"
    # Only the site can opt in. A bundle cannot change the expected count.
    bundle = dict(
        read(meta),
        image=image,
        verify_rocm_devices=not strict,
        rocm_device_count=2 if strict else 1,
    )
    bundle["parts"]["gemm"]["gpus"] = requested
    meta.write_text(json.dumps(bundle))
    settings["images"] = [image]
    if strict is not None:
        settings["verify_rocm_devices"] = strict
    (tmp_path / "site.json").write_text(json.dumps(settings))
    for command, script in (
        ("sbatch", "echo 72"),
        ("sacct", "exit 0"),
        ("squeue", "exit 0"),
    ):
        executable(tmp_path / command, script)
    args = tmp_path / "args"
    executable(
        tmp_path / "podman",
        f"""printf '%s\\n' "$@" > {args}
exit 125""",
    )
    if mask is not None:
        executable(
            tmp_path / "allocated-devices",
            f"exec {sys.executable} -IB {FIXTURE} {topology[0]}",
        )
    for key in MASKS:
        monkeypatch.delenv(key, raising=False)
    intent = staged(lab)
    aid = intent["attempt"]
    Site(lab[1]).submit(intent)
    env = dict(os.environ, SLURM_JOB_ID="72", SIMOPUS_COLLECTION_DEVICES="/dev/stale")
    if mask is not None:
        env["SLURM_JOB_GPUS"] = mask
    result = subprocess.run(
        [settings["worker"], aid],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        timeout=10,
    )
    folder = Site(settings).folder(aid)
    assert result.returncode and not read(folder / "failed.json")["retryable"]
    if mask == "2,0" and (not strict or requested == 2):
        cmd = args.read_text().splitlines()
        assert [cmd[i + 1] for i, s in enumerate(cmd) if s == "--device"] == [
            "/dev/kfd",
            "/dev/dri/renderD141",
            "/dev/dri/renderD132",
        ]
    else:
        assert not args.exists() and not (folder / "started").exists()
        expected = (
            "ROCm render devices" if mask == "2,0" else "missing allocated devices"
        )
        assert expected in read(folder / "failed.json")["reason"]
    assert Site(lab[1]).observe(intent)["state"] == "FAILED"


@pytest.mark.parametrize(
    "override",
    [
        *({"verify_rocm_devices": v} for v in (1, 0, "true", None)),
        {"backend": "manual"},
        {"backend": "direct"},
        {"image": None},
        {"gpus": 0},
        {"gpus": 0, "host_gpus": True},
    ],
)
def test_strict_rocm_policy_refused_before_claim(lab, override):
    cfg, settings, rev, *_ = lab
    image = "fixture@sha256:" + "a" * 64
    settings.update(
        backend="slurm",
        worker="/worker",
        images=[image],
        verify_rocm_devices=True,
        host_measurement=True,
        host_gpu_visible=True,
        host_partition="host",
        host_cpus="2-3",
        host_numa=1,
    )
    settings.update(override)
    path = Path(settings["root"]) / "builds" / rev / "tiny" / "bundle.json"
    meta = dict(read(path), image=settings.pop("image", image))
    meta["parts"]["gemm"]["gpus"] = settings.pop("gpus", 1)
    path.write_text(json.dumps(meta))
    intent = staged(lab)
    site = Site(settings)
    with pytest.raises(ValueError, match="verify_rocm_devices|host_gpus"):
        site.submit(intent)
    assert not (site.folder(intent["attempt"]) / "claimed").exists()


@pytest.mark.parametrize("runtime", ["podman", "docker"])
def test_strict_render_devices_keep_helper_order(tmp_path, monkeypatch, runtime):
    meta = dict(
        backend="slurm",
        image="fixture@sha256:" + "a" * 64,
        runtime=runtime,
        rocm_device_count=4,
    )
    devices = ["/dev/kfd"] + [f"/dev/dri/renderD{i}" for i in (141, 128, 136, 130)]
    monkeypatch.setenv("SIMOPUS_COLLECTION_DEVICES", ",".join(devices))
    cmd, _ = worker.command(tmp_path, tmp_path / "work", meta, ["-m", "simopus"])
    assert [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--device"] == devices
    monkeypatch.delenv("SIMOPUS_COLLECTION_DEVICES")
    verify, _ = worker.command(tmp_path, tmp_path / "work", meta, ["bridge.py"])
    assert "--device" not in verify


@pytest.mark.parametrize(
    "devices,count",
    [
        ("/dev/dri/renderD128", 1),
        ("/dev/kfd,/dev/kfd,/dev/dri/renderD128", 1),
        ("/dev/kfd,/dev/dri/renderD128,/dev/dri/renderD128", 2),
        ("/dev/kfd,/dev/dri/renderD128,/dev/other", 2),
        ("/dev/kfd,/dev/dri/renderD127", 1),
        ("/dev/kfd,/dev/dri/renderD0128", 1),
        ("/dev/kfd,/dev/dri/renderD128\n", 1),
        ("/dev/kfd,/dev/dri/card0", 1),
    ],
)
def test_strict_mapping_requires_only_canonical_unique_devices(devices, count):
    with pytest.raises(ValueError, match="ROCm render devices"):
        worker.check_rocm_devices(devices.split(","), count)


@pytest.mark.parametrize(
    "case", ["idle", "busy", "vram", "queue", "other", "missing", "teardown"]
)
def test_idle_check_reads_only_the_selected_gpu(topology, helper, case):
    root, _, _ = topology
    sysfs = root / "sys"
    driver = sysfs / "class/drm/renderD132/device"
    driver.mkdir(parents=True)
    (driver / "gpu_busy_percent").write_text("2" if case == "busy" else "0")
    (driver / "mem_info_vram_used").write_text("1024")
    proc = sysfs / "class/kfd/kfd/proc/45"
    queue = proc / "queues/5"
    queue.mkdir(parents=True)
    (queue / "gpuid").write_text("11" if case == "queue" else "23")
    (proc / "vram_11").write_text("1" if case == "vram" else "0")
    if case == "teardown":
        (queue / "gpuid").unlink()
    if case == "other":
        (proc / "vram_23").write_text("123")
    if case == "missing":
        (driver / "gpu_busy_percent").unlink()
        with pytest.raises(OSError):
            helper.idle(sysfs, [132])
    else:
        assert helper.idle(sysfs, [132]) is (case in ("idle", "other"))


def test_production_mapper_has_no_fixture_mode(topology):
    result = subprocess.run(
        [sys.executable, "-IB", HELPER, "--fixture-root", topology[0]],
        env={"SLURM_JOB_GPUS": "0"},
        capture_output=True,
        timeout=5,
    )
    assert result.returncode == 2 and not result.stdout


@pytest.mark.parametrize(("state", "code"), [("idle", 0), ("busy", 1), ("link", 2)])
def test_idle_command_samples_only_real_character_devices(
    topology, helper, monkeypatch, capsys, state, code
):
    root, _, dev = topology
    driver = root / "sys/class/drm/renderD132/device"
    driver.mkdir(parents=True)
    (driver / "gpu_busy_percent").write_text("1" if state == "busy" else "0")
    (driver / "mem_info_vram_used").write_text("0")
    (root / "sys/class/kfd/kfd/proc").mkdir(parents=True)
    if state == "link":
        (dev / "kfd").symlink_to((dev / "kfd").rename(dev / "other"))
    samples = []
    idle = helper.idle
    monkeypatch.setattr(helper, "idle", lambda _, minors: idle(root / "sys", minors))
    monkeypatch.setattr(helper.time, "sleep", samples.append)
    monkeypatch.setenv("SLURM_JOB_GPUS", "0")
    from device_fixture import simulate_files

    simulate_files(helper, root)
    # Both names resolve to the same simulated character device.
    monkeypatch.setattr(Path, "is_char_device", lambda path: path == Path("/dev/kfd"))
    monkeypatch.setattr(sys, "argv", [str(HELPER), "/dev/kfd", "/dev/dri/renderD132"])
    with pytest.raises(SystemExit) as end:
        helper.main()
    assert end.value.code == code
    assert len(samples) == (2 if code == 0 else 0)
    assert capsys.readouterr() == ("", "")
