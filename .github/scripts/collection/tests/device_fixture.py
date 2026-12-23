"""Give the real allocation mapper a private device tree for offline tests."""

import importlib.util
import os
import stat
import sys
from pathlib import Path
from types import SimpleNamespace


def simulate_files(helper, root):
    discover, plain = helper.topology, helper.plain

    def device(path):
        if not path.is_relative_to("/dev"):
            return plain(path)
        info = plain(root / path.relative_to("/"))
        if not stat.S_ISREG(info.st_mode):
            return info
        minor = 0 if path.name == "kfd" else int(path.name.removeprefix("renderD"))
        return SimpleNamespace(st_mode=stat.S_IFCHR, st_rdev=os.makedev(226, minor))

    helper.topology = lambda _: discover(root / "sys")
    helper.plain = device


def simulated(helper, root):
    simulate_files(helper, root)
    return helper.devices()


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "allocated-devices.py"
    spec = importlib.util.spec_from_file_location("allocated_devices", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    try:
        print(simulated(module, Path(sys.argv[1])))
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(f"allocated-devices failed. {exc}")
