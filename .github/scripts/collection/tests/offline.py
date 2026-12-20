"""Install the step-by-step scheduler and in-process fixture policy only in tests."""

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from collection_agent import install, site, worker  # noqa: E402
from collection_shared import settings  # noqa: E402

container_command = worker.command
approve = worker.approved_image
check_package = install.check_installation


class LabSite(site.Site):
    def check_approval(self, intent):
        if self.backend == "manual" and "profile" in intent:
            intent = {k: v for k, v in intent.items() if k != "package"}
        super().check_approval(intent)

    def check_allocation(self, meta, part):
        if self.backend != "manual":
            super().check_allocation(meta, part)

    def launch(self, folder, intent, locks):
        if self.backend == "manual":
            return intent["attempt"]
        return super().launch(folder, intent, locks)

    def scheduler(self, intent, job):
        if self.backend != "manual":
            return super().scheduler(intent, job)
        queued = job and not (self.folder(intent["attempt"]) / "staged.json").exists()
        return dict(state="QUEUED" if queued else "UNKNOWN", job=job)

    def cancel(self, intent):
        if self.backend == "manual":
            raise ValueError("manual queue has no scheduler")
        return super().cancel(intent)


def approved_image(settings, image):
    if settings.get("backend") != "manual":
        approve(settings, image)


def check_installation(meta, settings, mounts):
    if settings["backend"] != "manual":
        check_package(meta, settings, mounts)


def command(root, work, meta, args):
    if meta.get("backend") == "manual" and not meta["image"]:
        env = worker.environment(root, work)
        env.update(
            SIMOPUS_PERFDB_DIR=str(work),
            SIMOPUS_SCRATCH_DIR=str(work / "scratch"),
            SIMOPUS_CACHE_DIR=str(work / "cache"),
        )
        if args[-2:] == ["--image", None]:
            args = args[:-2]
        return [sys.executable, "-B", *args], env
    if meta.get("backend") in (None, "manual"):
        meta = dict(meta, backend="direct", devices=["/dev/kfd", "/dev/dri/renderD128"])
    return container_command(root, work, meta, args)


def enable():
    settings.BACKENDS += ("manual",)
    site.Site = LabSite
    site.approved_image = worker.approved_image = approved_image
    install.check_installation = check_installation
    worker.command = command


if __name__ == "__main__":
    enable()
    if sys.argv[1:3] == ["collection_agent", "serve"]:
        from collection_daemon.bootstrap import REQUEST

        assert sys.stdin.buffer.readline() == REQUEST
    runpy.run_module(sys.argv.pop(1), run_name="__main__", alter_sys=True)
