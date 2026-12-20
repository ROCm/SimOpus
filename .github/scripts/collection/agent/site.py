"""Site-side receipt store, scheduler adapters and site request handling."""

import fcntl
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from shared.bundle import describe_bundle, inspect_bundle, receive_bundle
from shared.common import (
    InvalidReceipt,
    digest,
    has_receipt,
    header,
    name,
    publish,
    read,
    require,
    sha,
    sync,
)
from shared.models import (
    approved,
    identities,
    verify_models,
)
from shared.settings import check_site_options

from .batch import (
    allocation,
    batch_options,
    host_cpu_count,
    native,
    node_capacity,
    observe_batch,
    reserved_pool,
    rocm_device_count,
    submit_batch,
    validate_capacity,
)
from .checkpoints import cache_hints
from .worker import (
    approved_image,
    check_rocm_devices,
    container_options,
    execute,
)

# The detached worker needs the site's runtime sockets and user session.
# Its collector receives a separate, explicit environment in worker.command.
DIRECT_ENV = (
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "XDG_RUNTIME_DIR",
    "TMPDIR",
    "DOCKER_HOST",
    "CONTAINER_HOST",
)


class BundleTransferError(ValueError):
    """The archive could not be authenticated. No placement decision is possible."""


def scratch_report(scratch):
    try:
        return has_receipt(scratch / "collector.json") or has_receipt(
            scratch / "result.json"
        )
    except InvalidReceipt:
        # Recovery under the worker lock will record a permanent failure.
        return True


class Site:
    def __init__(self, config):
        check_site_options(config)
        self.config = config
        self.root = Path(config["root"]).resolve()
        self.backend = config["backend"]

    def prime(self):
        """Pre-hash reviewed replicas before a short controller call or allocation."""
        local = self.config.get("model_mounts", {})
        return sorted(identities(local, cache=self.root / "verified-models").values())

    def bundle(self, request):
        builds = self.root / "builds" / sha(request["revision"])
        if "profile" in request:
            return builds / name(request["profile"])
        content = request.get("bundle")
        require(
            isinstance(content, str) and re.fullmatch("[0-9a-f]{64}", content),
            "invalid bundle digest",
        )
        # A direct input is stored under its own digest. No profile can be
        # named like this folder, so every existing profile name stays valid.
        return builds / "_direct" / content

    def describe(self, request):
        if node := request.get("node"):
            require(name(node) in self.config["nodes"], "unauthorized node")
        folder = self.bundle(request)
        meta = inspect_bundle(folder)
        require(meta["revision"] == request["revision"], "unprepared commit")
        if request.get("part"):
            part = name(request["part"])
            require(part in meta["parts"], "changed build")
            self.check_placement(meta, part)

        return describe_bundle(folder)

    def capacity(self, payload):
        """Supply live counters and job sizes. Only the daemon chooses nodes."""
        require(self.backend == "slurm", "placement requires Slurm")
        jobs = payload.get("jobs", {})
        require(isinstance(jobs, dict), "invalid job descriptions")
        sizes = {}
        for key, job in jobs.items():
            try:
                sizes[key] = allocation(self.config, job)[1]
            except ValueError as error:
                sizes[key] = {"error": str(error)}
        # Read running job IDs first so their allocations are already reflected
        # in the counters. A racing start can only defer work for one pass.
        running = [
            match[1]
            for line in native(
                ["squeue", "--me", "--noheader", "--format=%k|%T"]
            ).splitlines()
            if (
                match := re.fullmatch(
                    r"collection-agent-([a-f0-9]{32})[|]RUNNING", line
                )
            )
        ]
        nodes = node_capacity(self.config)
        for node, row in nodes.items():
            row["cache"] = cache_hints(self.config, node)
        # A failure to prove the reservation scope only disables native queueing.
        # The live node counters still suffice for a named placement.
        try:
            queue = bool(jobs) and reserved_pool(self.config)
        except (OSError, subprocess.SubprocessError, ValueError, KeyError):
            queue = False
        return dict(nodes=nodes, jobs=sizes, running=running, queue=queue)

    def installed(self, intent):
        folder = self.bundle(intent)
        if folder.is_dir():
            return {"bundle": digest(folder / "bundle.json")}
        try:
            self.check_approval(intent)
        except ValueError:
            return {"bundle": None, "can_install": False}
        return {"bundle": None}

    def check_installation(self, meta, mounts):
        require(
            meta["image"] in self.config.get("images", []) and meta["image"],
            "unapproved execution image",
        )
        require(
            approved(meta["model_paths"].values(), mounts),
            "unapproved model mount",
        )

    def install_bundle(self, intent, incoming):
        """Publish only an authenticated bundle approved by this site."""
        folder = self.bundle(intent)
        folder.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            try:
                candidate, check = receive_bundle(
                    incoming, Path(tmp), intent, last=True
                )
                require(
                    all(
                        check[k] == intent[k] for k in ("revision", "recipe", "models")
                    ),
                    "wrong bundle contents",
                )
                meta = inspect_bundle(candidate)
            except (ValueError, TypeError, KeyError, EOFError, tarfile.TarError) as exc:
                raise BundleTransferError("unverified bundle transfer") from exc
            mounts = self.config.get("model_mounts", {})
            self.check_installation(meta, mounts)
            verify_models(meta, mounts, cache=self.root / "verified-models")
            for root, _, _ in os.walk(candidate, topdown=False):
                sync(root)
            with (folder.parent / ".install.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if folder.exists():
                    require(
                        describe_bundle(folder) == check, "immutable build collision"
                    )
                else:
                    candidate.rename(folder)
                    sync(folder.parent)

    def check_approval(self, intent):
        """Check declared policy even before the first package reaches this site."""
        managed = "package" in intent
        direct = "profile" not in intent
        if direct:
            # No reviewed name stands for a direct input. The site opts in, then
            # its image, model mount and GPU class checks alone guard placement.
            require(
                self.config.get("direct_inputs") is True,
                "direct inputs are not enabled at this site",
            )
            require("package" in intent, "direct inputs require an automatic build")
        elif managed or "profiles" in self.config:
            require(
                intent["profile"] in self.config.get("profiles", []),
                "unapproved site profile",
            )
        # Older profile intents omit the image, a direct one never may.
        # Installation and placement always check the actual bundle
        # independently of this early check.
        if managed and (direct or "image" in intent):
            approved_image(self.config, intent.get("image"))

    def check_placement(self, meta, part):
        container_options(self.config, measuring=True)
        if "verify_rocm_devices" in self.config:
            rocm_device_count(
                self.config, meta["parts"][part]["gpus"], meta.get("image")
            )
        self.check_allocation(meta, part)

    def check_allocation(self, meta, part):
        require(
            Path(self.config["worker"]).is_absolute(), "use an absolute worker path"
        )
        require(meta["gpu"] == self.config["gpu"], "wrong site GPU class")
        require(
            approved(
                meta.get("model_paths", {}).values(),
                self.config.get("model_mounts", {}),
            ),
            "unapproved site model mount",
        )
        gpus = meta["parts"][part]["gpus"]
        validate_capacity(self.config, gpus)
        if self.backend == "direct":
            if self.config.get("isolated") is False:
                self.check_shared_gpu(gpus)
            else:
                require(
                    self.config.get("gpu_count")
                    and self.config.get("isolated") is True,
                    "direct workers require a dedicated isolated host",
                )
            name(self.config.get("direct_node"))
            require(os.access(self.config["worker"], os.X_OK), "missing direct worker")
        approved_image(self.config, meta.get("image"))
        if not gpus:
            require(
                self.config.get("host_measurement") is True
                and self.config.get("host_gpu_visible") is True,
                "host requires isolated CPU/NUMA placement and GPU visibility",
            )
            if "host_cpu_count" in self.config:
                require(meta.get("image"), "host_cpu_count requires an image")
            else:
                node = self.config.get("host_numa")
                require(type(node) is int and node >= 0, "invalid host NUMA node")
            host_cpu_count(self.config)
            if self.backend == "slurm":
                name(self.config.get("host_partition"))

    def verification_runtime(self):
        return self.config.get(
            "verification_runtime", self.config.get("runtime", "podman")
        )

    def check_shared_gpu(self, gpus):
        check = self.config.get("idle_check")
        devices = self.config.get("devices")
        count = self.config.get("gpu_count")
        require(
            type(count) is int
            and 1 <= gpus <= count
            and self.config.get("runtime") == "docker"
            and self.verification_runtime() == "docker"
            and isinstance(check, str)
            and Path(check).is_absolute()
            and Path(check).is_file()
            and os.access(check, os.X_OK)
            and isinstance(devices, list)
            and all(isinstance(d, str) for d in devices),
            "shared direct workers require GPUs, pinned Docker and an idle check",
        )
        check_rocm_devices(devices, count)

    def folder(self, attempt):
        require(re.fullmatch("[a-f0-9]{32}", attempt), "invalid attempt")
        return self.root / "attempts" / attempt

    def request(self, action, payload, stream=None):
        """Use the same receipt protocol for local calls and the SSH gateway."""
        try:
            return self._request(action, payload, stream)
        except InvalidReceipt as exc:
            if "attempt" not in payload:
                raise
            return dict(
                state="FAILED",
                attempt=payload["attempt"],
                retryable=False,
                reason=str(exc),
            )

    def _request(self, action, payload, stream):
        if action == "submit-bundle":
            require(stream is not None and "package" in payload, "missing package")
        elif action not in ("submit", "observe"):
            require(
                action in {"describe", "cancel", "recover", "installed", "capacity"},
                "invalid site operation",
            )
            return getattr(self, action)(payload)
        try:
            if action == "submit-bundle":
                return self.submit(payload, incoming=stream)
            return self.submit(payload) if action == "submit" else self.observe(payload)
        except BundleTransferError:
            return {"state": "UNKNOWN", "reason": "unverified bundle transfer"}
        except ValueError as exc:
            if action == "observe":
                return {"state": "UNKNOWN", "reason": "invalid site receipt"}
            # A competing dispatcher may already be admitting this attempt.
            # Fence a definitive refusal under the very same lock as the claim.
            folder = self.folder(payload["attempt"])
            folder.mkdir(parents=True, exist_ok=True)
            sync(folder.parent)
            with (folder / "dispatch.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return {"state": "UNKNOWN", "reason": "site submitting"}
                if has_receipt(folder / "claimed", directory=True):
                    return {
                        "state": "UNKNOWN",
                        "claimed": True,
                        "reason": "submission receipt unavailable after claim",
                    }
                if has_receipt(folder / "rejected.json"):
                    return self.observe(payload)
                reply = dict(
                    state="FAILED",
                    attempt=payload["attempt"],
                    retryable=False,
                    reason="site rejected submission: " + str(exc),
                )
                publish(folder / "rejected.json", dict(intent=payload, reply=reply))
                return reply

    def submit(self, intent, *, incoming=None):
        folder = self.folder(intent["attempt"])
        self.check_approval(intent)
        node = intent["node"]
        require(not node or name(node) in self.config["nodes"], "unauthorized node")
        if "queue_nodes" in intent:
            require(
                self.backend == "slurm" and reserved_pool(self.config),
                "Slurm reservation no longer covers the approved nodes",
            )
        if incoming is not None:
            # Verify the transfer before the site makes a placement decision.
            # No claim or native submission can precede atomic installation.
            self.install_bundle(intent, incoming)
        meta = self.describe(intent)
        require(
            meta["bundle"] == intent["bundle"]
            and meta["image"] == intent.get("image", meta["image"])
            and meta.get("models", {}) == intent.get("models", {})
            and meta["parts"][name(intent["part"])] == intent["spec"],
            "changed build",
        )
        if self.backend == "direct":
            require(
                not node or node == self.config["direct_node"], "not the direct host"
            )
        if self.backend == "slurm":
            batch_options(self.config, intent)
        else:
            # Nothing else builds scheduler flags. Never drop a request silently.
            require(
                not intent.get("resources"),
                "resource overrides require a batch scheduler",
            )
        if has_receipt(folder / "claimed", directory=True):
            return self.observe(intent)
        proof = verify_models(
            read(self.bundle(intent) / "bundle.json"),
            self.config.get("model_mounts"),
            cache=self.root / "verified-models",
        )
        folder.mkdir(parents=True, exist_ok=True)
        sync(folder.parent)
        publish(folder / "intent.json", intent)
        publish(folder / "models.json", proof)
        with (folder / "dispatch.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return {"state": "UNKNOWN", "reason": "site submitting"}
            if self.backend == "direct":
                # The detached worker inherits both locks. A disconnected SSH
                # command cannot release the slot while its child is still alive.
                with (
                    (self.root / "slot.lock").open("a") as slot,
                    (folder / "direct.lock").open("a") as active,
                ):
                    for handle in (slot, active):
                        try:
                            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            return {"state": "WAITING_FOR_SLOT"}
                    return self._dispatch(
                        folder, intent, (slot.fileno(), active.fileno())
                    )
            return self._dispatch(folder, intent)

    def _dispatch(self, folder, intent, locks=()):
        # A stale controller can reach this lock after policy changed again.
        if has_receipt(folder / "rejected.json"):
            return self.observe(intent)
        # The durable, exclusive claim fences other runners even during a lost SSH reply.
        try:
            (folder / "claimed").mkdir()
        except FileExistsError:
            return self.observe(intent)
        sync(folder)
        job = self.launch(folder, intent, locks)
        publish(folder / "job.json", name(job))
        return self.observe(intent)

    def launch(self, folder, intent, locks):
        aid = intent["attempt"]
        if self.backend == "direct":
            job = "direct-" + aid
            with (folder / "worker.log").open("ab") as log:
                subprocess.Popen(
                    [self.config["worker"], aid],
                    start_new_session=True,
                    pass_fds=locks,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env={k: os.environ[k] for k in DIRECT_ENV if k in os.environ}
                    | {
                        "PYTHONNOUSERSITE": "1",
                        "PYTHONDONTWRITEBYTECODE": "1",
                    },
                )
            return job
        return submit_batch(self.config, intent, folder / "worker.log")

    def scheduler(self, intent, job):
        aid = intent["attempt"]
        if self.backend == "direct":
            with (self.folder(aid) / "direct.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return dict(state="RUNNING", job="direct-" + aid)
            return dict(
                state="UNKNOWN", job=job, reason="direct worker exited without marker"
            )
        return observe_batch(
            intent,
            job,
            controller=self.config.get("scontrol_status") is True,
        )

    def observe(self, intent):
        reply = self.receipts(intent)
        host = self.folder(intent["attempt"]) / "host.json"
        try:
            # Where the scheduler placed the attempt, once its worker has noted it.
            if reply["state"] != "ABSENT" and has_receipt(host):
                reply = reply | {"host": name(read(host))}
        except (OSError, ValueError):
            pass
        return reply

    def receipts(self, intent):
        folder = self.folder(intent["attempt"])
        if not has_receipt(folder / "claimed", directory=True):
            if has_receipt(folder / "rejected.json"):
                refusal = read(folder / "rejected.json")
                require(refusal["intent"] == intent, "attempt collision")
                return refusal["reply"]
            return {"state": "ABSENT"}
        require(read(folder / "intent.json") == intent, "attempt collision")
        receipt = folder / "job.json"
        job = name(read(receipt)) if has_receipt(receipt) else None
        if evidence := self._evidence(folder, intent, job):
            return evidence
        reply = self.scheduler(intent, job)
        if reply.get("job") and not job:
            publish(receipt, name(reply["job"]))
        require(
            reply["state"] in ("UNKNOWN", "QUEUED", "RUNNING", "FAILED"),
            "invalid native status",
        )
        if reply["state"] == "FAILED":
            require(reply.get("job"), "terminal scheduler status without receipt")
            reply.setdefault("reason", "scheduler terminal failure")
            # Re-read after the accounting query, under the same lock that
            # protects sealing. A worker may have finished while we waited.
            with (folder / "lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return dict(
                        state="UNKNOWN",
                        job=reply["job"],
                        reason="site worker still active",
                    )
                if evidence := self._evidence(folder, intent, reply["job"]):
                    return evidence
                publish(folder / "failed.json", reply)
        return reply

    def _evidence(self, folder, intent, job):
        for file in ("complete.json", "failed.json"):
            if (folder / file).exists():
                return read(folder / file) | {"job": job}
        if (folder / "audit.json").exists():
            audit = read(folder / "audit.json")
            return dict(
                state="FAILED",
                job=job,
                attempt=intent["attempt"],
                audit=audit,
                retryable=False,
                reason="site confirmed " + audit["decision"],
            )
        scratch = Path(self.config["scratch"]) / intent["attempt"]
        staged = folder / "staged.json"
        if (
            has_receipt(staged)
            or any(
                has_receipt(folder / f)
                for f in (
                    "collector.json",
                    "transfer",
                    "collected.json",
                    "perfdb.sqlite",
                )
            )
            or scratch_report(scratch)
        ):
            # The CLI report may still be in allocation scratch when first
            # observed. Fence that observation before replying to the daemon.
            # Later cleanup and a nonzero batch exit cannot undo CLI success.
            if not has_receipt(staged):
                publish(staged, {"attempt": intent["attempt"]})
            return {"state": "STAGED", "job": job}
        return None

    def attest(self, aid, decision, evidence):
        """Site operator only. Record verified loss or non-admission, never resubmit."""
        require(decision in ("lost", "not-submitted"), "invalid decision")
        evidence = name(evidence)
        folder = self.folder(aid)
        require(has_receipt(folder / "claimed", directory=True), "missing claim")
        with (
            (folder / "dispatch.lock").open("a") as dispatch,
            (folder / "lock").open("a") as lock,
        ):
            for handle in (dispatch, lock):
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            log = folder / "audit.json"
            if log.exists():
                old = read(log)
                require(
                    (old["decision"], old["evidence"]) == (decision, evidence),
                    "conflicting site attestation",
                )
                return old
            intent = read(folder / "intent.json")
            require(intent["attempt"] == aid, "attempt collision")
            status = self.observe(intent)
            job = status.get("job")
            if decision == "not-submitted":
                require(
                    status["state"] == "UNKNOWN"
                    and not job
                    and not (folder / "started").exists(),
                    "existing submission evidence",
                )
            else:
                require(
                    status["state"] in ("UNKNOWN", "STAGED"),
                    "attempt is active or finished",
                )
                scratch = Path(self.config["scratch"]) / aid
                if status["state"] == "STAGED":
                    native_status = self.scheduler(intent, job)
                    require(
                        native_status["state"] not in ("QUEUED", "RUNNING"),
                        "active allocation",
                    )
                require(
                    not any(
                        has_receipt(p)
                        for p in (
                            folder / "perfdb.sqlite",
                            scratch / "snapshot.sqlite",
                            scratch / "perfdb.sqlite",
                        )
                    ),
                    "retain and recover the measurement first",
                )
            audit = dict(
                attempt=aid,
                decision=decision,
                evidence=evidence,
                recorded=datetime.now(timezone.utc).isoformat(),
            )
            publish(log, audit)
            return audit

    def recover(self, intent):
        """Restricted retry of post-processing only, under the worker's own lock."""
        status = self.observe(intent)
        if status["state"] != "STAGED":
            return status
        folder = self.folder(intent["attempt"])
        with (folder / "lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return status
            status = self.observe(intent)
            if status["state"] != "STAGED":
                return status
            try:
                verification = {
                    "backend": self.backend,
                    "images": self.config.get("images", []),
                    "runtime": self.verification_runtime(),
                    "limits": self.config.get("limits", {}),
                    "shm_size": self.config.get("shm_size", "8g"),
                    "python_overlay": self.config.get("python_overlay"),
                    # The host may still need to verify the original replica.
                    # No model or GPU is mounted in the verifier container.
                    "root": str(self.root),
                    "model_mounts": self.config.get("model_mounts"),
                }
                if self.backend == "direct" and "minutes" in self.config:
                    verification["minutes"] = self.config["minutes"]
                # A CPU recovery job has its own allocation. Never reuse the
                # measurement's cgroup, devices or engine settings here.
                if (
                    self.backend == "slurm"
                    and self.config.get("inherit_slurm_cgroup")
                    and "SLURM_JOB_ID" in os.environ
                ):
                    verification["inherit_slurm_cgroup"] = True
                result = execute(
                    self.bundle(intent),
                    Path(self.config["scratch"]),
                    folder,
                    intent,
                    resume_only=True,
                    site=verification,
                )
                if (
                    result.get("reason")
                    in ("missing measurement copy", "missing collector report")
                    and self.config.get("scratch_lifetime") == "allocation"
                    and self.scheduler(intent, status.get("job")).get("terminal")
                ):
                    result.update(
                        state="FAILED", retryable=False, attempt=intent["attempt"]
                    )
                    publish(folder / "failed.json", result)
            except (RuntimeError, OSError, ValueError, subprocess.SubprocessError):
                return status | {"reason": "transfer or verifier unavailable"}
            return result | {k: status.get(k) for k in ("job", "host") if k in status}

    def cancel(self, intent):
        status = self.observe(intent)
        require(
            status["state"] in ("RUNNING", "QUEUED") and status["job"],
            "no cancellable job",
        )
        if self.backend == "direct":
            publish(
                self.folder(intent["attempt"]) / "cancel.json",
                {"attempt": intent["attempt"]},
            )
        else:
            native(["scancel", status["job"]])
        return {"state": "CANCEL_REQUESTED"}

    def work(self, aid):
        folder = self.folder(aid)
        require(has_receipt(folder / "claimed", directory=True), "missing claim")
        with (folder / "lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            intent = read(folder / "intent.json")
            require(intent["attempt"] == aid, "wrong attempt")
            if "queue_nodes" in intent:
                node = os.environ.get("SLURMD_NODENAME")
                require(
                    node in intent["queue_nodes"] and node in self.config["nodes"],
                    "allocation outside the approved reservation pool",
                )
            if (folder / "audit.json").exists():
                return self.observe(intent)
            try:
                # A convenience for the operator. It never decides anything.
                if not has_receipt(folder / "host.json"):
                    host = name(socket.gethostname().split(".")[0])
                    publish(folder / "host.json", host)
            except (OSError, ValueError):
                pass
            if self.backend == "direct":
                publish(folder / "job.json", "direct-" + aid)
            elif job := os.getenv("SLURM_JOB_ID"):
                require(job.isdecimal(), "invalid job")
                publish(folder / "job.json", job)
            return execute(
                self.bundle(intent),
                Path(self.config["scratch"]),
                folder,
                intent,
                site=self.config,
                mounts=self.config.get("model_mounts"),
                proof=read(folder / "models.json")
                if (folder / "models.json").exists()
                else None,
            )

    def retrieve(self, intent, out):
        require(self.observe(intent)["state"] == "SEALED", "not sealed")
        with (self.folder(intent["attempt"]) / "perfdb.sqlite").open("rb") as f:
            shutil.copyfileobj(f, out)


def serve(config):
    action, payload = header(sys.stdin.buffer)
    site = Site(config)
    if action == "retrieve":
        site.retrieve(payload, sys.stdout.buffer)
    else:
        print(json.dumps(site.request(action, payload, sys.stdin.buffer)))
