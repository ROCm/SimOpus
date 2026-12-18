"""Hand a collection to the Collection Daemon that serves this machine.

A machine that a Collection Daemon serves names the Daemon's socket in
``SIMOPUS_COLLECTION_SOCKET`` and has the Daemon's client on the search path. The Daemon
collects the job on the sites it schedules, in place of this machine, and its client
leaves the result in the PerfDB directory of the command. Everywhere else, and when no
Daemon answers, the command collects on this machine.
"""

from __future__ import annotations

import shutil
import signal
import subprocess
import sys
from types import FrameType

from simopus import __revision__
from simopus.utils.environment import getenv
from simopus.utils.streams import write_text

SOCKET_ENVIRONMENT = "SIMOPUS_COLLECTION_SOCKET"
CLIENT = "simopus-collection-daemon"
# The exit status of the client when no Daemon answers on the socket.
NO_DAEMON = 3


def _run(command: list[str]) -> int:
    """Run the client and return its exit status, as a shell reports it.

    The client is told what this command is told: Ctrl-C, SIGTERM and SIGHUP end the wait of the
    client, which says how the collection goes on under the Daemon. It runs in a session
    of its own, so Ctrl-C in a terminal reaches it once, through this command. A client
    that a signal ended has the status 128 plus the number of the signal.
    """
    with subprocess.Popen(command, start_new_session=True) as client:

        def tell(number: int, _frame: FrameType | None) -> None:
            client.send_signal(number)

        found = {
            number: signal.signal(number, tell)
            for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
        }
        try:
            status = client.wait()
        finally:
            for number, handler in found.items():
                # None: a handler that Python did not install, and cannot install again.
                if handler is not None:
                    signal.signal(number, handler)
    return 128 - status if status < 0 else status


def hand_over(options: list[str]) -> int | None:
    """Give the collection of ``simopus collector --run`` to the Collection Daemon.

    ``options`` are the arguments of the action. The client gets them unchanged, with the
    commit of the running code, and decides which of them a Daemon can honor.

    Returns:
        The exit status of the collection, or ``None`` when the command collects on this
        machine: the environment names no socket, no Daemon answers on it, or the command
        is a dry run or asks for help, which this machine answers itself.

    Example:
        ``hand_over(["--config", "job.yaml", "--perfdb-dir", "out"])`` with a Daemon
        that answers -> ``0`` once ``out/perfdb.sqlite`` holds the runs of the job.
    """
    if not getenv(SOCKET_ENVIRONMENT, "").strip():
        return None
    if any(
        option in ("--help", "-h") or option.partition("=")[0] == "--dry-run"
        for option in options
    ):
        return None
    client = shutil.which(CLIENT)
    if client is None:
        write_text(
            sys.stderr,
            f"{SOCKET_ENVIRONMENT} is set, but {CLIENT} is not on the search path: "
            "collecting on this machine\n",
        )
        return None
    command = [client, "collector-run"]
    if __revision__ is not None:
        command += ["--revision", __revision__]
    status = _run([*command, "--", *options])
    return None if status == NO_DAEMON else status


__all__ = ["hand_over"]
