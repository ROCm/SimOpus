#!/usr/bin/env -S python3 -IB
"""Hand the listener's two anonymous pipes to one disposable worker on Linux."""

import os
import socket
import subprocess
import sys
import time

# An abstract socket is visible only to this listener/worker network namespace.
ADDRESS = b"\0collection-runner-worker"


def forward(handles):
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as server:
        server.bind(ADDRESS)
        server.listen(1)
        server.settimeout(28)
        channel, _ = server.accept()
    with channel:
        socket.send_fds(channel, [b"W"], handles)
        for handle in handles:
            os.close(handle)
        result = channel.recv(1)
        return result[0] if result else 1


def execute():
    deadline = time.monotonic() + 25
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as channel:
        while True:
            try:
                channel.connect(ADDRESS)
                break
            except ConnectionRefusedError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.1)
        message, handles, flags, _ = socket.recv_fds(channel, 1, 2)
        if message != b"W" or len(handles) != 2 or flags & socket.MSG_CTRUNC:
            raise ValueError("invalid worker pipes")
        with subprocess.Popen(
            ["/runner/bin/Runner.Worker", "spawnclient", *map(str, handles)],
            pass_fds=handles,
            cwd="/runner/bin",
            stdin=subprocess.DEVNULL,
        ) as worker:
            for handle in handles:
                os.close(handle)
            status = worker.wait()
        channel.sendall(bytes([status if status >= 0 else 1]))
        return status


if __name__ == "__main__":
    if sys.argv[1:] == ["job"]:
        sys.exit(execute())
    if len(sys.argv) == 4 and sys.argv[1] == "spawnclient":
        sys.exit(forward(list(map(int, sys.argv[2:]))))
    sys.exit("unexpected runner worker arguments")
