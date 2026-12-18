"""Collection command adapters; execution belongs to the collector."""

from __future__ import annotations

import argparse
import json
import signal
import sys
from types import FrameType

from simopus.cli.common import UsageError


def run(args: argparse.Namespace) -> int:
    """Execute ``simopus collector --run`` with the options it was given.

    A command that is told to end (SIGTERM: ``kill``, ``docker stop``, a cancelled job)
    ends as one that is interrupted (Ctrl-C): the collection stops what it started and
    ends the run it is in ``failed``. It ends once: from its first interrupt on, Ctrl-C
    or SIGTERM, it takes no notice of SIGTERM, so that a command which is told to end
    while it ends goes on with that. A runner that cancels a job sends SIGINT and then
    SIGTERM, and so does a user who presses Ctrl-C and then sends ``kill``. A second
    Ctrl-C still makes the collection kill at once.

    The command handles that SIGTERM and does nothing; it does not ignore the signal. A
    process inherits what its parent ignores, not what it handles: what the command
    starts while it ends, the check of the GPUs after the Collection among it, can
    still be told to end.

    A command that finds SIGINT ignored leaves it ignored: one that a script started in
    the background is not meant by Ctrl-C in the terminal of the script. When the
    command returns, however it ends, the two signals are handled as it found them.

    Where a Collection Daemon serves the machine, the Daemon collects the job and the
    command only waits for its result (:mod:`simopus.cli.collector.daemon`).
    """
    from simopus.cli.collector import daemon

    handed = daemon.hand_over(list(args.options))
    if handed is not None:
        return handed

    from simopus.cli.collector.jobs import workflow

    interrupt = signal.getsignal(signal.SIGINT)

    def told_again(_number: int, _frame: FrameType | None) -> None:
        """Take no notice: the command is ending."""

    def end_once(number: int, frame: FrameType | None) -> None:
        """Interrupt the command, which takes no notice of SIGTERM from here on."""
        try:
            if number == signal.SIGINT and callable(interrupt):
                # What the command found for Ctrl-C. Python's handler raises the
                # interrupt. A handler of the calling process may take the signal and
                # return, as the one of a debugger does: the command is not
                # interrupted then, and SIGTERM still interrupts it.
                return interrupt(number, frame)
            raise KeyboardInterrupt
        except BaseException:
            signal.signal(signal.SIGTERM, told_again)
            raise

    # What the command changes, and what it found there.
    found = {signal.SIGTERM: signal.signal(signal.SIGTERM, end_once)}
    try:
        if callable(interrupt):
            found[signal.SIGINT] = signal.signal(signal.SIGINT, end_once)
        return workflow.run(list(args.options))
    finally:
        for number, handler in found.items():
            # None: a handler that Python did not install, and cannot install again.
            if handler is not None:
                signal.signal(number, handler)


def list_models(args: argparse.Namespace) -> int:
    """Execute ``simopus collector --list``: the registered models, or one model."""
    from simopus import sdk

    if args.model is None:
        if args.view is not None or args.fetch:
            raise UsageError("--view and --fetch need --model")
        sys.stdout.write(sdk.render_support_matrix(fmt=args.format))
        return 0
    if args.fetch:
        path = sdk.download_model_config(
            args.model,
            revision=args.revision,
            cache_dir=args.cache_dir,
            force=args.force,
        )
        sys.stdout.write(str(path) + "\n")
        return 0
    description = sdk.build_model_description(
        args.model,
        args.backend,
        allow_download=args.allow_download,
        revision=args.revision,
        cache_dir=args.cache_dir,
    )
    if args.view != "trace":
        if args.out:
            sys.stdout.write(
                str(sdk.write_model_description(description, args.out)) + "\n"
            )
        else:
            sys.stdout.write(json.dumps(description.to_dict(), indent=2) + "\n")
        return 0
    runtime = {
        "B": args.batch,
        "S": args.isl,
        "G": args.prefix_len,
        "tp": args.tp,
        "ep": args.ep,
    }
    trace = sdk.resolve_op_trace(description, runtime)
    if args.out:
        sys.stdout.write(str(sdk.write_op_trace(trace, args.out)) + "\n")
    elif args.format == "json":
        sys.stdout.write(json.dumps(trace.to_dict(), indent=2) + "\n")
    else:
        sys.stdout.write(sdk.op_trace_to_markdown(trace))
    return 0
