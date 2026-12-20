"""Bound the work that one collector or isolated command can impose on the host."""

import sys

import pytest
from collection_agent import worker
from collection_daemon import isolated
from collection_shared.common import InvalidReceipt


def test_oversized_receipt_and_snapshot_are_rejected_before_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "MAX_INPUT", 64, raising=False)
    monkeypatch.setattr(worker, "MAX_DATABASE", 128, raising=False)
    source = tmp_path / "result.json"
    source.write_bytes(b'"' + b"a" * 100 + b'"')
    with pytest.raises(InvalidReceipt, match="size limit"):
        worker.receipt_json(source)
    (tmp_path / "snapshot.sqlite").write_bytes(b"x" * 129)
    host = tmp_path / "host"
    host.mkdir()
    with pytest.raises(InvalidReceipt, match="size limit"):
        worker.private_snapshot(tmp_path, host)


def test_only_a_bounded_diagnostic_tail_is_retained(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "LOG_LIMIT", 40, raising=False)
    (tmp_path / "stderr").write_bytes(b"x" * 200 + b"end")
    worker.save_stderr(tmp_path, tmp_path / "durable")
    assert (tmp_path / "durable/stderr").read_bytes() == b"x" * 37 + b"end"


def test_offline_command_caps_reply_and_keeps_only_the_error_tail(monkeypatch):
    monkeypatch.setattr(isolated, "MAX_ARCHIVE", 32, raising=False)
    oversized = "import sys;print('{}');sys.stdout.buffer.write(b'x' * (2<<20))"
    command = [
        sys.executable,
        "-IB",
        "-c",
        oversized.replace("print('{}')", "print('{}',flush=True)"),
    ]
    with (
        pytest.raises(isolated.Unavailable, match="size limit"),
        isolated.exchange({"builder": command}, "builder", {}, []),
    ):
        pytest.fail("oversized reply was accepted")
    command[-1] = "import sys;sys.stderr.write('early'+'x'*1000000+'final');sys.exit(1)"
    with (
        pytest.raises(isolated.Unavailable) as error,
        isolated.exchange({"builder": command}, "builder", {}, []),
    ):
        pytest.fail("failed command was accepted")
    assert str(error.value).endswith("final") and "early" not in str(error.value)
    assert len(str(error.value)) < 900


def test_verifier_timeout_keeps_staged_bytes_and_mismatch_caps_log(lab, monkeypatch):
    from collection_agent.site import Site
    from conftest import staged

    gate = Site(lab[1])
    real = worker.command
    monkeypatch.setattr(worker, "VERIFY_TIMEOUT", 0.25, raising=False)
    monkeypatch.setattr(worker, "LOG_LIMIT", 40, raising=False)

    def command(root, work, meta, args):
        if args[0] == "-m":
            return real(root, work, meta, args)
        return [sys.executable, "-IB", "-c", script], {}

    monkeypatch.setattr(worker, "command", command)
    for key, script in (
        ("a", "import time;time.sleep(1)"),
        ("b", "import sys;sys.stderr.write('x'*1000000+'end');sys.exit(3)"),
    ):
        intent = staged(lab, attempt=key * 32)
        gate.submit(intent)
        result = gate.work(intent["attempt"])
        folder = gate.folder(intent["attempt"])
        if key == "a":
            assert result == {
                "state": "STAGED",
                "reason": "provenance verifier timed out",
            }
            assert (folder / "perfdb.sqlite").is_file()
            assert not (folder / "failed.json").exists()
        else:
            assert result["state"] == "FAILED" and not result["retryable"]
            assert (folder / "verification.log").read_bytes() == b"x" * 37 + b"end"


@pytest.mark.parametrize("oversized_line", [False, True])
def test_only_the_final_report_line_has_a_size_limit(lab, monkeypatch, oversized_line):
    from collection_agent.site import Site
    from conftest import staged

    gate = Site(lab[1])
    intent = staged(lab)
    gate.submit(intent)
    collect = worker.collect

    def verbose(cmd, env, work, dest, seconds):
        code = collect(cmd, env, work, dest, seconds)
        stdout = work / "stdout"
        report = stdout.read_bytes()
        with stdout.open("wb") as log:
            log.seek(worker.MAX_INPUT + 512)
            log.write(b" " if oversized_line else b"\n")
            log.write(report)
        return code

    monkeypatch.setattr(worker, "collect", verbose)
    result = gate.work(intent["attempt"])
    if oversized_line:
        assert result["state"] == "FAILED" and not result["retryable"]
        assert "size limit" in result["reason"]
    else:
        assert result["state"] == "SEALED"
