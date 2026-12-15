"""Contracts available to applications through the public package."""

import pytest

from simopus import SimOpusError, sdk


@pytest.mark.parametrize("prefill_workers, expected", [(1, 10.0), (2, 12.0)])
def test_slower_pool_limits_disaggregated_throughput(prefill_workers, expected):
    # One prefill worker serves 10 sequences/s. The decode pool serves 12.
    rate = sdk.rate_matched_seq_per_s(
        prefill_seq_per_s_worker=10.0,
        decode_seq_per_s_worker=4.0,
        prefill_num_workers=prefill_workers,
        decode_num_workers=3,
        prefill_degradation=1.0,
        decode_degradation=1.0,
    )
    assert rate == pytest.approx(expected)


def test_base_error_has_a_stable_payload_code():
    assert SimOpusError("failed").to_payload().code == "simopus_error"
