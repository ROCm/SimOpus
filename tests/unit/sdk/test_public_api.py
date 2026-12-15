"""Contracts available to applications through the public package."""

import simopus
from simopus import sdk


def test_estimator_entry_points_are_available():
    assert callable(sdk.build_umd_static_model)
    assert callable(sdk.SglangRocmBackend.run_static)


def test_base_error_has_a_stable_payload_code():
    assert simopus.SimOpusError("failed").to_payload().code == "simopus_error"
