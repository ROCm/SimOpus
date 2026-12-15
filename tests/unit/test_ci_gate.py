"""Temporary negative control for the required pull request check."""

import pytest


def test_required_check_blocks_a_failure():
    pytest.fail("Intentional CI gate verification. This draft will be closed.")
