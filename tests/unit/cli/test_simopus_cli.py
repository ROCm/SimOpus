"""Exercise the public command line without starting a workload."""

import json

import pytest

from simopus.cli import main
from simopus.sdk import DEFAULT_REGISTRY


def test_collector_lists_registered_models(capsys):
    assert main(["collector", "--list", "--format", "json"]) == 0
    rows = json.loads(capsys.readouterr().out)["support_matrix"]
    assert {row["model"] for row in rows} == {
        entry.model for entry in DEFAULT_REGISTRY.models
    }


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(["unknown"], id="unknown-command"),
        pytest.param(["estimator"], id="missing-action"),
        pytest.param(["perfdb", "--lis"], id="abbreviated-action"),
        pytest.param(["collector", "--list", "--run"], id="conflicting-actions"),
    ],
)
def test_invalid_command_line_returns_usage_error(argv):
    with pytest.raises(SystemExit) as error:
        main(argv)
    assert error.value.code == 2
