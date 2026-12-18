"""A visible MI325X can register its own collection in a fresh PerfDB."""

import sqlite3
from contextlib import closing

import pytest

from simopus.cli.collector.jobs.planning import observed_platform
from simopus.sdk.collector.assessment.contracts import NodeDevice, NodeResources
from simopus.sdk.collector.assessment.evaluate import assess_collection_environment
from simopus.sdk.perfdb import store
from simopus.sdk.perfdb.engine import use_database
from simopus.sdk.perfdb.schema.ddl import initial_data_sql, schema_sql
from simopus.sdk.perfdb.system_spec import SystemSpec


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "perfdb.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.executescript(schema_sql())
        db.executescript(initial_data_sql())
    return path


@pytest.mark.parametrize("name", ["AMD Instinct MI325X", "AMD Instinct Mi325X VF"])
def test_mi325x_collection_records_the_observed_gpu(database, name):
    node = NodeResources(
        devices=(NodeDevice(name, total_bytes=261824 << 20, free_bytes=0),),
        framework_version="0.5.21",
        hip_version="7.2",
    )
    platform = observed_platform(node)
    assert platform.gpu == "mi325x"
    assessment = assess_collection_environment(
        gpu=platform.gpu, backend="sglang", perfdb_dir=database.parent, node=node
    )
    assert [f.status for f in assessment.findings if f.area == "output"] == ["ok"]
    with use_database(database, writable=True):
        run_id = store.start_run(platform.gpu)
        assert store.run(run_id)["gpu"] == "mi325x"


def test_mi325x_hardware_facts(database):
    with use_database(database):
        spec = SystemSpec(store.gpu_description("mi325x"))
    assert spec.gpu_sku == "mi325x"
    assert spec.get("gpu", "hbm_capacity_bytes") == 256 << 30
    assert spec.hbm_bandwidth_bytes_per_second == 6_000_000_000_000
    assert spec.matrix_flops_per_second("bf16") == 1_307_400_000_000_000
    assert (
        spec.matrix_flops_per_second("fp32")
        == spec.vector_flops_per_second
        == 163_400_000_000_000
    )
    assert spec.num_gpus_per_node == 8
    assert spec.get("node", "xgmi_bandwidth_bytes_per_second") == 64_000_000_000
    assert spec.link_bandwidth_bytes_per_second == 448_000_000_000
    for dtype in ("fp8", "fp4"):
        with pytest.raises(ValueError, match="holds no"):
            spec.matrix_flops_per_second(dtype)
