"""Small, independent checks of storage and memory budgets."""

import pytest

from simopus.sdk import (
    CacheAllocation,
    MemoryBudgetPolicy,
    ModelResources,
    ResourceBuildOptions,
    ResourceError,
    ResourceProvenance,
    ResourceTopology,
    TensorStorage,
    estimate_memory_budget,
)


@pytest.mark.parametrize(
    "dimensions", [{"tp_size": True}, {"ep_size": 0}, {"pp_size": 1.5}, {"ep_size": 2}]
)
def test_topology_rejects_invalid_dimensions(dimensions):
    with pytest.raises(ResourceError):
        ResourceTopology(**dimensions)


@pytest.mark.parametrize(
    "bounds",
    [{"state_slots": True}, {"max_running_requests": 0}, {"swa_token_capacity": -1}],
)
def test_build_options_reject_invalid_bounds(bounds):
    with pytest.raises(ResourceError):
        ResourceBuildOptions(**bounds)


def test_fp8_scales_are_counted_per_expert_matrix():
    storage = TensorStorage("fp8_block", "fp8", (4, 4), "float32")
    # Each 5 x 4 matrix needs two scales, even in a batch of matrices.
    assert storage.byte_counts((2, 5, 4)) == (40, 16)


def test_mxfp4_packs_two_values_per_byte_and_one_scale_per_group():
    storage = TensorStorage("mxfp4_group", "fp4", (1, 32), "uint8")
    assert storage.byte_counts((3, 5, 64)) == (480, 30)


def test_mxfp4_rejects_incomplete_groups():
    storage = TensorStorage("mxfp4_group", "fp4", (1, 32), "uint8")
    with pytest.raises(ResourceError):
        storage.byte_counts((5, 33))


@pytest.fixture
def two_stages():
    return ModelResources(
        "example/decoder",
        "Example",
        "EXAMPLE",
        ResourceTopology(pp_size=2),
        tensors=(),
        cache_allocations=(
            CacheAllocation("state", "recurrent", 0, 0, 1, fixed_bytes=100),
            CacheAllocation("kv", "paged", 1, 16, 4, fixed_bytes=16),
        ),
        provenance=ResourceProvenance("local", None, None, "test", None, "fixed-pool"),
    )


def test_fixed_state_that_fits_does_not_limit_token_capacity(two_stages):
    result = estimate_memory_budget(
        two_stages, device_capacity_bytes=100, policy=MemoryBudgetPolicy(1, 0)
    )
    # Rank 1 fits five full 16-byte pages of four tokens each.
    assert result.max_cache_tokens == 20
    assert result.limiting_ranks == (1,)
    assert result.ranks[0].max_cache_tokens is None


def test_fixed_state_one_byte_over_budget_prevents_serving(two_stages):
    result = estimate_memory_budget(
        two_stages, device_capacity_bytes=[99, 100], policy=MemoryBudgetPolicy(1, 0)
    )
    assert result.status == "over_budget"
    assert result.max_cache_tokens == 0
    assert result.limiting_ranks == (0,)
    assert result.ranks[0].budget_shortfall_bytes == 1
