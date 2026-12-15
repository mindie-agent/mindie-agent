# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from collections.abc import Iterator
from dataclasses import replace
from fractions import Fraction
from time import perf_counter

import pytest
from _support.clean_step import compile_clean_step as compile_origin_step
from _support.clean_step import compose_clean_case as compose_case
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.ir import linear_sharding
from mindie_agent.sim.ir.bindings import ModelingError, canonical_sha256
from mindie_agent.sim.ir.linear_sharding import (
    AxisPartition,
    MeshAxisSpec,
    MeshTopology,
    TensorShardingSpec,
    derive_reshard,
)
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.schema.step import StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


@pytest.fixture(autouse=True)
def clear_reshard_cache() -> Iterator[None]:
    linear_sharding._derive_reshard.cache_clear()
    yield
    linear_sharding._derive_reshard.cache_clear()


@pytest.mark.parametrize(("max_hops", "status"), [(1, "unsupported"), (2, "supported")])
def test_cached_reshard_matches_uncached(
    max_hops: int, status: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    mesh = MeshTopology(
        (MeshAxisSpec("pcp", 2), MeshAxisSpec("tp", 8)), 16,
        axis_bandwidth_gbps=(("pcp", 1000.0), ("tp", 10.0)),
    )
    source = TensorShardingSpec(
        "activation", (8, 64), (AxisPartition(0, "pcp", 2), AxisPartition(1, "tp", 8)),
        tuple(range(16)),
    )
    target = replace(source, partitions=())
    kwargs = {"mesh": Slot.of(mesh), "elem_bits": Slot.of(16), "max_hops": max_hops}
    cache = linear_sharding._derive_reshard
    with monkeypatch.context() as patch:
        patch.setattr(linear_sharding, "_derive_reshard", cache.__wrapped__)
        expected = derive_reshard(source, target, op_id=" decode.layer.47 ", **kwargs)

    first = derive_reshard(source, target, op_id="decode.layer.0", **kwargs)
    cached = derive_reshard(source, target, op_id=" decode.layer.47 ", **kwargs)
    assert first.op_id == "decode.layer.0"
    assert cached.op_id == "decode.layer.47"
    assert cached.status == status
    assert cached == expected
    assert canonical_sha256(cached) == canonical_sha256(expected)
    assert cache.cache_info().hits == cache.cache_info().misses == 1


def test_reshard_cache_snapshots_public_sequences() -> None:
    ranks = [5, 11]
    edges = [(5, 11, 17)]
    source = TensorShardingSpec("activation", (4, 8), (AxisPartition(0, "ep", 2),))
    target = replace(source, partitions=(AxisPartition(1, "ep", 2),))
    action = derive_reshard(source, target, elem_bits=Slot.of(16), group_ranks=ranks, directed_peer_bytes=edges)
    assert derive_reshard(
        source, target, elem_bits=Slot.of(16), group_ranks=tuple(ranks), directed_peer_bytes=tuple(edges),
    ) is action

    edges.append((11, 5, 19))
    ranks.reverse()
    updated = derive_reshard(source, target, elem_bits=Slot.of(16), group_ranks=ranks, directed_peer_bytes=edges)
    assert action.group_ranks == (5, 11)
    assert action.directed_peer_bytes == ((5, 11, 17),)
    assert updated.group_ranks == (11, 5)
    assert updated.directed_peer_bytes == tuple(edges)

    peer_slices = [2, 4]
    sliced = derive_reshard(source, target, elem_bits=Slot.of(16), peer_slices=Slot.of(peer_slices))
    assert derive_reshard(
        source, target, elem_bits=Slot.of(16), peer_slices=Slot.of(tuple(peer_slices)),
    ) is sliced
    peer_slices.append(8)
    assert derive_reshard(
        source, target, elem_bits=Slot.of(16), peer_slices=Slot.of(peer_slices),
    ) != sliced


def test_reshard_cache_preserves_decimal_element_width_validation() -> None:
    # Equal as Python numbers, but the float's decimal spelling is 0.2 bytes
    # above the integer part while its exact value is 0.25 bytes above it.
    float_width = 1125899906842624.2
    fraction_width = Fraction(float_width)
    assert float_width == fraction_width
    source = TensorShardingSpec("activation", (2,), (AxisPartition(0, "tp", 2),))
    target = replace(source, partitions=())
    valid = derive_reshard(source, target, elem_bytes=Slot.of(fraction_width))
    assert valid.element_bits.value == fraction_width * 8
    with pytest.raises(ModelingError, match="reshard_element_width_invalid"):
        derive_reshard(source, target, elem_bytes=Slot.of(float_width))


def test_reshard_validates_normalized_dimensions_before_planning_pipeline_transfer() -> None:
    source = TensorShardingSpec(
        "activation", (4, 8), (AxisPartition(0, "tp", 2, dim=Slot.of(-1)),),
    )
    target = replace(source, partitions=())
    with pytest.raises(ModelingError, match="axis_partition_dim_conflict:0:1"):
        derive_reshard(source, target, pp_stage_delta=1)


def test_reshard_cache_preserves_decimal_axis_order_costs() -> None:
    rate = 1_000_000_000_000_000_128
    mesh = MeshTopology(
        (MeshAxisSpec("pcp", 2), MeshAxisSpec("tp", 2)), 4,
        axis_bandwidth_gbps=(("pcp", rate), ("tp", float(rate))),
    )
    rounded = replace(mesh, axis_bandwidth_gbps=(("pcp", float(rate)), ("tp", float(rate))))
    assert mesh == rounded
    source = TensorShardingSpec(
        "activation", (8, 8), (AxisPartition(0, "pcp", 2), AxisPartition(1, "tp", 2)),
        tuple(range(4)),
    )
    target = replace(source, partitions=())
    exact = derive_reshard(source, target, mesh=Slot.of(mesh), elem_bits=Slot.of(16))
    tied = derive_reshard(source, target, mesh=Slot.of(rounded), elem_bits=Slot.of(16))
    assert tuple(step.mesh_axis for step in exact.steps) == ("tp", "pcp")
    assert tuple(step.mesh_axis for step in tied.steps) == ("pcp", "tp")


def test_reshard_cache_evicts_least_recently_used_plan() -> None:
    source = TensorShardingSpec("activation", (2,), (AxisPartition(0, "tp", 2),))
    target = replace(source, partitions=())
    cache = linear_sharding._derive_reshard
    maxsize = cache.cache_info().maxsize
    assert maxsize is not None and maxsize > 0
    for width in range(1, maxsize + 2):
        derive_reshard(source, target, elem_bits=Slot.of(width))
    filled = cache.cache_info()
    assert filled.currsize == maxsize
    derive_reshard(source, target, elem_bits=Slot.of(1))
    assert cache.cache_info().misses == filled.misses + 1
    assert cache.cache_info().currsize == maxsize


# 48-layer DP16 decode compilation takes ~12.3s locally and can exceed 30s default budget under loaded xdist.
@pytest.mark.case_timeout(60)
def test_qwen3_a3_dp16_48_layer_step_compiles_with_reshard_cache_hits() -> None:
    case = compose_case("qwen3-30b-a3b", "Ascend910_9362", options={
        "admission_mode": _PROBE,
        "dp": 16, "tp": 1, "ep": 16, "layers": 48, "concurrency": 8,
        "prompt_tokens": 512, "output_tokens": 32,
        "graph_capture_mode": "decode_only_graph_capture",
    })
    request = StepRequest("decode", admission_mode=_PROBE, context=512, sequences=8, scope="model")
    started = perf_counter()
    _, _, _, plan = compile_origin_step(case, request)
    elapsed = perf_counter() - started
    info = linear_sharding._derive_reshard.cache_info()
    assert len(plan.kernels_by_rank) == 16
    r0_layers = {
        op.occurrence_key[-1].split(".")[1]
        for op in plan.kernels_by_rank[0][1]
        if op.occurrence_key[-1].startswith("s0.l")
    }
    assert len(r0_layers) == 48
    # Periodic layer lowering reuses template layer 0 across layers 1..47 while
    # hitting the reshard cache across all 16 ranks (1 miss + 31 hits).
    assert info.hits >= 16
    assert 0 < info.misses < info.hits
    assert elapsed < 45, f"48-layer DP16 decode compilation took {elapsed:.3f} s"
