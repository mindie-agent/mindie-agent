# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Check live expert histograms against indivisible Cube tiles and DMA payloads."""

from __future__ import annotations

from dataclasses import replace
from itertools import accumulate
from math import ceil

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir import DTypeCode, ResolvedAbiCapability
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram
from mindie_agent.sim.ir.leaf_specs import GroupedMatrixParams, MatrixKernelSpec
from mindie_agent.sim.ir.op_enums import AccessDirection
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.grouped_moe.leaf import GROUPED_MOE_DESCRIPTOR
from mindie_agent.sim.schema.common import ModelingError
from tests.sim._support.modes import ObservedStage

_SKU = "Ascend950DT_9582"
_N, _K = 256, 512


def _gmm(
    group: GroupedMatrixParams, *, ports: tuple[TensorPortContract, ...] = (),
    dtype: DTypeCode = DTypeCode.BF16,
) -> LeafExecutionProgram:
    abi = ResolvedAbiCapability(
        "grouped_gemm", symbols.GroupedMatmulV4, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT,
        device_kernel_expansion=("GroupedMatmul",),
    )
    spec = MatrixKernelSpec(
        variant="grouped_gemm", m=sum(group.group_rows), n=_N, k=_K, grouped=Slot.of(group),
        dtype_a=dtype, dtype_b=dtype, compute_dtype=dtype, output_dtype=DTypeCode.BF16,
        l2_weight_cache_disable=True,
    )
    if dtype == DTypeCode.FP8_E4M3:
        spec = replace(
            spec, compute_dtype=DTypeCode.MXFP8,
            activation_scale_format=DTypeCode.FP8_E8M0, weight_scale_format=DTypeCode.FP8_E8M0,
        )
    elif dtype == DTypeCode.INT8:
        spec = replace(
            spec, dtype_b=DTypeCode.INT4,
            activation_scale_format=DTypeCode.FP32, weight_scale_format=DTypeCode.FP32,
        )
    op = PhysicalKernelOp(
        (0, 0, 0, "grouped"), ("grouped",), "grouped_moe", abi, (), (), spec, 0,
        EMPTY_SLOT, 0, "eager", (), (), input_ports=ports,
    )
    return GROUPED_MOE_DESCRIPTOR.kernel.build_program(op, resolve_hardware_env(_SKU))


def _read(p: LeafExecutionProgram, name: str) -> int:
    return sum(
        a.logical_bytes for s in p.stages if s.stage_id == name
        for a in s.hbm_accesses if a.direction == AccessDirection.READ.value
    )


def _cycles(p: LeafExecutionProgram) -> float:
    stage = next(s for s in p.stages if s.stage_id == ObservedStage.GROUP_TILING.value)
    return stage.latency_ms * resolve_hardware_env(_SKU).microarch.value.clock_hz / 1000


@pytest.mark.parametrize("rows", [
    (8,) + (0,) * 15,
    (1, 0) * 8,
    (1, 15, 16, 17, 0, 3, 12, 0) + (0,) * 24,
    (4,) * 64,
    (8, 0) * 32,
])
@pytest.mark.parametrize("dtype", [DTypeCode.BF16, DTypeCode.FP8_E4M3])
def test_cube_issues_whole_m_fractals_for_each_live_bank(rows: tuple[int, ...], dtype: DTypeCode) -> None:
    group = GroupedMatrixParams(group_rows=rows, group_list=rows, group_list_type="count")
    program = _gmm(group, dtype=dtype)
    issued_m = sum(16 * ceil(m / 16) for m in rows)
    active = sum(m > 0 for m in rows)
    assert program.total_work.total_aic_flops == 2 * issued_m * _N * _K
    assert program.useful_flops.value == (("bf16" if dtype == DTypeCode.BF16 else "mxfp8", 2 * sum(rows) * _N * _K),)
    # One N strip. Each live matrix and logical activation row is cold once.
    # E8M0 is an additional byte per group of 32 real elements.
    elements = (active * _N + sum(rows)) * _K
    traffic = 2 * elements if dtype == DTypeCode.BF16 else elements + elements // 32
    assert program.total_work.hbm_read_bytes == traffic + 8 * len(rows)
    assert _read(program, "groups") == 8 * len(rows)
    assert _cycles(program) == pytest.approx(len(rows) + 3 * active)


def test_equal_m_and_active_count_can_still_cross_a_fractal_boundary() -> None:
    equal = _gmm(GroupedMatrixParams(group_rows=(16, 16) + (0,) * 14))
    skewed = _gmm(GroupedMatrixParams(group_rows=(1, 31) + (0,) * 14))
    assert equal.total_work.hbm_read_bytes == skewed.total_work.hbm_read_bytes
    assert 3 * equal.total_work.total_aic_flops == 2 * skewed.total_work.total_aic_flops


def test_idle_rank_scans_dense_lists_but_issues_no_cube_or_weight_traffic() -> None:
    rows = (0,) * 32
    counts = _gmm(GroupedMatrixParams(group_rows=rows, group_list=rows, group_list_type="count"))
    prefix = _gmm(GroupedMatrixParams(group_rows=rows, group_list=rows, group_list_type="cumsum"))
    sparse = _gmm(GroupedMatrixParams(group_rows=rows, group_list_type="key_value"))
    for program in (counts, prefix, sparse):
        assert program.total_work.total_aic_flops == 0
        assert program.total_work.hbm_write_bytes == 0
        assert program.total_work.hbm_read_bytes == _read(program, "groups")
    assert _read(counts, "groups") == _read(prefix, "groups") == len(rows) * 8
    assert _cycles(prefix) == pytest.approx(2 * _cycles(counts))
    assert _read(sparse, "groups") == 0


def test_runtime_mc2_cumulative_endpoints_and_explicit_counts() -> None:
    rows = (1, 0, 2, 0) * 4
    group = GroupedMatrixParams(group_rows=rows, group_list_type="none")
    port = TensorPortContract(
        "group_list", "ND", DTypeCode.INT64, (16,), (16,), 128, 128,
        producer_op_id="dispatch", producer_port_name="expert_token_nums",
    )
    runtime = _gmm(group, ports=(port,))
    count = _gmm(replace(group, group_list_type="count", group_list=rows), ports=(port,))
    prefix = _gmm(replace(group, group_list_type="cumsum", group_list=tuple(accumulate(rows))), ports=(port,))
    assert _cycles(runtime) == pytest.approx(_cycles(prefix))
    assert _cycles(prefix) - _cycles(count) == pytest.approx(len(rows))
    assert runtime.total_work == prefix.total_work == count.total_work
    # A separate count producer does not need an endpoint subtraction.
    count32 = replace(port, dtype=DTypeCode.INT32, producer_port_name="expert_tokens",
                      payload_bytes=64, physical_bytes=64)
    other = _gmm(group, ports=(count32,))
    assert _read(other, "groups") == 4 * len(rows)
    assert _cycles(other) == pytest.approx(_cycles(count))


def test_descriptor_rejects_missing_expert_entries_and_invalid_dtype() -> None:
    rows = (1, 0, 2, 0) * 4
    group = GroupedMatrixParams(group_rows=rows, group_list_type="count")
    short = TensorPortContract("group_list", "ND", DTypeCode.INT64, (8,), (8,), 64, 64)
    with pytest.raises(ModelingError, match="descriptor_too_short"):
        _gmm(group, ports=(short,))
    invalid = TensorPortContract("group_list", "ND", DTypeCode.BF16, (16,), (16,), 32, 32)
    with pytest.raises(ModelingError, match="invalid_descriptor_dtype"):
        _gmm(group, ports=(invalid,))


def test_sparse_key_value_descriptor_preserves_holes_without_scanning_empty_ids() -> None:
    rows = (1,) + (0,) * 62 + (17,)
    count = _gmm(GroupedMatrixParams(group_rows=rows, group_list_type="count", group_list=rows))
    keyed = _gmm(GroupedMatrixParams(group_rows=rows, group_list_type="key_value", group_list=(0, 1, 63, 17)))
    assert _read(keyed, "groups") == 4 * 8
    assert _cycles(keyed) == pytest.approx(2 + 3 * 2)
    assert count.total_work.hbm_read_bytes - keyed.total_work.hbm_read_bytes == (64 - 4) * 8
    assert keyed.total_work.total_aic_flops == count.total_work.total_aic_flops


def test_ub_descriptor_still_costs_offsets_but_has_no_external_transfer() -> None:
    rows = (0, 1, 3, 0) * 8
    group = GroupedMatrixParams(group_rows=rows, group_list_type="cumsum")
    port = TensorPortContract("group_list", "ND", DTypeCode.INT64, (32,), (32,), 256, 256)
    external = _gmm(group, ports=(port,))
    local = _gmm(group, ports=(replace(port, onchip_ub_resident=True),))
    assert _read(local, "groups") == 0
    assert external.total_work.hbm_read_bytes - local.total_work.hbm_read_bytes == 8 * len(rows)
    assert _cycles(local) == _cycles(external)
    assert local.total_work.total_aic_flops == external.total_work.total_aic_flops


def test_w4a8_mc2_list_is_converted_to_counts_before_gmm() -> None:
    rows = (1, 0, 2, 5) * 4
    port = TensorPortContract(
        "group_list", "ND", DTypeCode.INT64, (16,), (16,), 128, 128,
        producer_op_id="dispatch", producer_port_name="expert_token_nums",
    )
    group = GroupedMatrixParams(group_rows=rows, group_list_type="none")
    runtime = _gmm(group, dtype=DTypeCode.INT8, ports=(port,))
    explicit = _gmm(replace(group, group_list_type="count"), dtype=DTypeCode.INT8, ports=(port,))
    prefix = _gmm(replace(group, group_list_type="cumsum"), dtype=DTypeCode.INT8, ports=(port,))
    assert _cycles(runtime) == _cycles(explicit)
    assert _cycles(prefix) - _cycles(runtime) == pytest.approx(len(rows))
    assert runtime.total_work == prefix.total_work == explicit.total_work
