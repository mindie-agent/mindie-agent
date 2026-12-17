# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Grouped expert geometry, vector pairing and physical data movement."""

from collections import Counter
from dataclasses import replace
from typing import Literal

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.sim.hub.evaluator import _typed_engine
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir import DTypeCode, ResolvedAbiCapability
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram, LeafStageSpec
from mindie_agent.sim.ir.leaf_specs import (
    GroupedMatrixParams,
    MatrixKernelSpec,
    MxQuantEpilogueParams,
)
from mindie_agent.sim.ir.op_enums import TransferPipe
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, matrix_geometry_flops
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.grouped_moe.leaf import GROUPED_MOE_DESCRIPTOR
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from tests.profiler.live_npu_bench_support import require_live_npu, visible_live_phy_ids
from tests.sim._support.modes import live_npu_enabled

_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"
_Q = MatrixKernelSpec(
    variant="grouped_gemm", m=2, n=4096, k=1024, dtype_a=DTypeCode.INT8, dtype_b=DTypeCode.INT8,
    compute_dtype=DTypeCode.INT8, activation_scale_format=DTypeCode.FP32, weight_scale_format=DTypeCode.FP32,
)
_MX = replace(_Q, dtype_a=DTypeCode.FP8_E4M3, dtype_b=DTypeCode.FP8_E4M3, compute_dtype=DTypeCode.MXFP8,
              activation_scale_format=DTypeCode.FP8_E8M0, weight_scale_format=DTypeCode.FP8_E8M0)
_FUSED = symbols.GroupedMatmulSwigluQuantV2
_V1 = symbols.GroupedMatmulSwigluQuant
_DQ = symbols.DequantSwigluQuant


def _run(
    sku: str, spec: MatrixKernelSpec, rows: tuple[int, ...], symbol: str = symbols.GroupedMatmulV5,
    expansion: tuple[str, ...] = (),
) -> LeafExecutionProgram:
    variant: Literal["grouped_gemm", "dequant_swiglu_quant", "grouped_swiglu_quant"]
    impl, variant = "grouped_gemm", "grouped_gemm"
    if symbol == _DQ:
        impl, variant = symbol, "dequant_swiglu_quant"
    if symbol in (_FUSED, _V1):
        impl, variant = symbol, "grouped_swiglu_quant"
    spec = replace(spec, m=sum(rows), grouped=Slot.of(GroupedMatrixParams(group_rows=rows)), variant=variant)
    abi = ResolvedAbiCapability(impl, symbol, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT,
                                device_kernel_expansion=expansion)
    op = PhysicalKernelOp((0, 0, 0, "gmm"), ("gmm",), "grouped_moe", abi, (), (), spec, 0, EMPTY_SLOT, 0,
                          "eager", (), ())
    hw = resolve_hardware_env(sku)
    leaf = GROUPED_MOE_DESCRIPTOR.kernel.build_program(op, hw)
    assert sum(dict(leaf.useful_flops.value).values()) == matrix_geometry_flops(spec)
    engine = _typed_engine(hw, (op,))
    done = lower_leaf_program(leaf, hw).start(engine, "grouped", engine.submit("ready"))
    engine.advance()
    assert done.time is not None and done.time > 0
    assert leaf.lineage.theoretical_bound.l_star_us <= done.time * 1000 + 1e-9
    for direction, amount in (("read", leaf.total_work.hbm_read_bytes), ("write", leaf.total_work.hbm_write_bytes)):
        assert sum(a.miss_bytes for stage in leaf.stages for a in stage.hbm_accesses if a.direction == direction) == amount
    return leaf


def _stage(leaf: LeafExecutionProgram, name: str) -> LeafStageSpec:
    return next(stage for stage in leaf.stages if stage.stage_id == name)


def _units(leaf: LeafExecutionProgram, pipe: str) -> set[int]:
    return {unit for stage in leaf.stages for p in stage.placement if p.pipe == pipe for unit in p.units}


@pytest.mark.live_npu
@pytest.mark.case_timeout(85)
@pytest.mark.skipif(not live_npu_enabled(), reason="requires an assigned Ascend die")
def test_live_grouped_matmul_preserves_empty_experts_and_row_boundaries() -> None:
    visible_live_phy_ids()
    torch, npu = require_live_npu()
    sku = torch.npu.get_device_name(torch.npu.current_device())
    assert sku in {_A3, "Ascend910_9382", _A5}, f"unsupported hardware for this live contract: {sku}"
    k, n = 128, 256
    rows = (3, 0, 7, 1)
    x = (torch.arange(sum(rows) * k).reshape(sum(rows), k) % 3 - 1).float()
    w = (torch.arange(len(rows) * k * n).reshape(len(rows), k, n) % 7 - 3).float()
    group = torch.tensor(rows, dtype=torch.int64).cumsum(0)
    out = npu.npu_grouped_matmul(
        x=[x.bfloat16().npu()], weight=[w.bfloat16().npu()], group_list=group.npu(),
        group_list_type=0, group_type=0, split_item=2,
    )[0]
    expected = torch.cat([part @ bank for part, bank in zip(x.split(rows), w, strict=True)])
    torch.testing.assert_close(out.cpu().float(), expected, atol=0, rtol=0)
    leaf = _run(sku, MatrixKernelSpec(k=k, n=n, transpose_b=False, layout_b="ND"), rows)
    assert leaf.total_work.hbm_write_bytes == out.numel() * out.element_size()


def test_a3_decode_strips_preserve_base_tile_sized_accumulator_ring() -> None:
    leaf = _run(_A3, _Q, (1, 1))
    assert len(_units(leaf, "aic")) == 8
    assert len(_units(leaf, "aiv")) == 8
    assert leaf.total_work.total_aiv_ops == 4 * 2 * _Q.n
    assert leaf.memory_delta.workspace_peak_bytes == 4 * 128 * 256 * 20 * 4
    assert leaf.total_work.fixpipe_bytes == 4 * 2 * _Q.n
    assert leaf.total_work.mte3_bytes == 2 * 2 * _Q.n
    assert _stage(leaf, "handoff_to_aiv").latency_ms == pytest.approx(
        4 * resolve_hardware_env(_A3).primitive_band("P13_crosscore_sync", "mode2_paired_ns").value / 1e6
    )
    assert len(_units(_run(_A3, _Q, (32, 33)), "aic")) == 20
    assert len(_units(_run(_A3, replace(_Q, layout_b="ND"), (1, 1)), "aic")) == 20


def test_a5_mix_streams_int32_to_ub_and_publishes_once() -> None:
    leaf = _run(_A5, _Q, (8,))
    assert _stage(leaf, "fixpipe_to_ub").work.fixpipe_bytes == 8 * _Q.n * 4
    assert len(_units(leaf, "aiv")) == 2 * len(_units(leaf, "aic"))
    assert leaf.total_work.hbm_write_bytes == 8 * _Q.n * 2
    assert leaf.total_work.total_aiv_ops == 8 * _Q.n * 4
    assert not leaf.memory_delta.workspace_peak_bytes


def test_a5_gate_up_share_owner_without_losing_a_product() -> None:
    rows = (16, 16)
    cgmct = _run(_A5, _Q, rows, _FUSED)
    tensor = _run(_A5, _Q, rows, _FUSED, ("TensorApiV3",))
    assert len(_units(cgmct, "aic")) == 16
    assert len(_units(tensor, "aic")) == 32
    for leaf in (cgmct, tensor):
        assert leaf.total_work.total_aic_flops == 2 * sum(rows) * _Q.k * _Q.n
    mx = _run(_A5, _MX, rows, _FUSED)
    size = sum(rows) * (_Q.n // 2) * 4
    assert cgmct.memory_delta.workspace_peak_bytes == size
    assert _stage(cgmct, "store_swiglu").hbm_accesses[0].logical_bytes == size
    assert _stage(cgmct, "reload_swiglu").hbm_accesses[0].logical_bytes == size
    assert _stage(cgmct, "row_reduce_ready").latency_ms > 0
    assert not mx.memory_delta.workspace_peak_bytes


def test_a5_mx_tail_splits_respect_empty_trailing_expert_and_mx_bank() -> None:
    spec = replace(_MX, dtype_b=DTypeCode.FP4_E2M1)
    split = _run(_A5, spec, (1,))
    unsplit = _run(_A5, spec, (1, 0))
    aligned = _run(_A5, spec, (1,), expansion=("Aligned",))
    assert len(_units(split, "aic")) == 32
    assert len(_units(unsplit, "aic")) == 16
    assert len(_units(aligned, "aiv")) == len(_units(split, "aiv")) // 2
    for leaf in (split, unsplit, aligned):
        assert sum(t.amount for t in leaf.total_work.extended if t.pipe == "ub_write_bytes") == spec.n * spec.k
        assert 0 < leaf.total_work.total_aiv_ops < spec.n * spec.k
        assert leaf.memory_delta.l0b_peak_bytes == 2 * 256 * 128
        assert leaf.total_work.total_aic_flops == 2 * 16 * spec.k * spec.n
    # V310 HandleMxA8W4Scale gathers valid pairs into UB and publishes a
    # 4096-K scale window. BasicApiV1 reserves one full FP32 L0C bank.
    lookup_bytes = resolve_hardware_env(_A5).microarch.value.aiv_count * 128 * 2
    for leaf, groups, tiles in ((split, 1, 32), (unsplit, 2, 16)):
        assert sum(t.amount for t in leaf.total_work.extended if t.pipe == TransferPipe.MTE3_UB_L1.value) == spec.n * (spec.k + 4096 // 32)
        assert leaf.total_work.mte2_aiv_bytes == spec.n * (spec.k // 2 + spec.k // 32) + lookup_bytes
        assert leaf.total_work.mte2_aic_bytes == groups * 8 + tiles * (spec.k + spec.k // 32)
        assert leaf.memory_delta.l0c_peak_bytes == 256 * 256 * 4
    assert sum(t.amount for t in aligned.total_work.extended if t.pipe == TransferPipe.MTE3_UB_L1.value) == spec.n * spec.k
    assert aligned.total_work.mte2_aiv_bytes == spec.n * spec.k // 2
    assert aligned.total_work.mte2_aic_bytes >= spec.n * spec.k // 32
    assert aligned.memory_delta.l0c_peak_bytes == 2 * 16 * 256 * 4


def test_a3_msd_splits_activation_but_s8s4_expands_the_full_bank() -> None:
    spec = replace(_Q, dtype_b=DTypeCode.INT4)
    rows = (32, 0)
    msd = _run(_A3, spec, rows, _FUSED)
    assert dict(msd.total_work.aic_flops)["int4"] == 2 * 64 * spec.k * spec.n
    assert msd.total_work.fixpipe_bytes == 4 * 32 * spec.n
    assert msd.memory_delta.workspace_peak_bytes == 32 * (spec.k + 4 * spec.n)
    assert _stage(msd, "split_ready").latency_ms == _stage(msd, "accumulator_ready").latency_ms > 0
    for sku in (_A3, _A5):
        expanded = _run(sku, spec, rows)
        unpack = _stage(expanded, "unpack_bank")
        assert [access.logical_bytes for access in unpack.hbm_accesses] == [spec.k * spec.n, 2 * spec.k * spec.n]
        assert _stage(expanded, "bank_ready").latency_ms > 0


def test_a3_v1_serial_threshold_and_v2_strip_overlap() -> None:
    limit = 64 * 1024**2 // (2 * 4 * _Q.n)
    small = _run(_A3, _Q, (2 * limit,), _V1)
    split = _run(_A3, _Q, (2 * limit + 1,), _V1)
    v2 = _run(_A3, _Q, (256,), _FUSED)
    assert [s.stage_id for s in small.stages if s.work.total_aic_flops] == ["cube"]
    assert len([s for s in split.stages if s.work.total_aic_flops]) == 3
    assert len([s for s in v2.stages if s.work.total_aic_flops]) == 2
    assert any(e.src_stage == "cube" and e.dst_stage == "cube_1" for e in v2.sync_edges)


def test_a3_dequant_pack_before_core_assignment_and_cut_group() -> None:
    spec = replace(_Q, dtype_a=DTypeCode.INT32)
    for rows, expected in [((12,), 3), ((512,), 36), ((8,) * 32, 40)]:
        leaf = _run(_A3, spec, rows, _DQ)
        assert len(_units(leaf, "aiv")) == expected
        assert not leaf.total_work.total_aic_flops
        assert _stage(leaf, "swiglu_quant").latency_ms > 0


@pytest.mark.parametrize("dtype", [DTypeCode.INT32, DTypeCode.BF16, DTypeCode.FP16])
def test_a5_dequant_not_full_consumes_fp32_workspace_once_per_direction(dtype: DTypeCode) -> None:
    for width in (5120, 5128):
        spec = replace(_Q, dtype_a=dtype, n=2 * width, mx_quant=Slot.of(
            MxQuantEpilogueParams(epilogue_quant_dtype=DTypeCode.FP8_E4M3)))
        leaf = _run(_A5, spec, (4,), _DQ)
        assert leaf.memory_delta.workspace_peak_bytes == (4 * width * 4 if width > 5120 else 0)
        assert sum(a.logical_bytes for stage in leaf.stages if stage.stage_id in {"store_swiglu", "reload_swiglu"}
                   for a in stage.hbm_accesses) == (8 * width * 4 if width > 5120 else 0)


def test_concurrent_banks_evict_weights_but_single_strip_bypasses_them() -> None:
    spec = replace(_Q, n=256, k=65536)
    one = _run(_A3, spec, (256,))
    many = _run(_A3, spec, (256,) * 32)
    assert _stage(one, "load").hbm_accesses[1].hit_bytes > 0
    assert _stage(many, "load").hbm_accesses[1].hit_bytes == 0
    decode = _run(_A3, _Q, (1, 1))
    a, b = _stage(decode, "load").hbm_accesses[:2]
    assert b.l2_bypass and b.hit_bytes == 0
    assert a.hit_bytes > 0


def test_mx_scales_do_not_activate_the_full_bank_without_a_histogram() -> None:
    from mindie_agent.sim.ir.leaf_linkage import ScalePlane, TensorPortContract
    from mindie_agent.sim.prediction.operators.grouped_moe.leaf import _groups

    e, n, k = 64, 512, 512
    bank = (e, n, k)
    scale = ScalePlane("e8m0_block1x32", DTypeCode.FP8_E8M0, "", (e, n, 8, 2), e * n * 16, 32)
    weight = TensorPortContract("weight", "ND", DTypeCode.FP8_E4M3, bank, bank, e * n * k, e * n * k, scale)
    group = GroupedMatrixParams(group_list_type="none", routing_valid_tokens=8)
    spec = replace(_MX, n=n, k=k, m=8, grouped=Slot.of(group))
    abi = ResolvedAbiCapability("grouped_gemm", symbols.GroupedMatmulV5, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT)
    op = PhysicalKernelOp((0, 0, 0, "gmm"), ("gmm",), "grouped_moe", abi, (), (), spec, 0, EMPTY_SLOT, 0,
                          "eager", (), (), input_ports=(weight,))
    rows, minimum = _groups(op, spec, group)
    harmonic = sum(1 / rank for rank in range(1, e + 1))
    expected = sum(1 - (1 - 1 / (rank * harmonic)) ** 8 for rank in range(1, e + 1))
    assert sum(r > 0 for r in rows) == round(expected)
    assert minimum == 1 and sum(rows) == 8 and len(rows) == e

    from mindie_agent.sim.ir.physical_plan import invocation_tensor_scale_demand

    demand = invocation_tensor_scale_demand(spec, weight, box=(), full_shape=()).value
    assert demand.required_physical_scale_bytes == round(expected) * n * (k // 32)
    leaf = GROUPED_MOE_DESCRIPTOR.kernel.build_program(op, resolve_hardware_env(_A5))
    assert sum(repeats * access.logical_bytes for stage, repeats in leaf.stage_runs() for access in stage.hbm_accesses
               if access.operand_port.present and access.operand_port.value.value == "scale_b") == (
        round(expected) * n * (k // 32)
    )


def test_grouped_fp8_reads_k_block_activation_scales_and_active_weight_banks_separately() -> None:
    from mindie_agent.sim.ir.leaf_linkage import ScalePlane, TensorPortContract

    m, n, k, banks = 7, 256, 2048, 4
    f8, f32 = DTypeCode.FP8_E4M3, DTypeCode.FP32
    a = (m, k)
    b = (banks, n, k)
    x = (m, k // 128)
    a_bytes = m * (k // 128) * 4
    w_bytes = (n // 128) * (k // 128) * 4
    scales = TensorPortContract("activation_scales", "ND", f32, x, x, a_bytes, a_bytes)
    payload = TensorPortContract("payload", "ND", f8, a, a, m * k, m * k,
        ScalePlane("per_token_fp32", f32, "", x, a_bytes, 128))
    weight = TensorPortContract("weight", "ND", f8, b, b, banks * n * k, banks * n * k,
        ScalePlane("per_channel_fp32", f32, "block2d", (banks, n // 128, k // 128), banks * w_bytes, 128))
    spec = replace(_Q, n=n, k=k, m=m, dtype_a=f8, dtype_b=f8, compute_dtype=f8,
                   grouped=Slot.of(GroupedMatrixParams(group_rows=(0, 2, 5, 0))))
    abi = ResolvedAbiCapability("grouped_gemm", symbols.GroupedMatmulV5, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT)
    op = PhysicalKernelOp((0, 0, 0, "gmm"), ("gmm",), "grouped_moe", abi, (), (), spec, 0, EMPTY_SLOT, 0,
                          "eager", (), (), input_ports=(payload, scales, weight))
    leaf = GROUPED_MOE_DESCRIPTOR.kernel.build_program(op, resolve_hardware_env(_A5))
    accesses: Counter[str] = Counter()
    for stage in leaf.stages:
        if stage.stage_id == "load" or stage.stage_id.startswith("load_"):
            for access in stage.hbm_accesses:
                name = access.operand_port.value.value
                accesses[name] += access.logical_bytes
    assert accesses == {"payload": m * k, "activation_scales": a_bytes, "weight": 2 * n * k, "scale_b": 2 * w_bytes}

    from mindie_agent.sim.hub.evaluator import _claim_grouped_input_scales
    from mindie_agent.sim.ir.bindings import ModelingError

    used: Counter[str] = Counter()
    reads = Counter({("read", name): size for name, size in accesses.items()})
    claim = _claim_grouped_input_scales
    assert claim(op.occurrence_key, payload, a_bytes, a_bytes, reads, used) == a_bytes
    assert claim(op.occurrence_key, weight, 2 * w_bytes, weight.scale_bytes, reads, used) == 2 * w_bytes
    # An identical dtype, a second claim on an expert bank, and a write
    # to the same address must never cover a missing scale read.
    with pytest.raises(ModelingError, match="insufficient_leaf_scale_traffic"):
        claim(op.occurrence_key, weight, w_bytes, weight.scale_bytes, reads, used)
    for port, name, required in [(payload, "activation_scales", a_bytes), (weight, "scale_b", 2 * w_bytes)]:
        incomplete = {**reads, ("read", name): required - 1, ("write", name): required}
        with pytest.raises(ModelingError, match="insufficient_leaf_scale_traffic"):
            claim(op.occurrence_key, port, required, port.scale_bytes, Counter(incomplete), Counter())
