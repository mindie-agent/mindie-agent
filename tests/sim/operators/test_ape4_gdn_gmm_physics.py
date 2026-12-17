# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""AIV state lifetimes, masked WY tiles and expert-local Cube service."""

from __future__ import annotations

from dataclasses import replace
from math import ceil, prod

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir import ResolvedAbiCapability, ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import DTypeCode, PortName
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    SpeculativeStepContract,
    StreamOverlapContract,
    TensorPortContract,
)
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram, LeafStageSpec
from mindie_agent.sim.ir.leaf_specs import (
    CausalConvParams,
    GdnParams,
    GroupedMatrixParams,
    KdaParams,
    LeafKernelSpec,
    MatrixKernelSpec,
    MoeRoutingKernelSpec,
    MxQuantEpilogueParams,
    RecoverSsmParams,
    RecurrentKernelSpec,
    VectorNormKernelSpec,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import OpPortContract
from mindie_agent.sim.ir.op_domain_contracts import MoeTransportGeometry, TensorGeometry
from mindie_agent.sim.ir.op_enums import DeviceArch, TransferPipe, parse_kernel_family
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalPort
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.causal_conv import CAUSAL_CONV_DESCRIPTOR
from mindie_agent.sim.prediction.operators.grouped_moe import GROUPED_MOE_DESCRIPTOR
from mindie_agent.sim.prediction.operators.kda import KDA_DESCRIPTOR
from mindie_agent.sim.prediction.operators.linear_attention import LINEAR_ATTENTION_DESCRIPTOR
from mindie_agent.sim.prediction.operators.moe_routing import MOE_ROUTING_DESCRIPTOR
from mindie_agent.sim.prediction.operators.moe_transport.leaf import _resolve_dispatch_quant_inputs
from mindie_agent.sim.prediction.operators.recurrent import RECURRENT_DESCRIPTOR
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from tests.profiler.live_npu_bench_support import require_live_npu, visible_live_phy_ids
from tests.sim._support.modes import ObservedPort, ObservedStage, live_npu_enabled

_A3 = "Ascend910_9362"
_A3_48 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"
_NATIVE = symbols.RecurrentGatedDeltaRule
_V2 = symbols.RecurrentGatedDeltaRuleV2
_WY = "recompute_w_u_fwd_kernel"
_SCAN = "chunk_gated_delta_rule_fwd_kernel_h_blockdim64"
_OUT = "chunk_fwd_kernel_o"
_MTP = SpeculativeStepContract("mtp", "target_verify", 3, 4, 3, 3, 1)


def _port(name: str, shape: tuple[int, ...], dtype: DTypeCode, *, capacity: int = 0) -> TensorPortContract:
    physical = (capacity, *shape[1:]) if capacity else shape
    return TensorPortContract(name, "ND", dtype, shape, physical, int(prod(shape) * dtype_bytes(dtype)),
                              int(prod(physical) * dtype_bytes(dtype)))


def _program(
    hw: ResolvedHardwareEnv, descriptor: LeafKernelDescriptor, spec: LeafKernelSpec, implementation: str,
    symbol: str, *, launch: symbols.AbiLaunchPath = "aclnn", ports: tuple[TensorPortContract, ...] = (),
    aiv: tuple[int, ...] = (), aic: tuple[int, ...] = (), outputs: tuple[TensorPortContract, ...] = (),
    expansion: tuple[str, ...] = (),
) -> LeafExecutionProgram:
    binding = ResolvedAbiCapability(implementation, symbol, True, EMPTY_SLOT, launch, "caller", EMPTY_SLOT,
                                    device_kernel_expansion=expansion)
    stream = StreamOverlapContract(0, "compute_main", aiv_core_partition=aiv, aic_core_partition=aic)
    op = PhysicalKernelOp(
        (0, 0, 0, implementation), (implementation,), parse_kernel_family(descriptor.family_name), binding,
        (), (), spec, 0, EMPTY_SLOT, 0, "aclgraph_full", (), (), input_ports=ports, output_ports=outputs,
        stream_overlap=Slot.of(stream),
    )
    program = descriptor.kernel.build_program(op, hw)
    assert lower_leaf_program(program, hw, include_dispatch=False).source is program
    return program


def _matching(program: LeafExecutionProgram, suffix: str) -> list[LeafStageSpec]:
    return [s for s, n in program.stage_runs() if s.stage_id.endswith(suffix) for _ in range(n)]


def _cap(stage: LeafStageSpec, pipe: str) -> float:
    return next(c.max_rate for c in stage.caps if c.pipe_name == pipe)


@pytest.mark.tier0
@pytest.mark.parametrize("sku", (_A3, _A3_48, _A5))
@pytest.mark.parametrize("descriptor", (LINEAR_ATTENTION_DESCRIPTOR, RECURRENT_DESCRIPTOR), ids=("linear", "recurrent"))
def test_serial_gdn_state_precision_and_discrete_head_waves(sku: str, descriptor: LeafKernelDescriptor) -> None:
    hw = resolve_hardware_env(sku)
    cores = hw.microarch.value.aiv_count
    heads, batch, steps, dim = 16, 9, 4, 128
    tasks = heads * batch
    spec = RecurrentKernelSpec(
        lengths=(steps,) * batch, gdn=Slot.of(GdnParams(4, 4, heads, dim, dim)), speculative=Slot.of(_MTP),
        fused_qk_l2norm_ops=batch * steps * 2 * 4 * dim * 5, fused_gdn_gate_ops=batch * steps * heads * 18,
    )
    linear = descriptor is LINEAR_ATTENTION_DESCRIPTOR
    impl = "ascend_gdn_decode" if linear else _NATIVE
    for dtype, item in ((DTypeCode.FP32, 4), (DTypeCode.BF16, 2)):
        program = _program(hw, descriptor, replace(spec, state_dtype=dtype), impl, _NATIVE)
        reads = _matching(program, "load_state_tile" if linear else ".state_load")
        writes = _matching(program, ".checkpoint" if linear else ".state_store")
        assert sum(s.work.hbm_read_bytes for s in reads) == tasks * dim**2 * item
        assert sum(s.work.hbm_write_bytes for s in writes) == tasks * steps * dim**2 * item
        assert all(_cap(s, "hbm_w") > 0 for s in writes)
        assert all(_cap(s, "hbm_r") > 0 for s in reads)
        assert len(_matching(program, "load_head_inputs" if linear else ".qkv_load")) == ceil(tasks / cores)
        casts = tasks * dim**2 * (steps + 1) if item == 2 else 0
        assert program.total_work.total_aiv_ops == spec.gdn_decode_work() + casts
        assert program.total_work.total_aic_flops == 0
        assert 0 < program.memory_delta.ub_peak_bytes <= hw.microarch.value.ub_bytes


@pytest.mark.tier0
@pytest.mark.parametrize(("sku", "owners"), ((_A3, (4, 2)), (_A5, (3, 2, 1))))
def test_gdn_ragged_assignment_follows_whole_head_token_load(sku: str, owners: tuple[int, ...]) -> None:
    spec = RecurrentKernelSpec(lengths=(1, 4, 1), gdn=Slot.of(GdnParams(1, 1, 2, 128, 128)))
    program = _program(resolve_hardware_env(sku), LINEAR_ATTENTION_DESCRIPTOR, spec, "ascend_gdn_decode",
                       _NATIVE, aiv=(2, 4, 6, 8, 10, 12))
    inputs = _matching(program, "load_head_inputs")
    assert tuple(len(stage.placement[0].units) for stage in inputs) == owners
    assert sum(s.work.hbm_read_bytes for s in _matching(program, "load_state_tile")) == 6 * 128**2 * 4
    assert sum(s.work.hbm_write_bytes for s in _matching(program, ".checkpoint")) == 12 * 128**2 * 4
    assert program.total_work.total_aiv_ops == spec.gdn_decode_work()


@pytest.mark.tier0
@pytest.mark.parametrize("sku", (_A3_48, _A5))
def test_fla_padding_slots_gate_ports_and_live_state_not_pool_capacity(sku: str) -> None:
    hw = resolve_hardware_env(sku)
    spec = RecurrentKernelSpec(
        lengths=(1, 2, 5), gdn_launch_lengths=(0, 1, 2, 0, 5), cache_indices=(Slot.of(5), Slot.of(-1), Slot.of(3)),
        gdn=Slot.of(GdnParams(2, 2, 4, 128, 128)),
    )
    ports = (
        _port("g", (8, 4), DTypeCode.BF16), _port("beta", (8, 4), DTypeCode.BF16),
        _port("state", (6, 4, 128, 128), DTypeCode.FP32, capacity=1024),
        _port("actual_seq_lengths", (6,), DTypeCode.INT32, capacity=512),
        _port("ssm_state_indices", (8,), DTypeCode.INT32, capacity=512),
    )
    program = _program(hw, LINEAR_ATTENTION_DESCRIPTOR, spec, "ascend_gdn_decode", _V2, ports=ports, launch="fla_npu")
    assert _matching(program, "load_state_indices")[0].work.hbm_read_bytes == (6 + 8) * 4
    assert sum(s.work.hbm_read_bytes for s in _matching(program, "load_head_inputs")) == 6 * 4 * (3 * 128 + 2) * 2
    assert sum(s.work.hbm_read_bytes for s in _matching(program, "load_state_tile")) == 2 * 4 * 128**2 * 4
    assert sum(s.work.hbm_write_bytes for s in _matching(program, ".checkpoint")) == 6 * 4 * 128**2 * 4
    bad = replace(spec, gdn_launch_lengths=(1, 2, 4))
    with pytest.raises(ValueError, match="fla_gdn_invalid_recurrent_geometry"):
        _program(hw, LINEAR_ATTENTION_DESCRIPTOR, bad, "ascend_gdn_decode", _V2, launch="fla_npu")
    with pytest.raises(ValueError, match="gdn_decode_duplicate_operand:g"):
        _program(hw, LINEAR_ATTENTION_DESCRIPTOR, spec, "ascend_gdn_decode", _V2, launch="fla_npu",
                 ports=(*ports, _port("gate", (8, 4), DTypeCode.FP32)))


@pytest.mark.tier0
@pytest.mark.parametrize("descriptor", (LINEAR_ATTENTION_DESCRIPTOR, RECURRENT_DESCRIPTOR), ids=("linear", "recurrent"))
def test_recover_ssm_writes_only_fp32_correction_key_and_decay(descriptor: LeafKernelDescriptor) -> None:
    hw = resolve_hardware_env(_A5)
    heads = 8
    spec = RecurrentKernelSpec(
        variant="recover_ssm_verify", lengths=(4, 2), gdn=Slot.of(GdnParams(4, 4, heads, 128, 128)),
        speculative=Slot.of(replace(_MTP, recover_ssm_enabled=True)),
        recover_ssm=Slot.of(RecoverSsmParams(32, record_bytes_per_token=heads * 128**2)),
    )
    impl = "ascend_gdn_decode" if descriptor is LINEAR_ATTENTION_DESCRIPTOR else "gdn_recoverssm_verify"
    for state, item in ((DTypeCode.BF16, 2), (DTypeCode.FP32, 4)):
        program = _program(hw, descriptor, replace(spec, state_dtype=state), impl, "_gdn_recoverssm_verify_kernel",
                           launch="triton")
        assert _matching(program, "load_state_tile")[0].work.hbm_read_bytes == 2 * heads * 128**2 * item
        assert program.total_work.hbm_write_bytes == 6 * heads * (128 * 2 + (128 + 128 + 1) * 4)
        assert not _matching(program, ".checkpoint")
        assert program.total_work.total_aic_flops == 0
        assert len(_matching(program, "verify_records")[0].placement[0].units) == 2 * heads * 2

    # A padded row keeps its place in the launch grid but never dereferences
    # the page table. Bind the ABI pointer names and physical index widths.
    padded = replace(spec, lengths=(0, 2))
    ports = (_port("state_ptr", (2, heads, 128, 128), DTypeCode.BF16),
             _port("a_ptr", (2, heads), DTypeCode.FP32),
             _port("b_ptr", (2, heads), DTypeCode.BF16),
             _port("query_start_loc_ptr", (3,), DTypeCode.INT64),
             _port("state_indices_ptr", (2,), DTypeCode.INT64))
    program = _program(hw, descriptor, padded, impl, "_gdn_recoverssm_verify_kernel", launch="triton", ports=ports)
    assert _matching(program, "verify_records")[0].placement[0].units == tuple(range(16, 32))
    assert _matching(program, "load_state_tile")[0].work.hbm_read_bytes == heads * 128**2 * 2
    assert _matching(program, "verify_inputs")[0].work.hbm_read_bytes == (
        2 * heads * 2 * (2 * 128 * 2 + 4 + 2) + 2 * heads * 128 * 2 + heads * 2 * 8 + (3 + 1) * 8
    )


@pytest.mark.tier0
def test_gdn_replay_only_loads_accepted_rows_and_publishes_one_state_per_layer() -> None:
    hw = resolve_hardware_env(_A5)
    recover = RecoverSsmParams(8, num_layers=2, record_bytes_per_token=1048576, accepted_lengths=Slot.of((0, 2)))
    spec = RecurrentKernelSpec(
        variant="recover_ssm_commit", lengths=(4, 4), gdn=Slot.of(GdnParams(2, 2, 4, 128, 128)),
        speculative=Slot.of(replace(_MTP, step_role="cache_commit", recover_ssm_enabled=True)),
        recover_ssm=Slot.of(recover),
    )
    program = _program(hw, RECURRENT_DESCRIPTOR, spec, "gdn_recoverssm_commit", "_commit_gdn_state_kernel",
                       launch="triton")
    states = 2 * 4 * 128**2 * 4
    assert sum(s.work.hbm_read_bytes for s in _matching(program, ".state_load")) == states
    records = 2 * 2 * 4 * (128 + 128 + 1) * 4
    repeated = 2 * 2 * 4 * (128 + 1) * 4
    assert program.total_work.hbm_read_bytes == states + records + (2 + 2) * 4 + 2 * 4 * 8
    assert program.total_work.l2_bytes == program.memory_delta.l2_hit_bytes == repeated
    assert program.total_work.mte2_aiv_bytes == program.total_work.hbm_read_bytes + repeated
    assert _matching(program, ".compose")[0].placement[0].units == tuple(range(8, 16))
    assert program.memory_delta.ub_peak_bytes == 2 * 2 * 128 * 4 * (64 + 2)
    assert sum(s.work.hbm_write_bytes for s in _matching(program, ".checkpoint")) == states
    assert program.total_work.hbm_write_bytes == states


@pytest.mark.tier0
@pytest.mark.parametrize(("sku", "group", "bv"), ((_A3, 1, 32), (_A5, 2, 32)))
def test_gdn_replay_boundary_ub_and_index_only_rejection(sku: str, group: int, bv: int) -> None:
    hw = resolve_hardware_env(sku)
    params = RecoverSsmParams(2, num_layers=2, align_mode="mrv2_aligned")
    step = replace(_MTP, step_role="cache_commit", recover_ssm_enabled=True)
    spec = RecurrentKernelSpec(
        variant="recover_ssm_commit", lengths=(4, 4), gdn=Slot.of(GdnParams(2, 2, 4, 128, 128)),
        speculative=Slot.of(step),
    )

    def replay(accepted: tuple[int, ...]) -> LeafExecutionProgram:
        recover = replace(params, accepted_lengths=Slot.of(accepted))
        return _program(hw, RECURRENT_DESCRIPTOR, replace(spec, recover_ssm=Slot.of(recover)),
                        "gdn_recoverssm_commit", "_commit_gdn_state_kernel", launch="triton",
                        ports=(_port("state_ref", (8, 4, 128, 128), DTypeCode.BF16),), aiv=(1, 2, 3))

    empty = replay((0, 0))
    assert empty.total_work.total_hbm_bytes == 2 * 4
    assert empty.total_work.total_aiv_ops == empty.memory_delta.ub_peak_bytes == 0
    program = replay((1, 4))
    assert program.memory_delta.ub_peak_bytes == 6 * group * 128 * 4 * (bv + 2)
    assert program.total_work.hbm_write_bytes == 2 * 2 * 4 * 128**2 * 2
    assert _matching(program, "commit_plan")[0].work.hbm_read_bytes == 2 * 5 * 4 + 2 * 4 * 8
    tiles = 2 * 4 * (128 // bv)
    assert program.total_work.total_aiv_ops == tiles * (5 * 2 * 128 * (bv + 1) + 2 * 4 * 128 * bv)
    for invalid in ((-1, 1), (1, 5), (0, 0, 1)):
        with pytest.raises(ValueError, match="recover_ssm_commit_exceeds_record_capacity"):
            replay(invalid)


@pytest.mark.tier0
def test_wy_masked_rows_and_issued_cube_tiles_have_different_extents() -> None:
    hw = resolve_hardware_env(_A3_48)
    heads, dim, bt = 4, 128, 64
    seed = RecurrentKernelSpec(variant="gdn_prefill_chunk64", state_dtype=DTypeCode.BF16,
                               gdn=Slot.of(GdnParams(2, 2, heads, dim, dim)))
    for rows in (1, 63, 64, 65, 129):
        spec = replace(seed, lengths=(rows,))
        chunks = ceil(rows / bt)
        wy, scan, out = (_program(hw, LINEAR_ATTENTION_DESCRIPTOR, spec, name, name, launch="triton", aic=(0, 1))
                         for name in (_WY, _SCAN, _OUT))
        assert wy.total_work.total_aic_flops == 2 * chunks * heads * bt**2 * (dim + dim)
        assert wy.total_work.hbm_read_bytes == rows * heads * ((bt + 2 * dim) * 2 + 6)
        assert wy.total_work.total_aiv_ops > 0
        assert _cap(wy.stages[0], "aic") == pytest.approx(chunks / ceil(chunks / 2) / hw.microarch.value.aic_count)
        assert scan.total_work.total_aic_flops == 4 * chunks * bt * heads * dim**2
        assert scan.total_work.hbm_write_bytes == heads * ((2 * chunks + 4) * dim**2 + rows * dim * 2)
        assert out.total_work.total_aic_flops == 2 * chunks * heads * bt * (dim**2 + bt * (dim + dim))
        assert out.total_work.hbm_read_bytes == heads * (chunks * dim**2 * 2 + rows * (3 * dim * 2 + 4))
        assert out.total_work.hbm_write_bytes == rows * heads * dim * 2


@pytest.mark.tier0
def test_wy_two_value_programs_reload_qk_and_gate_but_partition_h() -> None:
    hw = resolve_hardware_env(_A5)
    spec = RecurrentKernelSpec(variant="gdn_prefill_chunk64", lengths=(1, 65),
                               gdn=Slot.of(GdnParams(1, 1, 2, 128, 256)))
    out = _program(hw, LINEAR_ATTENTION_DESCRIPTOR, spec, _OUT, _OUT, launch="triton")
    recurrent = _program(hw, RECURRENT_DESCRIPTOR, spec, "gdn_recurrent_output", "gdn_recurrent_output", launch="triton")
    assert out.total_work.hbm_read_bytes == 2 * (3 * 128 * 256 * 2 + 66 * ((4 * 128 + 256) * 2 + 2 * 4))
    assert out.total_work.total_aic_flops == 2 * 2 * 3 * 64 * (128 * 256 + 64 * (2 * 128 + 256))
    assert out.total_work.hbm_read_bytes == recurrent.total_work.hbm_read_bytes
    assert out.total_work.total_aic_flops == recurrent.total_work.total_aic_flops
    assert _cap(out.stages[0], "aic") == pytest.approx(6 / hw.microarch.value.aic_count)


@pytest.mark.tier0
def test_kda_indexed_verification_and_dense_final_state_are_distinct() -> None:
    hw = resolve_hardware_env(_A5)
    p = KdaParams(8, 4, 128, 128, state_v_first=True, has_a_log=True, has_dt_bias=True, gate_dtype=DTypeCode.BF16)
    spec = RecurrentKernelSpec(variant="kda_recurrent_decode", lengths=(4, 2), kda=Slot.of(p))
    for variant, count in ((spec, 2), (replace(spec, speculative=Slot.of(_MTP)), 6),
                           (replace(spec, cache_indices=(Slot.of(2), Slot.of(11))), 6)):
        program = _program(hw, KDA_DESCRIPTOR, variant, "kda_recurrent_raw_beta", "aclnnRecurrentKda")
        writes = _matching(program, ".checkpoint")
        assert sum(a.logical_bytes for s in writes for a in s.hbm_accesses) == count * 8 * 128**2 * 4
        assert all(0 < _cap(s, "hbm_w") <= hw.microarch.value.hbm_write_gbps * 1e6 / 4 for s in writes)


@pytest.mark.tier0
@pytest.mark.parametrize("sku", (_A3, _A5))
def test_conv_shifted_window_masked_slots_and_channel_owners(sku: str) -> None:
    hw = resolve_hardware_env(sku)
    channels = 8192
    spec = RecurrentKernelSpec(
        variant="causal_conv_update", lengths=(1, 4, 3), state_dtype=DTypeCode.BF16, speculative=Slot.of(_MTP),
        cache_indices=(Slot.of(2), Slot.of(10), Slot.of(-1)),
        causal_conv=Slot.of(CausalConvParams(channels, 4, state_history_slots=5, rolling_update=True)),
    )
    program = _program(hw, CAUSAL_CONV_DESCRIPTOR, spec, "causal_conv1d_update", symbols.CausalConv1d)
    write, = _matching(program, "state_writeback")
    row = channels * 2
    assert sum(a.logical_bytes for a in write.hbm_accesses) == (3 + 5) * row
    assert 0 < program.memory_delta.ub_peak_bytes <= hw.microarch.value.ub_bytes
    assert bool(_matching(program, "state_reload")) == (sku == _A3)
    owners = len(write.placement[0].units)
    # The FP32 bias plane takes an 8192-channel row beyond A5 UB. The
    # first CUTBSD choice reaching 80% occupancy is 32 stripes of 256.
    assert owners == (32 if sku == _A3 else 2 * 32)
    stripe = row // (owners // 2)
    p01 = hw.primitive_band("P01_datacopy", "hbm_write_bytes_per_s").value
    rate = min(p01, hw.gather_cold_bw(stripe, scatter=True).value_or(p01))
    assert _cap(write, "hbm_w") == pytest.approx(rate * owners / (1000 * hw.microarch.value.aiv_count))


@pytest.mark.tier0
def test_conv_transposed_state_uses_history_axis_and_rounds_each_row() -> None:
    hw = resolve_hardware_env(_A5)
    vec = VectorNormKernelSpec(rows=2, width=192, input_dtype=DTypeCode.BF16, output_dtype=DTypeCode.BF16)
    for shape in ((2, 192, 3), (2, 3, 192)):
        program = _program(hw, CAUSAL_CONV_DESCRIPTOR, vec, symbols.CausalConv1d, symbols.CausalConv1d,
                           ports=(_port("x", (2, 192), DTypeCode.BF16), _port("conv_states", shape, DTypeCode.BF16)))
        write, = _matching(program, "state_writeback")
        assert sum(a.logical_bytes for a in write.hbm_accesses) == 2 * 3 * 192 * 2
        assert sum(a.dram_service_bytes for a in write.hbm_accesses) == 2 * 3 * 512


@pytest.mark.live_npu
@pytest.mark.case_timeout(85)
@pytest.mark.skipif(not live_npu_enabled(), reason="requires an assigned live NPU")
def test_live_gdn_packed_decode_writes_distinct_intermediate_slots() -> None:
    """Three token slots in two requests with a hole in the paged state cache."""
    visible_live_phy_ids()
    torch, torch_npu = require_live_npu()
    device = torch.device("npu", torch.npu.current_device())
    q = torch.zeros((3, 4, 128), dtype=torch.bfloat16, device=device)
    q[..., 0] = 1
    v = torch.tensor([2.0, 3.0, 6.0], dtype=q.dtype).reshape(3, 1, 1).expand(3, 8, 128).contiguous().to(device)
    for dtype in (torch.bfloat16, torch.float32):
        state = torch.zeros((4, 8, 128, 128), dtype=dtype, device=device)
        y = torch_npu.npu_recurrent_gated_delta_rule(
            q, q.clone(), v, state, beta=torch.full((3, 8), 0.5, dtype=q.dtype, device=device),
            g=torch.zeros((3, 8), dtype=torch.float32, device=device), scale=1.0,
            actual_seq_lengths=torch.tensor([2, 1], dtype=torch.int32, device=device),
            ssm_state_indices=torch.tensor([2, 1, 3], dtype=torch.int32, device=device),
            num_accepted_tokens=torch.ones(2, dtype=torch.int32, device=device),
        )
        torch.npu.synchronize()
        expected = torch.tensor([1.0, 2.0, 3.0]).reshape(3, 1, 1).expand(3, 8, 128)
        torch.testing.assert_close(y.float().cpu(), expected, rtol=0, atol=0)
        snapshots = torch.zeros(state.shape)
        snapshots[[2, 1, 3], :, :, 0] = expected
        torch.testing.assert_close(state.float().cpu(), snapshots, rtol=0, atol=0)


def _gmm(
    hw: ResolvedHardwareEnv, spec: MatrixKernelSpec, rows: tuple[int, ...], *,
    ports: tuple[TensorPortContract, ...] = (), aic: tuple[int, ...] = (), expansion: tuple[str, ...] = (),
) -> LeafExecutionProgram:
    matrix = replace(spec, m=sum(rows), variant="grouped_gemm", grouped=Slot.of(GroupedMatrixParams(group_rows=rows)))
    return _program(hw, GROUPED_MOE_DESCRIPTOR, matrix, "grouped_gemm", symbols.GroupedMatmulV4,
                    ports=ports, aic=aic, expansion=expansion)


def _port_bytes(program: LeafExecutionProgram, name: str) -> int:
    return sum(access.logical_bytes * count for stage, count in program.stage_runs() for access in stage.hbm_accesses
               if access.operand_port.present and access.operand_port.value.value == name)


def _stage_bytes(program: LeafExecutionProgram, stage_id: str, direction: str) -> int:
    return sum(
        count * access.logical_bytes for stage, count in program.stage_runs() if stage.stage_id == stage_id
        for access in stage.hbm_accesses if access.direction == direction
    )


@pytest.mark.tier0
@pytest.mark.parametrize("sku", (_A3, _A3_48, _A5))
def test_gmm_fractal_padding_and_one_more_expert_wave(sku: str) -> None:
    hw = resolve_hardware_env(sku)
    cores = hw.microarch.value.aic_count
    spec = MatrixKernelSpec(n=256, k=1024)
    one = _gmm(hw, spec, (1,) * cores)
    two = _gmm(hw, spec, (1,) * cores + (0, 1))
    part = _gmm(hw, spec, (1, 0, 1, 1), aic=(1, 3))
    for program, active in ((one, cores), (two, cores + 1), (part, 3)):
        assert program.total_work.total_aic_flops == 2 * active * 16 * spec.n * spec.k
        assert program.total_work.hbm_write_bytes == active * spec.n * 2
    first = sum(s.latency_ms for s in one.stages if s.work.total_aic_flops)
    assert first > 0
    for program in (two, part):
        assert sum(s.latency_ms for s in program.stages if s.work.total_aic_flops) == pytest.approx(2 * first)
    assert {i for s in part.stages for p in s.placement if p.pipe == TransferPipe.AIC.value for i in p.units} == {1, 3}


@pytest.mark.tier0
def test_p01_chip_saturation_does_not_bill_idle_tail_owners() -> None:
    hw = resolve_hardware_env(_A5)
    cores = hw.microarch.value.aic_count
    spec = MatrixKernelSpec(n=256, k=4096)
    banks = cores + cores // 2
    p = _gmm(hw, spec, (16,) * banks)
    loads = [s for s in p.stages if s.stage_id == ObservedStage.LOAD.value or s.stage_id.startswith("load_")]
    bank_bytes = (16 + spec.n) * spec.k * 2
    aggregate_ms = banks * bank_bytes * 1_000 / hw.cold_aic_hbm_bw(cores).value
    local_bps = min(hw.cold_aic_hbm_bw(1).value, hw.warm_aic_mte2_bw(cores).value / cores)
    assert _cap(loads[0], "hbm_r") == pytest.approx(hw.cold_aic_hbm_bw(cores).value / 1_000)
    assert sum(s.latency_ms for s in loads) == pytest.approx(2 * bank_bytes * 1_000 / local_bps)
    assert sum(s.latency_ms for s in loads) < aggregate_ms
    assert sum(a.miss_bytes for s in loads for a in s.hbm_accesses) == banks * bank_bytes
    # A private MTE1 port must service both tiles on the longest owner.
    feed = next(s for s in p.stages if s.stage_id == ObservedStage.OPERANDS_TO_L0.value)
    rates = dict(hw.rate_overlay.value.rates)
    directional = 2 * cores * spec.k * 2 * (16 / rates["mte1_l0a"] + spec.n / rates["mte1_l0b_transpose"])
    # Each of the two transfers also consumes the owner's share of the common MTE1 port.
    shared = 2 * bank_bytes * cores / hw.pipe_rate_contract("mte1").value.replay_rate
    service = max(directional, shared)
    assert p.total_work.mte1_bytes == banks * bank_bytes
    assert _cap(feed, "mte1") == pytest.approx(banks * bank_bytes / service / 1_000)
    # Host baseM/baseN stay fixed even when each expert consumes one fractal.
    assert p.memory_delta.l0c_peak_bytes == 256 * 256 * 4
    assert p.memory_delta.l1_peak_bytes == 2 * (256 + 256) * 256 * 2


@pytest.mark.tier0
def test_ragged_expert_queue_has_a_serial_interval_across_opposite_bottlenecks() -> None:
    hw = resolve_hardware_env(_A5)
    n, k = 256, 4096
    spec = MatrixKernelSpec(n=n, k=k, layout_b="NZ")
    p = _gmm(hw, spec, (1, 0, 256), aic=(3,))
    active = next(s for s in p.stages if s.stage_id == ObservedStage.EXPERT_QUEUE_READY.value)
    depth = sum(s.work.mte1_bytes > 0 for s in p.stages)
    rate = min(hw.cold_aic_hbm_bw(1).value, hw.warm_aic_mte2_bw(1).value)
    first = (1 + n) * k * 2 * 1_000 / rate
    last = 2 * 256 * n * k * hw.microarch.value.aic_count / (hw.native_cube_peak_tflops("bf16") * 1e9)
    assert depth > 1
    assert active.latency_ms == pytest.approx((first + last) * (depth - 1) / depth)
    assert p.total_work.total_aic_flops == 2 * (16 + 256) * n * k
    assert p.total_work.hbm_read_bytes == 3 * 8 + (257 + 2 * n) * k * 2
    for flat in ((1, 0, 1), (256, 0, 256)):
        uniform = _gmm(hw, spec, flat, aic=(3,))
        assert all(s.stage_id != active.stage_id for s in uniform.stages)


@pytest.mark.tier0
@pytest.mark.parametrize("dt", (DTypeCode.BF16, DTypeCode.MXFP8, DTypeCode.MXFP4))
def test_nd_queue_first_stripe_only_when_strided_and_cached(dt: DTypeCode) -> None:
    hw = resolve_hardware_env(_A5)
    spec = MatrixKernelSpec(n=256, k=4096, layout_b="ND", dtype_a=dt, dtype_b=dt, compute_dtype=dt)

    def load_ms(program: LeafExecutionProgram) -> float:
        return sum(s.latency_ms for s in program.stages if any(a.copy_pipe == TransferPipe.MTE2_AIC.value for a in s.hbm_accesses))

    nd = _gmm(hw, spec, (1,))
    bypass = _gmm(hw, replace(spec, l2_weight_cache_disable=True), (1,))
    nz = _gmm(hw, replace(spec, layout_b="NZ"), (1,))
    assert nd.total_work.hbm_read_bytes == bypass.total_work.hbm_read_bytes == nz.total_work.hbm_read_bytes
    assert load_ms(nd) > load_ms(bypass)
    assert load_ms(bypass) == pytest.approx(load_ms(nz))
    single = replace(spec, k=64)
    assert load_ms(_gmm(hw, single, (1,))) == pytest.approx(load_ms(_gmm(hw, replace(single, l2_weight_cache_disable=True), (1,))))


@pytest.mark.tier0
@pytest.mark.parametrize(("dtype", "width"), ((DTypeCode.BF16, 2), (DTypeCode.FP16, 4)))
def test_a3_per_channel_prepass_converts_empty_banks_but_reloads_only_live_scales(dtype: DTypeCode, width: int) -> None:
    hw = resolve_hardware_env(_A3)
    rows, n, k = (1, 0, 2, 0), 256, 512
    spec = MatrixKernelSpec(n=n, k=k, dtype_a=DTypeCode.INT8, dtype_b=DTypeCode.INT4,
                            compute_dtype=DTypeCode.INT8, activation_scale_format=DTypeCode.FP32,
                            weight_scale_format=DTypeCode.INT64, output_dtype=dtype)
    p = _gmm(hw, spec, rows)
    assert _port_bytes(p, "scale_b") == len(rows) * n * 8
    assert _stage_bytes(p, "unpack_channel_scales", "write") == len(rows) * n * width
    assert _stage_bytes(p, "fixpipe_to_gm", "write") == sum(rows) * n * 4
    assert _stage_bytes(p, "reload_partials", "read") == sum(rows) * (n * 4 + 4) + 2 * n * width
    assert p.memory_delta.ub_peak_bytes == 192 * 1024
    assert p.lineage.theoretical_bound.hbm_floor_us == pytest.approx(
        (sum(rows) * k + 2 * n * (k // 2 + 8)) / (hw.hbm_peak_gbps * 1_000)
    )


@pytest.mark.tier0
@pytest.mark.parametrize("element,compute,bits", (
    (DTypeCode.FP8_E4M3, DTypeCode.MXFP8, 8),
    (DTypeCode.FP4_E2M1, DTypeCode.MXFP4, 4),
))
def test_mx_pairs_and_last_k_fractal_cross_the_two_memory_levels(
    element: DTypeCode, compute: DTypeCode, bits: int,
) -> None:
    hw = resolve_hardware_env(_A5)
    spec = MatrixKernelSpec(n=256, k=96, layout_b="ND", dtype_a=element, dtype_b=element, compute_dtype=compute,
                            activation_scale_format=DTypeCode.FP8_E8M0, weight_scale_format=DTypeCode.FP8_E8M0)
    p = _gmm(hw, spec, (1, 0, 3, 0))
    rows, banks, n = 4, 2, spec.n
    paired = 2 * ceil(spec.k / 64)
    assert _port_bytes(p, "scale_a") == rows * paired
    assert _port_bytes(p, "scale_b") == banks * n * paired
    assert p.total_work.hbm_read_bytes == (rows + banks * n) * (spec.k * bits // 8 + paired) + 4 * 8
    assert p.total_work.mte1_bytes == banks * (16 + n) * (128 * bits // 8 + paired)
    assert sum(s.work.mte1_bytes for s in p.stages) == p.total_work.mte1_bytes
    assert p.total_work.total_aic_flops == 2 * banks * 16 * n * 128
    assert p.total_work.total_aiv_ops == 0  # Native MX uses the Cube scale path.
    assert p.memory_delta.l1_peak_bytes <= hw.microarch.value.l1_bytes
    assert p.memory_delta.l0c_peak_bytes <= hw.microarch.value.l0c_bytes


@pytest.mark.tier0
@pytest.mark.parametrize("dtype,bits,rows,ka,kb,slots", (
    (DTypeCode.MXFP8, 8, 2, 4096, 256, 3),
    (DTypeCode.MXFP4, 4, 2, 5120, 512, 3),
    (DTypeCode.MXFP8, 8, 32, 256, 256, 2),
    (DTypeCode.MXFP4, 4, 32, 512, 512, 2),
))
def test_mx_nd_independent_prefetch_depths_share_longer_scale_windows(
    dtype: DTypeCode, bits: int, rows: int, ka: int, kb: int, slots: int,
) -> None:
    hw = resolve_hardware_env(_A5)
    spec = MatrixKernelSpec(n=1536, k=5120, layout_b="ND", dtype_a=dtype, dtype_b=dtype, compute_dtype=dtype)
    p = _gmm(hw, spec, (rows,) * 8)
    # The host reserves M from X. The device masks M per expert. One
    # 64-KiB request per operand, capped by K, can cover different depths.
    m, n = 8 * rows, 256
    payload = (m * ka + n * kb) * bits // 8
    scales = (m + n) * (spec.k // 32)
    assert p.memory_delta.l1_peak_bytes == slots * payload + 2 * scales
    assert p.memory_delta.l0a_peak_bytes == 2 * m * 128
    assert p.memory_delta.l0b_peak_bytes == 2 * n * 128
    assert p.total_work.total_aic_flops == 2 * 8 * max(16, rows) * spec.n * spec.k
    assert p.total_work.hbm_read_bytes == (m + 8 * spec.n) * (spec.k * bits // 8 + spec.k // 32) + 8 * 8
    release = {(e.src_stage, e.dst_stage) for e in p.sync_edges}
    assert (ObservedStage.OPERANDS_TO_L0.value, f"load_{slots}") in release
    assert (ObservedStage.CUBE_0.value, ObservedStage.OPERANDS_TO_L0_2.value) in release


@pytest.mark.tier0
def test_mx_shares_a_only_across_n_and_retains_a_full_l0c_tile() -> None:
    hw = resolve_hardware_env(_A5)
    spec = MatrixKernelSpec(n=512, k=1024, layout_b="ND", dtype_a=DTypeCode.MXFP8, dtype_b=DTypeCode.MXFP8,
                            compute_dtype=DTypeCode.MXFP8)
    p = _gmm(hw, spec, (256, 0))
    a, b = 256 * (spec.k + spec.k // 32), spec.n * (spec.k + spec.k // 32)
    assert p.total_work.hbm_read_bytes == 2 * 8 + a + b
    assert p.total_work.l2_bytes == a
    assert p.total_work.mte2_aic_bytes == 2 * 8 + 2 * a + b
    assert p.memory_delta.l0c_peak_bytes == 256 * 256 * 4
    assert _port_bytes(p, "scale_b") == spec.n * spec.k // 32
    load = next(s for s in p.stages if s.stage_id == ObservedStage.LOAD.value)
    seconds = (a + b) / hw.cold_aic_hbm_bw(2).value + a / hw.warm_aic_mte2_bw(2).value
    assert _cap(load, "mte2_aic") == pytest.approx((2 * a + b) / seconds / 1_000)


@pytest.mark.tier0
@pytest.mark.parametrize("k", (1024, 4096, 5120))
def test_mixed_mx_expands_only_the_nibbles_in_the_active_banks(k: int) -> None:
    hw = resolve_hardware_env(_A5)
    spec = MatrixKernelSpec(n=256, k=k, dtype_a=DTypeCode.FP8_E4M3, dtype_b=DTypeCode.FP4_E2M1,
                            compute_dtype=DTypeCode.MXFP8, activation_scale_format=DTypeCode.FP8_E8M0,
                            weight_scale_format=DTypeCode.FP8_E8M0)
    p = _gmm(hw, spec, (2, 1, 0, 0))
    elements = 2 * spec.k * spec.n
    lookup = 128 * 2
    assert p.total_work.mte2_aiv_bytes == elements // 2 + elements // 32 + hw.microarch.value.aiv_count * lookup
    assert _port_bytes(p, "scale_b") == elements // 32
    # Two 128-column owners consume the same A rows through L2.
    assert _port_bytes(p, "scale_a") == 2 * 3 * spec.k // 32
    assert p.total_work.l2_bytes == 3 * (k + k // 32) + (hw.microarch.value.aiv_count - 1) * lookup
    # GMM reads only valid pairs from GM. Each CopyWeightMxScaleUbToL1
    # emits a full 4096/32 byte stripe per N column, even at the last K.
    stripes = 2 * spec.n * 128 * ceil(k / 4096)
    assert sum(t.amount for t in p.total_work.extended if t.pipe == TransferPipe.MTE3_UB_L1.value) == elements + stripes
    assert sum(t.amount for t in p.total_work.extended if t.pipe == TransferPipe.PIPE_V_ISSUE.value) == (
        5 * (elements // 256) + 2 * (spec.n // 16) * ceil(k / 512)
    )
    assert p.total_work.hbm_read_bytes == 4 * 8 + lookup + elements // 2 + elements // 32 + 3 * (k + k // 32)
    assert p.total_work.hbm_write_bytes == 3 * spec.n * 2
    assert p.memory_delta.ub_peak_bytes == (80 + 128 + 1 + 2 * 16) * 1024
    assert p.memory_delta.l1_peak_bytes == 2 * (64 + 32 + 32 + 80) * 1024
    assert p.memory_delta.l0a_peak_bytes == p.memory_delta.l0b_peak_bytes == 64 * 1024
    # The controller and BasicApiV1 may use a different K depth. Here
    # both live 128-column tiles fit 512 in L1 and 256 per paired LoadData.
    l1, l0 = ceil(k / 512), ceil(k / 256)
    setup = hw.primitive_band("P02_load_data", "setup_ns").value
    flag = hw.primitive_band("P12_intracore_flag", "flag_ns").value
    assert sum(s.latency_ms for s in p.stages if s.stage_id.startswith("operands_to_l0")) == pytest.approx(
        2 * (l0 * setup + (l1 + l0) * flag) / 1e6
    )
    alu = hw.primitive_band("P07_vec_alu", "vec_alu_ops_per_s_per_aiv").value
    cast = hw.primitive_band("P09_vec_reduce_cast", "cast_bytes_per_s_per_aiv").value
    assert p.total_work.aiv_ops == pytest.approx(elements * alu / cast, abs=1e-7, rel=0)
    assert {(a.operand_port.value.value, a.copy_pipe) for s in p.stages
            for a in s.hbm_accesses if a.operand_port.present} == {(ObservedPort.SCALE_A.value, TransferPipe.MTE2_AIC.value), (PhysicalPort.SCALE_B.value, TransferPipe.MTE2_AIV.value)}
    assert any(s.stage_id == ObservedStage.UNPACK_WEIGHT.value for s in p.stages)


@pytest.mark.tier0
def test_mixed_mx_resplits_n_before_group_list_and_balances_large_expert_rows() -> None:
    hw = resolve_hardware_env(_A5)
    spec = MatrixKernelSpec(n=1536, k=1024, dtype_a=DTypeCode.FP8_E4M3, dtype_b=DTypeCode.FP4_E2M1,
                            compute_dtype=DTypeCode.MXFP8, activation_scale_format=DTypeCode.FP8_E8M0,
                            weight_scale_format=DTypeCode.FP8_E8M0)
    # Eight declared experts select 8 x 192 instead of 6 x 256 columns.
    # One active expert splits its 257 rows into 129+128 on 16 owners.
    p = _gmm(hw, spec, (257, *([0] * 7)))
    assert {u for s in p.stages for placement in s.placement if placement.pipe == TransferPipe.AIC.value
            for u in placement.units} == set(range(16))
    assert p.total_work.total_aic_flops == 2 * (144 + 128) * spec.n * spec.k
    assert _port_bytes(p, "scale_a") == 8 * 257 * spec.k // 32
    assert _port_bytes(p, "scale_b") == 2 * spec.n * spec.k // 32
    part = _gmm(hw, spec, (1, 0, 2), aic=(1, 3))
    init = next(s for s in part.stages if s.stage_id == ObservedStage.SCALE_TRANSPOSE_INDICES.value)
    assert init.placement[0].units == (2, 3, 6, 7)
    assert init.hbm_accesses[0].logical_bytes == 4 * 256


@pytest.mark.tier0
@pytest.mark.parametrize("group_k", (32, 64, 128, 256))
def test_a3_msd_api_splits_once_and_reloads_only_the_final_pair(group_k: int) -> None:
    hw = resolve_hardware_env(_A3)
    rows, n, k = (1, 0, 2), 256, 256
    live, banks, groups = sum(rows), 2, k // group_k
    spec = MatrixKernelSpec(n=n, k=k, dtype_a=DTypeCode.INT8, dtype_b=DTypeCode.INT4, compute_dtype=DTypeCode.INT8,
                            activation_scale_format=DTypeCode.FP32, weight_scale_format=DTypeCode.FP32)
    ports = (
        _port("bias", (banks, n), DTypeCode.FP32),
        _port("weight_scale", (banks, groups, n), DTypeCode.INT64),
        _port("per_token_scale", (live,), DTypeCode.FP32),
    )
    p = _gmm(hw, spec, rows, ports=ports)
    partials = 2 * live * n * 2 * groups
    assert _port_bytes(p, "weight_scale") == banks * groups * n * 8
    assert _port_bytes(p, "bias") == banks * n * 4
    assert _port_bytes(p, "per_token_scale") == live * 4
    assert _stage_bytes(p, "split_input", "read") == _stage_bytes(p, "split_input", "write") == live * k
    assert p.total_work.fixpipe_bytes == _stage_bytes(p, "fixpipe_to_gm", "write") == partials
    assert _stage_bytes(p, "reload_partials", "read") == partials // groups + live * 4 + banks * n * 4
    assert p.total_work.hbm_write_bytes == live * k + partials + live * n * 2
    assert p.total_work.total_aic_flops == 2 * banks * 16 * n * groups * ceil(group_k / 64) * 64
    assert p.total_work.total_aiv_ops == 6 * live * k + live * k // 2 + live * n * 7
    assert p.memory_delta.ub_peak_bytes == 32 * 256 * (9 + 6) + (512 + 32) * 4
    assert p.memory_delta.workspace_peak_bytes == 4 * 64 * 512 * hw.microarch.value.aic_count * 2
    stores = next(s for s in p.stages if s.stage_id == ObservedStage.FIXPIPE_TO_GM.value)
    assert any(c.pipe == TransferPipe.HBM_W.value for c in stores.caps) is (groups > 1)
    assert all(a.copy_pipe == TransferPipe.MTE2_AIC.value for s in p.stages for a in s.hbm_accesses
               if a.operand_port.present and a.operand_port.value.value == PhysicalPort.WEIGHT_SCALE.value)


@pytest.mark.tier0
def test_a3_msd_offset_sums_and_vector_group_kernel_are_distinct() -> None:
    hw = resolve_hardware_env(_A3)
    rows, k, n = (3, 0), 1024, 512
    live, groups = sum(rows), k // 256
    spec = MatrixKernelSpec(n=n, k=k, dtype_a=DTypeCode.INT8, dtype_b=DTypeCode.INT4, compute_dtype=DTypeCode.INT8,
                            activation_scale_format=DTypeCode.FP32, has_bias=True)
    ports = (_port("weight_scale", (1, groups, n), DTypeCode.INT64),)
    offset = _port("offset", (1, groups, n), DTypeCode.FP32)
    plain = _gmm(hw, spec, rows, ports=ports)
    corrected = _gmm(hw, spec, rows, ports=(*ports, offset))
    assert _port_bytes(corrected, "offset") == groups * n * 4
    assert _stage_bytes(corrected, "split_input", "write") == live * (k + groups * 4)
    assert _stage_bytes(corrected, "reload_partials", "read") == live * (4 * n + 4 + 4 * groups) + (1 + groups) * n * 4
    assert corrected.memory_delta.workspace_peak_bytes == plain.memory_delta.workspace_peak_bytes + 512
    assert corrected.total_work.total_aiv_ops - plain.total_work.total_aiv_ops == live * (2 * k - groups + 2 * n * groups)
    expansion = ("GROUPED_MATMUL_A8W4_KERNEL_TEMPLATE_MSD_VECTOR_DEQUANT",)
    vector = _gmm(hw, spec, rows, ports=ports, expansion=expansion)
    assert _stage_bytes(vector, "reload_partials", "read") == live * (4 * n * groups + 4) + n * (4 + groups * 8)
    assert vector.total_work.total_aiv_ops == (6 * live * k + live * k // 2 + n * groups
                                             + live * n * (4 * groups + 2 * (groups - 1) + 5))
    assert _port_bytes(vector, "weight_scale") == n * groups * 8
    assert all(a.copy_pipe == TransferPipe.MTE2_AIV.value for s in vector.stages for a in s.hbm_accesses
               if a.operand_port.present and a.operand_port.value.value == PhysicalPort.WEIGHT_SCALE.value)
    with pytest.raises(ModelingError, match="vector_dequant_excludes_offset"):
        _gmm(hw, spec, rows, ports=(*ports, offset), expansion=expansion)
    with pytest.raises(ModelingError, match="vector_dequant_requires_group_256"):
        _gmm(hw, spec, rows, expansion=expansion)
    with pytest.raises(ModelingError, match="int4_offset_requires_msd_with_bias"):
        _gmm(hw, replace(spec, has_bias=False), rows, ports=(*ports, offset))
    with pytest.raises(ModelingError, match="offset_group_mismatch"):
        _gmm(hw, spec, rows, ports=(*ports, _port("offset", (1, 1, n), DTypeCode.FP32)))
    with pytest.raises(ModelingError, match="scale_axis_mismatch"):
        _gmm(hw, spec, rows, ports=(_port("weight_scale", (1, groups, n // 2), DTypeCode.INT64),))


@pytest.mark.tier0
@pytest.mark.parametrize("sku,expanded", ((_A3, False), (_A5, True)))
def test_integer_a4w4_arch22_and_arch35_have_distinct_workspace_paths(sku: str, expanded: bool) -> None:
    hw = resolve_hardware_env(sku)
    rows, n, k = (1, 0, 2, 0), 256, 512
    live, banks, groups = 3, 2, 4
    spec = MatrixKernelSpec(n=n, k=k, layout_b="ND", transpose_b=False, dtype_a=DTypeCode.INT4,
                            dtype_b=DTypeCode.INT4, compute_dtype=DTypeCode.INT4,
                            activation_scale_format=DTypeCode.FP32, weight_scale_format=DTypeCode.INT64,
                            mx_quant=Slot.of(MxQuantEpilogueParams(weight_scale_group_size=k // groups)))
    p = _gmm(hw, spec, rows)
    assert _port_bytes(p, "scale_b") == banks * n * groups * 8
    assert p.total_work.aic_flops[0][0] == ("int8" if expanded else "int4")
    assert _stage_bytes(p, "fixpipe_to_gm", "write") == live * n * 2 * groups
    assert _stage_bytes(p, "reload_partials", "read") == live * (n * 2 + 4)
    assert p.total_work.hbm_write_bytes == (live * n * 2 * (1 + groups)
                                            + (len(rows) * n + live) * k * expanded)
    assert (ObservedStage.UNPACK_BANK.value in {s.stage_id for s in p.stages}) is expanded
    assert _stage_bytes(p, "unpack_bank", "read") == expanded * len(rows) * n * k // 2
    assert _stage_bytes(p, "unpack_activation", "write") == expanded * live * k
    assert p.memory_delta.workspace_peak_bytes >= expanded * (len(rows) * n + live) * k
    assert p.lineage.theoretical_bound.hbm_floor_us == pytest.approx(
        (live * k // 2 + banks * n * (k // 2 + groups * 8)) / (hw.hbm_peak_gbps * 1_000)
    )
    assert 0 < p.memory_delta.ub_peak_bytes <= hw.microarch.value.ub_bytes
    if expanded:
        # Fixed 128x256 base tile. Half of L1 holds seven A and four B
        # panels of depth 128 after reserving one uint64 scale strip.
        memory = p.memory_delta
        assert memory.l1_peak_bytes == 2 * ((7 * 128 + 4 * 256) * 128 + n * 8)
        assert memory.l0a_peak_bytes == 2 * 128 * 128
        assert memory.l0b_peak_bytes == 2 * 256 * 128
        assert memory.l0c_peak_bytes == 2 * 128 * 256 * 4
        assert memory.ub_peak_bytes == 2 * 24 * 1024 * 7 // 2
        default = _gmm(hw, replace(spec, activation_scale_format=""), rows)
        fill = _matching(default, "unit_token_scale")[0]
        assert fill.work.total_aiv_ops == 256 and fill.placement[0].units == (0,)
        assert default.memory_delta.ub_peak_bytes == memory.ub_peak_bytes + 256 * 4
        assert default.memory_delta.workspace_peak_bytes == memory.workspace_peak_bytes + live * 4


@pytest.mark.tier0
@pytest.mark.parametrize(("transposed", "c0"), ((True, 64), (False, 64), (True, 32), (False, 32)))
def test_a5_s4s4_nz_prepass_changes_c0_and_masks_odd_n16_tail(transposed: bool, c0: int) -> None:
    hw = resolve_hardware_env(_A5)
    k, n = 256, 80
    spec = MatrixKernelSpec(n=n, k=k, layout_b="FRACTAL_NZ_C0_32" if c0 == 32 else "NZ",
                            transpose_b=transposed, dtype_a=DTypeCode.INT4, dtype_b=DTypeCode.INT4,
                            activation_scale_format=DTypeCode.FP32, weight_scale_format=DTypeCode.INT64,
                            compute_dtype=DTypeCode.INT4)
    p = _gmm(hw, spec, (1, 0))
    packed = k * (n if transposed else ceil(n / c0) * c0)
    assert _stage_bytes(p, "unpack_bank", "read") == packed
    assert _stage_bytes(p, "unpack_bank", "write") == 2 * k * 96
    stage = _matching(p, "unpack_bank")[0]
    assert stage.work.total_aiv_ops == 4 * packed
    tasks = (2 * (k // c0) * 3 if transposed else 2 * packed // (2048 if c0 == 32 else 1024))
    assert len(stage.placement[0].units) == tasks


@pytest.mark.tier0
def test_s8s4_offset_requires_an_activation_row_sum_and_each_channel_once() -> None:
    hw = resolve_hardware_env(_A5)
    rows, n, k = (1, 0, 2, 0), 256, 512
    spec = MatrixKernelSpec(n=n, k=k, layout_b="ND", transpose_b=False, dtype_a=DTypeCode.INT8,
                            dtype_b=DTypeCode.INT4, compute_dtype=DTypeCode.INT8, output_dtype=DTypeCode.FP16,
                            activation_scale_format=DTypeCode.FP32, weight_scale_format=DTypeCode.FP32)
    ports = (_port("offset", (2, 1, n), DTypeCode.FP32), _port("scale", (2, 1, n), DTypeCode.INT64))
    p = _gmm(hw, spec, rows, ports=ports)
    assert _stage_bytes(p, "activation_row_sum", "read") == 3 * k
    assert _stage_bytes(p, "activation_row_sum", "write") == 3 * 4
    assert _port_bytes(p, "offset") == 2 * n * 4
    assert _port_bytes(p, "scale") == 2 * n * 8
    assert _stage_bytes(p, "reload_partials", "read") == 3 * (n * 2 + 4 + 4) + 2 * n * 4
    assert _stage_bytes(p, "unpack_bank", "write") == len(rows) * n * k
    assert _stage_bytes(p, "fixpipe_to_gm", "write") == 3 * n * 2
    assert _matching(p, "activation_row_sum")[0].work.total_aiv_ops == 3 * (3 * k - 1)
    assert p.memory_delta.ub_peak_bytes == 24 * 1024 * 7 // 2 + 7 * k + 256 * 4 + 32
    assert p.memory_delta.workspace_peak_bytes == len(rows) * n * k + 16 * n * 2 * hw.microarch.value.aic_count + 512
    assert p.memory_delta.l1_peak_bytes == 2 * ((16 + n) * 256 + n * 8)
    abi_bias = _port("bias", (2, n), DTypeCode.FP32)
    signed = _gmm(hw, spec, rows, ports=(*ports, abi_bias))
    assert signed.total_work == p.total_work
    assert _port_bytes(signed, "bias") == 0
    with pytest.raises(ModelingError, match="s8s4_requires_group_256"):
        _gmm(hw, spec, rows, ports=(_port("scale", (2, k // 128, n), DTypeCode.INT64),))
    with pytest.raises(ModelingError, match="offset_requires_s8s4"):
        _gmm(hw, replace(spec, output_dtype=DTypeCode.BF16), rows, ports=ports)
    with pytest.raises(ModelingError, match="scale_group_mismatch"):
        _gmm(hw, replace(spec, mx_quant=Slot.of(MxQuantEpilogueParams(weight_scale_group_size=128))), rows, ports=ports)


@pytest.mark.tier0
@pytest.mark.parametrize("out", (DTypeCode.INT4, DTypeCode.FP4_E2M1, DTypeCode.FP8_E4M3))
def test_routing_emits_exactly_the_scale_plane_consumed_by_gmm(out: DTypeCode) -> None:
    hw = resolve_hardware_env(_A5)
    width, tokens = 160, 3
    routed = 2 * tokens
    is_int = out == DTypeCode.INT4
    scale_dtype = DTypeCode.FP32 if is_int else DTypeCode.FP8_E8M0
    scale_shape = (routed,) if is_int else (routed, ceil(width / 64), 2)
    ports = (_port("x", (tokens, width), DTypeCode.BF16), _port("expert_idx", (tokens, 2), DTypeCode.INT32))
    outputs = (_port("expanded_x", (routed, width), out), _port("expanded_scale", scale_shape, scale_dtype))
    spec = MoeRoutingKernelSpec(variant="moe_init_routing_v3", tokens=tokens, hidden_size=width,
                                num_experts=4, top_k=2, output_dtype=out)
    route = _program(hw, MOE_ROUTING_DESCRIPTOR, spec, symbols.MoeInitRoutingV3, symbols.MoeInitRoutingV3,
                     ports=ports, outputs=outputs)
    assert any(s.stage_id == ObservedStage.QUANTIZE_ROWS.value for s in route.stages)
    assert _port_bytes(route, "expanded_x") == outputs[0].payload_bytes
    assert _port_bytes(route, "expanded_scale") == outputs[1].payload_bytes
    precision = DTypeCode.INT4 if is_int else DTypeCode.MXFP4 if out == DTypeCode.FP4_E2M1 else DTypeCode.MXFP8
    matrix = MatrixKernelSpec(n=256, k=width, dtype_a=out, dtype_b=out, compute_dtype=precision, layout_b="ND",
                              transpose_b=not is_int, activation_scale_format=scale_dtype,
                              weight_scale_format=DTypeCode.INT64 if is_int else scale_dtype)
    gmm = _gmm(hw, matrix, (2, 0, 4, 0), ports=outputs)
    assert _port_bytes(gmm, "expanded_x") == outputs[0].payload_bytes
    assert _port_bytes(gmm, "expanded_scale") == outputs[1].payload_bytes


@pytest.mark.tier0
@pytest.mark.parametrize(("dtype", "payload"), ((DTypeCode.MXFP4, 80), (DTypeCode.MXFP8, 160)))
def test_routing_prequantized_rows_have_one_paired_e8m0_plane(dtype: DTypeCode, payload: int) -> None:
    hw = resolve_hardware_env(_A5)
    spec = MoeRoutingKernelSpec(variant="moe_init_routing_v3", tokens=3, hidden_size=160, num_experts=4,
                                top_k=2, dtype=dtype, output_dtype=dtype, has_input_scale=True)
    scale = _port("scale", (3, 6), DTypeCode.FP8_E8M0)
    ports = (scale, _port("expert_idx", (3, 2), DTypeCode.INT32), _port("x", (3, 160), dtype))
    outputs = (_port("expanded_x", (6, 160), dtype), _port("dynamic_scales", (6, 6), DTypeCode.FP8_E8M0))
    p = _program(hw, MOE_ROUTING_DESCRIPTOR, spec, symbols.MoeInitRoutingV3, symbols.MoeInitRoutingV3,
                 ports=ports, outputs=outputs)
    assert all(s.stage_id != ObservedStage.QUANTIZE_ROWS.value for s in p.stages)
    assert _port_bytes(p, "expanded_x") == 6 * payload
    assert _port_bytes(p, "dynamic_scales") == _port_bytes(p, "scale") == 6 * 6
    invalid = replace(outputs[1], logical_shape=(6, 5))
    with pytest.raises(ValueError, match="moe_init_routing_scale_geometry_mismatch"):
        _program(hw, MOE_ROUTING_DESCRIPTOR, spec, symbols.MoeInitRoutingV3, symbols.MoeInitRoutingV3,
                 ports=ports, outputs=(outputs[0], invalid))


@pytest.mark.tier0
def test_dispatch_needs_an_input_dtype_and_never_uses_a_quantized_output_as_input() -> None:
    route = MoeTransportGeometry()
    op = LogicalOpNode("dispatch", parse_kernel_family("moe_transport"), 0, "decode", (),
                       (TensorSpec("expand_x", (2, 256), DTypeCode.INT8, 512),), (), (), "none")
    with pytest.raises(ModelingError, match="dispatch_input_dtype_required"):
        _resolve_dispatch_quant_inputs(op, route, None, None, None)
    x = TensorGeometry(PortName("x"), dtype=Slot.of(DTypeCode.FP16))
    op = replace(op, ports=OpPortContract(tensor_inputs=(x,)))
    assert _resolve_dispatch_quant_inputs(op, route, None, None, None)[0] == DTypeCode.FP16


@pytest.mark.live_npu
@pytest.mark.case_timeout(85)
@pytest.mark.skipif(not live_npu_enabled(), reason="requires an assigned live NPU")
def test_live_gmm_empty_banks_and_packed_mx_pairs() -> None:
    """Distinct signs make an empty expert skip observable without model weights."""
    visible_live_phy_ids()
    torch, torch_npu = require_live_npu()
    ordinal = torch.npu.current_device()
    device = torch.device("npu", ordinal)
    counts = torch.tensor([1, 0, 3, 0], dtype=torch.int64, device=device)
    x = torch.ones((4, 256), dtype=torch.bfloat16, device=device)
    weight = torch.ones((4, 256, 256), dtype=torch.bfloat16, device=device)
    weight[2].neg_()
    expected = torch.full((4, 256), -256.0)
    expected[0].neg_()
    (dense,) = torch_npu.npu_grouped_matmul(
        [x], [weight.transpose(1, 2)], group_list=counts, split_item=3, group_type=0, group_list_type=1,
        output_dtype=torch.bfloat16,
    )
    torch.npu.synchronize()
    torch.testing.assert_close(dense.float().cpu(), expected, rtol=0, atol=0)
    if resolve_hardware_env(torch.npu.get_device_name(ordinal)).soc_arch == DeviceArch.A5.value:
        fp4 = torch_npu.float4_e2m1fn_x2
        for dtype, packed_k, logical in ((fp4, 128, fp4), (torch.float8_e4m3fn, 256, None)):
            packed_x, xs = torch_npu.npu_dynamic_mx_quant(x, dst_type=dtype)
            packed_b, bs = torch_npu.npu_dynamic_mx_quant(weight.reshape(-1, 256), dst_type=dtype)
            (mx,) = torch_npu.npu_grouped_matmul(
                x=[packed_x], weight=[packed_b.reshape(4, 256, packed_k).transpose(1, 2)],
                scale=[bs.reshape(4, 256, 4, 2).transpose(1, 2)], per_token_scale=[xs.reshape(4, 4, 2)],
                group_list=counts, split_item=2, group_type=0, group_list_type=1,
                x_dtype=logical, weight_dtype=logical, output_dtype=torch.bfloat16,
                scale_dtype=torch_npu.float8_e8m0fnu, per_token_scale_dtype=torch_npu.float8_e8m0fnu,
            )
            torch.npu.synchronize()
            torch.testing.assert_close(mx.float().cpu(), expected, rtol=0, atol=0)
