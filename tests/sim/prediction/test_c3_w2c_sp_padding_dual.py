# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock white-box physics tests for causal dual-launch SP padding (MemSet -> PadV3)."""
from __future__ import annotations

import math

import pytest
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.domain_types import AxisName, SymbolName
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    LeafExecutionProgram,
    LeafStageSpec,
    LowerBoundFloor,
    ResourceWorkTerms,
    SyncEdge,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import OpShardingContract
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.runtime.engine import Engine
from mindie_agent.sim.prediction.runtime.engine_types import Resource
from mindie_agent.sim.prediction.runtime.leaf_lowering import (
    _CausalDualLaunchProgram,
    lower_leaf_program,
)
from mindie_agent.sim.prediction.sharding import sequence_parallel
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.step import StepRequest

pytestmark = pytest.mark.tier0

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_RC1 = StackReleasePin.ASCEND_V0340RC1.value
_A3 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"


def _ts(name: str, shape: tuple[int, ...], dt: DTypeCode = DTypeCode.BF16) -> TensorSpec:
    return TensorSpec(name, shape, dt, int(round(math.prod(shape) * dtype_bytes(dt.value))))


def _sp_plan(
    *, tokens_global: int, input_rows: int, tp: int = 4, padding: str = "right_to_tp",
    sp_pad_provider: str = "constant_pad_nd",
) -> sequence_parallel.SequenceParallelPlan:
    return sequence_parallel.SequenceParallelPlan(
        implementation=sequence_parallel.IMPLEMENTATION,
        tokens_global=tokens_global, tokens_local=tokens_global // tp,
        cohort_tokens=tokens_global, source_partitions=1,
        tp=tp, ep=tp, dp=1, phases=("decode",), source=(), assumptions=(),
        padding=padding, input_rows=input_rows, valid_global=input_rows,
        sp_scope="stage_entry_all_layers", sp_pad_provider=sp_pad_provider,
    )


def test_sp_dual_pad_producer_causal_ssa_and_zero_extra_when_divisible() -> None:
    plan_padded = _sp_plan(tokens_global=8, input_rows=5, tp=4)
    prod_node = LogicalOpNode(
        "s0.l0.o_proj", "o_projection", 0, "decode",
        (_ts("x", (5, 512)),), (_ts("output", (5, 512)),),
        ("s0.l0.attn",), (), "o_projection",
        input_producers=((0, "s0.l0.attn", "output"),), stage=0, requests=("r0",),
    )
    ar_node = LogicalOpNode(
        "s0.l0.tp_attn", "allreduce", 0, "decode",
        (_ts("output", (5, 512)),), (_ts("output", (5, 512)),),
        ("s0.l0.o_proj",), (), "collective",
        input_producers=((0, "s0.l0.o_proj", "output"),),
        sharding=OpShardingContract(group_axis=Slot.of(AxisName("tp"))),
        stage=0, requests=("r0",),
    )

    rewritten, out_id = sequence_parallel.close_output_logical(
        (prod_node, ar_node), "s0.l0.tp_attn", plan=plan_padded, width=512, dtype="bf16", input_rows=5,
    )
    assert out_id == "s0.l0.tp_attn.reduce_scatter"
    assert [n.op_id for n in rewritten] == [
        "s0.l0.o_proj",
        "s0.l0.tp_attn.reduce_scatter.pad",
        "s0.l0.tp_attn.reduce_scatter",
    ]
    pad_n, rs_n = rewritten[1], rewritten[2]
    assert pad_n.semantic_kind == "pad"
    assert pad_n.data_deps == ("s0.l0.o_proj",)
    assert pad_n.control_deps == ()
    assert pad_n.logical_inputs[0].shape == (5, 512)
    assert pad_n.logical_outputs[0].shape == (8, 512)
    assert pad_n.execution.lowering.native_kinds == (SymbolName("MemSet"), SymbolName("PadV3"))
    assert pad_n.execution.lowering.aclnn_symbol == Slot.of(SymbolName(cann_symbols.ConstantPadNd))
    assert rs_n.data_deps == (pad_n.op_id,)

    # Divisible batch (M_p == M): zero extra pad or memset launches.
    plan_aligned = _sp_plan(tokens_global=8, input_rows=8, tp=4)
    prod8 = LogicalOpNode(
        "s0.l0.o_proj", "o_projection", 0, "decode",
        (_ts("x", (8, 512)),), (_ts("output", (8, 512)),),
        ("s0.l0.attn",), (), "o_projection",
        input_producers=((0, "s0.l0.attn", "output"),), stage=0, requests=("r0",),
    )
    ar8 = LogicalOpNode(
        "s0.l0.tp_attn", "allreduce", 0, "decode",
        (_ts("output", (8, 512)),), (_ts("output", (8, 512)),),
        ("s0.l0.o_proj",), (), "collective",
        input_producers=((0, "s0.l0.o_proj", "output"),),
        sharding=OpShardingContract(group_axis=Slot.of(AxisName("tp"))),
        stage=0, requests=("r0",),
    )
    aligned, aligned_out = sequence_parallel.close_output_logical(
        (prod8, ar8), "s0.l0.tp_attn", plan=plan_aligned, width=512, dtype="bf16", input_rows=8,
    )
    assert aligned_out == "s0.l0.tp_attn.reduce_scatter"
    assert [n.op_id for n in aligned] == ["s0.l0.o_proj", "s0.l0.tp_attn.reduce_scatter"]
    assert sequence_parallel.emit_reduce_scatter_pad_dual_logical(
        plan=plan_aligned, op_id="pad", deps=("s0.l0.o_proj",), stage=0, layer=0,
        requests=("r0",), phase="decode", width=512, dtype="bf16", source_rows=8, target_rows=8,
    ) == ()

    shard_dual = sequence_parallel.input_shard_dual_logical(
        plan=plan_padded, op_id="s0.sp_shard", deps=("s0.embed",), stage=0, layer=-1,
        requests=("r0",), phase="decode", width=512, dtype="bf16",
    )
    assert [n.op_id for n in shard_dual] == ["s0.sp_shard"]
    assert shard_dual[0].semantic_kind == "pad"
    assert shard_dual[0].data_deps == ("s0.embed",)
    assert shard_dual[0].control_deps == ()
    assert shard_dual[0].logical_inputs[0].shape == (5, 512)
    assert shard_dual[0].logical_outputs[0].shape == (2, 512)
    assert shard_dual[0].ports.target_layout.value.storage_shape == Slot.of((8, 512))
    assert shard_dual[0].execution.lowering.native_kinds == (SymbolName("MemSet"), SymbolName("PadV3"))
    assert shard_dual[0].execution.lowering.aclnn_symbol == Slot.of(SymbolName(cann_symbols.ConstantPadNd))

    shard_aligned = sequence_parallel.input_shard_dual_logical(
        plan=plan_aligned, op_id="s0.sp_shard", deps=("s0.embed",), stage=0, layer=-1,
        requests=("r0",), phase="decode", width=512, dtype="bf16",
    )
    assert len(shard_aligned) == 1 and shard_aligned[0].semantic_kind == "barrier"


def test_sp_dual_pad_end_to_end_abi_conservation_and_no_double_floor() -> None:
    # A3 with M=1, TP=4 -> M_p=4 > M: causal MemSet -> PadV3 with independent 1x floors.
    case_a3 = compose_case("minimax-m3.1-flash", _A3, options={
        "layers": 4, "tp": 4, "dp": 1, "ep": 4, "quant": "bf16",
        "sp": True, "enable_flashcomm1": True, "stack_version": _RC1, "admission_mode": _PROBE,
    })
    spine_a3 = CanonicalOriginSpine(case_a3)
    inv_pad = spine_a3.resolve_invocation(StepRequest("decode", 1, 256, 1, scope="model", admission_mode=_PROBE))
    plan_pad = spine_a3.compile_physical_plan(inv_pad.program, inv_pad)
    plan_pad.validate_executable_abis()
    assert plan_pad.verify_work_conservation().value.is_clean
    receipt_pad = spine_a3.evaluate(plan_pad, "model")
    assert receipt_pad.subgraph_conservation.value.is_clean

    r0_ops = {k.occurrence_key[-1]: k for k in plan_pad.kernels_by_rank[0][1]}
    r0_rec = {kr.occurrence_key[-1]: kr for kr in receipt_pad.kernels if kr.occurrence_key[2] == 0}
    assert "s0.l0.tp_attn.reduce_scatter.pad.memset" not in r0_ops
    pad_op = r0_ops["s0.l0.tp_attn.reduce_scatter.pad"]
    rs_op = r0_ops["s0.l0.tp_attn.reduce_scatter"]

    assert pad_op.abi_binding.aclnn_symbol == cann_symbols.ConstantPadNd
    assert pad_op.control_deps == ()
    assert rs_op.data_deps == (pad_op.occurrence_key[-1],)

    pad_lowered = spine_a3.lower_kernel(pad_op, plan_pad.hardware_env)
    assert isinstance(pad_lowered.program, _CausalDualLaunchProgram)
    pad_src = pad_lowered.source
    expected_full_bytes = 4 * 6144 * 2
    expected_payload_bytes = 1 * 6144 * 2
    single_floor_ms = next(
        ms for role, ms in reversed(plan_pad.hardware_env.microarch.value.invocation_floors_ms) if role == "vector"
    )
    issue_ms = plan_pad.hardware_env.dispatch_envelope.value.graph_task_issue_ms
    # One aclnnConstantPadNd owns the causal MemSet(M_p, D) -> PadV3(M, D) dual launch on A3.
    assert [stage.stage_id for stage in pad_src.stages] == ["padding", "pad_initialize", "read", "write"]
    assert pad_src.total_work.hbm_read_bytes == expected_payload_bytes
    assert pad_src.total_work.hbm_write_bytes == expected_full_bytes + expected_payload_bytes
    assert pad_src.floor.minimum_ms == pytest.approx(2.0 * single_floor_ms)

    # Causal dual launch on device timeline separates both 1x floors by graph_task_issue_ms.
    pad_rec = r0_rec[pad_op.occurrence_key[-1]]
    assert pad_rec.duration_us >= (2.0 * single_floor_ms + issue_ms) * 1000.0 - 1e-6

    # Single-node sp_shard also lowers via _CausalDualLaunchProgram with MemSet(M_p, D) + PadV3(M, D).
    shard_op = r0_ops["sp_shard"]
    shard_lowered = spine_a3.lower_kernel(shard_op, plan_pad.hardware_env)
    assert isinstance(shard_lowered.program, _CausalDualLaunchProgram)
    shard_src = shard_lowered.source
    assert shard_src.total_work.hbm_read_bytes == expected_payload_bytes
    assert shard_src.total_work.hbm_write_bytes == expected_full_bytes + expected_payload_bytes
    assert r0_rec["sp_shard"].duration_us > 2.0 * single_floor_ms * 1000.0

    # Divisible batch (M=4, TP=4 -> M_p == M): zero extra pad/memset launches.
    inv_eq = spine_a3.resolve_invocation(StepRequest("decode", 1, 256, 4, scope="model", admission_mode=_PROBE))
    plan_eq = spine_a3.compile_physical_plan(inv_eq.program, inv_eq)
    plan_eq.validate_executable_abis()
    assert plan_eq.verify_work_conservation().value.is_clean
    eq_ids = {k.occurrence_key[-1] for k in plan_eq.kernels_by_rank[0][1]}
    assert not any(oid.endswith((".pad", ".memset")) for oid in eq_ids)
    assert "sp_shard" not in eq_ids

    # A5 live silicon binds single-kernel PadV3 (not _CausalDualLaunchProgram).
    case_a5 = compose_case("minimax-m3.1-flash", _A5, options={
        "layers": 4, "tp": 4, "dp": 1, "ep": 4, "quant": "bf16",
        "sp": True, "enable_flashcomm1": True, "stack_version": _RC1, "admission_mode": _PROBE,
    })
    spine_a5 = CanonicalOriginSpine(case_a5)
    inv_a5 = spine_a5.resolve_invocation(StepRequest("decode", 1, 256, 1, scope="model", admission_mode=_PROBE))
    plan_a5 = spine_a5.compile_physical_plan(inv_a5.program, inv_a5)
    plan_a5.validate_executable_abis()
    a5_ops = {k.occurrence_key[-1]: k for k in plan_a5.kernels_by_rank[0][1]}
    assert "s0.l0.tp_attn.reduce_scatter.pad" in a5_ops
    assert "s0.l0.tp_attn.reduce_scatter.pad.memset" not in a5_ops
    a5_pad_lowered = spine_a5.lower_kernel(a5_ops["s0.l0.tp_attn.reduce_scatter.pad"], plan_a5.hardware_env)
    assert not isinstance(a5_pad_lowered.program, _CausalDualLaunchProgram)
    assert a5_pad_lowered.source.total_work.hbm_write_bytes == expected_full_bytes


def test_causal_dual_launch_lowering_separates_per_launch_floors_and_issue() -> None:
    hw = resolve_hardware_env(_A3)
    arch = hw.microarch.value
    single_floor_ms = next(ms for role, ms in reversed(arch.invocation_floors_ms) if role == "vector")
    issue_ms = hw.dispatch_envelope.value.graph_task_issue_ms
    assert single_floor_ms > 0.0 and issue_ms > 0.0

    # Launch 1 (MemSet) exceeds 1x floor (latency=0.010 ms > 0.0025 ms); Launch 2 (PadV3) is floor-bound (0.0002 ms).
    # Collapsed single-floor math would give max(0.0102, 0.005) = 0.0102 ms;
    # true causal dual launch gives 0.010 + issue_ms + 0.0025 ms.
    memset_work_ms = 0.010
    pad_work_ms = 0.0002
    stages = (
        LeafStageSpec("padding", latency_ms=memset_work_ms, keep_empty=True),
        LeafStageSpec("pad_initialize", keep_empty=True),
        LeafStageSpec("read", latency_ms=pad_work_ms, keep_empty=True),
        LeafStageSpec("write", keep_empty=True),
    )
    edges = (
        SyncEdge("padding", "pad_initialize"),
        SyncEdge("pad_initialize", "read"),
        SyncEdge("read", "write"),
    )
    lineage = CaptureAndCalibrationLineage(
        (0, 0, 0, "sp_pad_test"), ("sp_pad_test",), "pad", "ssa_vector", cann_symbols.ConstantPadNd, "AIV",
        CaptureEligibility(True, "aclgraph_full", "aclgraph_replay"),
        TheoreticalLowerBound(0.0, 0.0, 0.0),
    )
    leaf = LeafExecutionProgram(
        (0, 0, 0, "sp_pad_test"), "pad", "ssa_vector", "dag", ResourceWorkTerms(), lineage,
        StreamOverlapContract(0, "compute_main"), stages=stages, sync_edges=edges,
        floor=LowerBoundFloor(minimum_ms=2.0 * single_floor_ms, provenance="hardware_invocation"),
    )
    lowered = lower_leaf_program(leaf, hw)
    engine = Engine((Resource("die:0:stars_issue", 1.0, "ms", "fifo"),))
    start = engine.submit("start")
    done = lowered.start(engine, "sp_pad_test", start, owner="sp_pad_test")
    engine.advance()
    assert done.time is not None
    expected_ms = memset_work_ms + issue_ms + single_floor_ms
    assert done.time == pytest.approx(expected_ms, rel=1e-6)
    assert done.time > max(memset_work_ms + pad_work_ms, 2.0 * single_floor_ms)
