# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave 2B white-box physics tests for graph_rewrite D2D clones and Triton v3.6.0 engine/profiles."""

from __future__ import annotations

from dataclasses import replace

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.hub import graph_rewrite
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir import op_contracts
from mindie_agent.sim.ir.bindings import DTypeCode, ModelingError, ResolvedHardwareEnv
from mindie_agent.sim.ir.leaf_specs import (
    TritonDot,
    TritonProgramSpec,
    TritonProgramWork,
    TritonTransfer,
    VectorNormKernelSpec,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.operators.triton.engine import evaluate_triton_program
from mindie_agent.sim.prediction.operators.triton.profiles import (
    FusedGdnPrepareGeometry,
    GdnGatingGeometry,
    L2NormGeometry,
    RopeGeometry,
    TritonExtendedKernel,
    TritonKernel,
    profile_triton_kernel,
    triton_program_for_op,
)
from mindie_agent.sim.schema.step import StepRequest
from tests.sim.prediction._helpers import compile_pred_step, compose_pred_case

pytestmark = pytest.mark.tier0

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"
_NIGHTLY = StackReleasePin.ASCEND_NIGHTLY
_PREVIEW = StackReleasePin.ASCEND_QWEN4_PREVIEW


@pytest.fixture(scope="module")
def hw_a3() -> ResolvedHardwareEnv:
    return resolve_hardware_env(_A3)


@pytest.fixture(scope="module")
def hw_a5() -> ResolvedHardwareEnv:
    return resolve_hardware_env(_A5)


def test_triton_gm_spill_disables_mode4_and_uses_paired_sync(hw_a5: ResolvedHardwareEnv) -> None:
    """Even with dynamic_cv_pipeline=True on A5, GM workspace spill must bill paired_sync_ms (149 ns), not mode4."""
    dot = TritonDot(64, 64, 64, "bf16")
    mode4_ms = hw_a5.primitive_band("P13_crosscore_sync", "mode4_intra_block_ns").value / 1_000_000.0
    paired_ms = hw_a5.dispatch_envelope.value.paired_sync_ms
    assert paired_ms > mode4_ms * 20.0

    direct_work = TritonProgramWork(
        reads=(TritonTransfer(1, 4096),),
        writes=(TritonTransfer(1, 4096),),
        vector_ops=4096,
        epilogue_ops=4096,
        dots=(dot,),
        ub_working_bytes=16 * 1024,
    )
    direct_prog = evaluate_triton_program(TritonProgramSpec("mix_direct_a5", 2, direct_work), hw_a5)
    direct_stages = {stage.stage_id: stage for stage, _ in direct_prog.stage_runs()}
    assert direct_stages["wave0_dot0_0_aiv_to_aic"].latency_ms == pytest.approx(mode4_ms)
    assert direct_stages["wave0_dot0_0_aic_to_aiv"].latency_ms == pytest.approx(mode4_ms)

    # UB working bytes + dot handoff exceeds 248 KiB on A5 -> forces GM workspace spill.
    spill_work = TritonProgramWork(
        reads=(TritonTransfer(1, 4096),),
        writes=(TritonTransfer(1, 4096),),
        vector_ops=4096,
        epilogue_ops=4096,
        dots=(dot,),
        ub_working_bytes=232 * 1024,
    )
    spill_prog = evaluate_triton_program(TritonProgramSpec("mix_spill_a5", 2, spill_work), hw_a5)
    stage_ids = [stage.stage_id for stage, _ in spill_prog.stage_runs()]
    spill_stages = {stage.stage_id: stage for stage, _ in spill_prog.stage_runs()}
    assert "wave0_dot0_0_stage_operands" in spill_stages
    assert "wave0_dot0_0_spill_accumulator" in spill_stages
    assert spill_stages["wave0_dot0_0_aiv_to_aic"].latency_ms == pytest.approx(paired_ms)
    assert spill_stages["wave0_dot0_0_aic_to_aiv"].latency_ms == pytest.approx(paired_ms)
    # Sync barriers sit causally between GM write and GM read.
    assert stage_ids.index("wave0_dot0_0_stage_operands") < stage_ids.index("wave0_dot0_0_aiv_to_aic")
    assert stage_ids.index("wave0_dot0_0_aiv_to_aic") < stage_ids.index("wave0_dot0_0_load_operands")
    assert stage_ids.index("wave0_dot0_0_spill_accumulator") < stage_ids.index("wave0_dot0_0_aic_to_aiv")
    assert stage_ids.index("wave0_dot0_0_aic_to_aiv") < stage_ids.index("wave0_dot0_0_reload_accumulator")


def test_small_grid_triton_emits_p12_intracore_sync_and_compliant_floor(
    hw_a3: ResolvedHardwareEnv, hw_a5: ResolvedHardwareEnv,
) -> None:
    """Small-grid under-UB Triton kernels emit P12 flag/barrier sync and avoid A5's 0.88 us empty-vector floor."""
    rope_1 = profile_triton_kernel(TritonKernel.ROPE, RopeGeometry(1, 32, 8, 128, 64)).program
    rope_64 = profile_triton_kernel(TritonKernel.ROPE, RopeGeometry(64, 32, 8, 128, 64)).program
    gdn_1 = profile_triton_kernel(TritonExtendedKernel.FUSED_GDN_GATING, GdnGatingGeometry(1, 32, aiv_count=64)).program
    l2_4 = profile_triton_kernel(TritonExtendedKernel.L2NORM, L2NormGeometry(4, 128, aiv_count=64)).program

    a5_empty_vec_floor = dict(hw_a5.microarch.value.invocation_floors_ms)["vector"]
    a5_full_die_floor = hw_a5.dispatch_envelope.value.aiv_full_die_floor_ms
    a5_allcore_floor = hw_a5.primitive_band("P15_rts_stars", "min_kernel_floor_allcore_ns").value / 1_000_000.0
    mte2_v_ns = hw_a5.primitive_band("P12_intracore_flag", "flag_mte2_v_ns").value
    v_mte3_ns = hw_a5.primitive_band("P12_intracore_flag", "flag_v_mte3_ns").value
    barrier_ns = 1_000_000_000.0 / hw_a5.microarch.value.clock_hz

    for spec in (rope_1, gdn_1, l2_4):
        prog = evaluate_triton_program(spec, hw_a5)
        stages = {stage.stage_id: stage for stage, _ in prog.stage_runs()}
        assert "wave0_intracore_sync" in stages
        sync = stages["wave0_intracore_sync"]
        assert sync.latency_ms >= (mte2_v_ns + barrier_ns + v_mte3_ns) / 1_000_000.0
        assert sync.placement and sync.placement[0].pipe == "aiv"
        assert prog.floor.minimum_ms >= a5_full_die_floor > a5_empty_vec_floor

    prog_64 = evaluate_triton_program(rope_64, hw_a5)
    assert prog_64.floor.minimum_ms == pytest.approx(a5_allcore_floor)
    assert prog_64.floor.minimum_ms > evaluate_triton_program(rope_1, hw_a5).floor.minimum_ms

    prog_a3 = evaluate_triton_program(rope_1, hw_a3)
    stages_a3 = {stage.stage_id: stage for stage, _ in prog_a3.stage_runs()}
    assert "wave0_intracore_sync" in stages_a3
    assert prog_a3.floor.minimum_ms >= hw_a3.dispatch_envelope.value.aiv_full_die_floor_ms

    # Pure GM-sourced Cube dot with zero AIV load/compute/store emits no phantom AIV sync stage.
    pure_gm = TritonProgramWork(dots=(TritonDot(64, 64, 64, "bf16"),), ub_working_bytes=4096)
    pure_prog = evaluate_triton_program(TritonProgramSpec("pure_gm_cube", 2, pure_gm), hw_a5)
    assert not any(stage.stage_id.endswith("_intracore_sync") for stage, _ in pure_prog.stage_runs())


def test_nightly_rotary_small_d2d_clones_accounted_without_double_counting(hw_a5: ResolvedHardwareEnv) -> None:
    """ASCEND_NIGHTLY Q/K <= 400_000 B take CopyNpuToNpu D2D inline without fake TensorMove or double counting."""
    def _compile_rope(rows: int) -> tuple[dict[str, PhysicalKernelOp], PhysicalKernelOp]:
        case = compose_pred_case("qwen3-32b", _A5, options={
            "admission_mode": _PROBE, "layers": 1, "tp": 2,
            "stack_version": _NIGHTLY.value, "quant": "bf16", "graph_capture_mode": "none",
        })
        _, _, _, plan = compile_pred_step(
            case, StepRequest("prefill", tokens=rows, sequences=1, context=32, scope="model", admission_mode=_PROBE),
        )
        plan.validate_executable_abis()
        assert plan.verify_work_conservation().value.is_clean
        by_id = {k.occurrence_key[-1]: k for k in plan.kernels_by_rank[0][1]}
        return by_id, by_id["s0.l0.rope"]

    # rows=4: Q=32_768 B <= 400_000 B, K=4_096 B <= 400_000 B -> both cloned via CopyNpuToNpu D2D.
    by_4, rope_4 = _compile_rope(4)
    assert not any(by_4[p.producer_op_id].abi_binding.device_kernel_expansion == ("TensorMove",) for p in rope_4.input_ports[:2])
    assert isinstance(rope_4.spec, VectorNormKernelSpec) and rope_4.spec.triton_program.present
    prog_4 = evaluate_triton_program(rope_4.spec.triton_program.value, hw_a5, op=rope_4)
    no_clone_4 = evaluate_triton_program(profile_triton_kernel(TritonKernel.ROPE, RopeGeometry(4, 32, 4, 128, 128)).program, hw_a5)
    assert prog_4.total_work.hbm_read_bytes == no_clone_4.total_work.hbm_read_bytes + 32_768 + 4_096
    assert prog_4.total_work.hbm_write_bytes == no_clone_4.total_work.hbm_write_bytes + 32_768 + 4_096
    assert prog_4.total_work.aiv_ops == no_clone_4.total_work.aiv_ops
    program = rope_4.spec.triton_program.value
    copies = tuple(transfer for transfer in program.work.reads if transfer.pattern == "contiguous")
    assert [(copy.rows, copy.row_bytes) for copy in copies] == [(1, 32 * 128 * 2), (1, 4 * 128 * 2)]
    assert program.work.writes[:2] == copies
    assert replace(rope_4) == rope_4  # Replaying the sealed invocation must not clone twice.
    for incorrect in (copies[:1], (*copies, *copies)):
        wrong = replace(program.work, reads=(*incorrect, *program.work.reads[2:]), writes=(*incorrect, *program.work.writes[2:]))
        with pytest.raises(ModelingError, match="rotary_clone_transfer_mismatch"):
            replace(rope_4, spec=replace(rope_4.spec, triton_program=Slot.of(replace(program, work=wrong))))

    # rows=60: Q=491_520 B > 400_000 B (TensorMove), K=61_440 B <= 400_000 B (CopyNpuToNpu only for K).
    by_60, rope_60 = _compile_rope(60)
    assert by_60[rope_60.input_ports[0].producer_op_id].abi_binding.device_kernel_expansion == ("TensorMove",)
    assert by_60[rope_60.input_ports[1].producer_op_id].abi_binding.device_kernel_expansion != ("TensorMove",)
    assert isinstance(rope_60.spec, VectorNormKernelSpec) and rope_60.spec.triton_program.present
    prog_60 = evaluate_triton_program(rope_60.spec.triton_program.value, hw_a5, op=rope_60)
    k_only_60 = evaluate_triton_program(
        profile_triton_kernel(TritonKernel.ROPE, RopeGeometry(60, 32, 4, 128, 128, clone_key=True)).program, hw_a5,
    )
    assert prog_60.total_work.hbm_read_bytes == k_only_60.total_work.hbm_read_bytes
    assert prog_60.total_work.hbm_write_bytes == k_only_60.total_work.hbm_write_bytes

    # rows=400: both Q and K > 400_000 B (both have standalone TensorMove -> zero inline clone transfers).
    by_400, rope_400 = _compile_rope(400)
    assert all(by_400[p.producer_op_id].abi_binding.device_kernel_expansion == ("TensorMove",) for p in rope_400.input_ports[:2])
    assert isinstance(rope_400.spec, VectorNormKernelSpec) and rope_400.spec.triton_program.present
    prog_400 = evaluate_triton_program(rope_400.spec.triton_program.value, hw_a5, op=rope_400)
    no_clone_400 = evaluate_triton_program(profile_triton_kernel(TritonKernel.ROPE, RopeGeometry(400, 32, 4, 128, 128)).program, hw_a5)
    assert prog_400.total_work.hbm_read_bytes == no_clone_400.total_work.hbm_read_bytes
    assert prog_400.total_work.hbm_write_bytes == no_clone_400.total_work.hbm_write_bytes


def test_graph_rewrite_allreduce_respects_capture_bucket_and_release_pin() -> None:
    """Captured AllReduce crossing 400_000 B via bucket padding emits TensorMove on ASCEND_NIGHTLY only."""
    case = compose_pred_case("qwen3-32b", _A5, options={
        "admission_mode": _PROBE, "layers": 1, "tp": 2,
        "stack_version": _NIGHTLY.value, "quant": "bf16", "graph_capture_mode": "none",
    })
    _, _, _, plan = compile_pred_step(
        case, StepRequest("decode", tokens=1, sequences=1, context=32, scope="model", admission_mode=_PROBE),
    )
    feature_plan = plan.feature_plan.value

    src = LogicalOpNode(
        op_id="s0.l0.output", semantic_kind="gemm", layer_idx=0, role="decode",
        logical_inputs=(), logical_outputs=(TensorSpec("output", (32, 5120), DTypeCode.BF16, 327_680),),
        data_deps=(), control_deps=(), quant_role="gemm",
    )
    ar_small = LogicalOpNode(
        op_id="s0.l0.tp_attn", semantic_kind="tp_allreduce", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("output", (32, 5120), DTypeCode.BF16, 327_680),),
        logical_outputs=(TensorSpec("output", (32, 5120), DTypeCode.BF16, 327_680),),
        data_deps=("s0.l0.output",), control_deps=(), quant_role="tp_allreduce",
        input_producers=((0, "s0.l0.output", "output"),),
    )
    # Uncaptured 327_680 B <= 400_000 B takes CopyNpuToNpu (no AICore TensorMove node).
    uncap = graph_rewrite.apply_release_track_isolation_logical(
        (src, ar_small), soc_arch="A5", feature_plan=feature_plan, stack_revision=_NIGHTLY.value,
    )
    assert "s0.l0.tp_attn.nightly_tensor_move" not in {n.op_id for n in uncap}

    # Captured bucket=48 -> 48 * 5120 * 2 = 491_520 B > 400_000 B -> emits TensorMove on NIGHTLY, not PREVIEW.
    ar_bucketed = LogicalOpNode(
        op_id=ar_small.op_id, semantic_kind=ar_small.semantic_kind, layer_idx=0, role="decode",
        logical_inputs=ar_small.logical_inputs, logical_outputs=ar_small.logical_outputs,
        data_deps=ar_small.data_deps, control_deps=(), quant_role="tp_allreduce",
        input_producers=ar_small.input_producers,
        capture=Slot.of(op_contracts.PhysicalCaptureDeclaration(
            graph_captured=Slot.of(True), graph_physical_query_rows=Slot.of(48),
        )),
    )
    cap_nightly = graph_rewrite.apply_release_track_isolation_logical(
        (src, ar_bucketed), soc_arch="A5", feature_plan=feature_plan, stack_revision=_NIGHTLY.value,
    )
    assert "s0.l0.tp_attn.nightly_tensor_move" in {n.op_id for n in cap_nightly}
    cap_preview = graph_rewrite.apply_release_track_isolation_logical(
        (src, ar_bucketed), soc_arch="A5", feature_plan=feature_plan, stack_revision=_PREVIEW.value,
    )
    assert "s0.l0.tp_attn.nightly_tensor_move" not in {n.op_id for n in cap_preview}


def test_fused_gdn_prepare_triton_profile_and_inplace_copy_binding(hw_a5: ResolvedHardwareEnv) -> None:
    """fused_gdn_prepare_kernel tiles per vllm_ascend/ops/triton/fla/fused_gdn_prepare.py and binds aclnnInplaceCopy."""
    dec_2 = profile_triton_kernel(
        TritonExtendedKernel.FUSED_GDN_PREPARE, FusedGdnPrepareGeometry(2, 2560, 1536, 12),
    ).program
    mid_32 = profile_triton_kernel(
        TritonExtendedKernel.FUSED_GDN_PREPARE, FusedGdnPrepareGeometry(32, 2560, 1536, 12),
    ).program
    long_narrow = profile_triton_kernel(
        TritonExtendedKernel.FUSED_GDN_PREPARE, FusedGdnPrepareGeometry(8192, 2048, 1024, 8),
    ).program
    wide_fp32 = profile_triton_kernel(
        TritonExtendedKernel.FUSED_GDN_PREPARE, FusedGdnPrepareGeometry(4, 4096, 2048, 16, element_bytes=4),
    ).program
    assert dec_2.grid_programs == 2
    assert mid_32.grid_programs == 16
    assert long_narrow.grid_programs == 2048
    assert wide_fp32.grid_programs == 16

    # Real compiled PhysicalKernelOp has implementation_id='aclnnInplaceCopy', aclnn_symbol='fused_gdn_prepare_kernel'.
    case = compose_pred_case("qwen3.8-27b", _A5, options={
        "admission_mode": _PROBE, "layers": 1, "tp": 4,
        "stack_version": _NIGHTLY.value, "quant": "w8a8_dynamic", "graph_capture_mode": "none",
    })
    _, _, _, plan = compile_pred_step(
        case, StepRequest("decode", tokens=1, sequences=2, context=32, scope="model", admission_mode=_PROBE),
    )
    prep_op = next(k for k in plan.kernels_by_rank[0][1] if k.abi_binding.aclnn_symbol == "fused_gdn_prepare_kernel")
    assert prep_op.abi_binding.implementation_id == "aclnnInplaceCopy"
    assert prep_op.abi_binding.launch_path == "triton"

    spec = triton_program_for_op(prep_op)
    assert spec.implementation_id == TritonExtendedKernel.FUSED_GDN_PREPARE
    assert spec.grid_programs == 2
    prog = evaluate_triton_program(spec, hw_a5, op=prep_op)
    assert prog.implementation_id == "fused_gdn_prepare_kernel"
    assert prog.total_work.hbm_read_bytes > 0 and prog.total_work.hbm_write_bytes > 0
    assert any(stage.stage_id == "wave0_intracore_sync" for stage, _ in prog.stage_runs())
    assert prog.floor.minimum_ms >= hw_a5.dispatch_envelope.value.aiv_full_die_floor_ms
