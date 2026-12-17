# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Stage 3b end-to-end tests for affine Slice/Cast/AsStrided materialization and guards."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import pytest
from _support.clean_step import (
    build_clean_spec,
    compose_clean_case,
    evaluate_clean_step,
    step_request_to_workload,
)
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.stage_e_admission import ProvenanceTier, SimulationAdmissionMode
from mindie_agent.sim.frontend.driver import build_logical_graph, compile_logical_step
from mindie_agent.sim.hub.abi_resolver import load_cann_abi_snapshot
from mindie_agent.sim.hub.graph_rewrite import bind_affine_transfer
from mindie_agent.sim.hub.lowering.values import prepare_rank_inputs
from mindie_agent.sim.ir.affine_legalize import (
    AffinePortRealization,
    AffineTransfer,
    AliasZeroCopyWitness,
    AuthorizedBitRegion,
    BitAffineIndexMap,
    BitAffineLayout,
    ConsumerPortContract,
    ExplicitCapabilityGap,
    MaterializeGlueOpWitness,
    legalize_affine_edge,
)
from mindie_agent.sim.ir.bindings import DTypeCode, SortedLabels
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.operators.vector.leaf import VectorPhysicsKernel
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.step import OriginStepEvaluation, StepRequest
from mindie_agent.sim.schema.workload import RequestView
from mindie_agent.sim.spec import DecodeRequest

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalKernelPlan

pytestmark = pytest.mark.tier1

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3_9362 = "Ascend910_9362"
_A3_9382 = "Ascend910_9382"
_A5_9582 = "Ascend950DT_9582"

_BF16_BITS = 16
_BF16_BYTES = 2
_FP32_BITS = 32
_FP32_BYTES = 4
_ALIGN_BITS = 8
_PACKED_COLS = 64
_SLICE_COLS = 16
_SLICE_OFFSET_COLS = 32
_MULTI_ROWS = 4
_SINGLE_ROW = 1
_DECODE_CONTEXT = 512
_LAYERS_4 = 4
_MTP_PROPOSAL_TOKENS = 3
_ROLLBACK_TAIL_CAPACITY = 8
_ROLLBACK_CONTEXT = 64
_ROLLBACK_Q_LEN = 2
_MAX_MODEL_LEN = 1024


@dataclass(frozen=True, slots=True)
class _BindingOptions:
    options: Mapping[str, object]


def _packed_layout(rows: int) -> tuple[BitAffineLayout, AuthorizedBitRegion]:
    alloc_bits = rows * _PACKED_COLS * _BF16_BITS
    layout = BitAffineLayout(
        "packed_proj", alloc_bits, _BF16_BITS, 0,
        (rows, _PACKED_COLS), (_PACKED_COLS * _BF16_BITS, _BF16_BITS),
        _BF16_BITS, DTypeCode.BF16,
    )
    auth = AuthorizedBitRegion("proj", "output", 1, 0, alloc_bits)
    return layout, auth


def _evaluate_and_verify_vector_physics(
    model_name: str,
    sku: str,
    options: Mapping[str, object],
    step_request: StepRequest,
    *,
    fp32_indexer_weights: bool = False,
) -> tuple[PhysicalKernelPlan, tuple[PhysicalKernelOp, ...]]:
    if fp32_indexer_weights:
        spec = build_clean_spec(model_name, sku, options={**options, "admission_mode": _PROBE})
        scenario = resolve_scenario(spec, enforce_production_admission=False)
        quant = scenario.model_spec.quant.value
        overrides = dict(quant.category_overrides)
        overrides["indexer.weights"] = (("activation_format", "fp32"), ("weight_format", "fp32"))
        updated = replace(quant, category_overrides=tuple(sorted(overrides.items())))
        scenario = replace(scenario, model_spec=replace(scenario.model_spec, quant=Slot.of(updated)))
        step = resolve_step(scenario, step_request_to_workload(step_request, scenario=scenario))
        plan = compile_logical_step(step).physical_plan
    else:
        case = compose_clean_case(model_name, sku, options={**options, "admission_mode": _PROBE})
        result = evaluate_clean_step(case, step_request)
        assert isinstance(result, OriginStepEvaluation)
        plan = result.physical_plan
    plan.validate_executable_abis()
    conservation = plan.verify_work_conservation()
    assert conservation.present and conservation.value.is_clean
    kernels = plan.kernels_by_rank[0][1]
    leaf_kernel = VectorPhysicsKernel()
    for kernel in kernels:
        if kernel.spec.kind == "vector_norm" and kernel.spec.affine_transfer.present:
            transfer = kernel.spec.affine_transfer.value
            program = leaf_kernel.build_program(kernel, plan.hardware_env)
            assert program.total_work.hbm_read_bytes > 0
            assert program.total_work.hbm_write_bytes == transfer.destination.payload_bytes
            if transfer.kind == "Cast":
                assert program.total_work.aiv_ops > 0
            else:
                assert program.total_work.aiv_ops == 0
    return plan, kernels


def _affine_map(kernels: tuple[PhysicalKernelOp, ...]) -> dict[str, tuple[str, ...]]:
    return {
        kernel.occurrence_key[-1]: kernel.abi_binding.device_kernel_expansion
        for kernel in kernels
        if ".affine." in kernel.occurrence_key[-1]
    }


def test_legalize_affine_edge_strided_cast_two_stage_collapse_and_fail_closed() -> None:
    strided_index = BitAffineIndexMap(
        (_MULTI_ROWS, _SLICE_COLS),
        _SLICE_OFFSET_COLS * _BF16_BITS,
        (_PACKED_COLS * _BF16_BITS, _BF16_BITS),
        _BF16_BITS,
    )
    layout_multi, auth_multi = _packed_layout(_MULTI_ROWS)
    realization = AffinePortRealization(
        "output", Slot.of(strided_index), required_dtype=DTypeCode.FP32, accepts_strided=False,
    )
    verdict_multi = legalize_affine_edge(
        layout_multi, auth_multi,
        ConsumerPortContract(
            "consumer", "output", DTypeCode.FP32, _ALIGN_BITS,
            accepts_strided=False, realization=Slot.of(realization),
        ),
    )
    assert isinstance(verdict_multi, MaterializeGlueOpWitness)
    assert tuple(stage.kind for stage in verdict_multi.before_stages) == ("Slice", "Cast")
    slice_stage, cast_stage = verdict_multi.before_stages
    assert slice_stage.aclnn_symbol == cann_symbols.Contiguous
    assert slice_stage.source.dtype == DTypeCode.BF16
    assert slice_stage.destination.dense and slice_stage.destination.dtype == DTypeCode.BF16
    assert cast_stage.aclnn_symbol == cann_symbols.Cast
    assert cast_stage.source == slice_stage.destination
    assert cast_stage.destination.shape == (_MULTI_ROWS, _SLICE_COLS)
    assert cast_stage.destination.dtype == DTypeCode.FP32
    assert cast_stage.destination.elem_bits == _FP32_BITS

    single_index = BitAffineIndexMap(
        (_SINGLE_ROW, _SLICE_COLS),
        _SLICE_OFFSET_COLS * _BF16_BITS,
        (_PACKED_COLS * _BF16_BITS, _BF16_BITS),
        _BF16_BITS,
    )
    layout_single, auth_single = _packed_layout(_SINGLE_ROW)
    single_realization = AffinePortRealization(
        "output", Slot.of(single_index), required_dtype=DTypeCode.FP32, accepts_strided=False,
    )
    verdict_single = legalize_affine_edge(
        layout_single, auth_single,
        ConsumerPortContract(
            "consumer", "output", DTypeCode.FP32, _ALIGN_BITS,
            accepts_strided=False, realization=Slot.of(single_realization),
        ),
    )
    assert isinstance(verdict_single, MaterializeGlueOpWitness)
    assert tuple(stage.kind for stage in verdict_single.before_stages) == ("Cast",)
    assert verdict_single.before_stages[0].aclnn_symbol == cann_symbols.Cast

    same_dtype = AffinePortRealization("output", Slot.of(single_index), accepts_strided=False)
    verdict_zero = legalize_affine_edge(
        layout_single, auth_single,
        ConsumerPortContract(
            "consumer", "output", DTypeCode.BF16, _ALIGN_BITS,
            accepts_strided=False, realization=Slot.of(same_dtype),
        ),
    )
    assert isinstance(verdict_zero, AliasZeroCopyWitness)

    non_rect_index = BitAffineIndexMap(
        (_MULTI_ROWS, _SLICE_COLS),
        _SLICE_OFFSET_COLS * _BF16_BITS,
        (0, _BF16_BITS),
        _BF16_BITS,
    )
    verdict_non_rect = legalize_affine_edge(
        layout_multi, auth_multi,
        ConsumerPortContract(
            "consumer", "output", DTypeCode.FP32, _ALIGN_BITS,
            accepts_strided=False,
            realization=Slot.of(AffinePortRealization(
                "output", Slot.of(non_rect_index), required_dtype=DTypeCode.FP32, accepts_strided=False,
            )),
        ),
    )
    assert isinstance(verdict_non_rect, ExplicitCapabilityGap)
    assert verdict_non_rect.reason == "unproved_affine_strided_cast"

    verdict_explicit_slice = legalize_affine_edge(
        layout_multi, auth_multi,
        ConsumerPortContract(
            "consumer", "output", DTypeCode.FP32, _ALIGN_BITS,
            accepts_strided=False,
            realization=Slot.of(AffinePortRealization(
                "output", Slot.of(strided_index), required_dtype=DTypeCode.FP32,
                accepts_strided=False, intent="slice",
            )),
        ),
    )
    assert isinstance(verdict_explicit_slice, ExplicitCapabilityGap)
    assert verdict_explicit_slice.reason == "unsupported_affine_strided_cast"


# Eight full A3/A5 decode, MTP, and FP32-indexer compiles exceed 30s tier1 budget on ARM workers.
@pytest.mark.case_timeout(90)
def test_glm53_flash_a3_and_a5_kda_mla_mtp_and_indexer_weight_guards() -> None:
    a3_opts = {"layers": _LAYERS_4, "tp": 2, "ep": 2, "dp": 1, "quant": "w8a8", "kv_cache_dtype": "bf16"}
    a5_opts = {"layers": _LAYERS_4, "tp": 4, "ep": 4, "dp": 1, "quant": "w8a8_mxfp8", "kv_cache_dtype": "int8"}

    _, a3_bs1 = _evaluate_and_verify_vector_physics(
        "glm-5.3-flash", _A3_9362, a3_opts,
        StepRequest("decode", 1, _DECODE_CONTEXT, _SINGLE_ROW, scope="model", admission_mode=_PROBE),
    )
    # The KPool caller streams FP32 head weights on both pinned stacks.
    kpool_casts = {
        "s0.l3.index_weights.affine.before.norm.0": ("Cast",),
        "s0.l3.index_weights_scale.affine.before.output.0": ("Cast",),
    }
    assert _affine_map(a3_bs1) == kpool_casts

    _, a3_bs4 = _evaluate_and_verify_vector_physics(
        "glm-5.3-flash", _A3_9362, a3_opts,
        StepRequest("decode", 1, _DECODE_CONTEXT, _MULTI_ROWS, scope="model", admission_mode=_PROBE),
    )
    a3_aff = _affine_map(a3_bs4)
    assert a3_aff["s0.l0.kda_gate_a_slice.affine.before.output.0"] == ("Slice",)
    assert a3_aff["s0.l0.kda_decay_a_slice.affine.before.output.0"] == ("Slice",)
    assert a3_aff["s0.l0.kda_qkv_slice.affine.before.output.0"] == ("Slice",)
    assert a3_aff["s0.l0.kda_beta_slice.affine.before.output.0"] == ("Slice",)
    assert a3_aff["s0.l3.q_a_slice.affine.before.output.0"] == ("Slice",)
    assert a3_aff["s0.l3.kv_norm.affine.before.output.0"] == ("Slice",)
    # Guard #3 (gate_rank > 0 -> no AsStrided), Guard #5 (NoPE -> no q_nope/q_rope), Guard #6 (FP32 KPool weights).
    assert not any(exp == ("AsStrided",) for exp in a3_aff.values())
    assert not any(".q_nope." in op_id or ".q_rope." in op_id for op_id in a3_aff)
    assert {name: exp for name, exp in a3_aff.items() if "index_weights" in name} == kpool_casts
    scale, = (k for k in a3_bs4 if k.occurrence_key[-1].endswith(".index_weights_scale"))
    assert scale.abi_binding.aclnn_symbol == cann_symbols.Mul

    _, a5_bs1 = _evaluate_and_verify_vector_physics(
        "glm-5.3-flash", _A5_9582, a5_opts,
        StepRequest("decode", 1, _DECODE_CONTEXT, _SINGLE_ROW, scope="model", admission_mode=_PROBE),
    )
    a5_bs1_aff = _affine_map(a5_bs1)
    assert not any(
        tag in op_id for op_id in a5_bs1_aff
        for tag in ("kda_gate_a_slice", "kda_decay_a_slice", "kda_qkv_slice", "kda_beta_slice", "q_a_slice", "kv_norm")
    )

    _, a5_bs4 = _evaluate_and_verify_vector_physics(
        "glm-5.3-flash", _A5_9582, a5_opts,
        StepRequest("decode", 1, _DECODE_CONTEXT, _MULTI_ROWS, scope="model", admission_mode=_PROBE),
    )
    a5_aff = _affine_map(a5_bs4)
    # Guard #1: A5 MatMulV3 accepts strided inputs -> zero phantom Slices on linear_gate_b / linear_decay_b.
    assert not any("kda_gate_a_slice" in op_id or "kda_decay_a_slice" in op_id for op_id in a5_aff)
    assert a5_aff["s0.l0.kda_qkv_slice.affine.before.output.0"] == ("Slice",)
    assert a5_aff["s0.l0.kda_beta_slice.affine.before.output.0"] == ("Slice",)
    assert a5_aff["s0.l3.q_a_slice.affine.before.output.0"] == ("Slice",)
    assert a5_aff["s0.l3.kv_norm.affine.before.output.0"] == ("Slice",)
    assert not any(exp == ("AsStrided",) for exp in a5_aff.values())

    # Guard #2: RecoverSSM verify on MTP must NOT emit kda_beta_slice.
    for sku, opts in ((_A3_9362, a3_opts), (_A5_9582, a5_opts)):
        _, mtp_kernels = _evaluate_and_verify_vector_physics(
            "glm-5.3-flash", sku,
            {**opts, "spec_method": "mtp", "mtp_proposal_tokens": _MTP_PROPOSAL_TOKENS, "recover_ssm": True},
            StepRequest("decode", 1 + _MTP_PROPOSAL_TOKENS, _DECODE_CONTEXT, 2, scope="model", admission_mode=_PROBE),
        )
        mtp_aff = _affine_map(mtp_kernels)
        assert not any("kda_beta_slice" in op_id for op_id in mtp_aff)
        assert mtp_aff["s0.l0.kda_qkv_slice.affine.before.output.0"] == ("Slice",)

    # Guard #6 positive path: FP32 indexer.weights emits input Cast(BF16->FP32) + output Cast(FP32->BF16) + Muls on A3 & A5.
    for sku, opts in ((_A3_9362, a3_opts), (_A5_9582, a5_opts)):
        _, fp32_kernels = _evaluate_and_verify_vector_physics(
            "glm-5.3-flash", sku, opts,
            StepRequest("decode", 1, _DECODE_CONTEXT, _MULTI_ROWS, scope="model", admission_mode=_PROBE),
            fp32_indexer_weights=True,
        )
        fp32_aff = _affine_map(fp32_kernels)
        assert any(
            op_id.startswith("s0.l3.index_weights.affine.before.") and exp == ("Cast",)
            for op_id, exp in fp32_aff.items()
        )
        assert fp32_aff["s0.l3.index_weights_scale.affine.before.output.0"] == ("Cast",)
        scale_op = next(k for k in fp32_kernels if k.occurrence_key[-1] == "s0.l3.index_weights_scale")
        assert scale_op.abi_binding.aclnn_symbol == cann_symbols.Mul


def test_kimi_k31_a3_bf16_and_a5_mxfp_guards_and_vector_physics() -> None:
    a3_opts = {"layers": _LAYERS_4, "tp": 4, "ep": 4, "dp": 1, "quant": "bf16"}
    a5_opts = {"layers": _LAYERS_4, "tp": 4, "ep": 4, "dp": 1, "quant": "w4a8_mxfp"}

    _, a3_bs1 = _evaluate_and_verify_vector_physics(
        "kimi-k3.1", _A3_9382, a3_opts,
        StepRequest("decode", 1, _DECODE_CONTEXT, _SINGLE_ROW, scope="model", admission_mode=_PROBE),
    )
    a3_bs1_aff = _affine_map(a3_bs1)
    assert a3_bs1_aff["s0.l0.linear_beta_sigmoid.affine.before.output.0"] == ("Cast",)
    assert "s0.l0.linear_beta_sigmoid.affine.before.output.1" not in a3_bs1_aff
    assert not any("kda_decay_a_slice" in op_id or "kda_qkv_slice" in op_id for op_id in a3_bs1_aff)
    assert not any(exp == ("AsStrided",) for exp in a3_bs1_aff.values())
    assert not any(op_id.startswith(("s0.l3.q_a.", "s0.l3.kv_norm.", "s0.l3.index_weights.")) for op_id in a3_bs1_aff)
    # Guard #5: q_nope and q_rope fire even at bs==1 because heads > 1.
    assert a3_bs1_aff["s0.l3.q_nope.affine.before.output.0"] == ("Slice",)
    assert a3_bs1_aff["s0.l3.q_rope.affine.before.output.0"] == ("Slice",)
    # Guard #7: BF16 indexer on A3 collapses index_norm input to single Cast at bs==1 + FP32->BF16 output Cast.
    assert a3_bs1_aff["s0.l3.index_norm.affine.before.output.0"] == ("Cast",)
    assert "s0.l3.index_norm.affine.before.output.1" not in a3_bs1_aff
    assert a3_bs1_aff["s0.l3.index_norm_output.affine.before.norm.0"] == ("Cast",)

    _, a3_bs4 = _evaluate_and_verify_vector_physics(
        "kimi-k3.1", _A3_9382, a3_opts,
        StepRequest("decode", 1, _DECODE_CONTEXT, _MULTI_ROWS, scope="model", admission_mode=_PROBE),
    )
    a3_bs4_aff = _affine_map(a3_bs4)
    assert a3_bs4_aff["s0.l0.kda_decay_a_slice.affine.before.output.0"] == ("Slice",)
    assert a3_bs4_aff["s0.l0.kda_qkv_slice.affine.before.output.0"] == ("Slice",)
    assert a3_bs4_aff["s0.l0.linear_beta_sigmoid.affine.before.output.0"] == ("Slice",)
    assert a3_bs4_aff["s0.l0.linear_beta_sigmoid.affine.before.output.1"] == ("Cast",)
    assert a3_bs4_aff["s0.l0.kda_output_gate_slice.affine.before.output.0"] == ("AsStrided",)
    assert a3_bs4_aff["s0.l3.q_a.affine.before.output.0"] == ("Slice",)
    assert a3_bs4_aff["s0.l3.kv_norm.affine.before.output.0"] == ("Slice",)
    assert a3_bs4_aff["s0.l3.q_nope.affine.before.output.0"] == ("Slice",)
    assert a3_bs4_aff["s0.l3.q_rope.affine.before.output.0"] == ("Slice",)
    assert a3_bs4_aff["s0.l3.index_weights.affine.before.output.0"] == ("Slice",)
    assert a3_bs4_aff["s0.l3.index_norm.affine.before.output.0"] == ("Slice",)
    assert a3_bs4_aff["s0.l3.index_norm.affine.before.output.1"] == ("Cast",)
    assert a3_bs4_aff["s0.l3.index_norm_output.affine.before.norm.0"] == ("Cast",)
    assert not any(k.occurrence_key[-1].endswith(".index_weights_scale") for k in a3_bs4)

    _, a5_bs1 = _evaluate_and_verify_vector_physics(
        "kimi-k3.1", _A5_9582, a5_opts,
        StepRequest("decode", 1, _DECODE_CONTEXT, _SINGLE_ROW, scope="model", admission_mode=_PROBE),
    )
    a5_bs1_aff = _affine_map(a5_bs1)
    # Guard #4 & #5: MlaPrologV3 active on A5 -> zero q_a, kv_norm, q_nope, q_rope slices.
    assert not any(
        tag in op_id for op_id in a5_bs1_aff
        for tag in ("q_a", "kv_norm", "q_nope", "q_rope", "index_weights")
    )
    # Guard #7: A5 BF16 indexer now emits FP32 index_norm Cast pair.
    assert a5_bs1_aff["s0.l3.index_norm.affine.before.output.0"] == ("Cast",)
    assert a5_bs1_aff["s0.l3.index_norm_output.affine.before.norm.0"] == ("Cast",)

    _, a5_bs4 = _evaluate_and_verify_vector_physics(
        "kimi-k3.1", _A5_9582, a5_opts,
        StepRequest("decode", 1, _DECODE_CONTEXT, _MULTI_ROWS, scope="model", admission_mode=_PROBE),
    )
    a5_bs4_aff = _affine_map(a5_bs4)
    # Guard #1: A5 MatMulV3 -> zero kda_decay_a_slice.
    assert not any("kda_decay_a_slice" in op_id for op_id in a5_bs4_aff)
    assert not any(tag in op_id for op_id in a5_bs4_aff for tag in ("q_a", "kv_norm", "q_nope", "q_rope"))
    assert a5_bs4_aff["s0.l3.index_weights.affine.before.output.0"] == ("Slice",)
    assert a5_bs4_aff["s0.l3.index_norm.affine.before.output.0"] == ("Slice",)
    assert a5_bs4_aff["s0.l3.index_norm.affine.before.output.1"] == ("Cast",)
    assert a5_bs4_aff["s0.l3.index_norm_output.affine.before.norm.0"] == ("Cast",)

    # Guard #3: Kimi-K3.1 A5 mixed KDA (kda_input_projection active) must emit ZERO kda_output_gate_slice AsStrided.
    _, mixed_kda = _evaluate_and_verify_vector_physics(
        "Eco-Tech/Kimi-K3.1-Pro-w4a8-mxfp", _A5_9582,
        {"layers": _LAYERS_4, "tp": 4, "ep": 4, "dp": 1},
        StepRequest("decode", 1, _DECODE_CONTEXT, _MULTI_ROWS, scope="model", admission_mode=_PROBE),
    )
    assert not any("kda_output_gate_slice" in op_id for op_id in _affine_map(mixed_kda))


def test_quantized_indexer_guard7_and_keypool_rollback_fp32_output() -> None:
    ds_opts = {
        "layers": _LAYERS_4, "tp": 2, "dp": 2, "ep": 4, "quant": "w8a8", "indexer_kv_dtype": "int8",
        "sp": False, "graph_capture_mode": "full_decode_only",
    }
    _, ds_bs1 = _evaluate_and_verify_vector_physics(
        "deepseek-v3.2", _A3_9362, ds_opts,
        StepRequest("decode", 1, _DECODE_CONTEXT, _SINGLE_ROW, scope="model", admission_mode=_PROBE),
    )
    ds_bs1_aff = _affine_map(ds_bs1)
    assert not any(op_id.startswith("s0.l0.index_norm.") for op_id in ds_bs1_aff)

    _, ds_bs2 = _evaluate_and_verify_vector_physics(
        "deepseek-v3.2", _A3_9362, ds_opts,
        StepRequest("decode", 1, _DECODE_CONTEXT, 2, scope="model", admission_mode=_PROBE),
    )
    ds_bs2_aff = _affine_map(ds_bs2)
    assert ds_bs2_aff["s0.l0.index_norm.affine.before.output.0"] == ("Slice",)
    assert "s0.l0.index_norm.affine.before.output.1" not in ds_bs2_aff
    assert not any("index_norm_output" in op_id for op_id in ds_bs2_aff)

    # Clean-sheet GLM-5.3-Flash DSA indexer lowering verifies affine legalization on rank 0.
    views = (
        RequestView("r0", _ROLLBACK_Q_LEN, _ROLLBACK_CONTEXT, True, "decode"),
        RequestView("r1", _ROLLBACK_Q_LEN, _ROLLBACK_CONTEXT, True, "decode"),
    )
    scenario = resolve_scenario(build_clean_spec(
        "glm-5.3-flash", _A3_9362, options={
            "admission_mode": _PROBE, "layers": _LAYERS_4, "tp": 2, "ep": 2,
            "max_model_len": _MAX_MODEL_LEN, "language_model_only": True,
        },
    ))
    built = build_logical_graph(resolve_step(scenario, DecodeRequest(bs=2, ctx=_ROLLBACK_CONTEXT, request_views=views)))
    rank_nodes = built.nodes_by_rank[0][1]
    assert any(op.semantic_kind == "indexer" for op in rank_nodes)
    rank_inputs = prepare_rank_inputs(0, rank_nodes)
    assert isinstance(rank_inputs.affine.transfers, dict)


def test_analytic_index_pool_honors_native_layer_norm_without_unsliced_cast() -> None:
    views = (
        RequestView("r0", _ROLLBACK_Q_LEN, _ROLLBACK_CONTEXT, True, "decode"),
        RequestView("r1", _ROLLBACK_Q_LEN, _ROLLBACK_CONTEXT, True, "decode"),
    )
    scenario = resolve_scenario(build_clean_spec(
        "deepseek-v3.2", _A3_9362, options={
            "admission_mode": _PROBE, "layers": _LAYERS_4, "tp": 2, "ep": 2,
            "indexer_kv_dtype": "int8", "max_model_len": _MAX_MODEL_LEN,
        },
    ))
    built = build_logical_graph(resolve_step(scenario, DecodeRequest(bs=2, ctx=_ROLLBACK_CONTEXT, request_views=views)))
    rank_nodes = built.nodes_by_rank[0][1]
    assert any(op.op_id.endswith(".index_k_norm") or op.op_id.endswith(".index_norm") for op in rank_nodes)
    rank_inputs = prepare_rank_inputs(0, rank_nodes)
    assert not any(
        op_id.startswith("s0.l3.index_norm.affine.") and transfer.kind == "Cast"
        for op_id, transfer in rank_inputs.affine.transfers.items()
    )


def test_ideal_target_affine_transfer_binding_and_snapshot_invariance() -> None:
    layout, _ = _packed_layout(_MULTI_ROWS)
    strided = BitAffineLayout(
        "packed_proj", layout.alloc_bits, _BF16_BITS, _SLICE_OFFSET_COLS * _BF16_BITS,
        (_MULTI_ROWS, _SLICE_COLS), (_PACKED_COLS * _BF16_BITS, _BF16_BITS), _BF16_BITS, DTypeCode.BF16,
    )
    packed = BitAffineLayout(
        "dense_slice", _MULTI_ROWS * _SLICE_COLS * _BF16_BITS, _BF16_BITS, 0,
        (_MULTI_ROWS, _SLICE_COLS), (_SLICE_COLS * _BF16_BITS, _BF16_BITS), _BF16_BITS, DTypeCode.BF16,
    )
    transfer = AffineTransfer("Slice", strided, packed, cann_symbols.Contiguous)
    snapshot = load_cann_abi_snapshot("A5")
    empty_snapshot = replace(snapshot, available_symbols=SortedLabels(), entries=(), entries_by_symbol=())

    shipping = bind_affine_transfer(transfer, snapshot, "A5")
    assert shipping.binding_origin == "auto_default"
    assert shipping.abi_verification_basis == "range_inferred_shipping"
    assert shipping.device_kernel_expansion == ("Slice",)
    with pytest.raises(ModelingError, match="affine_device_abi_unavailable:A5:Slice:aclnnContiguous"):
        bind_affine_transfer(transfer, empty_snapshot, "A5")

    ideal_from_shipping = bind_affine_transfer(transfer, snapshot, "A5", ideal=True)
    ideal_from_empty = bind_affine_transfer(transfer, empty_snapshot, "A5", ideal=True)
    assert ideal_from_shipping == ideal_from_empty
    assert ideal_from_shipping.binding_origin == "ideal_hardware_primitive"
    assert ideal_from_shipping.abi_verification_basis == "theoretical_hardware_envelope"
    assert ideal_from_shipping.device_kernel_expansion == ("Slice",)

    ideal_case = compose_clean_case(
        "bailing-v3", _A5_9582,
        options={"runtime_stack": "ideal-target", "quant": "bf16", "layers": _LAYERS_4, "admission_mode": _PROBE},
    )
    result = evaluate_clean_step(
        ideal_case,
        StepRequest("decode", 1, _DECODE_CONTEXT, _SINGLE_ROW, scope="model", admission_mode=_PROBE),
    )
    assert isinstance(result, OriginStepEvaluation)
    assert result.provenance_tier == ProvenanceTier.THEORETICAL_UPPER_BOUND
    result.physical_plan.validate_executable_abis()
    kernels = result.physical_plan.kernels_by_rank[0][1]
    affine_kernels = tuple(k for k in kernels if k.spec.kind == "vector_norm" and k.spec.affine_transfer.present)
    assert any(k.occurrence_key[-1] == "s0.l3.q_nope.affine.before.output.0" for k in affine_kernels)
    assert {k.abi_binding.binding_origin for k in kernels} == {"ideal_hardware_primitive"}
    assert {k.abi_binding.abi_verification_basis for k in kernels} == {"theoretical_hardware_envelope"}
