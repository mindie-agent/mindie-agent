# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock parity tests for GLM-5.3-Flash quantized MTP, KeyPool reuse, KDA scatter, and MoE scale gather."""

from __future__ import annotations

import os
from dataclasses import replace

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.catalog import load_model
from mindie_agent.sim.catalog.checkpoint_reader import lookup_curated_checkpoint
from mindie_agent.sim.frontend.driver import (
    FrontendCompiledStep,
    admit_and_compile_step,
    compile_logical_step,
)
from mindie_agent.sim.ir.bindings import DTypeCode, ModelingError
from mindie_agent.sim.ir.physical_plan import VectorNormKernelSpec, kernel_work_totals
from mindie_agent.sim.resolve import ResolvedScenario, resolve_step
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.spec.requests import VerifyRequest
from tests.sim.prediction._helpers import (
    PredStepEvaluation,
    compose_pred_case,
    evaluate_pred_step,
    resolve_pred_invocation,
    resolve_pred_scenario,
)

pytestmark = pytest.mark.tier1

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_PROMPT_4K = 4096
_PROMPT_512 = 512
_OUTPUT_TOKENS = 48
_MTP_STEPS = 3
_QUERY_TOKENS_MTP3 = 1 + _MTP_STEPS
_DECODE_BATCH = 4
_ALLGATHER_LOCAL_ROWS = 16
_LAYERS_16 = 16
_LAYERS_8 = 8
_DP_2 = 2
_TP_2 = 2
_EP_4 = 4
_TP_4 = 4
_DP_1 = 1
_MEGAMOE_LEVEL = 3
_EXPECTED_TARGET_MOE_LAYERS_16 = 13
_EXPECTED_TARGET_KDA_LAYERS_16 = 12
_MTP_ACCEPTANCE_LEN = 2.0
_MXFP8_SCALE_GROUPS = 64
_MXFP8_SCALE_PACK = 2
_ALLGATHER_GLOBAL_ROWS = _ALLGATHER_LOCAL_ROWS * _TP_4

_ZERO_LOSSY_MARKERS = (
    "eh_norm",
    "cann_keypool_state_gather",
    "cann_keypool_nonempty_inputs",
    "index_topk",
    "recurrent_write_output",
    "sp_residual_concat",
    "final_norm.affine.before.x.0",
    "final_norm.affine.before.residual.0",
)


def _assert_no_elementwise_generic(plan_kernels) -> None:
    generic_hits = [
        kernel.occurrence_key[-1]
        for kernel in plan_kernels
        if isinstance(kernel.spec, VectorNormKernelSpec)
        and kernel.spec.variant == "elementwise_generic"
        and any(marker in kernel.occurrence_key[-1] for marker in _ZERO_LOSSY_MARKERS)
    ]
    assert generic_hits == []


def _evaluate_verify(scenario: ResolvedScenario, context: int) -> FrontendCompiledStep:
    request = VerifyRequest(
        bs=_DECODE_BATCH, ctx=context, proposal_tokens=_MTP_STEPS,
        recover_ssm=scenario.speculation.recover_ssm,
    )
    step = resolve_step(scenario, request)
    assert step.phase == "verify" and step.verify_width == _QUERY_TOKENS_MTP3
    result = admit_and_compile_step(step)
    assert result.evaluated_origin.present
    result.physical_plan.validate_executable_abis()
    return result


def test_quant_policy_emits_glm53_draft_ports_with_bf16_eh_proj_and_indexer() -> None:
    full_model = load_model("glm-5.3-flash")
    assert full_model.layers > 0
    for checkpoint_id, expected_type in (
        ("Eco-Tech/GLM-5.3-Flash-w8a8-mxfp8", "w8a8_mxfp8"),
        ("Eco-Tech/GLM-5.3-Flash-w8a8", "w8a8_dynamic"),
    ):
        checkpoint = lookup_curated_checkpoint(checkpoint_id).value
        assert checkpoint.model_quant_type.lower() == expected_type
        assert checkpoint.provenance.checkpoint_id == checkpoint_id
        ignored = set(checkpoint.ignored_modules)
        assert any("eh_proj" in item or "indexer" in item for item in ignored) or checkpoint.rules

    k31 = load_model("kimi-k3.1")
    assert k31.layers > 0
    assert not lookup_curated_checkpoint("Eco-Tech/Kimi-K3.1-w8a8-mxfp8").present


# Compiles and evaluates 16L A5 MXFP8 MegaMoe3+MTP3+SP (~16s local / >30s under A3 farm concurrency).
@pytest.mark.case_timeout(90)
def test_glm53_a5_mxfp8_megamoe3_mtp3_sp_fused_eh_norm_and_kpool_reuse() -> None:
    scenario = resolve_pred_scenario("glm-5.3-flash", "Ascend950DT_9582", options={
        "admission_mode": _PROBE,
        "layers": _LAYERS_16,
        "quant": "w8a8_mxfp8",
        "dp": _DP_2,
        "tp": _TP_2,
        "ep": _EP_4,
        "prompt_tokens": _PROMPT_4K,
        "output_tokens": _OUTPUT_TOKENS,
        "concurrency": _DECODE_BATCH,
        "spec_method": "mtp",
        "mtp_proposal_tokens": _MTP_STEPS,
        "enable_fused_mc2": _MEGAMOE_LEVEL,
        "sp": True,
        "installed_providers": ["cann_ops_transformer"],
    })
    result = _evaluate_verify(scenario, _PROMPT_4K)
    ops_by_id = {op.op_id: op for op in dict(result.verified_program.graph.nodes_by_rank)[0]}
    _, kernels = result.physical_plan.kernels_by_rank[0]
    by_name = {kernel.occurrence_key[-1]: kernel for kernel in kernels}
    _assert_no_elementwise_generic(kernels)

    # 1. Quantized MTP unlocks MegaMoe on ALL target + ALL 3 MTP draft layers, keeping eh_proj/router BF16.
    target_megamoe = [
        k.occurrence_key[-1] for k in kernels
        if not k.occurrence_key[-1].startswith("draft") and k.abi_binding.aclnn_symbol == symbols.MegaMoe
    ]
    draft_megamoe = [
        k.occurrence_key[-1] for k in kernels
        if k.occurrence_key[-1].startswith("draft") and k.abi_binding.aclnn_symbol == symbols.MegaMoe
    ]
    phantom_draft_gmm = [
        k.occurrence_key[-1] for k in kernels
        if k.occurrence_key[-1].startswith("draft") and "GroupedMatmul" in k.abi_binding.aclnn_symbol
    ]
    assert len(target_megamoe) == _EXPECTED_TARGET_MOE_LAYERS_16
    assert len(draft_megamoe) == _MTP_STEPS
    assert phantom_draft_gmm == []
    assert by_name["draft0.eh_proj"].abi_binding.aclnn_symbol == symbols.Matmul
    assert by_name["draft0.s0.l0.router"].abi_binding.aclnn_symbol == symbols.Matmul

    # 2. Fused _fused_eh_norm_kernel (no duplicate enorm/hnorm) + complete ports/NativeCallDeclaration + SSA vector.
    for step in range(_MTP_STEPS):
        prefix = f"draft{step}."
        assert prefix + "enorm" not in ops_by_id
        assert prefix + "hnorm" not in ops_by_id
        eh_op = ops_by_id[prefix + "eh_norm"]
        assert eh_op.execution.lowering.native_kind.value.value == "_fused_eh_norm_kernel"
        assert eh_op.execution.lowering.native_implementation.value.abi_id.value == "_fused_eh_norm_kernel"
        assert tuple(p.port.value for p in eh_op.ports.tensor_inputs) == (
            "pos_ptr", "embeds_ptr", "prev_ptr", "enorm_w_ptr", "hnorm_w_ptr",
        )
        assert tuple(p.port.value for p in eh_op.ports.tensor_outputs) == ("out_ptr",)
        eh_kernel = by_name[prefix + "eh_norm"]
        assert isinstance(eh_kernel.spec, VectorNormKernelSpec)
        assert eh_kernel.spec.variant == "ssa"

    # MTP gathers two column ranges before the shared head norm. The old graph
    # materialized both using Slice. SSA assigns the same disjoint ranges to contiguous transfers.
    ordered_draft0 = [k.occurrence_key[-1] for k in kernels if k.occurrence_key[-1].startswith("draft0.")]
    expected_sp_chain = (
        "draft0.eh_norm",
        "draft0.eh_proj",
        "draft0.s0.l0.norm1",
        "draft0.s0.l0.attention.sp_gather",
        "draft0.s0.l0.output_reduce.reduce_scatter",
        "draft0.s0.l0.norm2",
        "draft0.sp_residual_concat",
        "draft0.sp_output_gather",
        "draft0.final_norm",
    )
    positions = [ordered_draft0.index(name) for name in expected_sp_chain]
    assert positions == sorted(positions)
    assert by_name["draft0.s0.l0.norm2"].abi_binding.aclnn_symbol == "_C_ascend.add_rms_norm_bias"
    assert by_name["draft0.sp_residual_concat"].abi_binding.aclnn_symbol == symbols.Cat
    width = scenario.model_spec.hidden_size
    for step in range(_MTP_STEPS):
        prefix = f"draft{step}."
        rows = _DECODE_BATCH * (_QUERY_TOKENS_MTP3 if step == 0 else 1)
        packed = by_name[prefix + "sp_residual_concat"]
        gather = by_name[prefix + "sp_output_gather"]
        norm = by_name[prefix + "final_norm"]
        assert norm.abi_binding.aclnn_symbol == "_C_ascend.add_rms_norm_bias"
        assert packed.output_ports[0].logical_shape == (rows // _TP_2, 2 * width)
        assert gather.output_ports[0].logical_shape == (rows, 2 * width)
        assert gather.data_deps == (packed.occurrence_key[-1],)
        left, right = (by_name[dep] for dep in norm.data_deps)
        for half, transfer in enumerate((left, right)):
            assert transfer.abi_binding.aclnn_symbol == symbols.Contiguous
            assert transfer.data_deps == (gather.occurrence_key[-1],)
            source = transfer.inputs[0].affine_view.value
            assert source.alloc_id == gather.outputs[0].name
            assert source.shape == (rows, width)
            assert source.strides_bits == (2 * width * 16, 16)
            assert source.offset_bits == half * width * 16
            assert kernel_work_totals(transfer) == (0, 0)
        assert left.outputs[0].physical_bytes + right.outputs[0].physical_bytes == gather.outputs[0].physical_bytes

    # Both pinned indexer_kpool._forward_cann implementations refresh the tail and
    # pooled cache before returning early on compute_topk=False. Only Q/selection
    # is shared. The proposer compacts one accepted slot per request exactly once.
    first = "draft0.s0.l0."
    first_rows = _DECODE_BATCH * _QUERY_TOKENS_MTP3
    pool = ops_by_id[first + "cann_key_pool"].ports.tensor_inputs[1].shape.value[1]
    assert pool == 4
    weights = by_name[first + "index_weights"]
    assert weights.abi_binding.aclnn_symbol == symbols.Matmul
    assert {p.dtype for p in (*weights.input_ports, *weights.output_ports)} == {DTypeCode.FP32}
    prep = by_name[first + "cann_keypool_nonempty_inputs"]
    assert set(prep.data_deps) == {first + "index_weights_scale", first + "index_q"}
    assert sorted(p.logical_shape[0] for p in prep.input_ports) == [first_rows, first_rows]
    assert {p.port_name: p.logical_shape for p in prep.output_ports} == {
        "output": (first_rows + 1, 32, 128), "padded_weights": (first_rows + 1, 32),
    }
    scored = by_name[first + "cann_pool_key_indexer"]
    assert set(scored.data_deps) == {first + "cann_keypool_cache_write", prep.occurrence_key[-1]}
    assert "padded_weights" in {p.port_name for p in scored.input_ports}
    selected = by_name[first + "index_topk"]
    assert selected.data_deps == (scored.occurrence_key[-1],)
    cols = 2048 + pool - 1
    assert selected.output_ports[0].logical_shape == (first_rows, cols)
    compact, = (k for k in kernels if k.occurrence_key[-1].endswith(".compact_topk_indices"))
    assert compact.abi_binding.aclnn_symbol == symbols.IndexSelect
    assert compact.data_deps == (selected.occurrence_key[-1],)
    assert [p.logical_shape for p in compact.input_ports] == [(first_rows, cols), (_DECODE_BATCH,)]
    assert compact.output_ports[0].logical_shape == (_DECODE_BATCH, cols)
    assert kernel_work_totals(compact) == (0, 0)
    for step in range(_MTP_STEPS):
        prefix = f"draft{step}.s0.l0."
        gathered = by_name[prefix + "cann_keypool_state_gather"]
        assert gathered.abi_binding.aclnn_symbol == symbols.IndexSelect
        assert [(p.dtype, p.logical_shape) for p in gathered.input_ports] == [
            (DTypeCode.FP32, (_DECODE_BATCH, pool + _MTP_STEPS, 256)),
            (DTypeCode.INT64, (_DECODE_BATCH * pool,)),
        ]
        assert gathered.output_ports[0].logical_shape == (_DECODE_BATCH, pool, 256)
        extract = by_name[prefix + "cann_key_pool"]
        write = by_name[prefix + "cann_keypool_cache_write"]
        assert extract.abi_binding.aclnn_symbol == symbols.KeyPool
        assert gathered.occurrence_key[-1] in extract.data_deps
        assert write.abi_binding.aclnn_symbol == "_write_keypool_caches_kernel"
        assert write.data_deps == (extract.occurrence_key[-1],)
        for name in ("cann_key_pool", "cann_keypool_cache_write"):
            alias, = ops_by_id[prefix + name].state_aliases
            first_alias, = ops_by_id[first + name].state_aliases
            assert alias.input_state.state_id == first_alias.input_state.state_id
            assert alias.backing_pool_id == first_alias.backing_pool_id
            assert (alias.input_state.version, alias.output_state.version) == (step, step + 1)
        attention = by_name[prefix + "latent_attention_batch"]
        if step:
            for skipped in ("index_q", "index_weights", "cann_keypool_nonempty_inputs", "cann_pool_key_indexer", "index_topk"):
                assert prefix + skipped not in by_name
            assert write.occurrence_key[-1] in attention.control_deps
            assert compact.occurrence_key[-1] in attention.data_deps
        else:
            assert selected.occurrence_key[-1] in attention.data_deps


def test_glm53_a3_w8a8_mtp3_quantized_draft_and_non_recoverssm_kda_scatter_update() -> None:
    scenario = resolve_pred_scenario("glm-5.3-flash", "Ascend910_9382", options={
        "admission_mode": _PROBE,
        "layers": _LAYERS_16,
        "quant": "w8a8",
        "dp": _DP_2,
        "tp": _TP_2,
        "ep": _EP_4,
        "prompt_tokens": _PROMPT_4K,
        "output_tokens": _OUTPUT_TOKENS,
        "concurrency": _DECODE_BATCH,
        "spec_method": "mtp",
        "mtp_proposal_tokens": _MTP_STEPS,
        "recover_ssm": False,
    })
    assert not scenario.speculation.recover_ssm
    result = _evaluate_verify(scenario, _PROMPT_4K)

    _, kernels = result.physical_plan.kernels_by_rank[0]
    by_name = {kernel.occurrence_key[-1]: kernel for kernel in kernels}
    _assert_no_elementwise_generic(kernels)

    # Quantized W8A8 MTP on A3 uses GroupedMatmulSwigluQuant, keeping eh_proj BF16.
    for step in range(_MTP_STEPS):
        prefix = f"draft{step}."
        fused, = (
            k for k in kernels if k.occurrence_key[-1].startswith(prefix + "s0.l0.")
            and k.abi_binding.aclnn_symbol == symbols.GroupedMatmulSwigluQuant
        )
        assert fused.occurrence_key[-1] in by_name[prefix + "s0.l0.expert_down"].data_deps
        assert by_name[prefix + "eh_proj"].abi_binding.aclnn_symbol == symbols.Matmul

    # Non-RecoverSSM speculative decode emits ScatterUpdate (aclnnInplaceIndexCopy) after every KDA RecurrentKda.
    kda_writes = [
        op for op in dict(result.verified_program.graph.nodes_by_rank)[0]
        if op.op_id.endswith(".recurrent_write_output")
    ]
    assert len(kda_writes) == _EXPECTED_TARGET_KDA_LAYERS_16
    sample = kda_writes[0]
    assert sample.execution.lowering.native_kind.value.value == "ScatterUpdate"
    call = sample.execution.lowering.native_implementation.value
    assert call.abi_id.value == "aclnnInplaceIndexCopy"
    assert call.native_kinds == ("ScatterUpdate",)
    assert tuple(p.port.value for p in sample.ports.tensor_inputs) == ("var", "indices", "updates")
    assert tuple(p.dtype.value.value for p in sample.ports.tensor_inputs) == ("bf16", "int32", "bf16")
    assert tuple(p.port.value for p in sample.ports.tensor_outputs) == ("var",)
    write_kernel = by_name[sample.op_id]
    assert isinstance(write_kernel.spec, VectorNormKernelSpec)
    assert write_kernel.spec.variant == "ssa"


def test_glm53_pure_decode_kda_write_output_and_tp4_ep4_dp1_mxfp8_scale_gather() -> None:
    case = compose_pred_case("glm-5.3-flash", "Ascend950DT_9582", options={
        "admission_mode": _PROBE,
        "layers": _LAYERS_16,
        "quant": "w8a8_mxfp8",
        "dp": _DP_1,
        "tp": _TP_4,
        "ep": _EP_4,
        "prompt_tokens": _PROMPT_4K,
        "output_tokens": _OUTPUT_TOKENS,
        "concurrency": _DECODE_BATCH,
    })
    request = StepRequest("decode", 1, _PROMPT_4K, _DECODE_BATCH, scope="model", admission_mode=_PROBE)
    result = evaluate_pred_step(case, request)
    assert isinstance(result, PredStepEvaluation)
    result.physical_plan.validate_executable_abis()
    _, kernels = result.physical_plan.kernels_by_rank[0]
    _assert_no_elementwise_generic(kernels)

    pure_writes = [k for k in kernels if k.occurrence_key[-1].endswith(".recurrent_write_output")]
    assert len(pure_writes) == _EXPECTED_TARGET_KDA_LAYERS_16
    assert all(
        k.abi_binding.aclnn_symbol == "_write_output"
        and isinstance(k.spec, VectorNormKernelSpec)
        and k.spec.variant == "ssa"
        for k in pure_writes
    )

    # Task 3: AllGatherTokenPartition preserves 3D MXFP8 (16, 64, 2) -> (64, 64, 2) and 1D W8A8 (16,) -> (64,).
    gather_options = {
        "admission_mode": _PROBE, "layers": _LAYERS_16, "sp": True, "moe_comm_mode": "allgather",
        "dp": _DP_1, "tp": _TP_4, "ep": _EP_4, "prompt_tokens": _PROMPT_4K,
        "output_tokens": _OUTPUT_TOKENS, "concurrency": _ALLGATHER_GLOBAL_ROWS,
    }
    allgather_mxfp8 = compose_pred_case("glm-5.3-flash", "Ascend950DT_9582", options=gather_options, quant="w8a8_mxfp8")
    req_ag = StepRequest("decode", 1, _PROMPT_4K, _ALLGATHER_GLOBAL_ROWS, scope="model", admission_mode=_PROBE)
    inv_ag = resolve_pred_invocation(allgather_mxfp8, req_ag)
    scale_gather_mxfp8 = next(op for op in dict(inv_ag.logical_graph.nodes_by_rank)[0] if op.op_id == "s0.l3.moe_scale_gather")
    assert scale_gather_mxfp8.ports.tensor_inputs[0].shape.value == (
        _ALLGATHER_LOCAL_ROWS, _MXFP8_SCALE_GROUPS, _MXFP8_SCALE_PACK,
    )
    assert scale_gather_mxfp8.ports.tensor_outputs[0].shape.value == (
        _ALLGATHER_GLOBAL_ROWS, _MXFP8_SCALE_GROUPS, _MXFP8_SCALE_PACK,
    )
    assert scale_gather_mxfp8.logical_outputs[0].shape == (
        _ALLGATHER_GLOBAL_ROWS, _MXFP8_SCALE_GROUPS, _MXFP8_SCALE_PACK,
    )

    allgather_w8a8 = compose_pred_case("glm-5.3-flash", "Ascend950DT_9582", options=gather_options, quant="w8a8")
    inv_w8 = resolve_pred_invocation(allgather_w8a8, req_ag)
    scale_gather_w8a8 = next(op for op in dict(inv_w8.logical_graph.nodes_by_rank)[0] if op.op_id == "s0.l3.moe_scale_gather")
    assert scale_gather_w8a8.ports.tensor_inputs[0].shape.value == (_ALLGATHER_LOCAL_ROWS,)
    assert scale_gather_w8a8.ports.tensor_outputs[0].shape.value == (_ALLGATHER_GLOBAL_ROWS,)


# Compiles and evaluates 16L/8L A5 MXFP8 RecoverSSM+MTP/DSpark (~28s local / >30s under A3 farm concurrency).
@pytest.mark.case_timeout(90)
@pytest.mark.parametrize(
    ("model_id", "spec_method", "layers"),
    [
        pytest.param("glm-5.3-flash", "mtp", _LAYERS_16, id="glm53-flash-mtp"),
        pytest.param("kimi-k3.1", "dspark", _LAYERS_8, id="kimi-k31-dspark"),
    ],
)
def test_recoverssm_verify_and_commit_launch_order_on_glm53_and_k31(
    model_id: str, spec_method: str, layers: int,
) -> None:
    scenario = resolve_pred_scenario(model_id, "Ascend950DT_9582", options={
        "admission_mode": _PROBE,
        "layers": layers,
        "quant": "w8a8_mxfp8",
        "dp": _DP_2,
        "tp": _TP_2,
        "ep": _EP_4,
        "prompt_tokens": _PROMPT_512,
        "output_tokens": _OUTPUT_TOKENS,
        "concurrency": _DECODE_BATCH,
        "spec_method": spec_method,
        "mtp_proposal_tokens": _MTP_STEPS,
        "mtp_acceptance_length": _MTP_ACCEPTANCE_LEN,
        "recover_ssm": True,
    })
    assert scenario.speculation.recover_ssm
    result = _evaluate_verify(scenario, _PROMPT_512)
    ops_by_id = {op.op_id: op for op in dict(result.verified_program.graph.nodes_by_rank)[0]}
    _, kernels = result.physical_plan.kernels_by_rank[0]
    by_name = {kernel.occurrence_key[-1]: kernel for kernel in kernels}
    names = [kernel.occurrence_key[-1] for kernel in kernels]

    # RecoverSSM uses _kda_recoverssm_verify_kernel (never ScatterUpdate) and commits after acceptance.
    assert not any(name.endswith(".recurrent_write_output") for name in names)
    verify_kernel, = (
        k for k in kernels if k.occurrence_key[-1].startswith("s0.l0.")
        and k.abi_binding.aclnn_symbol == "_kda_recoverssm_verify_kernel"
    )
    verify_op = ops_by_id[verify_kernel.occurrence_key[-1]]
    assert verify_op.execution.lowering.native_implementation.value.abi_id.value == "_kda_recoverssm_verify_kernel"
    assert len(verify_op.ports.tensor_inputs) > 0
    assert len(verify_op.ports.tensor_outputs) > 0
    # Both GLM5Next and Kimi take the verify branch in place of recurrent_kda.
    assert not any(
        k.occurrence_key[-1].startswith("s0.l0.") and "RecurrentKda" in k.abi_binding.device_kernel_expansion
        for k in kernels
    )

    expected_commit_chain = (
        verify_op.op_id,
        "accept",
        "s0.kda_prepare_commit_plan",
        "s0.kda_compact_conv_state",
        "s0.recover_ssm_commit",
    )
    commit_positions = [names.index(op_name) for op_name in expected_commit_chain]
    assert commit_positions == sorted(commit_positions)
    prepare, compact, replay = (by_name[key] for key in expected_commit_chain[2:])
    assert prepare.abi_binding.aclnn_symbol == "_prepare_commit_plan_kernel"
    assert tuple(port.port_name for port in prepare.input_ports) == (
        "num_accepted", "request_indices", "state_indices", "query_start_loc",
    )
    assert compact.abi_binding.aclnn_symbol == "_compact_conv_state_kernel"
    assert kernel_work_totals(compact) == (0, 0)
    assert compact.input_ports[0].physical_bytes == compact.output_ports[0].physical_bytes
    assert replay.abi_binding.aclnn_symbol == "_commit_kda_state_kernel"
    assert replay.abi_binding.abi_verification_basis == "caller_unverified"
    assert replay.spec.kind == "recurrent" and replay.spec.variant == "recover_ssm_commit"
    assert replay.spec.recover_commit_lengths() == (int(_MTP_ACCEPTANCE_LEN),) * _DECODE_BATCH
    assert replay.spec.recover_commit_work() == kernel_work_totals(replay)[1]
    assert verify_kernel.spec.kind == "recurrent"
    params = verify_kernel.spec.kda.value
    # A5 verifies into raw K, normalized K, decay and FP32 correction.
    # Replay needs two key-width vectors and the correction for surviving rows.
    verify_record = params.heads * (params.dk * 3 * 2 + params.dv * 4)
    assert verify_op.execution.recurrent.state_write_bytes.value == _DECODE_BATCH * _QUERY_TOKENS_MTP3 * verify_record
    replay_records = sum(replay.spec.recover_commit_lengths()) * replay.spec.recover_ssm.value.num_layers
    assert replay.input_ports[1].dtype == DTypeCode.FP32
    assert replay.input_ports[1].physical_bytes == replay_records * params.heads * params.dv * 4
    assert replay.input_ports[2].physical_bytes == replay_records * params.heads * params.dk * 2 * 2
    assert {"accept"} <= set(ops_by_id[prepare.occurrence_key[-1]].control_deps)
    assert {prepare.occurrence_key[-1], compact.occurrence_key[-1]} <= set((*replay.data_deps, *replay.control_deps))
    published = [op for op in ops_by_id.values() if op.execution.recurrent.state_contract.text_or("") == "state_publish"]
    assert len(published) == replay.spec.recover_ssm.value.num_layers
    for publication in published:
        assert publication.declares_component_exit and publication.control_deps == (replay.occurrence_key[-1],)
        assert {a.input_state.plane for a in publication.state_aliases} == {"conv", "ssm"}
        assert all((a.input_state.version, a.output_state.version) == (0, 1) for a in publication.state_aliases)
    with pytest.raises(ModelingError, match="kda_replay_correction_mismatch"):
        replace(replay, input_ports=(
            replay.input_ports[0], replace(replay.input_ports[1], dtype=DTypeCode.BF16), *replay.input_ports[2:],
        ))

    if spec_method == "dspark":
        assert by_name["draft0.context_features"].abi_binding.aclnn_symbol == symbols.Matmul
        # The former .mla_prolog.native suffix was private to the old graph rewriter.
        # The query invocation consumes P rows per request, distinct from the P+1 context writer.
        query, = (
            k for k in kernels if k.occurrence_key[-1].startswith("draft0.s0.l0.")
            and k.spec.kind == "attention" and k.spec.variant == "mla_prolog"
        )
        assert query.abi_binding.device_kernel_expansion == ("MlaPrologV3",)
        assert query.spec.kind == "attention" and query.spec.query_tokens == _DECODE_BATCH * _MTP_STEPS
        assert by_name["draft0.s0.l0.o_proj"].abi_binding.aclnn_symbol == symbols.Matmul


@pytest.mark.parametrize("accepted", [0, _MTP_STEPS])
def test_kda_replay_counts_sampled_prefix_and_bonus_token_on_a3(accepted: int) -> None:
    scenario = resolve_pred_scenario("glm-5.3-flash", "Ascend910_9382", options={
        "admission_mode": _PROBE, "layers": 4, "quant": "w8a8", "dp": 2, "tp": 2, "ep": 4,
        "prompt_tokens": _PROMPT_512, "output_tokens": _OUTPUT_TOKENS, "concurrency": _DECODE_BATCH,
        "spec_method": "mtp", "mtp_proposal_tokens": _MTP_STEPS, "recover_ssm": True,
        "mtp_acceptance_length": _MTP_ACCEPTANCE_LEN,
    })
    step = resolve_step(scenario, VerifyRequest(
        bs=_DECODE_BATCH, ctx=_PROMPT_512, proposal_tokens=_MTP_STEPS,
        accepted_tokens=accepted, recover_ssm=True,
    ))
    result = compile_logical_step(step)
    result.physical_plan.validate_executable_abis()
    for _, kernels in result.physical_plan.kernels_by_rank:
        replay, = (k for k in kernels if k.abi_binding.aclnn_symbol == "_commit_kda_state_kernel")
        assert replay.spec.kind == "recurrent"
        spec = replay.spec
        params, record = spec.kda.value, spec.recover_ssm.value
        assert spec.recover_commit_lengths() == (accepted + 1,) * _DECODE_BATCH
        assert record.record_bytes_per_token == params.heads * (2 * params.dk * 2 + params.dv * 4)
        verify = [k for k in kernels if k.abi_binding.aclnn_symbol == "_kda_recoverssm_verify_kernel"]
        assert len(verify) == record.num_layers
        for k in verify:
            assert k.spec.kind == "recurrent"
            assert k.spec.recover_ssm.value.record_bytes_per_token == record.record_bytes_per_token
        assert sum(p.payload_bytes for p in replay.input_ports[1:3]) == (
            record.record_bytes_per_token * record.num_layers * (accepted + 1) * _DECODE_BATCH
        )


@pytest.mark.live_npu
@pytest.mark.case_timeout(60)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
def test_live_npu_glm53_clipped_swiglu_and_mtp_plan_on_live_sku() -> None:
    import torch
    import torch_npu
    from mindie_agent.contracts.stage_e_admission import STAGE_E_ACTIVE_SKUS

    torch_npu.npu.set_device(0)
    sku = torch_npu.npu.get_device_name(0)
    assert sku in STAGE_E_ACTIVE_SKUS
    dev = torch.device("npu:0")
    gate_up = torch.tensor([[10.0, 2.0, -10.0, 3.0]], device=dev, dtype=torch.bfloat16)
    clipped = torch_npu.npu_clipped_swiglu(gate_up, dim=-1, alpha=1.702, limit=7.0, interleaved=False)
    torch_npu.npu.synchronize()
    assert clipped.shape == (1, 2) and clipped.dtype == torch.bfloat16 and torch.isfinite(clipped).all().item()

    case = compose_pred_case("glm-5.3-flash", sku, options={
        "admission_mode": _PROBE,
        "layers": 4,
        "quant": "w8a8",
        "dp": _DP_2,
        "tp": _TP_2,
        "ep": _EP_4,
        "prompt_tokens": _PROMPT_512,
        "output_tokens": _OUTPUT_TOKENS,
        "concurrency": _DECODE_BATCH,
        "spec_method": "mtp",
        "mtp_proposal_tokens": _MTP_STEPS,
        "mtp_acceptance_length": _MTP_ACCEPTANCE_LEN,
    })
    request = StepRequest("decode", _QUERY_TOKENS_MTP3, _PROMPT_512, _DECODE_BATCH, scope="model", admission_mode=_PROBE)
    result = evaluate_pred_step(case, request)
    assert isinstance(result, PredStepEvaluation)
    result.physical_plan.validate_executable_abis()
    assert result.physical_plan.hardware_env.canonical_sku == sku
    assert result.step_time_ms > 0.0
    kernels = result.physical_plan.kernels_by_rank[0][1]
    assert any(k.occurrence_key[-1].startswith("draft0.") for k in kernels)
    assert all(k.family != "elementwise_generic" for k in kernels)
