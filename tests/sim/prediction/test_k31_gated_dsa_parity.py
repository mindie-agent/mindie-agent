# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Kimi-K3.1 Gated DSA parity, clean-spine MlaPrologV3, and zero-lossy-lowering tests."""
from __future__ import annotations

import os

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.catalog.kimi import kimi_dspark_for_checkpoint
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.leaf_specs import MatrixKernelSpec, VectorNormKernelSpec
from mindie_agent.sim.ir.op_semantics import VectorSemantics
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.frontend.mla_index_operand_builders import (
    FLASH_ATTENTION_GATE_KERNEL,
    TRITON_INDEXER_QUANT_CACHE_INT8,
    _indexer_rotates_basis,
    fuse_triton_int8_indexer_quant_cache_logical,
)
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.checkpoint import CheckpointProvenance, CheckpointQuantMap
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.stacks.vllm_ascend.adapter import VllmAscendStackAdapter
from mindie_agent.sim.stacks.vllm_ascend.speculative import attach_default_speculative_companion

pytestmark = pytest.mark.tier0

_A3 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_CURATED_K31_MXFP = "kimi-k3.1-pro-w4a8-mxfp"
_SWA_DRAFT = "Inferact/Kimi-K3.1-Pro-DSpark"
_ML_ROPE_TAIL = 64
_INDEX_HEAD_DIM = 128
_TRITON_IQC_OVER_CAP_ROWS = 129


def _compile_rank0(case, *, context: int = 1024, sequences: int = 4):
    spine = CanonicalOriginSpine(case)
    invocation = spine.resolve_invocation(
        StepRequest("decode", context=context, sequences=sequences, scope="model", admission_mode=_PROBE),
    )
    plan = spine.compile_physical_plan(invocation.program, invocation)
    plan.validate_executable_abis()
    work_check = plan.verify_work_conservation()
    assert work_check.present and work_check.value.is_clean
    return invocation, plan, plan.kernels_by_rank[0][1]


def _assert_flash_gate_ssa_preserved(kernels) -> None:
    gate_kernels = [op for op in kernels if op.occurrence_key[-1].endswith(".gated_output")]
    assert gate_kernels
    for op in gate_kernels:
        assert op.abi_binding.abi_id == FLASH_ATTENTION_GATE_KERNEL
        assert isinstance(op.spec, VectorNormKernelSpec)
        assert op.spec.variant == "ssa"
        assert op.semantics.present and isinstance(op.semantics.value, VectorSemantics)
        sem = op.semantics.value
        assert sem.independent_rows == 0
        ops_kind = [(term.kind, term.operation) for term in sem.terms]
        assert ("unary", "sigmoid") in ops_kind
        assert ("binary", "mul") in ops_kind


def test_kimi_k31_clears_legacy_qkv_a_gate_fusion_and_keeps_dspark_companion() -> None:
    k31 = compose_case("kimi-k3.1", _A5, options={"admission_mode": _PROBE, "layers": 4, "tp": 2, "ep": 2}).model
    mla_plans = [plan for plan in k31.layer_plans if plan.attention == "mla"]
    assert mla_plans
    for plan in mla_plans:
        assert plan.mla_qkv_a_gate_fused is False
        assert plan.mla_output_gate is True
        assert plan.mla_use_nope is True
        assert plan.qk_rope_head_dim == _ML_ROPE_TAIL

    for target_model_key in ("kimi-k3", "kimi-k3.1"):
        target = compose_case(
            target_model_key, _A5, options={"admission_mode": _PROBE, "layers": 4, "tp": 2, "ep": 2},
        ).model
        companion = kimi_dspark_for_checkpoint(target, _SWA_DRAFT)
        assert companion.present
        assert companion.value.kind == "dspark"
        assert companion.value.layers > 0


def test_k31_a5_w4a8mxfp_gated_dsa_parity_dcp1_bf16_and_dcp2_c8kv() -> None:
    case_dcp1 = compose_case(_CURATED_K31_MXFP, _A5, options={
        "admission_mode": _PROBE, "layers": 4, "tp": 2, "dp": 1, "ep": 2, "dcp": 1,
        "graph_capture_mode": "none",
    })
    _, _, kernels_dcp1 = _compile_rank0(case_dcp1)
    l3_dcp1 = [op for op in kernels_dcp1 if op.occurrence_key[-1].startswith("s0.l3.")]
    by_suffix_1 = {op.occurrence_key[-1].rsplit(".", 1)[-1]: op for op in l3_dcp1}
    expanded_1 = {sym for op in l3_dcp1 for sym in op.abi_binding.device_kernel_expansion}
    assert "MlaPrologV3" in expanded_1
    assert "k_weights_proj" in by_suffix_1
    assert isinstance(by_suffix_1["k_weights_proj"].spec, MatrixKernelSpec)
    assert by_suffix_1["k_weights_proj"].spec.dtype_b == "bf16"
    assert isinstance(by_suffix_1["output_gate"].spec, MatrixKernelSpec)
    assert by_suffix_1["output_gate"].spec.dtype_b == "bf16"
    assert isinstance(by_suffix_1["output"].spec, MatrixKernelSpec)
    assert by_suffix_1["output"].spec.dtype_b == "bf16"
    assert not any(
        op.occurrence_key[-1].endswith((".output_gate_quant", ".output_quant"))
        for op in l3_dcp1
    )
    _assert_flash_gate_ssa_preserved(kernels_dcp1)

    case_dcp2 = compose_case(_CURATED_K31_MXFP, _A5, options={
        "admission_mode": _PROBE, "layers": 4, "tp": 2, "dp": 1, "ep": 2, "dcp": 2,
        "kv_cache_dtype": "fp8", "indexer_kv_dtype": "fp8",
        "stack_version": StackReleasePin.ASCEND_NIGHTLY.value,
        "graph_capture_mode": "none",
    })
    _, _, kernels_dcp2 = _compile_rank0(case_dcp2)
    l3_ops = [op for op in kernels_dcp2 if op.occurrence_key[-1].startswith("s0.l3.")]
    l3_suffixes = {op.occurrence_key[-1].rsplit(".", 1)[-1] for op in l3_ops}
    expanded_2 = {sym for op in l3_ops for sym in op.abi_binding.device_kernel_expansion}
    assert "MlaPrologV3" in expanded_2
    assert "k_weights_proj" in l3_suffixes
    assert "index_query_hadamard" in l3_suffixes
    assert "index_key_hadamard" in l3_suffixes
    assert "index_query_basis_scale" not in l3_suffixes
    assert "index_key_basis_scale" not in l3_suffixes
    _assert_flash_gate_ssa_preserved(kernels_dcp2)


def test_k31_synthetic_w4a8mxfp_excludes_gated_dsa_float_roles() -> None:
    case = compose_case("kimi-k3.1", _A5, options={
        "admission_mode": _PROBE, "layers": 4, "tp": 2, "dp": 1, "ep": 2,
        "quant": "w4a8_mxfp", "graph_capture_mode": "none",
    })
    adapter = VllmAscendStackAdapter()
    opts = adapter.resolve_options(
        case.model, case.machine, case.runtime.parallel,
        role="colocated", track="shipping", field_origins={},
        requested_options={"quant": "w4a8_mxfp"},
    )
    synthetic_ckpt = CheckpointQuantMap(
        provenance=CheckpointProvenance(
            checkpoint_id="explicit-preset/w4a8_mxfp",
            origin="explicit_synthetic_preset",
            source_format="explicit_synthetic_preset",
        ),
        model_quant_type="w4a8_mxfp",
        native_float_dtype="bf16",
    )
    qplan = adapter.resolve_quant_instantiation(
        case.model, synthetic_ckpt, case.machine, case.runtime.parallel,
        opts, role="colocated", phase="decode",
    )
    by_key = dict(qplan.port_abis)
    for role in ("mla.g_proj", "mla.o_proj", "indexer.wk", "indexer.weights_proj"):
        abi = by_key[("target", 3, role)]
        assert abi.weight_dtype == "bf16"
        assert abi.linear_method == "dense"
    for role in ("mla.q_a_proj", "mla.q_b_proj", "mla.kv_a_proj_with_mqa"):
        abi = by_key[("target", 3, role)]
        assert abi.weight_dtype == "fp8_e4m3"
        assert abi.linear_method == "mx_fp8"


def test_k31_a3_bf16_c8kv_fused_projections_hadamard_and_block_quant_store() -> None:
    case = compose_case("kimi-k3.1", _A3, options={
        "admission_mode": _PROBE, "layers": 4, "tp": 2, "dp": 1, "ep": 2,
        "quant": "bf16", "kv_cache_dtype": "int8", "indexer_kv_dtype": "int8",
        "graph_capture_mode": "none",
    })
    _, _, kernels = _compile_rank0(case)
    l3_ops = [op for op in kernels if op.occurrence_key[-1].startswith("s0.l3.")]
    l3_suffixes = {op.occurrence_key[-1].rsplit(".", 1)[-1] for op in l3_ops}
    l3_expanded = {
        sym for op in l3_ops for sym in op.abi_binding.device_kernel_expansion
    }
    assert "qkv_a_proj" in l3_suffixes
    assert "k_weights_proj" in l3_suffixes
    assert "index_query_hadamard" in l3_suffixes
    assert "index_key_hadamard" in l3_suffixes
    assert "index_query_basis_scale" not in l3_suffixes
    assert "index_key_basis_scale" not in l3_suffixes
    assert "DynamicBlockQuant" in l3_expanded
    assert "ConcatD" in l3_expanded
    assert "ScatterNdUpdateSk" in l3_expanded
    assert "KvCompressEpilog" not in l3_expanded
    _assert_flash_gate_ssa_preserved(kernels)


def test_a3_triton_indexer_quant_cache_int8_fusion_and_token_bound() -> None:
    case = compose_case("kimi-k3.1", _A3, options={
        "admission_mode": _PROBE, "layers": 4, "tp": 2, "dp": 1, "ep": 2,
        "quant": "bf16", "kv_cache_dtype": "int8", "indexer_kv_dtype": "int8",
        "graph_capture_mode": "none",
    })
    mla_plan = case.model.layer_plans[3]

    def _triton_shipping(symbol: str, arch: str) -> bool:
        return symbol == TRITON_INDEXER_QUANT_CACHE_INT8 and arch == "A3"

    spine = CanonicalOriginSpine(case)
    inv_small = spine.resolve_invocation(
        StepRequest("decode", context=1024, sequences=4, scope="model", admission_mode=_PROBE),
    )
    l3_after = [op for op in inv_small.logical_graph.nodes_by_rank[0][1] if op.layer_idx == 3]
    assert not any(op.op_id.endswith(".index_key_quantize") for op in l3_after)
    assert not any(op.op_id.endswith(".index_scale_cast") for op in l3_after)
    assert not any(op.op_id.endswith(".index_scale_store") for op in l3_after)
    fused_ops = [op for op in l3_after if op.semantic_kind == "indexer_quant_cache"]
    assert len(fused_ops) == 1
    fused = fused_ops[0]
    assert fused.execution.lowering.native_kind.present
    assert fused.execution.lowering.native_kind.value.value == TRITON_INDEXER_QUANT_CACHE_INT8
    assert fused.execution.lowering.native_implementation.present
    decl = fused.execution.lowering.native_implementation.value
    assert decl.abi_id == Slot.of(TRITON_INDEXER_QUANT_CACHE_INT8)
    assert tuple(p.port.value for p in decl.inputs) == ("x", "slots", "key_cache", "scale_cache")
    assert tuple(p.port.value for p in decl.outputs) == ("key_cache", "scale_cache")
    assert fused.semantics.present and isinstance(fused.semantics.value, VectorSemantics)
    term_ops = [(t.kind, t.operation) for t in fused.semantics.value.terms]
    assert ("reduce", "max") in term_ops
    assert ("indexed_move", "scatter") in term_ops

    # Verify PCP=2 leaves decomposed INT8 ops unfused.
    case_pcp2 = compose_case("kimi-k3.1", _A3, options={
        "admission_mode": _PROBE, "layers": 4, "tp": 2, "dp": 1, "ep": 4, "pcp": 2,
        "quant": "bf16", "kv_cache_dtype": "int8", "indexer_kv_dtype": "int8",
        "graph_capture_mode": "none",
    })
    inv_pcp2 = CanonicalOriginSpine(case_pcp2).resolve_invocation(
        StepRequest("decode", context=1024, sequences=4, scope="model", admission_mode=_PROBE),
    )
    ops_pcp2 = inv_pcp2.logical_graph.nodes_by_rank[0][1]
    assert any(op.op_id.endswith(".index_key_quantize") for op in ops_pcp2 if op.layer_idx == 3)
    after_pcp2 = fuse_triton_int8_indexer_quant_cache_logical(
        ops_pcp2, plan=mla_plan, arch="A3", pcp=2, shipping_available=_triton_shipping,
    )
    assert any(op.op_id.endswith(".index_key_quantize") for op in after_pcp2 if op.layer_idx == 3)

    inv_large = spine.resolve_invocation(
        StepRequest("decode", context=1024, sequences=_TRITON_IQC_OVER_CAP_ROWS, scope="model", admission_mode=_PROBE),
    )
    ops_large = inv_large.logical_graph.nodes_by_rank[0][1]
    count_before = len(ops_large)
    after_large = fuse_triton_int8_indexer_quant_cache_logical(
        ops_large, plan=mla_plan, arch="A3", pcp=1, shipping_available=_triton_shipping,
    )
    assert len(after_large) == count_before


def test_glm53_flash_nope_has_no_hadamard_and_stays_native_decomposed_on_a5() -> None:
    case = compose_case("glm-5.3-flash", _A5, options={
        "admission_mode": _PROBE, "layers": 4, "tp": 2, "dp": 1, "ep": 2,
        "quant": "w4a8_mxfp", "kv_cache_dtype": "bf16",
        "graph_capture_mode": "none",
    })
    mla_plans = [plan for plan in case.model.layer_plans if plan.attention == "mla"]
    assert mla_plans
    for plan in mla_plans:
        assert plan.qk_rope_head_dim == 0
        assert plan.index_kpool > 1
        assert _indexer_rotates_basis(plan, case.model) is False

    _, _, kernels = _compile_rank0(case)
    suffixes = {op.occurrence_key[-1].rsplit(".", 1)[-1] for op in kernels}
    assert "mla_prolog" not in suffixes
    assert "index_query_hadamard" not in suffixes
    assert "index_key_hadamard" not in suffixes


def test_paired_sfa_ngp19_allows_a3_bf16_dspark_swa2048_dcp4_and_rejects_true_ngps() -> None:
    base_a3 = compose_case("kimi-k3.1", _A3, options={
        "admission_mode": _PROBE, "layers": 13, "tp": 4, "dp": 1, "ep": 4, "dcp": 4,
        "quant": "bf16", "kv_cache_dtype": "bf16", "indexer_kv_dtype": "int8",
        "graph_capture_mode": "none", "prompt_tokens": 4096, "output_tokens": 8,
    })
    a3_with_swa = attach_default_speculative_companion(
        base_a3.model, "dspark", hw_family="a3", tp=4, proposals=6, draft_model=Slot.of(_SWA_DRAFT),
    )
    a3_swa_dcp4 = compose_case(a3_with_swa.to_dict(), _A3, options={
        "admission_mode": _PROBE, "layers": 13, "tp": 4, "dp": 1, "ep": 4, "dcp": 4,
        "quant": "bf16", "kv_cache_dtype": "bf16", "indexer_kv_dtype": "int8",
        "spec_method": "dspark", "mtp_proposal_tokens": 6, "mtp_acceptance_length": 3,
        "graph_capture_mode": "none", "prompt_tokens": 4096, "output_tokens": 8,
    })
    _, plan, _ = _compile_rank0(a3_swa_dcp4, context=4096, sequences=4)
    assert plan.kernels_by_rank

    a5_mxfp = compose_case("kimi-k3.1", _A5, options={
        "admission_mode": _PROBE, "layers": 13, "tp": 4, "ep": 4,
        "quant": "w4a8_mxfp", "graph_capture_mode": "none",
    })
    with pytest.raises(ModelingError, match=r"NGP#19:paired_sfa_dcp_requires_native_c8_or_fp8_kv"):
        VllmAscendStackAdapter().resolve_options(
            a5_mxfp.model, a5_mxfp.machine, ParallelSpec(tp=4, ep=4, dcp=Slot.of(2)),
            role="colocated", track="shipping", field_origins={},
            requested_options={"stack_version": StackReleasePin.ASCEND_NIGHTLY.value, "kv_cache_dtype": "bf16"},
        )

    a3_swa_dcp1 = compose_case(a3_with_swa.to_dict(), _A3, options={
        "admission_mode": _PROBE, "layers": 13, "tp": 4, "dp": 1, "ep": 4, "dcp": 1,
        "quant": "bf16", "kv_cache_dtype": "bf16", "indexer_kv_dtype": "int8",
        "spec_method": "dspark", "mtp_proposal_tokens": 6, "mtp_acceptance_length": 3,
        "graph_capture_mode": "none", "prompt_tokens": 4096, "output_tokens": 8,
    })
    with pytest.raises(ModelingError, match="paired_sfa_draft_swa_requires_separate_unsharded_cache"):
        CanonicalOriginSpine(a3_swa_dcp1).resolve_environment(
            StepRequest("decode", context=4096, admission_mode=_PROBE),
        )


@pytest.mark.live_npu
@pytest.mark.case_timeout(60)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
def test_live_npu_k31_gated_dsa_quant_scatter_and_plan_on_live_sku() -> None:
    import torch
    import torch_npu
    from mindie_agent.contracts.stage_e_admission import STAGE_E_ACTIVE_SKUS
    from mindie_agent.sim.public.sdk import evaluate_step
    from mindie_agent.sim.schema.step import OriginStepEvaluation

    torch_npu.npu.set_device(0)
    sku = torch_npu.npu.get_device_name(0)
    assert sku in STAGE_E_ACTIVE_SKUS
    dev = torch.device("npu:0")
    k_in = torch.full((2, 128), 2.0, device=dev, dtype=torch.bfloat16)
    q_int8, q_scale = torch_npu.npu_dynamic_quant(k_in)
    cache = torch.zeros((8, 128), device=dev, dtype=torch.int8)
    idx = torch.tensor([[2], [5]], device=dev, dtype=torch.int32)
    torch_npu.npu_scatter_nd_update_(cache, idx, q_int8)
    gate = torch.sigmoid(torch.zeros((2, 128), device=dev, dtype=torch.bfloat16))
    torch_npu.npu.synchronize()
    assert q_int8.dtype == torch.int8 and q_scale.dtype == torch.float32
    assert int(cache[2, 0].cpu()) == 127 and float(gate[0, 0].cpu()) == pytest.approx(0.5, abs=1e-2)

    case = compose_case("kimi-k3.1", sku, options={
        "admission_mode": _PROBE, "layers": 4, "tp": 4, "dp": 1, "ep": 4,
        "quant": "bf16", "kv_cache_dtype": "bf16", "indexer_kv_dtype": "int8",
        "graph_capture_mode": "none", "prompt_tokens": 512, "output_tokens": 8,
    })
    request = StepRequest("decode", tokens=1, context=512, sequences=1, scope="model", admission_mode=_PROBE)
    ev = evaluate_step(case, request)
    assert isinstance(ev, OriginStepEvaluation)
    ev.physical_plan.validate_executable_abis()
    assert ev.physical_plan.hardware_env.canonical_sku == sku and ev.span_ms > 0.0
    kernels = ev.physical_plan.kernels_by_rank[0][1]
    assert any(k.abi_binding.aclnn_symbol == FLASH_ATTENTION_GATE_KERNEL for k in kernels)
    assert all(k.family != "elementwise_generic" for k in kernels)
