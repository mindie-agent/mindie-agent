# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Bidirectional causal explain index, IR hash purity, --against-trace, and renderer tests."""

from __future__ import annotations

import json

import pytest
from mindie_agent.sim.explain import (
    ONE_SCREEN_MAX_LINES,
    CausalExplainMap,
    CausalExplainMapBuilder,
    CausalLink,
    CausalNode,
    ExplainSummaryPayload,
    KernelTraceEntry,
    explain_against_trace,
    render_explain,
)
from mindie_agent.sim.ir.bindings import DTypeCode, canonical_sha256
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.provenance import EMPTY_PROVENANCE

pytestmark = pytest.mark.tier0


def _sample_explain_map() -> CausalExplainMap:
    """Build a 6-stage causal graph covering both 1:N expansion and N:1 fusion."""
    return (
        CausalExplainMapBuilder(total_step_ns=1_000_000)
        # 1:N expansion: opt.fused_mc2 -> rule:mc2 -> 1 LogicalOp -> 2 PhysicalKernels -> Events -> hccl
        .add_spec_field("opt.fused_mc2", label="MC2 mode requested=3, normalized=2")
        .add_policy_decision(
            "rule:mc2_normalize_3_to_2",
            label="A5 W8A8 falls back fused_mc2 3 -> 2",
            source_ref="vllm_ascend/ops/fused_moe/moe_comm_method.py",
            from_spec_fields=("opt.fused_mc2",),
        )
        .add_logical_op(
            "layer0.moe_dispatch_combine",
            label="MoE routed dispatch + combine",
            from_decisions=("rule:mc2_normalize_3_to_2",),
        )
        .add_physical_kernel(
            "kern:dispatch_a2a",
            symbol="aclnnMoeDistributeDispatch",
            duration_ns=120_000,
            stream_id=0,
            label="AllToAll dispatch kernel",
            from_logical_ops=("layer0.moe_dispatch_combine",),
            relation="expands_to",
        )
        .add_physical_kernel(
            "kern:combine_a2a",
            symbol="aclnnMoeDistributeCombine",
            duration_ns=80_000,
            stream_id=0,
            label="AllToAll combine kernel",
            from_logical_ops=("layer0.moe_dispatch_combine",),
            relation="expands_to",
        )
        .add_engine_event(
            "evt:hccl_dispatch",
            duration_ns=120_000,
            stream_id=0,
            from_kernels=("kern:dispatch_a2a",),
        )
        .add_engine_event(
            "evt:hccl_combine",
            duration_ns=80_000,
            stream_id=0,
            from_kernels=("kern:combine_a2a",),
        )
        .add_bottleneck(
            "hccl",
            duration_ns=200_000,
            label="Inter-rank HCCL transport",
            from_events=("evt:hccl_dispatch", "evt:hccl_combine"),
        )
        # N:1 fusion: 2 SpecFields -> 1 rule -> 2 LogicalOps -> 1 fused PhysicalKernel -> vector_alu
        .add_spec_field("opt.flashcomm1", label="FlashComm1 enabled")
        .add_spec_field("opt.quant", label="W8A8 dynamic quantization")
        .add_policy_decision(
            "rule:fuse_rmsnorm_quant",
            label="Fuse RMSNorm + dynamic per-token quant",
            source_ref="vllm_ascend/ops/layernorm.py",
            from_spec_fields=("opt.flashcomm1", "opt.quant"),
        )
        .add_logical_op(
            "layer0.rmsnorm",
            label="Input RMSNorm",
            from_decisions=("rule:fuse_rmsnorm_quant",),
        )
        .add_logical_op(
            "layer0.dynamic_quant",
            label="Dynamic activation quant",
            from_decisions=("rule:fuse_rmsnorm_quant",),
        )
        .add_physical_kernel(
            "kern:fused_rmsnorm_quant",
            symbol="aclnnAddRmsNormDynamicQuant",
            duration_ns=50_000,
            stream_id=0,
            label="Fused RMSNorm + dynamic quant",
            from_logical_ops=("layer0.rmsnorm", "layer0.dynamic_quant"),
        )
        .add_engine_event(
            "evt:vec_norm_quant",
            duration_ns=50_000,
            stream_id=0,
            from_kernels=("kern:fused_rmsnorm_quant",),
        )
        .add_bottleneck(
            "vector_alu",
            duration_ns=50_000,
            label="Vector ALU pipeline",
            from_events=("evt:vec_norm_quant",),
        )
        .build()
    )


def test_bidirectional_1_to_n_expansion_and_n_to_1_fusion() -> None:
    """Verify forward Spec->Kernel impact and backward Kernel/Bottleneck->Spec+Policy queries."""
    explain_map = _sample_explain_map()

    # Direct 1:N expansion lookup.
    expanded = explain_map.kernels_for_logical_op("layer0.moe_dispatch_combine")
    assert {node.node_id for node in expanded} == {"kern:dispatch_a2a", "kern:combine_a2a"}

    # Direct N:1 fusion lookup.
    fused_sources = explain_map.logical_ops_for_kernel("kern:fused_rmsnorm_quant")
    assert {node.node_id for node in fused_sources} == {"layer0.rmsnorm", "layer0.dynamic_quant"}

    # Forward from Spec field across 1:N expansion (zero double counting).
    fwd_mc2 = explain_map.forward_from_spec("opt.fused_mc2")
    assert [k.kernel_id for k in fwd_mc2.physical_kernels] == [
        "kern:dispatch_a2a",
        "kern:combine_a2a",
    ]
    assert fwd_mc2.total_affected_ns == 200_000
    assert fwd_mc2.affected_share_pct == 20.0
    assert [b.node_id for b in fwd_mc2.bottlenecks] == ["hccl"]
    assert [d.node_id for d in fwd_mc2.policy_decisions] == ["rule:mc2_normalize_3_to_2"]

    # Forward from Spec field into N:1 fused kernel (duration counted once!).
    fwd_quant = explain_map.forward_from_spec("opt.quant")
    assert [k.kernel_id for k in fwd_quant.physical_kernels] == ["kern:fused_rmsnorm_quant"]
    assert fwd_quant.total_affected_ns == 50_000
    assert fwd_quant.affected_share_pct == 5.0

    # Backward from N:1 fused physical kernel to BOTH logical ops and BOTH spec fields.
    back_fused = explain_map.backward_from_kernel("kern:fused_rmsnorm_quant")
    assert {n.node_id for n in back_fused.logical_ops} == {"layer0.rmsnorm", "layer0.dynamic_quant"}
    assert {n.node_id for n in back_fused.policy_decisions} == {"rule:fuse_rmsnorm_quant"}
    assert {n.node_id for n in back_fused.spec_fields} == {"opt.flashcomm1", "opt.quant"}
    assert len(back_fused.causal_paths) == 4

    # Backward from bottleneck all the way to SpecField and PolicyDecision.
    back_hccl = explain_map.backward_from_bottleneck("hccl")
    assert {n.node_id for n in back_hccl.spec_fields} == {"opt.fused_mc2"}
    assert {n.node_id for n in back_hccl.policy_decisions} == {"rule:mc2_normalize_3_to_2"}
    assert {n.node_id for n in back_hccl.physical_kernels} == {
        "kern:dispatch_a2a",
        "kern:combine_a2a",
    }


def test_modifying_explain_text_has_zero_impact_on_ir_hash_and_provenance() -> None:
    """Changing prose in CausalExplainMap never touches LogicalOpNode.provenance or IR SHA-256."""
    logical_node = LogicalOpNode(
        op_id="layer0.rmsnorm",
        semantic_kind="vector",
        layer_idx=0,
        role="decode",
        logical_inputs=(TensorSpec("x", (16, 4096), DTypeCode.BF16, 16 * 4096 * 2),),
        logical_outputs=(TensorSpec("y", (16, 4096), DTypeCode.BF16, 16 * 4096 * 2),),
        data_deps=(),
        control_deps=(),
        quant_role="none",
        provenance=EMPTY_PROVENANCE,
    )
    ir_sha_before = canonical_sha256(logical_node)

    explain_map_v1 = _sample_explain_map()
    explain_map_v2 = explain_map_v1.with_updated_label(
        "logical_op",
        "layer0.rmsnorm",
        "Completely rewritten Chinese/English explanation text for debugging",
    ).with_updated_label(
        "physical_kernel",
        "kern:fused_rmsnorm_quant",
        "Updated kernel explanation v2",
    )

    ir_sha_after = canonical_sha256(logical_node)
    assert ir_sha_after == ir_sha_before
    assert logical_node.provenance == EMPTY_PROVENANCE

    updated_node = explain_map_v2.get_node("logical_op", "layer0.rmsnorm")
    assert updated_node is not None
    assert updated_node.label == "Completely rewritten Chinese/English explanation text for debugging"


def test_explain_against_trace_first_divergence_and_root_cause() -> None:
    """Verify exact match, missing kernel, extra kernel, symbol mismatch, and signature mismatch."""
    explain_map = _sample_explain_map()
    k_norm = KernelTraceEntry(
        kernel_id="kern:fused_rmsnorm_quant",
        symbol="aclnnAddRmsNormDynamicQuant",
        stream_id=0,
        input_shapes=((16, 4096),),
        output_shapes=((16, 4096), (16,)),
        dtypes=("bf16", "int8"),
        signature="norm_dyn_quant_v1",
    )
    k_disp = KernelTraceEntry(
        kernel_id="kern:dispatch_a2a",
        symbol="aclnnMoeDistributeDispatch",
        stream_id=0,
        input_shapes=((16, 4096),),
        output_shapes=((16, 4096),),
        dtypes=("int8",),
        signature="mc2_dispatch_v2",
    )
    k_comb = KernelTraceEntry(
        kernel_id="kern:combine_a2a",
        symbol="aclnnMoeDistributeCombine",
        stream_id=0,
        input_shapes=((16, 4096),),
        output_shapes=((16, 4096),),
        dtypes=("bf16",),
        signature="mc2_combine_v2",
    )
    expected = (k_norm, k_disp, k_comb)

    # 1. Exact ordered match.
    exact = explain_against_trace(expected, expected, explain_map=explain_map)
    assert exact.exact_order_match is True
    assert exact.first_divergence_index is None
    assert exact.first_divergence_kind == "none"
    assert exact.missing_kernel_count == 0
    assert exact.extra_kernel_count == 0
    assert exact.signature_mismatches == ()

    # 2. Missing kernel at index 1 (k_disp dropped) -> root cause traces to opt.fused_mc2.
    missing_diff = explain_against_trace(expected, (k_norm, k_comb), explain_map=explain_map)
    assert missing_diff.exact_order_match is False
    assert missing_diff.first_divergence_index == 1
    assert missing_diff.first_divergence_kind == "missing_kernel"
    assert missing_diff.missing_kernel_count == 1
    assert missing_diff.extra_kernel_count == 0
    assert missing_diff.first_divergence_spec_fields == ("opt.fused_mc2",)
    assert missing_diff.first_divergence_policy_decisions == ("rule:mc2_normalize_3_to_2",)

    # 3. Extra kernel inserted at index 1.
    extra_kern = KernelTraceEntry(kernel_id="obs:cast", symbol="aclnnCast", stream_id=0)
    extra_diff = explain_against_trace(
        expected, (k_norm, extra_kern, k_disp, k_comb), explain_map=explain_map,
    )
    assert extra_diff.exact_order_match is False
    assert extra_diff.first_divergence_index == 1
    assert extra_diff.first_divergence_kind == "extra_kernel"
    assert extra_diff.missing_kernel_count == 0
    assert extra_diff.extra_kernel_count == 1

    # 4. Symbol mismatch at index 2 (k_comb replaced by fallback AllReduce).
    obs_alt = KernelTraceEntry(kernel_id="obs:ar", symbol="aclnnAllReduce", stream_id=0)
    sym_diff = explain_against_trace(expected, (k_norm, k_disp, obs_alt), explain_map=explain_map)
    assert sym_diff.first_divergence_index == 2
    assert sym_diff.first_divergence_kind == "symbol_mismatch"
    assert sym_diff.missing_kernel_count == 1
    assert sym_diff.extra_kernel_count == 1
    assert sym_diff.first_divergence_spec_fields == ("opt.fused_mc2",)

    # 5. Geometry / stream / dtype signature mismatch at index 0 beats any later divergence.
    bad_norm = KernelTraceEntry(
        kernel_id="obs:norm",
        symbol="aclnnAddRmsNormDynamicQuant",
        stream_id=1,
        input_shapes=((32, 4096),),
        output_shapes=((16, 4096), (16,)),
        dtypes=("fp16", "int8"),
        signature="norm_dyn_quant_v1",
    )
    sig_diff = explain_against_trace(expected, (bad_norm, k_disp, obs_alt), explain_map=explain_map)
    assert sig_diff.first_divergence_index == 0
    assert sig_diff.first_divergence_kind == "signature_mismatch"
    assert len(sig_diff.signature_mismatches) == 1
    detail = sig_diff.signature_mismatches[0]
    assert detail.mismatch_fields == ("stream_id", "input_shapes", "dtypes")
    assert set(detail.root_spec_fields) == {"opt.flashcomm1", "opt.quant"}
    assert detail.root_policy_decisions == ("rule:fuse_rmsnorm_quant",)


def test_one_screen_renderer_highlights_line1_alerts_across_formats() -> None:
    """Line 1 highlights SKU badge, degraded warnings, and unconsumed flags within 1 screen."""
    explain_map = _sample_explain_map()
    fwd = explain_map.forward_from_spec("opt.fused_mc2")
    back = explain_map.backward_from_bottleneck("hccl")
    diff = explain_against_trace(
        (KernelTraceEntry("kern:dispatch_a2a", "aclnnMoeDistributeDispatch"),),
        (KernelTraceEntry("obs:0", "aclnnAllToAll"),),
        explain_map=explain_map,
    )
    payload = ExplainSummaryPayload(
        sku="Ascend950DT_9582",
        calibration_status="partial_calibrated",
        calibrated_primitives=12,
        total_primitives=18,
        degraded_warnings=("fused_mc2:3->2_fallback", "c11_accel_disabled"),
        unconsumed_flags=("--unknown-flag", "--legacy-knob"),
        admission_tier="structural_probe",
        step_time_ns=1_000_000,
        spec_digest="a" * 64,
        resolved_digest="b" * 64,
        realized_execution_sha256="c" * 64,
        table_sha256="d" * 64,
        effective_table_sha256="e" * 64,
        bottlenecks=(("hccl", 600_000), ("cube", 300_000), ("vector_alu", 100_000)),
        forward_impacts=(fwd,),
        backward_causes=(back,),
        trace_diff=diff,
    )

    text_out = render_explain(payload, fmt="text")
    text_lines = text_out.splitlines()
    assert len(text_lines) <= ONE_SCREEN_MAX_LINES
    assert "SKU:Ascend950DT_9582" in text_lines[0]
    assert "partial_calibrated 12/18" in text_lines[0]
    assert "DEGRADED:2 fused_mc2:3->2_fallback" in text_lines[0]
    assert "UNCONSUMED_FLAGS:2 --unknown-flag,--legacy-knob" in text_lines[0]
    assert "TraceDiff[DIVERGED@0]" in text_out

    md_out = render_explain(payload, fmt="md")
    md_lines = md_out.splitlines()
    assert len(md_lines) <= ONE_SCREEN_MAX_LINES
    assert "SKU:Ascend950DT_9582" in md_lines[0]
    assert "DEGRADED:2" in md_lines[0]
    assert "UNCONSUMED_FLAGS:2" in md_lines[0]

    json_out = render_explain(payload, fmt="json")
    parsed = json.loads(json_out)
    assert parsed["header"]["sku"] == "Ascend950DT_9582"
    assert parsed["header"]["degraded_warnings"] == [
        "fused_mc2:3->2_fallback",
        "c11_accel_disabled",
    ]
    assert parsed["header"]["unconsumed_flags"] == ["--unknown-flag", "--legacy-knob"]
    assert parsed["trace_diff"]["first_divergence_index"] == 0
    assert parsed["trace_diff"]["first_divergence_spec_fields"] == ["opt.fused_mc2"]

    with pytest.raises(ValueError, match="unsupported_render_format"):
        render_explain(payload, fmt="xml")  # type: ignore[arg-type]


def test_causal_explain_map_structural_invariants_and_serialization() -> None:
    """Enforce strictly forward stage edges, no dangling links, and JSON serialization."""
    with pytest.raises(ValueError, match="explain_link_must_move_forward"):
        CausalLink("physical_kernel", "k0", "logical_op", "op0")

    with pytest.raises(ValueError, match="explain_dangling_link"):
        CausalExplainMap(
            nodes=(CausalNode("spec_field", "opt.fused_mc2"),),
            links=(CausalLink("spec_field", "opt.fused_mc2", "policy_decision", "missing_rule"),),
        )

    explain_map = _sample_explain_map()
    serialized = explain_map.to_dict()
    assert serialized["total_step_ns"] == 1_000_000
    assert isinstance(serialized["nodes"], list)
    assert isinstance(serialized["links"], list)
    assert len(serialized["nodes"]) == len(explain_map.nodes)
    assert len(serialized["links"]) == len(explain_map.links)
