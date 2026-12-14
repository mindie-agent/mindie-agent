# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Sub-Wave C2 GQA/SWA SSA and affine-legalization regression tests."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import api
from mindie_agent.sim.catalog.draft_geometry import native_draft_layer_plans
from mindie_agent.sim.hub.graph_rewrite import (
    AffineLogicalRankRewrite,
    prepare_affine_ports_logical,
)
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.affine_legalize import AliasZeroCopyWitness, MaterializeGlueOpWitness
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import SequenceParallelDeclaration
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.frontend.gqa_projections import (
    _gqa_projections_logical,
    _lower_gqa_dcp_query_logical,
)
from mindie_agent.sim.prediction.frontend.gqa_sparse_attention import (
    GBSA_METADATA_TOTAL_WORDS,
)
from mindie_agent.sim.prediction.frontend.gqa_tensor_declarations import uses_mrope_qkv_kernel
from mindie_agent.sim.prediction.values.typed import LoweringValue, produced_values_logical
from mindie_agent.sim.prediction.values.uses import producer_input_values_logical
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.stack import compute_model_checkpoint_fingerprint
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.workload import RequestView
from scripts.ci.sim._arch_governance_ratchet import _scan_ag023, _scan_ag025

pytestmark = pytest.mark.tier0

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A5 = "Ascend950DT_9582"
_SWA_DRAFT = "Inferact/Kimi-K3.1-Pro-DSpark"
_SWA_WINDOW = 2048
_SWA_PROPOSALS = 7
_SWA_ACCEPTANCE = 4.5
_K31_LAYERS = 13
_PROMPT_TOKENS = 4096
_OUTPUT_TOKENS = 8
_DECODE_CONTEXT = 512
_PREFILL_TOKENS = 256
_TP4 = 4
_EP4 = 4
_DCP4 = 4
_BATCH_FOUR = 4
_GEMMA_LAYERS = 6
_GEMMA_FULL_LAYER = 5
_BITS_PER_BYTE = 8
_MIGRATED_ZERO_AG025_FILES = frozenset({
    "mindie_agent/sim/prediction/frontend/gqa_projections.py",
    "mindie_agent/sim/prediction/frontend/gqa_attention_batches.py",
    "mindie_agent/sim/prediction/frontend/gqa_request_geometry.py",
    "mindie_agent/sim/prediction/frontend/gqa_sparse_attention.py",
})
_OWNED_FILES = _MIGRATED_ZERO_AG025_FILES
_HONESTLY_RETAINED_AG025: dict[str, tuple[int, int]] = {}


def _prepare_affine_logical(nodes: tuple[LogicalOpNode, ...]) -> AffineLogicalRankRewrite:
    by_id = {node.op_id: node for node in nodes}
    values = {node.op_id: produced_values_logical(node) for node in nodes}
    edges = {
        node.op_id: (tuple(d for d in node.data_deps if d not in node.control_deps), node.control_deps)
        for node in nodes
    }

    def _bind(
        node: LogicalOpNode,
        deps: tuple[str, ...],
        vals: Mapping[str, tuple[LoweringValue, ...]],
        _by_id: Mapping[str, LogicalOpNode],
    ) -> tuple[LoweringValue, ...]:
        return producer_input_values_logical(replace(node, data_deps=deps), vals)

    return prepare_affine_ports_logical(nodes, 0, by_id, values, edges, _bind, frozenset(), {})


def _compile(case: api.Case, step: StepRequest):
    spine = CanonicalOriginSpine(case)
    invocation = spine.resolve_invocation(step)
    plan = spine.compile_physical_plan(invocation.program, invocation)
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    return invocation, plan, plan.kernels_by_rank[0][1]


def test_c1h_owned_gqa_swa_files_ratchet_and_honest_retention() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    ag023_hits = [f for f in _scan_ag023(repo_root) if f.path.as_posix() in _OWNED_FILES]
    assert not ag023_hits
    shape_hits, opspec_hits = _scan_ag025(repo_root)
    for rel in _MIGRATED_ZERO_AG025_FILES:
        assert not [f for f in shape_hits if f.path.as_posix() == rel]
        assert not [f for f in opspec_hits if f.path.as_posix() == rel]
    for rel, (expected_shapes, expected_opspecs) in _HONESTLY_RETAINED_AG025.items():
        assert len([f for f in shape_hits if f.path.as_posix() == rel]) == expected_shapes
        assert len([f for f in opspec_hits if f.path.as_posix() == rel]) == expected_opspecs


@pytest.mark.parametrize(("tokens", "expect_slices"), [(1, 0), (2, 2)])
def test_unfused_ordinary_qk_norm_legalizes_via_affine_ports(tokens: int, expect_slices: int) -> None:
    base_case = api.compose_case(
        "qwen3-32b", _A5,
        options={
            "admission_mode": _PROBE, "layers": 1, "tp": _TP4, "quant": "bf16",
            "graph_capture_mode": "none",
            "exclude_optimizations": ("qkv_norm_rope_fusion",),
        },
    )
    model = replace(base_case.model, catalog_facts=())
    assert not uses_mrope_qkv_kernel(model, model.layer_plans[0])
    admission = replace(
        base_case.runtime.admission,
        model_checkpoint_fingerprint=compute_model_checkpoint_fingerprint(model),
    )
    case = replace(
        base_case,
        model=model,
        runtime=replace(base_case.runtime, admission=admission),
    )
    step = StepRequest("decode", 1, _DECODE_CONTEXT, tokens, scope="model", admission_mode=_PROBE)
    invocation, _, kernels = _compile(case, step)
    logical_nodes = invocation.logical_graph.nodes_by_rank[0][1]
    by_id = {node.op_id: node for node in logical_nodes}

    assert "s0.l0.q_slice" not in by_id
    assert "s0.l0.k_slice" not in by_id
    for port, suffix in (("query", "q"), ("key", "k")):
        norm_node = by_id[f"s0.l0.{suffix}_norm"]
        assert isinstance(norm_node, LogicalOpNode)
        assert norm_node.semantic_kind == "rmsnorm"
        assert norm_node.logical_outputs[0].dtype == DTypeCode.BF16
        assert norm_node.logical_outputs[0].shape[0] == tokens
        assert norm_node.control_deps == ()
        assert norm_node.data_deps == ("s0.l0.qkv",)
        assert len(norm_node.ports.affine_realizations) == 1
        real = norm_node.ports.affine_realizations[0]
        assert real.port_name == port
        assert real.shared_temporary == f"s0.l0.{suffix}_slice"

    affine = _prepare_affine_logical(logical_nodes)
    qkv_transfers = [
        transfer for transfer in affine.transfers.values()
        if transfer.consumer_op_id in {"s0.l0.q_norm", "s0.l0.k_norm"}
    ]
    assert len(qkv_transfers) == expect_slices
    if expect_slices:
        assert [t.kind for t in qkv_transfers] == ["Slice", "Slice"]
        assert [t.aclnn_symbol for t in qkv_transfers] == [
            cann_symbols.Contiguous, cann_symbols.Contiguous,
        ]
        plan = model.layer_plans[0]
        local_q = plan.num_heads // _TP4
        local_kv = plan.num_kv_heads // _TP4
        elem_bits = int(dtype_bytes(model.activation_dtype) * _BITS_PER_BYTE)
        assert qkv_transfers[0].source.offset_bits == 0
        assert qkv_transfers[1].source.offset_bits == local_q * plan.head_dim * elem_bits
        assert qkv_transfers[0].destination.payload_bytes == tokens * local_q * plan.head_dim * int(
            dtype_bytes(model.activation_dtype)
        )
        assert qkv_transfers[1].destination.payload_bytes == tokens * local_kv * plan.head_dim * int(
            dtype_bytes(model.activation_dtype)
        )
        kernel_ids = [k.occurrence_key[-1] for k in kernels]
        assert "s0.l0.q_norm.affine.before.query.0" in kernel_ids
        assert "s0.l0.k_norm.affine.before.key.0" in kernel_ids
        assert kernel_ids.index("s0.l0.q_norm.affine.before.query.0") < kernel_ids.index("s0.l0.q_norm")
        assert kernel_ids.index("s0.l0.k_norm.affine.before.key.0") < kernel_ids.index("s0.l0.k_norm")
    else:
        for port, suffix in (("query", "q"), ("key", "k")):
            verdict = affine.verdicts[f"s0.l0.{suffix}_norm", port]
            assert isinstance(verdict, AliasZeroCopyWitness)


@pytest.mark.parametrize("sequences", [1, _BATCH_FOUR])
def test_gemma4_v_norm_forces_explicit_affine_slice_for_q_k_v(sequences: int) -> None:
    case = api.compose_case(
        "gemma-4-31b", _A5,
        options={
            "admission_mode": _PROBE, "language_model_only": True,
            "layers": _GEMMA_LAYERS, "tp": _TP4, "quant": "bf16", "sp": False,
            "graph_capture_mode": "decode_only_graph_capture",
        },
    )
    step = StepRequest("decode", 1, _DECODE_CONTEXT, sequences, scope="model", admission_mode=_PROBE)
    invocation, _, kernels = _compile(case, step)
    logical_nodes = invocation.logical_graph.nodes_by_rank[0][1]
    affine = _prepare_affine_logical(logical_nodes)

    for layer in (0, _GEMMA_FULL_LAYER):
        prefix = f"s0.l{layer}"
        layer_logical = {node.op_id for node in logical_nodes if node.layer_idx == layer}
        for legacy in ("q_slice", "k_slice", "v_slice"):
            assert f"{prefix}.{legacy}" not in layer_logical

        for port, suffix in (("query", "q"), ("key", "k"), ("value", "v")):
            verdict = affine.verdicts[f"{prefix}.{suffix}_norm", port]
            assert isinstance(verdict, MaterializeGlueOpWitness)
            assert verdict.kind == "Slice"
            assert verdict.before_stages[0].aclnn_symbol == cann_symbols.Slice

        layer_kernels = [k.occurrence_key[-1] for k in kernels if k.occurrence_key[-1].startswith(f"{prefix}.")]
        expected_order = [
            f"{prefix}.q_norm.affine.before.query.0",
            f"{prefix}.q_norm",
            f"{prefix}.k_norm.affine.before.key.0",
            f"{prefix}.k_norm",
            f"{prefix}.rope",
            f"{prefix}.v_norm.affine.before.value.0",
            f"{prefix}.v_norm",
            f"{prefix}.cache",
        ]
        positions = [layer_kernels.index(op_id) for op_id in expected_order]
        assert positions == sorted(positions)


def test_k31_dspark_swa2048_fused_and_unfused_draft_qk_norm() -> None:
    case = api.compose_case(
        "kimi-k3.1", _A5,
        options={
            "admission_mode": _PROBE, "layers": _K31_LAYERS, "tp": _TP4, "ep": _EP4, "dcp": _DCP4,
            "quant": "w4a8_mxfp", "kv_cache_dtype": "fp8_e4m3", "enable_force_eplb": False,
            "graph_capture_mode": "none", "prompt_tokens": _PROMPT_TOKENS,
            "output_tokens": _OUTPUT_TOKENS, "spec_method": "dspark", "draft_model": _SWA_DRAFT,
            "mtp_proposal_tokens": _SWA_PROPOSALS, "mtp_acceptance_length": _SWA_ACCEPTANCE,
        },
    )
    step = StepRequest("decode", 1, _PROMPT_TOKENS, 1, scope="model", admission_mode=_PROBE)
    _, _, kernels = _compile(case, step)
    draft_l0 = [k for k in kernels if k.occurrence_key[-1].startswith("draft0.s0.l0.")]
    draft_ids = [k.occurrence_key[-1] for k in draft_l0]
    assert "draft0.s0.l0.qk_norm" in draft_ids
    assert "draft0.s0.l0.qkv.value" in draft_ids
    assert "draft0.s0.l0.rope" in draft_ids
    draft_attn = next(k for k in draft_l0 if k.family == "attention")
    assert draft_attn.abi_binding.device_kernel_expansion == ("FusedInferAttentionScore",)
    assert draft_attn.spec.window_size == _SWA_WINDOW

    # Also verify unfused ordinary QK norm path on the same SWA2048 draft geometry.
    draft_spec = case.model.auxiliary.value.dspark.value
    draft_plans = native_draft_layer_plans(case.model, draft_spec)
    unfused_plan = replace(draft_plans[0], qk_norm=True, q_output_gate=False)
    unfused_model = replace(case.model, catalog_facts=(), layer_plans=(unfused_plan,))
    assert not uses_mrope_qkv_kernel(unfused_model, unfused_plan)
    unfused_runtime = replace(
        case.runtime,
        lowering_passes=tuple(p for p in case.runtime.lowering_passes if p != "qkv_norm_rope"),
    )
    local_heads = unfused_plan.num_heads // _TP4
    local_kv_heads = unfused_plan.num_kv_heads // _TP4
    nodes, qkv, rope, _, _, _, normalized = _gqa_projections_logical(
        "draft0.s0.l0", unfused_plan, 0, "draft0.s0.l0.norm1", unfused_model,
        case.model.quant.value, "draft", 3, ("req0",), local_heads, local_kv_heads, 2,
        unfused_plan.head_dim, False, False, runtime=unfused_runtime,
    )
    assert normalized is None
    node_map = {node.op_id: node for node in (*nodes, rope)}
    assert "draft0.s0.l0.q_slice" not in node_map
    assert "draft0.s0.l0.k_slice" not in node_map
    affine = _prepare_affine_logical((*nodes, rope))
    transfers = [
        t for t in affine.transfers.values()
        if t.consumer_op_id in {"draft0.s0.l0.q_norm", "draft0.s0.l0.k_norm"}
    ]
    assert [t.kind for t in transfers] == ["Slice", "Slice"]
    assert qkv.op_id == "draft0.s0.l0.qkv"


def test_pcp_query_allgather_uses_ssa_collective() -> None:
    case = api.compose_case(
        "qwen3-32b", _A5,
        options={"admission_mode": _PROBE, "layers": 1, "tp": 2, "quant": "bf16", "graph_capture_mode": "none"},
    )
    plan = case.model.layer_plans[0]
    heads = plan.num_heads // 2
    width = plan.head_dim
    parallel = ParallelSpec(tp=2, pcp=2, dcp=Slot.of(2), cp_plan="pcp_dcp")
    view = RequestView.create("req0", _PREFILL_TOKENS // 2, _DECODE_CONTEXT, True, "prefill", global_q_len=_PREFILL_TOKENS)
    nodes: list[LogicalOpNode] = []
    _lower_gqa_dcp_query_logical(
        nodes, query_producer="s0.l0.rope", views=(view,), parallel=parallel,
        prefix="s0.l0", stage=0, plan=plan, requests=("req0",), mode="prefill",
        model=case.model, heads=heads, width=width, padded_tokens=_PREFILL_TOKENS // 2,
        layer_dcp=2, cacheless=False, pcp_factor=2, tp_gather=1, dp_width=1,
        cohort_dec_views=(), peer_dec_rows=None, local_dp_pos=0, idle_dcp_owner=False,
    )
    ag = next(node for node in nodes if node.op_id == "s0.l0.pcp_query_allgather")
    query_width = heads * width
    expected_in = (_PREFILL_TOKENS // 2, query_width)
    expected_out = (_PREFILL_TOKENS, query_width)
    assert ag.semantic_kind == "allgather"
    assert ag.logical_inputs[0].shape == expected_in
    assert ag.logical_outputs[0].shape == expected_out
    assert ag.ports.tensor_inputs[0].shape == Slot.of(expected_in)
    assert ag.ports.tensor_outputs[0].shape == Slot.of(expected_out)
    assert ag.ports.input_bindings.present
    assert ag.ports.input_bindings.value[0].producer.value == "s0.l0.rope"
    assert ag.ports.input_bindings.value[0].port.value == "query"
    assert ag.sharding.group_axis.value.value == "pcp"
    assert ag.sharding.sequence_parallel == Slot.of(SequenceParallelDeclaration(True))
    assert ag.logical_inputs[0].logical_bytes == (_PREFILL_TOKENS // 2) * query_width * dtype_bytes(case.model.activation_dtype)


def test_gbsa_metadata_and_gqa_batches_compile_cleanly() -> None:
    # Uniform decode graph replay omits per-layer QSA GBSA metadata (prepared before replay);
    # non-uniform mixed-q_len decode retains the real AI_CPU metadata fallback call.
    q38_case = api.compose_case(
        "qwen3.8-flash-next", _A5,
        options={
            "admission_mode": _PROBE, "layers": 4, "tp": _TP4, "ep": _EP4, "quant": "bf16",
            "prompt_tokens": _DECODE_CONTEXT, "output_tokens": 32, "concurrency": _BATCH_FOUR,
            "graph_capture_mode": "decode_only_graph_capture",
        },
    )
    q38_decode = StepRequest("decode", 1, _DECODE_CONTEXT, _BATCH_FOUR, scope="model", admission_mode=_PROBE)
    q38_dec_inv, _, _ = _compile(q38_case, q38_decode)
    assert not [
        node for node in q38_dec_inv.logical_graph.nodes_by_rank[0][1]
        if node.semantic_kind == "attention_metadata"
    ]

    mixed_reqs = (
        RequestView(request_id="r0", phase="decode", q_len=1, context=_DECODE_CONTEXT, samples=1),
        RequestView(request_id="r1", phase="decode", q_len=2, context=_DECODE_CONTEXT, samples=1),
    )
    q38_mixed = StepRequest("decode", 3, _DECODE_CONTEXT, 2, requests=mixed_reqs, scope="model", admission_mode=_PROBE)
    q38_inv, _, q38_kernels = _compile(q38_case, q38_mixed)
    meta_nodes = [
        node for node in q38_inv.logical_graph.nodes_by_rank[0][1]
        if node.semantic_kind == "attention_metadata"
    ]
    assert meta_nodes
    meta = meta_nodes[0]
    assert meta.logical_outputs[0].shape == (GBSA_METADATA_TOTAL_WORDS,)
    assert meta.execution.lowering.execution_core == Slot.of("aicpu")
    assert tuple(p.port.value for p in meta.ports.tensor_outputs) == ("metadata",)
    assert any(
        k.abi_binding.aclnn_symbol == cann_symbols.GenericBlockSparseAttentionMetadata
        for k in q38_kernels
    )

    # Dense FIA prefill binding & fused decode batching on Qwen3-32B.
    qwen_case = api.compose_case(
        "qwen3-32b", _A5,
        options={"admission_mode": _PROBE, "layers": 2, "tp": _TP4, "quant": "bf16", "graph_capture_mode": "none"},
    )
    prefill_inv, _, prefill_kernels = _compile(
        qwen_case, StepRequest("prefill", _PREFILL_TOKENS, 0, 1, scope="model", admission_mode=_PROBE),
    )
    prefill_attn = next(
        node for node in prefill_inv.logical_graph.nodes_by_rank[0][1]
        if node.op_id == "s0.l0.attention"
    )
    assert prefill_attn.execution.attention.attention_contract.present
    assert prefill_attn.logical_outputs[0].shape[0] == _PREFILL_TOKENS
    assert any(k.occurrence_key[-1] == "s0.l0.attention" for k in prefill_kernels)

    decode_inv, _, decode_kernels = _compile(
        qwen_case, StepRequest("decode", 1, _DECODE_CONTEXT, _BATCH_FOUR, scope="model", admission_mode=_PROBE),
    )
    decode_attn = next(
        node for node in decode_inv.logical_graph.nodes_by_rank[0][1]
        if node.op_id == "s0.l0.attention"
    )
    assert decode_attn.logical_outputs[0].shape[0] == _BATCH_FOUR
    assert len(decode_attn.ports.request_shapes) == _BATCH_FOUR
    assert any(k.occurrence_key[-1] == "s0.l0.attention" for k in decode_kernels)
