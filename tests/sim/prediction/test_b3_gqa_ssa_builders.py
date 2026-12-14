# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave II-B3 Step 3a-1A pure SSA LogicalOpNode tests for Attention/GQA/FIA/SharedKV."""
from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import api
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_execution_contracts import (
    AttentionTrafficPlan,
    OpAttentionContract,
    OpExecutionContract,
)
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.ir.window_lag import TransferOffloadSemantics
from mindie_agent.sim.prediction.frontend import (
    attention_builders,
    attention_prefix_reads,
    fia_call_builders,
    fia_host_policy,
    gqa_sparse_attention,
    partial_attention_builders,
    sharedkv_builders,
    software_bindings,
)
from mindie_agent.sim.prediction.operators.attention.leaf import (
    FIA_ABI,
    QUANT_MODE_BF16,
    AttentionContract,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.workload import PrefixIdentity, RequestView

pytestmark = pytest.mark.tier0

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A5 = "Ascend950DT_9582"

_B3_GQA_EXCLUSIVE_FILES: tuple[str, ...] = (
    "mindie_agent/sim/prediction/frontend/attention_builders.py",
    "mindie_agent/sim/prediction/frontend/attention_prefix_reads.py",
    "mindie_agent/sim/prediction/frontend/fia_call_builders.py",
    "mindie_agent/sim/prediction/frontend/fia_host_policy.py",
    "mindie_agent/sim/prediction/frontend/gqa_attention_batches.py",
    "mindie_agent/sim/prediction/frontend/gqa_batch_geometry.py",
    "mindie_agent/sim/prediction/frontend/gqa_cache_builders.py",
    "mindie_agent/sim/prediction/frontend/gqa_projections.py",
    "mindie_agent/sim/prediction/frontend/gqa_request_geometry.py",
    "mindie_agent/sim/prediction/frontend/gqa_sparse_attention.py",
    "mindie_agent/sim/prediction/frontend/gqa_tensor_declarations.py",
    "mindie_agent/sim/prediction/frontend/partial_attention_builders.py",
    "mindie_agent/sim/prediction/frontend/sharedkv_builders.py",
)

_FORBIDDEN_CORE_CALLS = frozenset({
    "gemm_op", "vector_op", "comm_op", "cache_store_op",
})
_FORBIDDEN_CORE_KEYWORDS = frozenset({
    "macs", "vector_ops", "mte2_bytes", "mte3_bytes", "link_bytes", "hbm_bytes",
    "recipe", "local_shape", "padded_shape", "semantic_shape", "launch_shape",
})


def test_b3_gqa_13_files_zero_legacy_bridge_and_pure_logical_cores() -> None:
    """Lock legacy emit_*_bridge == 0, legacy op factories == 0, .recipe == 0, and pure *_logical cores."""
    repo_root = Path(__file__).resolve().parents[3]
    bridge_hits: list[str] = []
    legacy_factory_hits: list[str] = []
    recipe_attr_hits: list[str] = []
    core_hits: list[str] = []

    for rel in _B3_GQA_EXCLUSIVE_FILES:
        src = (repo_root / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id.startswith("emit_") and node.id.endswith("_bridge"):
                bridge_hits.append(f"{rel}:{node.lineno}:{node.id}")
            if isinstance(node, ast.Attribute) and node.attr.startswith("emit_") and node.attr.endswith("_bridge"):
                bridge_hits.append(f"{rel}:{node.lineno}:.{node.attr}")
            if isinstance(node, ast.Call):
                fn = node.func
                name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                if name in _FORBIDDEN_CORE_CALLS:
                    legacy_factory_hits.append(f"{rel}:{node.lineno}:{name}")
            if isinstance(node, ast.Attribute) and node.attr == "recipe":
                recipe_attr_hits.append(f"{rel}:{node.lineno}")
            if isinstance(node, ast.FunctionDef) and node.name.endswith("_logical"):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Attribute) and sub.attr == "recipe":
                        core_hits.append(f"{rel}:{sub.lineno}:{node.name}:.recipe")
                    if isinstance(sub, ast.Call):
                        fn = sub.func
                        name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                        if name in _FORBIDDEN_CORE_CALLS:
                            core_hits.append(f"{rel}:{sub.lineno}:{node.name}:{name}")
                        for kw in sub.keywords:
                            if kw.arg in _FORBIDDEN_CORE_KEYWORDS:
                                core_hits.append(f"{rel}:{sub.lineno}:{node.name}:kw={kw.arg}")

    assert bridge_hits == []
    assert legacy_factory_hits == []
    assert recipe_attr_hits == []
    assert core_hits == []


def test_gqa_logical_emits_pure_ssa_nodes_on_qwen3_and_gemma4() -> None:
    """Verify gqa_logical produces complete LogicalOpNodes with native FIA contract and zero legacy ops."""
    qwen_case = api.compose_case(
        "qwen3-32b", _A5,
        options={"admission_mode": _PROBE, "layers": 2, "tp": 4, "quant": "bf16", "graph_capture_mode": "none"},
    )
    plan = qwen_case.model.layer_plans[0]
    quant = qwen_case.model.quant.value
    prefill_view = RequestView(request_id="r0", phase="prefill", q_len=128, context=0, samples=True)
    result = attention_builders.gqa_logical(
        prefix="s0.l0", plan=plan, views=(prefill_view,), stage=0, deps="s0.l0.norm",
        model=qwen_case.model, parallel=qwen_case.runtime.parallel, quant=quant,
        mode="prefill", padded_tokens=128, runtime=qwen_case.runtime, machine=qwen_case.machine,
    )
    assert isinstance(result, attention_builders.LogicalAttentionResult)
    assert all(isinstance(node, LogicalOpNode) for node in result.nodes)
    by_id = {node.op_id: node for node in result.nodes}
    qkv = by_id["s0.l0.qkv"]
    assert qkv.semantic_kind == "qkv_projection"
    assert qkv.execution.matrix.present
    assert qkv.logical_inputs[0].shape == (128, qwen_case.model.hidden_size)
    attn = by_id["s0.l0.attention"]
    assert attn.semantic_kind == "attention"
    assert attn.source_boundary == "kernel"
    assert attn.execution.attention.attention_contract.present
    assert attn.execution.attention.attention_contract.value.abi == SymbolName(FIA_ABI)
    assert result.last == "s0.l0.tp_attn"

    gemma_case = api.compose_case(
        "gemma-4-31b", _A5,
        options={"admission_mode": _PROBE, "layers": 6, "tp": 4, "quant": "bf16", "graph_capture_mode": "none"},
    )
    gemma_plan = gemma_case.model.layer_plans[0]
    gemma_res = attention_builders.gqa_logical(
        prefix="s0.l0", plan=gemma_plan, views=(prefill_view,), stage=0, deps="s0.l0.norm",
        model=gemma_case.model, parallel=gemma_case.runtime.parallel, quant=gemma_case.model.quant.value,
        mode="prefill", padded_tokens=128, runtime=gemma_case.runtime, machine=gemma_case.machine,
    )
    assert all(isinstance(node, LogicalOpNode) for node in gemma_res.nodes)
    assert any(node.semantic_kind == "rmsnorm" for node in gemma_res.nodes)


def test_make_attention_node_logical_emits_typed_native_contract() -> None:
    """Verify fia_call_builders.make_attention_node_logical emits a complete LogicalOpNode."""
    contract = AttentionContract(
        query_tokens=64, num_heads=16, num_kv_heads=2, head_dim=128, v_head_dim=128,
        sequences=((64, 64),), phase="prefill", causal=True, kv_layout="TND",
        quant_mode=QUANT_MODE_BF16, abi=FIA_ABI, return_lse=True,
    )
    node = fia_call_builders.make_attention_node_logical(
        contract, op_id="s0.l0.fia", deps=("s0.l0.rope",), stage=0, layer=0, requests=("r0",), dtype="bf16",
    )
    assert isinstance(node, LogicalOpNode)
    assert node.semantic_kind == "attention"
    assert node.source_boundary == "kernel"
    assert node.data_deps == ("s0.l0.rope",)
    assert node.logical_outputs[0].shape == (64, 16, 128)
    assert tuple(spec.name for spec in node.logical_outputs[1:]) == ("lse",)
    assert node.execution.attention.attention_contract.value.abi == SymbolName(FIA_ABI)
    assert node.execution.lowering.native_kind == Slot.of(SymbolName(FIA_ABI))


def test_attention_prefix_reads_logical_and_fia_host_policy_prefix_rebound() -> None:
    """Verify prefix reuse updates LogicalOpNode without .recipe and distinguishes non-fused vs rebound."""
    qwen_case = api.compose_case(
        "qwen3-32b", _A5,
        options={
            "admission_mode": _PROBE, "layers": 2, "tp": 4, "quant": "bf16",
            "prefix_cache_mode": "shared", "graph_capture_mode": "none",
        },
    )
    plan = qwen_case.model.layer_plans[0]
    quant = qwen_case.model.quant.value
    shared_id = PrefixIdentity(cache_key="shared-prompt")
    views = (
        RequestView(request_id="r0", phase="prefill", q_len=32, context=256, samples=True,
                    prefix_tokens=256, prefix_identity=shared_id),
        RequestView(request_id="r1", phase="prefill", q_len=32, context=256, samples=True,
                    prefix_tokens=256, prefix_identity=shared_id),
    )
    base_node = LogicalOpNode(
        op_id="s0.l0.attention", semantic_kind="attention", layer_idx=0, role="prefill",
        logical_inputs=(), logical_outputs=(TensorSpec("output", (64, 16, 128), DTypeCode.BF16, 262144),),
        data_deps=("s0.l0.rope",), control_deps=(), quant_role="attention",
        execution=OpExecutionContract(
            attention=OpAttentionContract(
                attention_traffic_plan=Slot.of(AttentionTrafficPlan(cache_read_bytes=Slot.of(4194304.0))),
            ),
        ),
        stage=0, requests=("r0", "r1"),
    )
    shared_runtime = replace(qwen_case.runtime, prefix_cache_mode="shared")
    updated, applied = attention_prefix_reads.apply_attention_prefix_reads_logical(
        base_node, views=views, sweeps_by_view=(288, 288), shared_sweeps_by_view=(256, 256),
        row_bytes=1024.0, layer_index=0, runtime=shared_runtime, kernel_reuse="tile",
    )
    assert applied is True
    assert updated.execution.attention.cert_kv_hbm_read_bytes.present
    assert updated.execution.attention.cert_kv_hbm_read_bytes.value < 4194304.0

    # Non-fused branch (prefix_rebound=False): still FIA-eligible even though cert_kv < cache_read.
    non_fused_key = fia_host_policy._dense_fia_prefill_tiling_key_logical(
        updated, views, mode="prefill", selected=None, user_pinned_attn=False,
        eff_topk=0, eff_window=0, dense_win=0, eff_cp=1, width=128, v_width=128,
        model=qwen_case.model, quant=quant, cacheless=False, plan=plan,
        machine=qwen_case.machine, prefix_rebound=False, has_explicit_prefill_recipe=False,
    )
    assert non_fused_key is not None
    assert non_fused_key[1] == "bf16"

    # Fused branch after prefix rebind (prefix_rebound=True): must reject dense FIA prefill.
    rebound_key = fia_host_policy._dense_fia_prefill_tiling_key_logical(
        updated, views, mode="prefill", selected=None, user_pinned_attn=False,
        eff_topk=0, eff_window=0, dense_win=0, eff_cp=1, width=128, v_width=128,
        model=qwen_case.model, quant=quant, cacheless=False, plan=plan,
        machine=qwen_case.machine, prefix_rebound=True, has_explicit_prefill_recipe=False,
    )
    assert rebound_key is None

    # Explicit flash_attention_prefill recipe in runtime config also suppresses dense FIA override.
    explicit_key = fia_host_policy._dense_fia_prefill_tiling_key_logical(
        updated, views, mode="prefill", selected=None, user_pinned_attn=False,
        eff_topk=0, eff_window=0, dense_win=0, eff_cp=1, width=128, v_width=128,
        model=qwen_case.model, quant=quant, cacheless=False, plan=plan,
        machine=qwen_case.machine, prefix_rebound=False, has_explicit_prefill_recipe=True,
    )
    assert explicit_key is None


def test_gbsa_metadata_logical_preserves_1d_word_shape_natively() -> None:
    """Verify gbsa_metadata (batch_query_grid=False) keeps 1D (1024,) word shape and typed metadata contract."""
    q38_case = api.compose_case(
        "qwen3.8-flash-next", _A5,
        options={
            "admission_mode": _PROBE, "layers": 4, "tp": 4, "ep": 4, "quant": "bf16",
            "prompt_tokens": 512, "output_tokens": 32, "concurrency": 2,
            "graph_capture_mode": "decode_only_graph_capture",
        },
    )
    sparse_plan = next(layer for layer in q38_case.model.layer_plans if layer.index_topk > 0)
    mixed_views = (
        RequestView(request_id="r0", phase="decode", q_len=1, context=512, samples=True),
        RequestView(request_id="r1", phase="decode", q_len=2, context=512, samples=True),
    )
    nodes: list[LogicalOpNode] = []
    meta_id = gqa_sparse_attention._emit_gbsa_metadata_if_needed_logical(
        nodes, prefix="s0.l3", stage=0, plan=sparse_plan, requests=("r0", "r1"), mode="decode",
        views=mixed_views, topk_id="s0.l3.index_topk", eff_topk=sparse_plan.index_topk,
        sel_topk=sparse_plan.index_topk, selected=None, local_heads=sparse_plan.num_heads // 4,
        kv_heads=max(1, sparse_plan.num_kv_heads // 4), head_dim=sparse_plan.head_dim,
        padded_tokens=3, quant=q38_case.model.quant.value, runtime=q38_case.runtime,
        machine=q38_case.machine, gbsa_metadata_cache=None,
    )
    assert meta_id == "s0.l3.gbsa_metadata"
    assert len(nodes) == 1
    meta_node = nodes[0]
    expected_shape = (gqa_sparse_attention.GBSA_METADATA_TOTAL_WORDS,)
    assert meta_node.semantic_kind == "attention_metadata"
    assert meta_node.source_boundary == "kernel"
    assert meta_node.data_deps == ("s0.l3.index_topk",)
    assert meta_node.logical_outputs[0].shape == expected_shape
    assert meta_node.logical_outputs[0].dtype == DTypeCode.INT32
    assert meta_node.logical_outputs[0].logical_bytes == gqa_sparse_attention.GBSA_METADATA_TOTAL_WORDS * 4
    assert meta_node.ports.tensor_outputs[0].shape == Slot.of(expected_shape)
    assert not meta_node.ports.input_shape.present and not meta_node.ports.output_shape.present
    assert meta_node.execution.lowering.execution_core == Slot.of("aicpu")
    assert meta_node.execution.lowering.invocation_class == Slot.of("aicpu")
    assert meta_node.execution.lowering.native_kind == Slot.of(SymbolName("GenericBlockSparseAttentionMetadata"))
    assert meta_node.execution.lowering.metadata_call.present
    assert meta_node.execution.lowering.metadata_call.value.batch == Slot.of(2)
    assert meta_node.execution.lowering.metadata_call.value.query_rows == Slot.of(3)


def test_partial_attention_builders_logical_and_sharedkv_logical() -> None:
    """Verify partial_attention_builders *_logical and sharedkv_builders._lower_op_logical emit pure SSA."""
    qwen_case = api.compose_case(
        "qwen3-32b", _A5,
        options={"admission_mode": _PROBE, "layers": 2, "tp": 2, "pp": 2, "quant": "bf16"},
    )
    plan = qwen_case.model.layer_plans[0]
    quant = qwen_case.model.quant.value
    view = RequestView(request_id="r0", phase="prefill", q_len=32, context=0, samples=True)

    unmodeled_nodes, unmodeled_last = partial_attention_builders.unmodeled_logical(
        prefix="s0.l0", deps="s0.l0.norm", stage=0, plan=plan, views=(view,), mode="prefill",
    )
    assert len(unmodeled_nodes) == 1
    assert unmodeled_nodes[0].semantic_kind == "barrier"
    assert unmodeled_last == "s0.l0.unmodeled_attention"
    assert unmodeled_nodes[0].execution.runtime.unmodeled_component == Slot.of(plan.architecture)

    shared_plan = replace(plan, index=1, kv_owner_layer_id=0)
    xfer_nodes, xfer_last = partial_attention_builders.shared_kv_input_logical(
        prefix="s1.l1", plan=shared_plan, stage=1, views=(view,), cache_ids={0: "s0.l0.cache"},
        stage_of=lambda layer: 0 if layer == 0 else 1, parallel=qwen_case.runtime.parallel,
        quant=quant, mode="prefill", model=qwen_case.model,
    )
    assert len(xfer_nodes) == 1
    assert xfer_nodes[0].semantic_kind == "cache_transfer"
    assert xfer_last == "s1.l1.shared_kv_transfer"
    assert isinstance(xfer_nodes[0].semantics.value, TransferOffloadSemantics)
    assert xfer_nodes[0].semantics.value.logical_transfer.payload_bytes > 0

    proj_nodes, proj_last, proj_cache = partial_attention_builders.projection_only_logical(
        prefix="s0.l0", deps="s0.l0.norm", stage=0, plan=plan, views=(view,), mode="prefill",
        model=qwen_case.model, parallel=qwen_case.runtime.parallel, quant=quant, padded_tokens=32,
        cache_ids={}, stage_of=lambda _: 0,
    )
    assert all(isinstance(n, LogicalOpNode) for n in proj_nodes)
    assert tuple(n.semantic_kind for n in proj_nodes) == (
        "qkv_projection", "cache_store", "barrier", "output_projection", "allreduce",
    )
    assert proj_last == "s0.l0.tp_attn"
    assert proj_cache == Slot.of("s0.l0.known_cache")

    selection = software_bindings.select(
        {
            "sharedkv_attention": {
                "implementation": sharedkv_builders.IMPLEMENTATION,
                "options": {
                    "owner_schedule": sharedkv_builders.OWNER_SCHEDULE,
                    "selected_rows": "valid_prefix",
                    "sinks_dtype": "fp32",
                    "metadata_s2_split": False,
                    "return_softmax_lse": False,
                    "scratch_policy": "resident",
                },
            }
        },
        "sharedkv_attention",
    )
    assert selection is not None
    scfa_view = RequestView(request_id="r0", phase="prefill", q_len=16, context=64, samples=True)
    scfa_base = LogicalOpNode(
        op_id="s0.l0.attention.0", semantic_kind="attention", layer_idx=0, role="prefill",
        logical_inputs=(), logical_outputs=(TensorSpec("output", (16, 16, plan.head_dim), DTypeCode.BF16, 65536),),
        data_deps=("s0.l0.rope",), control_deps=(), quant_role="attention",
        stage=0, requests=("r0",),
    )
    with pytest.raises(ModelingError, match="sharedkv_scfa_requires_compressed_sparse_index_producer"):
        sharedkv_builders._lower_op_logical(
            scfa_base, selection=selection, view=scfa_view, plan=plan, views=(scfa_view,),
            heads=16, parallel=replace(qwen_case.runtime.parallel, cp=1, pcp=1),
            model=qwen_case.model, quant=quant,
        )
