# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock Wave II-B3 Step 3a-1A tests for pure SSA MLA front builders."""

from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import DTypeCode, PortName
from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_semantics import LinearSemantics, NormPointwiseSemantics
from mindie_agent.sim.ir.provenance import export_provenance_pairs
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.frontend.mla_attention_batches import (
    finalize_mla_attention_group_logical,
)
from mindie_agent.sim.prediction.frontend.mla_batch_builders import (
    batch_general_mla_ops_logical,
    batch_ops_logical,
)
from mindie_agent.sim.prediction.frontend.mla_head_builders import (
    HeadPadding,
    query_inputs_logical,
)
from mindie_agent.sim.prediction.frontend.mla_projection_builders import (
    emit_output_inverse_rotary_logical,
    emit_unabsorbed_kv_b_logical,
    enforce_pre_rope_latent_order_logical,
)
from mindie_agent.sim.prediction.frontend.mla_prolog_builders import (
    declare_prolog_logical,
    declare_semantic_logical,
)
from mindie_agent.sim.prediction.frontend.mla_request_builders import (
    attach_mla_dcp_metadata_logical,
    build_mla_request_logical,
)
from mindie_agent.sim.prediction.frontend.mla_tensor_declarations import (
    absorption_matrix_logical,
    index_layer_norm_logical,
    index_rms_norm_logical,
)
from mindie_agent.sim.prediction.frontend.mla_view_geometry import attention_view_record
from mindie_agent.sim.prediction.memory_traffic import require_machine_memory_hierarchy
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.workload import RequestView

pytestmark = pytest.mark.tier0

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"
_REPO_ROOT = Path(__file__).resolve().parents[3]
_MLA_FRONT_FILES = (
    "mindie_agent/sim/prediction/frontend/mla_attention_batches.py",
    "mindie_agent/sim/prediction/frontend/mla_batch_builders.py",
    "mindie_agent/sim/prediction/frontend/mla_head_builders.py",
    "mindie_agent/sim/prediction/frontend/mla_projection_builders.py",
    "mindie_agent/sim/prediction/frontend/mla_prolog_builders.py",
    "mindie_agent/sim/prediction/frontend/mla_request_builders.py",
    "mindie_agent/sim/prediction/frontend/mla_tensor_declarations.py",
)
_BANNED_CORE_ATTRS = frozenset({
    "recipe", "semantic_shape", "local_shape", "padded_shape", "launch_shape",
    "flops", "vector_ops", "hbm_bytes", "mte2_bytes", "mte3_bytes", "link_bytes", "matrix_flops_typed",
})
_BANNED_FILE_CALLS = frozenset({"gemm_op", "vector_op"})


def test_mla_front_files_have_zero_legacy_bridge_and_pure_ssa_cores() -> None:
    """AST lock: 0 legacy emit_*_bridge calls, 0 gemm_op/vector_op/b.work, 0 legacy attrs in *_logical."""
    violations: list[str] = []
    for rel in _MLA_FRONT_FILES:
        src = (_REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id.startswith("emit_") and node.id.endswith("_bridge"):
                violations.append(f"{rel}:{node.lineno} references {node.id}")
            if isinstance(node, ast.Attribute) and node.attr.startswith("emit_") and node.attr.endswith("_bridge"):
                violations.append(f"{rel}:{node.lineno} accesses .{node.attr}")
            if isinstance(node, ast.Call):
                callee = (
                    node.func.id if isinstance(node.func, ast.Name)
                    else node.func.attr if isinstance(node.func, ast.Attribute)
                    else ""
                )
                if callee in _BANNED_FILE_CALLS:
                    violations.append(f"{rel}:{node.lineno} calls {callee}")
                if isinstance(node.func, ast.Attribute) and node.func.attr == "work":
                    violations.append(f"{rel}:{node.lineno} calls .work()")
        for fn in tree.body:
            if isinstance(fn, ast.FunctionDef) and "logical" in fn.name:
                for sub in ast.walk(fn):
                    if isinstance(sub, ast.Attribute) and sub.attr in _BANNED_CORE_ATTRS:
                        violations.append(f"{rel}:{fn.name}:{sub.lineno} reads .{sub.attr}")
                    if isinstance(sub, ast.keyword) and sub.arg in _BANNED_CORE_ATTRS:
                        violations.append(f"{rel}:{fn.name}:{sub.lineno} passes {sub.arg}=")
    assert violations == []


def test_tensor_declarations_logical_emit_pure_ssa_nodes() -> None:
    case = compose_case("deepseek-v3.2", _A5, options={
        "admission_mode": _PROBE, "layers": 1, "tp": 4, "quant": "bf16", "graph_capture_mode": "none",
    })
    plan = case.model.layer_plans[0]
    (abs_node,) = absorption_matrix_logical(
        prefix="s0.l0", plan=plan, model=case.model, quant=case.model.quant.value,
        stage=0, requests=("req0",), phase="decode", name="q_absorb", deps=("s0.l0.q_b",),
        tokens=4, heads=32, input_width=128, output_width=512, role="key_absorption",
    )
    assert isinstance(abs_node, LogicalOpNode)
    assert abs_node.op_id == "s0.l0.q_absorb"
    assert abs_node.semantic_kind == "gemm"
    assert abs_node.role == "decode"
    assert isinstance(abs_node.semantics.value, LinearSemantics)
    assert not abs_node.ports.input_shape.present and not abs_node.ports.output_shape.present
    assert abs_node.logical_outputs[0].shape == (4, 32, 512)
    assert abs_node.execution.lowering.matrix_groups == Slot.of(32)

    (rms_node,) = index_rms_norm_logical(
        prefix="s0.l0", model=case.model, stage=0, layer=0, requests=("req0",),
        phase="decode", source="s0.l0.index_k", rows=8, width=128,
    )
    assert rms_node.semantic_kind == "rmsnorm"
    assert isinstance(rms_node.semantics.value, NormPointwiseSemantics)
    assert rms_node.execution.pointwise.reduction_width == Slot.of(128)
    assert rms_node.execution.operands.present

    (ln_node,) = index_layer_norm_logical(
        prefix="s0.l0", model=case.model, stage=0, layer=0, requests=("req0",),
        phase="decode", source="s0.l0.index_k", rows=8, width=128, native=False,
    )
    assert ln_node.semantic_kind == "layernorm"
    assert ln_node.logical_inputs[0].dtype is DTypeCode.FP32
    assert len(ln_node.ports.affine_realizations) == 1
    assert ln_node.ports.affine_realizations[0].required_dtype is DTypeCode.FP32


def test_head_padding_query_inputs_logical_derives_tensor_copy_bytes() -> None:
    case = compose_case("deepseek-v3.2", _A3, options={
        "admission_mode": _PROBE, "layers": 1, "tp": 4, "quant": "bf16", "graph_capture_mode": "none",
    })
    plan = case.model.layer_plans[0]
    noop_nodes, noop_ids = query_inputs_logical(
        prefix="s0.l0", layer=0, stage=0, requests=("req0",), phase="decode",
        activation_dtype="bf16", declaration=HeadPadding(16, 16, 4), tokens=2,
        query="s0.l0.q_absorb", rotary="s0.l0.q_rotary", plan=plan,
    )
    assert noop_nodes == ()
    assert noop_ids == ("s0.l0.q_absorb", "s0.l0.q_rotary")

    nodes, out_ids = query_inputs_logical(
        prefix="s0.l0", layer=0, stage=0, requests=("req0", "req1"), phase="decode",
        activation_dtype="bf16", declaration=HeadPadding(12, 16, 4), tokens=2,
        query="s0.l0.q_absorb", rotary="s0.l0.q_rotary", plan=plan,
    )
    assert tuple(n.op_id for n in nodes) == (
        "s0.l0.mla_query_contiguous", "s0.l0.mla_query_pad_nope", "s0.l0.mla_query_pad_rope",
    )
    assert out_ids == ("s0.l0.mla_query_pad_nope", "s0.l0.mla_query_pad_rope")
    assert all(n.semantic_kind == "copy" for n in nodes)
    assert nodes[1].data_deps == ("s0.l0.mla_query_contiguous",)
    assert nodes[1].logical_inputs[0].shape == (2, 12, 512)
    assert nodes[1].logical_outputs[0].shape == (2, 16, 512)
    assert nodes[1].execution.memory.zero_fill_bytes == Slot.of(2 * 4 * 512 * 2)


def test_prolog_declare_logical_attaches_fused_mlapo_and_semantic_subgraphs() -> None:
    case = compose_case("deepseek-v3.2", _A3, options={
        "admission_mode": _PROBE, "layers": 1, "tp": 4, "quant": "w8a8", "graph_capture_mode": "none",
    })
    plan = case.model.layer_plans[0]
    quant = case.model.quant.value
    (q_a,) = absorption_matrix_logical(
        prefix="s0.l0", plan=plan, model=case.model, quant=quant, stage=0, requests=("r0",),
        phase="decode", name="q_a", deps=("in",), tokens=4, heads=1,
        input_width=case.model.hidden_size, output_width=plan.q_lora_rank, role="key_absorption",
    )
    (q_b,) = absorption_matrix_logical(
        prefix="s0.l0", plan=plan, model=case.model, quant=quant, stage=0, requests=("r0",),
        phase="decode", name="q_b", deps=("s0.l0.q_a",), tokens=4, heads=1,
        input_width=plan.q_lora_rank, output_width=1024, role="key_absorption",
    )
    (kv_a,) = absorption_matrix_logical(
        prefix="s0.l0", plan=plan, model=case.model, quant=quant, stage=0, requests=("r0",),
        phase="decode", name="kv_a", deps=("in",), tokens=4, heads=1,
        input_width=case.model.hidden_size, output_width=576, role="key_absorption",
    )
    (q_absorb,) = absorption_matrix_logical(
        prefix="s0.l0", plan=plan, model=case.model, quant=quant, stage=0, requests=("r0",),
        phase="decode", name="q_absorb", deps=("s0.l0.q_b",), tokens=4, heads=32,
        input_width=128, output_width=512, role="key_absorption",
    )
    base_nodes = (q_a, q_b, kv_a, q_absorb)
    members = tuple(n.op_id for n in base_nodes)

    fused = declare_prolog_logical(
        base_nodes, prefix="s0.l0", plan=plan, model=case.model, parallel=case.runtime.parallel,
        quant=quant, tokens=4, members=members, q_a=q_a.op_id, q_b=q_b.op_id,
        kv_a=kv_a.op_id, q_absorb=q_absorb.op_id, mlapo=True, fused=True,
    )
    anchor_fused = next(n for n in fused if n.op_id == q_absorb.op_id)
    assert anchor_fused.execution.lowering.native_call.present
    call = anchor_fused.execution.lowering.native_call.value
    assert len(call.inputs) == 23
    assert call.inputs[3].port == PortName("wdqkv")
    assert call.inputs[3].shape.value == (1, 224, 2112, 32)
    assert call.inputs[3].dtype == call.inputs[16].dtype == Slot.of(DTypeCode.INT8)
    assert [t.port.value for t in call.outputs] == ["q_out", "kv_cache_out", "q_rope_out", "kr_cache_out", "norm"]
    assert call.outputs[-1].shape.value == (4, plan.q_lora_rank)
    assert len(anchor_fused.execution.lowering.structure_subgraphs) == 1
    assert anchor_fused.execution.lowering.structure_subgraphs[0].key == "s0.l0.mla_prolog"

    semantic = declare_semantic_logical(
        base_nodes, prefix="s0.l0", plan=plan, model=case.model, parallel=case.runtime.parallel,
        quant=quant, tokens=4, members=members, q_a=q_a.op_id, q_b=q_b.op_id,
        kv_a=kv_a.op_id, q_absorb=q_absorb.op_id, anchor=q_absorb.op_id, reason="eager_unfused_mla_prolog",
    )
    anchor_sem = next(n for n in semantic if n.op_id == q_absorb.op_id)
    assert len(anchor_sem.execution.lowering.structure_subgraphs) == 1
    assert anchor_sem.execution.lowering.structure_subgraphs[0].key == "s0.l0.mla_prolog_semantic"


def test_request_batch_and_attention_group_logical_pipeline() -> None:
    case = compose_case("deepseek-r1", _A3, options={
        "admission_mode": _PROBE, "layers": 1, "tp": 4, "quant": "bf16", "graph_capture_mode": "none",
    })
    plan = case.model.layer_plans[0]
    quant = case.model.quant.value
    hierarchy = require_machine_memory_hierarchy(case.machine)
    v0 = RequestView.create("r0", 1, 512, True, "decode")
    v1 = RequestView.create("r1", 1, 768, True, "decode")
    views = (v0, v1)
    heads = plan.num_heads // case.runtime.parallel.tp
    qk_dim = plan.kv_lora_rank + plan.qk_rope_head_dim
    kv_row_b = float(qk_dim * 2)

    req_nodes: list[LogicalOpNode] = []
    for idx, view in enumerate(views):
        rec = {
            "orig_idx": idx,
            **attention_view_record(
                view, plan=plan, model=case.model, quant=quant, query_tile=64,
                eff_cp=1, block=128, interleave=128, tp=case.runtime.parallel.tp,
                dsa=False, topk_present=False, heads=heads, latent_dim=plan.kv_lora_rank,
                runtime=case.runtime,
            ),
        }
        (node,), kv_hbm, kv_mte2 = build_mla_request_logical(
            rec, views, False, 1, 0, 0, kv_row_b,
            prefix="s0.l0", plan=plan, model=case.model, stage=0, layer=0,
            requests=(view.request_id,), phase="mixed", mode="mixed",
            parallel=case.runtime.parallel, quant=quant, local_heads=heads, dcp_heads=heads,
            qk_dim=qk_dim, latent_dim=plan.kv_lora_rank, latent=True, query_tile=64,
            hierarchy=hierarchy, topk=None, q_local="s0.l0.q_absorb", rotary_local="s0.l0.q_rotary",
            q_dcp="s0.l0.q_absorb", rotary_dcp="s0.l0.q_rotary", store="s0.l0.kv_store",
            long_store=None, metadata_ready=None, machine=case.machine, head_contract=None,
            offload_info=None,
        )
        assert isinstance(node, LogicalOpNode)
        assert node.op_id == f"s0.l0.latent_attention{idx}"
        assert node.execution.lowering.program_kind == Slot.of("dense_latent_attention_generic")
        assert kv_hbm > 0.0 and kv_mte2 > 0.0
        req_nodes.append(node)

    # Pinning via stem prevents batching without reading .recipe.
    pinned_rt = replace(case.runtime, kernels={**case.runtime.kernels, "recipes": {"latent_attention0": "custom"}})
    unmerged, unmerged_outs = batch_ops_logical(
        req_nodes, [n.op_id for n in req_nodes], runtime=pinned_rt, views=views, prefix="s0.l0",
    )
    assert len(unmerged) == 2 and len(unmerged_outs) == 2

    # Pinning via structural batch_prefix_attention reuse prevents batching without reading .recipe.
    reused_node = replace(
        req_nodes[0],
        execution=replace(
            req_nodes[0].execution,
            attention=replace(req_nodes[0].execution.attention, cert_kv_hbm_read_bytes=Slot.of(1.0)),
        ),
    )
    prefix_rt = replace(
        case.runtime,
        prefix_cache_mode="shared",
        kernels={**case.runtime.kernels, "recipes": {"batch_prefix_attention": "custom"}},
    )
    pref_unmerged, _ = batch_ops_logical(
        (reused_node, req_nodes[1]), [n.op_id for n in req_nodes], runtime=prefix_rt, views=views, prefix="s0.l0",
    )
    assert len(pref_unmerged) == 2

    # Unpinned generic decode requests batch into one pure SSA LogicalOpNode.
    batched_nodes, batched_outs = batch_ops_logical(
        req_nodes, [n.op_id for n in req_nodes], runtime=case.runtime, views=views, prefix="s0.l0",
    )
    assert batched_outs == ["s0.l0.latent_attention_batch"]
    assert len(batched_nodes) == 1
    assert batched_nodes[0].execution.attention.attention_batch == Slot.of(2)
    assert batched_nodes[0].execution.attention.query_rows == Slot.of(2)

    # Finalize narrows mixed -> decode and attaches DCP metadata in pure SSA.
    finalized = finalize_mla_attention_group_logical(
        batched_nodes, prefix="s0.l0", grp_outputs=batched_outs, grp_views=views,
        mode="mixed", eff_cp=2, paired_sfa_mode=False, rank_pairs=(100.0, 200.0),
        rank_sweeps=(10, 20), worst_pairs_r=1, worst_sweeps_r=1, mtp_split=False, sparse_phase=True,
    )
    assert finalized[0].role == "decode"
    assert finalized[0].sharding.dcp_degree == Slot.of(2)
    assert finalized[0].sharding.gather_position == Slot.of("unified")
    assert dict(export_provenance_pairs(finalized[0].provenance))["cp_bottleneck_pairs_rank"] == "1"

    # General analytic batching merges non-generic nodes cleanly.
    sparse_nodes = tuple(
        replace(
            node,
            execution=replace(
                node.execution,
                lowering=replace(node.execution.lowering, program_kind=Slot.of("indexed_attention")),
            ),
        )
        for node in req_nodes
    )
    gen_nodes, gen_outs = batch_general_mla_ops_logical(
        sparse_nodes, [n.op_id for n in sparse_nodes], views=views,
        prefix="s0.l0", runtime=Software(parallel=case.runtime.parallel), policy=None,
    )
    assert gen_outs == ["s0.l0.latent_attention_batch"]
    assert len(gen_nodes) == 1 and gen_nodes[0].execution.attention.attention_batch == Slot.of(2)

    # Standalone attach_mla_dcp_metadata_logical works directly on LogicalOpNodes.
    dcp_only = attach_mla_dcp_metadata_logical(
        gen_nodes, prefix="s0.l0", grp_outputs=gen_outs, paired_sfa_mode=False,
        rank_pairs=(50.0, 50.0), rank_sweeps=(4, 4), worst_pairs_r=0, worst_sweeps_r=0,
        mtp_split=True, sparse_phase=False,
    )
    assert dcp_only[0].sharding.gather_position == Slot.of("after_attention")


def test_projection_logical_unabsorbed_kv_b_inverse_rotary_and_pre_rope_order() -> None:
    case = compose_case("deepseek-v3.2", _A5, options={
        "admission_mode": _PROBE, "layers": 1, "tp": 4, "quant": "bf16", "graph_capture_mode": "none",
    })
    plan = case.model.layer_plans[0]
    kv_b_node, copy_node = emit_unabsorbed_kv_b_logical(
        prefix="s0.l0", stage=0, layer=0, requests=("pf0",), phase="prefill",
        kv_deps=("s0.l0.kv_norm",), rows=16, heads=32, plan=plan, model=case.model,
    )
    assert kv_b_node.op_id == "s0.l0.kv_b"
    assert kv_b_node.execution.lowering.native_kind == Slot.of(SymbolName("kv_b_proj"))
    assert kv_b_node.execution.attention.unabsorbed_mla_prefill == Slot.of(True)
    assert copy_node.op_id == "s0.l0.kv_b_split_copy"
    assert copy_node.data_deps == ("s0.l0.kv_b",)
    assert copy_node.execution.lowering.native_kind == Slot.of(SymbolName("kv_b_split_contiguous"))

    (rot_node,) = emit_output_inverse_rotary_logical(
        prefix="s0.l0", stage=0, layer=0, requests=("pf0",), phase="prefill",
        deps=("s0.l0.latent_attention0",), q=16, heads=32,
        head_dim=plan.head_dim, rope_dim=plan.qk_rope_head_dim, act_dtype=case.model.activation_dtype,
    )
    assert rot_node.op_id == "s0.l0.output_inverse_rotary"
    assert rot_node.execution.lowering.native_kind == Slot.of(SymbolName("InplacePartialRotaryMul"))
    assert rot_node.execution.attention.inverse == Slot.of(True)

    ssa = LogicalGraphBuilder(prefix="s0.l0", layer_idx=0, role="prefill", stage=0, requests=("pf0",))
    x = ssa.input("x", (16, 512), DTypeCode.BF16)
    lat = ssa.native_vector(((PortName("x"), x),), family=OpFamilyId("vector"), name="compressed_latent")[0]
    rot = ssa.native_vector(((PortName("x"), lat),), family=OpFamilyId("rotary"), name="compress_rotary")[0]
    ssa.native_vector(((PortName("x"), rot),), family=OpFamilyId("cache_store"), name="compressed_store")
    ssa.native_vector(((PortName("x"), lat),), family=OpFamilyId("gemm"), name="index_k")
    reordered = enforce_pre_rope_latent_order_logical(
        ssa.emit_logical_nodes(), prefix="s0.l0", compressed_latent="s0.l0.compressed_latent",
    )
    assert tuple(n.op_id for n in reordered) == (
        "s0.l0.compressed_latent", "s0.l0.index_k", "s0.l0.compress_rotary", "s0.l0.compressed_store",
    )
    assert "s0.l0.index_k" in reordered[2].data_deps


@pytest.mark.parametrize(
    ("model", "hw", "opts", "req"),
    [
        pytest.param(
            "deepseek-v3.2", _A5,
            {"layers": 1, "tp": 2, "dp": 1, "ep": 1, "quant": "bf16", "graph_capture_mode": "none"},
            StepRequest("prefill", 64, 0, 1, scope="model", admission_mode=_PROBE),
            id="dsv32-a5-prefill",
        ),
        pytest.param(
            "deepseek-r1", _A3,
            {"layers": 1, "tp": 2, "dp": 1, "ep": 1, "quant": "bf16", "graph_capture_mode": "none"},
            StepRequest("decode", 1, 512, 4, scope="model", admission_mode=_PROBE),
            id="dsr1-a3-decode-batch",
        ),
    ],
)
def test_end_to_end_mla_front_compilation_conserves_work(
    model: str, hw: str, opts: dict[str, object], req: StepRequest,
) -> None:
    case = compose_case(model, hw, options={"admission_mode": _PROBE, **opts})
    spine = CanonicalOriginSpine(case)
    invocation = spine.resolve_invocation(req)
    plan = spine.compile_physical_plan(invocation.program, invocation)
    plan.validate_executable_abis()
    check = plan.verify_work_conservation()
    assert check.present and check.value.is_clean
