# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock Wave II-B3 Step 3b SSA tests for ``body_spec.py``, ``body.py``, and ``repeat.py``."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import api
from mindie_agent.sim.hub.graph_rewrite import hc_down_logical_shape_logical
from mindie_agent.sim.ir.bindings import DTypeCode, PortName
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.leaf_specs import HyperConnKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import AttentionTensorView, OpPortContract
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry, TensorLayoutDeclaration
from mindie_agent.sim.ir.op_execution_contracts import OpAttentionContract, OpExecutionContract
from mindie_agent.sim.ir.op_semantics import NormPointwiseSemantics
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.frontend import body, body_spec, repeat
from mindie_agent.sim.prediction.frontend.body import (
    _derive_sibling_group_keys_logical,
    _sandwich_residual_nodes_logical,
    _scope_logical,
)
from mindie_agent.sim.prediction.frontend.body_spec import (
    RESIDUAL_BUILDERS,
    AttentionResidual,
    HyperConnection,
    LowRankHyperConnection,
    Residual,
    lowrank_hyper_final_mixer_logical,
    norm_logical,
    pad_draft_attention_ports_logical,
)
from mindie_agent.sim.prediction.frontend.driver import Frontend
from mindie_agent.sim.prediction.fusion_regions import (
    is_residual_add_node,
    is_sandwich_residual_node,
)
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import LayerPlan, LayerSequence, QuantSpec
from mindie_agent.sim.schema.tensors import TensorLayout
from mindie_agent.sim.schema.workload import IterationPlan, RequestView

pytestmark = pytest.mark.tier0

_FRONTEND_DIR = Path(__file__).resolve().parents[3] / "mindie_agent" / "sim" / "prediction" / "frontend"
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"

_LOC_CEILINGS = {
    "body_spec.py": 900,
    "body.py": 1774,
    "repeat.py": 900,
}
_MIN_LOGICAL_CORES = 40
_FORBIDDEN_FILE_CALLS = frozenset({
    "gemm_op",
    "vector_op",
    "comm_op",
    "barrier_op",
    "cache_store_op",
})
_FORBIDDEN_CORE_KWARGS = frozenset({
    "recipe",
    "semantic_shape",
    "local_shape",
    "padded_shape",
    "launch_shape",
    "flops",
    "matrix_flops",
    "vector_ops",
    "mte2_bytes",
    "mte3_bytes",
    "hbm_bytes",
    "link_bytes",
    "precision_abi",
})

_HC_TOKENS = 8
_HC_HIDDEN = 256
_HC_HEADS = 16
_HC_HEAD_DIM = 128
_HC_MULT = 4
_HC_LOWRANK = 16
_HC_DOWN_WIDTH = _HC_LOWRANK + _HC_MULT
_HC_PADDED_DOWN = 32
_HC_EXPANDED = _HC_MULT * _HC_HIDDEN
_HC_SINKHORN_ITERS = 20
_ATTN_RES_NODES = 7
_HC_PRE_NODES = 6
_LOWRANK_NODES = 5
_ACTIVE_ROWS = 3
_PHYSICAL_ROWS = 8
_LAYERS_HOMO = 4
_LAYERS_PP = 4
_PP_STAGES = 2
_TP_WIDTH = 2
_PREFILL_LEN = 32
_DECODE_CTX_1 = 64
_DECODE_CTX_2 = 65


def _synthetic_hc_model(*, lowrank: int = 0, residual_block_size: int = 0, sandwich: bool = False) -> ModelSpec:
    plan = LayerPlan(
        index=0, attention="gqa", ffn="dense", num_heads=_HC_HEADS, num_kv_heads=_HC_HEADS,
        head_dim=_HC_HEAD_DIM, intermediate_size=_HC_HIDDEN,
        hyper_connections=(lowrank > 0 or residual_block_size == 0),
        hc_mult=_HC_MULT if (lowrank > 0 or residual_block_size == 0) else 1,
        hc_lowrank=lowrank, hc_sinkhorn_iters=_HC_SINKHORN_ITERS,
        residual_block_size=residual_block_size, has_sandwich_norm=sandwich,
    )
    return ModelSpec(
        name="synthetic-b3-body", layers=1, hidden_size=_HC_HIDDEN, num_heads=_HC_HEADS,
        head_dim=_HC_HEAD_DIM, intermediate_size=_HC_HIDDEN, vocab_size=_HC_HIDDEN,
        activation_dtype="bf16", weight_dtype="bf16",
        quant=Slot.of(QuantSpec(name="bf16", weight_format="bf16", activation_format="bf16")),
        layer_plans=LayerSequence.from_layers((plan,)),
    )


def test_b3_fe_body_ast_purity_zero_bridge_and_loc_ceilings() -> None:
    """Lock 0 legacy bridge calls, 0 legacy builders, 0 .recipe, pure *_logical cores, and LOC ceilings."""
    violations: list[str] = []
    logical_fn_count = 0
    for filename, ceiling in _LOC_CEILINGS.items():
        source = (_FRONTEND_DIR / filename).read_text(encoding="utf-8")
        lines = source.splitlines()
        if len(lines) > ceiling:
            violations.append(f"{filename}:LOC={len(lines)}>{ceiling}")
        tree = ast.parse(source, filename=filename)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id.startswith("emit_") and node.id.endswith("_bridge"):
                violations.append(f"{filename}:L{node.lineno}:name:{node.id}")
            elif isinstance(node, ast.Attribute) and (
                node.attr == "recipe"
                or (node.attr.startswith("emit_") and node.attr.endswith("_bridge"))
            ):
                violations.append(f"{filename}:L{node.lineno}:attr:.{node.attr}")
            elif isinstance(node, ast.Call):
                callee = node.func
                name = (
                    callee.id
                    if isinstance(callee, ast.Name)
                    else (callee.attr if isinstance(callee, ast.Attribute) else "")
                )
                if name in _FORBIDDEN_FILE_CALLS:
                    violations.append(f"{filename}:L{node.lineno}:call:{name}")
            elif isinstance(node, ast.FunctionDef) and node.name.endswith("_logical"):
                logical_fn_count += 1
                for sub in ast.walk(node):
                    if isinstance(sub, ast.keyword) and sub.arg in _FORBIDDEN_CORE_KWARGS:
                        violations.append(f"{filename}:{node.name}:L{sub.lineno}:kw:{sub.arg}")
                    elif isinstance(sub, ast.Attribute) and sub.attr in {"recipe", "precision_abi"}:
                        violations.append(f"{filename}:{node.name}:L{sub.lineno}:attr:.{sub.attr}")
    assert logical_fn_count >= _MIN_LOGICAL_CORES
    assert violations == []


def test_b3_fe_body_exports_and_ssa_surface_preserved() -> None:
    """Keep all pure-SSA cross-module exports and builder registries intact."""
    spec_exports = vars(body_spec)
    for sym in (
        "FINAL_LAYER", "RESIDUAL_BUILDERS", "Residual", "HyperConnection", "LowRankHyperConnection",
        "AttentionResidual", "norm_logical", "lowrank_hyper_final_mixer_logical",
        "pad_draft_attention_ports_logical", "physical_global_ranks", "describe_included_components",
    ):
        assert sym in spec_exports, f"missing body_spec.{sym}"
    body_exports = vars(body)
    for sym in (
        "before_forward_logical", "select_realization", "_derive_sibling_group_keys_logical",
        "_sandwich_residual_nodes_logical", "_scope_logical", "_strip_recover_intents_logical",
        "_has_sandwich_norm", "_verify_query_len", "_expand_target_cohort_views",
        "_resolve_hc_final_collapse", "_FrontendBody",
    ):
        assert sym in body_exports, f"missing body.{sym}"
    assert "_FrontendRepeat" in vars(repeat)
    assert set(RESIDUAL_BUILDERS) == {"plain", "hyper", "lowrank_hyper", "attention"}


def test_b3_residual_add_symbol_name_and_sandwich_typed_contract() -> None:
    """Lock Wave B1 Residual.after_logical SymbolName('Add') and sandwich flip without .recipe."""
    model = _synthetic_hc_model(sandwich=True)
    plan = model.layer_plans[0]
    ctx: body_spec._ResidualContext = {
        "prefix": "s0.l0.attention", "plan": plan, "stage": 0, "requests": ("r0",),
        "tokens": _HC_TOKENS, "model": model, "mode": "decode", "structure_block": "attention",
    }
    res_nodes, res_id = Residual().after_logical(ctx, "s0.l0.o_proj", "input_hidden")
    assert res_id == "s0.l0.attention.residual"
    assert len(res_nodes) == 1
    res_node = res_nodes[0]
    assert isinstance(res_node, LogicalOpNode)
    assert res_node.semantic_kind == "elementwise"
    assert res_node.execution.lowering.native_kind == Slot.of(SymbolName("Add"))
    assert res_node.data_deps == ("s0.l0.o_proj", "input_hidden")
    assert res_node.logical_outputs[0].shape == (_HC_TOKENS, _HC_HIDDEN)
    assert res_node.logical_outputs[0].dtype == DTypeCode.BF16
    assert not res_node.ports.input_shape.present and not res_node.ports.output_shape.present
    assert is_residual_add_node(res_node)

    flipped = _scope_logical(_sandwich_residual_nodes_logical(res_nodes, plan, model), "attention", "residual")
    assert len(flipped) == 1
    assert flipped[0].semantic_kind == "add"
    assert is_sandwich_residual_node(flipped[0])
    assert not is_residual_add_node(flipped[0])


def test_b3_body_spec_logical_cores_invariants() -> None:
    """Verify norm, HyperConnection, LowRankHyperConnection, AttentionResidual, and pad_draft_attention_ports."""
    hc_model = _synthetic_hc_model(lowrank=0)
    hc_plan = hc_model.layer_plans[0]
    ctx: body_spec._ResidualContext = {
        "prefix": "s0.l0.attention", "plan": hc_plan, "stage": 0, "requests": ("r0",),
        "tokens": _HC_TOKENS, "model": hc_model, "mode": "decode", "structure_block": "attention",
    }

    n_node = norm_logical(
        name="s0.l0.norm1", deps=("input_hidden",), stage=0, layer=0,
        requests=("r0",), tokens=_HC_TOKENS, width=_HC_HIDDEN, model=hc_model, mode="decode",
    )
    assert isinstance(n_node, LogicalOpNode)
    assert isinstance(n_node.semantics.value, NormPointwiseSemantics)
    assert n_node.op_id == "s0.l0.norm1"
    assert n_node.semantic_kind == "rmsnorm"
    assert n_node.data_deps == ("input_hidden",)
    assert n_node.logical_outputs[0].shape == (_HC_TOKENS, _HC_HIDDEN)
    assert n_node.logical_outputs[0].dtype == DTypeCode.BF16

    pre_nodes, mix_id, saved = HyperConnection().before_logical(ctx, "input_hidden")
    assert len(pre_nodes) == _HC_PRE_NODES
    assert all(isinstance(n, LogicalOpNode) for n in pre_nodes)
    assert mix_id == pre_nodes[-1].op_id and saved
    sinkhorn = next(n for n in pre_nodes if n.op_id.endswith(".hc_sinkhorn"))
    assert isinstance(sinkhorn.execution.kernels.value.hyper_connection.value, HyperConnKernelSpec)
    assert tuple(s.name for s in sinkhorn.logical_outputs) == ("output", "post", "comb")
    assert pre_nodes[-1].execution.lowering.structure_subgraphs

    post_nodes, post_id = HyperConnection().after_logical(ctx, "s0.l0.o_proj", saved)
    assert post_nodes and all(isinstance(n, LogicalOpNode) for n in post_nodes)
    assert post_id == post_nodes[-1].op_id
    assert any("s0.l0.o_proj" in n.data_deps for n in post_nodes)
    assert post_nodes[0].ports.input_bindings.present

    lr_model = _synthetic_hc_model(lowrank=_HC_LOWRANK)
    lr_ctx: body_spec._ResidualContext = {**ctx, "plan": lr_model.layer_plans[0], "model": lr_model}
    lr_nodes, lr_mix_id, lr_saved = LowRankHyperConnection().before_logical(lr_ctx, "input_hidden")
    assert len(lr_nodes) == _LOWRANK_NODES
    assert all(isinstance(n, LogicalOpNode) for n in lr_nodes)
    assert lr_mix_id == lr_nodes[-1].op_id and lr_saved
    down_node = next(n for n in lr_nodes if n.op_id.endswith(".hc_down_inject"))
    assert down_node.logical_outputs[0].shape == (_HC_TOKENS, _HC_DOWN_WIDTH)
    assert down_node.ports.output_layout.value.storage_shape == Slot.of((_HC_TOKENS, _HC_PADDED_DOWN))
    assert hc_down_logical_shape_logical(down_node) == (_HC_TOKENS, _HC_DOWN_WIDTH, _HC_EXPANDED)
    assert down_node.logical_inputs[0].shape == (_HC_TOKENS, _HC_EXPANDED)

    fm_nodes, fm_id = lowrank_hyper_final_mixer_logical(
        prefix="final", deps="s0.l0.out", stage=0, requests=("r0",), tokens=_HC_TOKENS, model=lr_model, mode="decode",
    )
    assert len(fm_nodes) == _LOWRANK_NODES and fm_id == fm_nodes[-1].op_id
    assert all(isinstance(n, LogicalOpNode) for n in fm_nodes)
    assert fm_nodes[0].data_deps == ("s0.l0.out",)

    ar_model = _synthetic_hc_model(residual_block_size=1)
    ar_ctx: body_spec._ResidualContext = {
        **ctx, "plan": ar_model.layer_plans[0], "model": ar_model, "residual_sources": ("prev_block",),
    }
    ar_nodes, ar_id, ar_saved = AttentionResidual().before_logical(ar_ctx, "input_hidden")
    assert len(ar_nodes) == _ATTN_RES_NODES
    assert all(isinstance(n, LogicalOpNode) for n in ar_nodes)
    assert ar_id == ar_nodes[-1].op_id and ar_saved

    shape = (_ACTIVE_ROWS, _HC_HEADS, _HC_HEAD_DIM)
    phys_shape = (_PHYSICAL_ROWS, _HC_HEADS, _HC_HEAD_DIM)
    lay = TensorLayout.contiguous(phys_shape).narrow(0, 0, _ACTIVE_ROWS)
    decl = TensorLayoutDeclaration(
        shape=Slot.of(lay.shape), strides=lay.strides, storage_shape=Slot.of(lay.storage_shape),
    )
    view = AttentionTensorView(
        kind=Slot.of("paged_gqa"), query_layout=Slot.of("TND"),
        query=Slot.of(TensorGeometry(PortName("query"), Slot.of(DTypeCode.BF16), Slot.of(shape))),
        output=Slot.of(TensorGeometry(PortName("output"), Slot.of(DTypeCode.BF16), Slot.of(shape))),
    )
    raw_attn = body_spec._vector_node_logical(
        op_id="draft0.s0.l0.attention", deps=("draft0.s0.l0.rope",), stage=0, layer=0, requests=("r0",),
        phase="draft", family="attention", dtype="bf16", shape=shape,
        ports=OpPortContract(output_shape=Slot.of(shape), output_layout=Slot.of(decl)),
        execution=OpExecutionContract(attention=OpAttentionContract(
            attention_tensor_view=Slot.of(view),
            query_rows=Slot.of(_ACTIVE_ROWS),
            physical_query_rows=Slot.of(_ACTIVE_ROWS),
        )),
    )
    (padded_node,) = pad_draft_attention_ports_logical((raw_attn,), _PHYSICAL_ROWS)
    assert not padded_node.ports.output_shape.present
    assert padded_node.execution.attention.query_rows == Slot.of(_ACTIVE_ROWS)
    assert padded_node.execution.attention.physical_query_rows == Slot.of(_PHYSICAL_ROWS)
    assert padded_node.execution.attention.attention_tensor_view.value.query.value.shape == Slot.of(phys_shape)
    assert padded_node.execution.attention.attention_tensor_view.value.output.value.shape == Slot.of(phys_shape)
    assert padded_node.ports.output_layout.value.storage_shape == Slot.of(phys_shape)


def test_b3_body_and_logits_logical_invariants_on_real_models() -> None:
    """Verify Frontend.body_logical, logits_logical, sibling keys, and PP2 stage transfer on real models."""
    frontend = Frontend()
    base_case = api.compose_case("qwen3-32b", _A3, options={
        "admission_mode": _PROBE, "layers": _TP_WIDTH, "tp": _TP_WIDTH, "dp": 1, "pp": 1,
        "quant": "bf16", "prompt_tokens": _PREFILL_LEN, "output_tokens": _LAYERS_HOMO, "concurrency": 1,
    })
    views = (RequestView("r0", _PREFILL_LEN, 0, True, "prefill"),)

    nodes, last_node = frontend.body_logical(
        base_case.model, base_case.runtime, views, ready="entry", mode="prefill", machine=base_case.machine,
    )
    assert nodes and last_node == nodes[-1].op_id
    assert all(isinstance(n, LogicalOpNode) for n in nodes)
    node_ids = {n.op_id for n in nodes}
    assert len(node_ids) == len(nodes)
    assert all(n.semantic_kind and n.layer_idx >= 0 for n in nodes)
    assert any("entry" in n.data_deps for n in nodes)
    sibling_keys = _derive_sibling_group_keys_logical(nodes)
    assert sibling_keys and set(sibling_keys).issubset(node_ids)

    l_nodes, l_last = frontend.logits_logical(base_case.model, base_case.runtime, views, last_node, mode="prefill")
    assert l_nodes and l_last == l_nodes[-1].op_id
    assert all(isinstance(n, LogicalOpNode) for n in l_nodes)
    assert any(last_node in n.data_deps for n in l_nodes)
    logits_exit = next(n for n in l_nodes if n.is_component_exit)
    assert logits_exit.ports.primary_output == Slot.of(PortName("logits"))

    pp_case = api.compose_case("qwen3-32b", _A3, options={
        "admission_mode": _PROBE, "layers": _LAYERS_PP, "tp": _TP_WIDTH, "pp": _PP_STAGES, "dp": 1,
        "quant": "bf16", "prompt_tokens": _PREFILL_LEN, "output_tokens": _LAYERS_HOMO, "concurrency": 1,
    })
    pp_nodes, pp_last = frontend.body_logical(
        pp_case.model, pp_case.runtime, views, ready="entry", mode="prefill", machine=pp_case.machine,
    )
    assert pp_nodes and pp_last == pp_nodes[-1].op_id
    assert all(isinstance(n, LogicalOpNode) for n in pp_nodes)
    assert any(n.semantic_kind == "pp_p2p" for n in pp_nodes)
    assert len({n.stage for n in pp_nodes}) == _PP_STAGES


def test_b3_repeat_homogeneous_logical_templates_and_fast_step_splice() -> None:
    """Verify repeat.py lowers pure LogicalOpNode templates and splices decode steps bit-identically."""
    case = api.compose_case("qwen3-32b", _A5, options={
        "admission_mode": _PROBE, "layers": _LAYERS_HOMO, "tp": _TP_WIDTH, "dp": 1, "pp": 1,
        "quant": "bf16", "prompt_tokens": _DECODE_CTX_1, "output_tokens": _LAYERS_HOMO, "concurrency": 1,
        "graph_capture_mode": "none",
    })
    frontend = Frontend()
    step1_views = (RequestView("req0", 1, _DECODE_CTX_1, True, "decode"),)
    step2_views = (RequestView("req0", 1, _DECODE_CTX_2, True, "decode"),)
    plan1 = IterationPlan(requests=step1_views, iteration=0)
    plan2 = IterationPlan(requests=step2_views, iteration=1)

    work1 = frontend.lower_iteration_logical(
        plan1, case.model, case.runtime, case.machine, assembly="model", dispatch_fast_step=True,
    )
    assert frontend._prev_arch_state is not None
    tmpl_map = frontend._prev_arch_state[2]
    assert tmpl_map
    assert all(isinstance(n, LogicalOpNode) for entry in tmpl_map.values() for n in entry[4])

    work2 = frontend.lower_iteration_logical(
        plan2, case.model, case.runtime, case.machine, assembly="model", dispatch_fast_step=True,
    )
    ref_frontend = Frontend()
    ref_work2 = ref_frontend.lower_iteration_logical(
        plan2, case.model, case.runtime, case.machine, assembly="model", dispatch_fast_step=False,
    )
    assert all(isinstance(n, LogicalOpNode) for n in work2.nodes)
    assert [
        (n.op_id, n.semantic_kind, n.data_deps, n.layer_idx, n.logical_outputs, n.execution.lowering.native_kind)
        for n in work2.nodes
    ] == [
        (n.op_id, n.semantic_kind, n.data_deps, n.layer_idx, n.logical_outputs, n.execution.lowering.native_kind)
        for n in ref_work2.nodes
    ]
    assert len(work1.nodes) == len(work2.nodes)
