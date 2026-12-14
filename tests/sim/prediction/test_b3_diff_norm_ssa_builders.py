# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock unit tests for Wave II-B3 Step 3a-1B Diffusion/Norm/Rotary/MX/Prolog/Bindings SSA builders."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import api
from mindie_agent.sim.hub.spine import CanonicalOriginSpine, StepRequest
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, ResourceKey
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import OpQuantContract
from mindie_agent.sim.ir.op_domain_contracts import LogicalMatrixGeometry, LogicalOpAttributes
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
    OpPointwiseContract,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    MatrixBackingDeclaration,
    MatrixExecutionDeclaration,
)
from mindie_agent.sim.ir.op_semantics import (
    AuxiliaryModelSemantics,
    RotaryPositionalSemantics,
    VectorSemantics,
)
from mindie_agent.sim.ir.provenance import OpaqueProvenance
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.frontend import (
    diffusion_builders,
    matrix_wrapper_builders,
    mx_matrix_builders,
    native_norm_builders,
    packed_prolog,
    rotary_builders,
    software_bindings,
)
from mindie_agent.sim.prediction.transforms import _MatrixWrapperOptions
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.workload import RequestView

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3 = "ascend910_9392"
_A5 = "ascend950dt_9582"
_FRONTEND_DIR = Path(__file__).resolve().parents[3] / "mindie_agent" / "sim" / "prediction" / "frontend"
_B3_DIFF_NORM_FILES = (
    "diffusion_builders.py",
    "matrix_wrapper_builders.py",
    "mx_matrix_builders.py",
    "native_norm_builders.py",
    "packed_prolog.py",
    "rotary_builders.py",
    "software_bindings.py",
)
_MAX_LOC = 900
_FORBIDDEN_OP_BUILDERS = frozenset({
    "barrier_op",
    "comm_op",
    "gemm_op",
    "vector_op",
    "cache_store_op",
})
_FORBIDDEN_LEGACY_KWARGS = frozenset({
    "semantic_shape",
    "local_shape",
    "padded_shape",
    "launch_shape",
    "flops",
    "vector_ops",
    "hbm_bytes",
    "mte2_bytes",
    "mte3_bytes",
    "link_bytes",
    "recipe",
})


def test_b3_diff_norm_ast_zero_legacy_bridge_and_pure_logical_cores() -> None:
    """All 7 leaves have 0 legacy bridge calls, 0 legacy op builders, <= 900 LOC, and pure *_logical cores."""
    for filename in _B3_DIFF_NORM_FILES:
        source = (_FRONTEND_DIR / filename).read_text(encoding="utf-8")
        lines = source.splitlines()
        assert len(lines) <= _MAX_LOC, f"{filename} exceeds {_MAX_LOC} LOC ({len(lines)})"
        tree = ast.parse(source, filename=filename)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr.startswith("emit_") and node.attr.endswith("_bridge"):
                raise AssertionError(f"{filename}:{node.lineno} still calls legacy bridge {node.attr}")
            if isinstance(node, ast.Name) and node.id.startswith("emit_") and node.id.endswith("_bridge"):
                raise AssertionError(f"{filename}:{node.lineno} still references legacy bridge {node.id}")
            if isinstance(node, ast.Call):
                callee = node.func.id if isinstance(node.func, ast.Name) else (
                    node.func.attr if isinstance(node.func, ast.Attribute) else ""
                )
                assert callee not in _FORBIDDEN_OP_BUILDERS, f"{filename}:{node.lineno} calls {callee}"
        logical_fns = [
            fn for fn in ast.walk(tree)
            if isinstance(fn, ast.FunctionDef) and fn.name.endswith("_logical")
        ]
        assert logical_fns, f"{filename} must define at least one *_logical core function"
        for fn in logical_fns:
            for sub in ast.walk(fn):
                if isinstance(sub, ast.Attribute) and sub.attr == "recipe":
                    raise AssertionError(f"{filename}:{sub.lineno} ({fn.name}) accesses .recipe")
                if isinstance(sub, ast.Call):
                    callee = sub.func.id if isinstance(sub.func, ast.Name) else (
                        sub.func.attr if isinstance(sub.func, ast.Attribute) else ""
                    )
                    for kw in sub.keywords:
                        if kw.arg in _FORBIDDEN_LEGACY_KWARGS and not (
                            kw.arg == "recipe" and callee == "NativeCallDeclaration"
                        ):
                            raise AssertionError(
                                f"{filename}:{sub.lineno} ({fn.name}) passes legacy kwarg {kw.arg}"
                            )


def test_diffusion_lower_denoiser_logical_and_spine_eval() -> None:
    """lower_denoiser_logical emits pure SSA LogicalOpNodes that compile and evaluate on Spine."""
    case = api.compose_case("hunyuan-video-dit", _A3, options={
        "admission_mode": _PROBE, "tp": 4, "layers": 1, "installed_providers": ["mindie_sd"],
    })
    plan = diffusion_builders.DenoiserPlan.from_case(case, 32)
    views = (RequestView.create("video0:0", 32, 0, False, "denoise_step", draft_verify=False, draft_prepare=False),)
    nodes = diffusion_builders.lower_denoiser_logical(case, plan, views, 0, None, 1, "model")
    assert nodes and all(isinstance(n, LogicalOpNode) for n in nodes)
    assert len({n.op_id for n in nodes}) == len(nodes)
    assert all(not n.ports.input_shape.present and not n.ports.output_shape.present for n in nodes)
    assert any(n.data_deps for n in nodes)
    kinds = {n.semantic_kind for n in nodes}
    assert {"gemm", "norm_rope_concat", "attention", "layernorm", "mul", "activation", "tensor_view"} <= kinds
    rope = next(n for n in nodes if n.semantic_kind == "norm_rope_concat")
    assert rope.semantics.present and isinstance(rope.semantics.value, RotaryPositionalSemantics)
    assert rope.execution.kernels.present and rope.execution.kernels.value.diffusion.present
    adaln = next(n for n in nodes if n.semantic_kind == "layernorm")
    assert adaln.semantics.present and isinstance(adaln.semantics.value, AuxiliaryModelSemantics)
    assert any(n.is_component_exit for n in nodes)

    spine = CanonicalOriginSpine(case)
    req = StepRequest("denoise_step", admission_mode=_PROBE, scope="model")
    env = spine.resolve_environment(req)
    inv = spine.resolve_invocation(req, environment=env)
    plan_phys = spine.compile_physical_plan(inv.program, inv)
    receipt = spine.evaluate(plan_phys, req.scope)
    assert receipt.summary.step_span_us > 0


def test_matrix_wrapper_apply_logical_invariants() -> None:
    """apply_matrix_wrapper_logical binds latent_moe projections via pure SSA and emits tensor_fill."""
    case = api.compose_case("kimi-k3", _A5, options={
        "admission_mode": _PROBE, "layers": 1, "tp": 1, "dp": 1, "ep": 1, "graph_capture_mode": "none",
    })
    rows, cols, width = 4, 256, 512
    scale_pairs = (width + matrix_wrapper_builders.MX_SCALE_PAIR_ROUNDUP) // matrix_wrapper_builders.MX_SCALE_GROUP_PAIR
    latent_node = LogicalOpNode(
        op_id="s0.l0.latent_down", semantic_kind="projection", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("x", (rows, width), DTypeCode.FP8_E4M3, rows * width),),
        logical_outputs=(TensorSpec("output", (rows, cols), DTypeCode.BF16, rows * cols * 2),),
        data_deps=("s0.l0.post_norm",), control_deps=(), quant_role="linear",
        logical_attrs=LogicalOpAttributes(matrix_geometry=Slot.of(LogicalMatrixGeometry(rows, cols, width))),
        quant=OpQuantContract(
            activation_format=Slot.of(DTypeCode.FP8_E4M3),
            weight_format=Slot.of(DTypeCode.FP8_E4M3),
            output_format=Slot.of(DTypeCode.BF16),
            activation_group_size=Slot.of(32),
            activation_scale_format=Slot.of(DTypeCode.FP8_E8M0),
            activation_scale_shape=Slot.of((rows, scale_pairs, 2)),
            packed_weight_bytes=Slot.of(cols * width + cols * (width // 32)),
        ),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(program_kind=Slot.of("matmul"), matrix_groups=Slot.of(1)),
            matrix=Slot.of(MatrixExecutionDeclaration(
                matrix_shape=Slot.of((rows, cols, width)),
                quant_category=Slot.of(ResourceKey("latent_moe")),
                backing=Slot.of(MatrixBackingDeclaration(
                    weight_representation=Slot.of("fp8_block1x32_fp8_e8m0"),
                )),
            )),
        ),
    )
    other_proj = LogicalOpNode(
        op_id="s0.l0.other_proj", semantic_kind="projection", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("x", (rows, width), DTypeCode.BF16, rows * width * 2),),
        logical_outputs=(TensorSpec("output", (rows, cols), DTypeCode.BF16, rows * cols * 2),),
        data_deps=(), control_deps=(), quant_role="linear",
        execution=OpExecutionContract(
            lowering=OpLoweringContract(program_kind=Slot.of("matmul")),
            matrix=Slot.of(MatrixExecutionDeclaration(
                matrix_shape=Slot.of((rows, cols, width)),
                quant_category=Slot.of(ResourceKey("mla.q_a")),
            )),
        ),
    )
    opts = _MatrixWrapperOptions({"projection_recipes": ["latent_projection"]})
    wrapped = matrix_wrapper_builders.apply_matrix_wrapper_logical(
        (other_proj, latent_node), matrix_wrapper_builders.IMPLEMENTATION, opts, case.runtime,
    )
    assert len(wrapped) == 3
    assert wrapped[0] is other_proj
    fill_node, mat_node = wrapped[1], wrapped[2]
    assert fill_node.op_id == "s0.l0.latent_down.group_list_fill"
    assert fill_node.semantic_kind == "tensor_fill"
    assert fill_node.execution.lowering.aclnn_symbol == Slot.of(SymbolName("aclnnInplaceFillScalar"))
    assert fill_node.logical_outputs[0].dtype == DTypeCode.INT64
    assert fill_node.op_id in mat_node.data_deps
    assert mat_node.execution.lowering.matrix_mapping_domain == Slot.of("single_group_dense_wrapper")
    assert mat_node.execution.operands.present
    assert mat_node.execution.operands.value.group_list_producer == Slot.of(NodeId(fill_node.op_id))

    assert fill_node.logical_outputs[0].shape == (1,)
    assert fill_node.role == "decode" and fill_node.layer_idx == 0
    assert mat_node.op_id == latent_node.op_id
    assert mat_node.execution.lowering.matrix_groups == Slot.of(1)
    assert not fill_node.ports.input_shape.present and not fill_node.ports.output_shape.present


def test_mx_matrix_apply_logical_invariants() -> None:
    """mx_matrix_builders.apply_logical matches strictly by typed quant_category with 0 .recipe."""
    sel = software_bindings.select({
        "mx_matrix": {
            "implementation": mx_matrix_builders.IMPLEMENTATION,
            "options": {
                "projection_recipes": ["q_b", "grouped_output_a"],
                "scale_storage": "replace_checkpoint_scales",
            },
        },
    }, "mx_matrix")
    assert sel is not None
    assert sel.has_logical_entrypoint("apply_logical")

    def _mx_node(op_id: str, cat: str, m: int, n: int, k: int, groups: int = 1) -> LogicalOpNode:
        return LogicalOpNode(
            op_id=op_id, semantic_kind="gemm", layer_idx=0, role="decode",
            logical_inputs=(TensorSpec("x", (m, k), DTypeCode.FP8_E4M3, m * k),),
            logical_outputs=(TensorSpec("output", (m, n), DTypeCode.BF16, m * n * 2),),
            data_deps=(), control_deps=(), quant_role="linear",
            logical_attrs=LogicalOpAttributes(matrix_geometry=Slot.of(LogicalMatrixGeometry(m, n, k))),
            quant=OpQuantContract(
                activation_format=Slot.of(DTypeCode.FP8_E4M3),
                weight_format=Slot.of(DTypeCode.FP8_E4M3),
                output_format=Slot.of(DTypeCode.BF16),
                activation_group_size=Slot.of(32),
                activation_scale_format=Slot.of(DTypeCode.FP8_E8M0),
                packed_weight_bytes=Slot.of(groups * n * k),
            ),
            execution=OpExecutionContract(
                lowering=OpLoweringContract(program_kind=Slot.of("matmul"), matrix_groups=Slot.of(groups)),
                matrix=Slot.of(MatrixExecutionDeclaration(
                    matrix_shape=Slot.of((m, n, k)), quant_category=Slot.of(ResourceKey(cat)),
                )),
            ),
        )

    qb = _mx_node("s0.l0.q_b", "mla.q_b", 4, 128, 128)
    wo_a = _mx_node("s0.l0.grouped_output_a", "mla.o_a", 8, 64, 128, groups=2)
    other = _mx_node("s0.l0.q_a", "mla.q_a", 4, 128, 128)
    out = mx_matrix_builders.apply_logical((qb, wo_a, other), sel)
    assert out[2] is other
    assert out[0].execution.lowering.prepared_mx32_matrix.present
    assert out[0].provenance == OpaqueProvenance.from_pairs((
        ("source", str(mx_matrix_builders.SOURCE)), ("semantic_recipe", "q_b"),
    ))
    assert out[1].provenance == OpaqueProvenance.from_pairs((
        ("source", str(mx_matrix_builders.SOURCE)), ("semantic_recipe", "wo_a"),
    ))
    assert out[0].execution.matrix.value.backing.value.weight_representation == Slot.of("fp8_block1x32_fp8_e8m0")
    assert out[1].execution.lowering.prepared_mx32_matrix.present
    assert out[1].execution.lowering.matrix_groups == Slot.of(2)
    assert out[2].op_id == "s0.l0.q_a"
    assert not out[2].execution.lowering.prepared_mx32_matrix.present


def test_native_norm_logical_and_software_bindings_logical() -> None:
    """native_norm_builders.*_logical and software_bindings.lower_operators_logical execute purely in SSA."""
    rows, width = 4, 128
    groups, padded, scale_shape = native_norm_builders._mx_layout(width, rows)
    assert groups == 4 and padded == 4
    norm_node = LogicalOpNode(
        op_id="s0.l0.input_norm", semantic_kind="rmsnorm_quant", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("x", (rows, width), DTypeCode.BF16, rows * width * 2),),
        logical_outputs=(TensorSpec("payload", (rows, width), DTypeCode.FP8_E4M3, rows * width),),
        data_deps=("s0.l0.in",), control_deps=(), quant_role="norm",
        quant=OpQuantContract(
            input_format=Slot.of(DTypeCode.BF16),
            output_format=Slot.of(DTypeCode.FP8_E4M3),
            activation_group_size=Slot.of(32),
            activation_scale_format=Slot.of(DTypeCode.FP8_E8M0),
            activation_scale_shape=Slot.of(scale_shape),
            activation_scale_bytes=Slot.of(float(rows * padded)),
        ),
        execution=OpExecutionContract(
            pointwise=OpPointwiseContract(norm_has_weight=Slot.of(True), norm_weight_offset=Slot.of(1.0)),
        ),
    )
    gemma = native_norm_builders.declare_gemma_rmsnorm_logical(
        LogicalOpNode(
            op_id="s0.l0.gemma_norm", semantic_kind="rmsnorm", layer_idx=0, role="decode",
            logical_inputs=(TensorSpec("x", (rows, width), DTypeCode.BF16, rows * width * 2),),
            logical_outputs=(TensorSpec("norm", (rows, width), DTypeCode.BF16, rows * width * 2),),
            data_deps=(), control_deps=(), quant_role="norm",
        ),
        rows=rows, width=width, gamma_dtype="bf16",
    )
    assert gemma.execution.lowering.native_kind == Slot.of(SymbolName("GemmaRmsNorm"))

    bindings = {
        "rmsnorm_quant": {
            "implementation": "ascend_native_norm",
            "options": {"external_gamma_shift": True},
        },
    }
    lowered = software_bindings.lower_operators_logical((norm_node,), bindings)
    assert len(lowered) == 2
    gamma_node, qnorm_node = lowered
    assert gamma_node.op_id == "s0.l0.input_norm.gamma_shift"
    assert gamma_node.semantic_kind == "elementwise"
    assert gamma_node.quant.weight_offset == Slot.of(1.0)
    assert gamma_node.op_id in qnorm_node.data_deps
    assert qnorm_node.execution.lowering.native_kind == Slot.of(SymbolName("RmsNormDynamicMxQuant"))
    assert qnorm_node.execution.lowering.selection.present
    assert qnorm_node.execution.lowering.selection.value.pass_id == "software_binding"
    assert qnorm_node.semantics.present and isinstance(qnorm_node.semantics.value, VectorSemantics)
    assert software_bindings.lower_operators_logical(lowered, bindings) == lowered

    norm_sel = software_bindings.select(bindings, "rmsnorm_quant")
    assert norm_sel is not None
    assert norm_sel.has_logical_entrypoint("lower_op_logical")
    assert norm_sel.matches_logical(norm_node)
    prolog_sel = software_bindings.select({"mla_prolog": "ascend_mla_prolog_v3"}, "mla_prolog")
    assert prolog_sel is not None and prolog_sel.has_logical_entrypoint("declare_prolog_logical")
    mqsmla_sel = software_bindings.select({"mqsmla_attention": "mixed_quant_sparse_flash_mla"}, "mqsmla_attention")
    assert mqsmla_sel is not None and mqsmla_sel.has_frontend and mqsmla_sel.logical_entrypoints == ()
    paged_sel = software_bindings.select(
        {"paged_mla_attention": "ascend_paged_mla_decode_arch35"}, "paged_mla_attention",
    )
    assert paged_sel is not None and paged_sel.has_frontend and paged_sel.logical_entrypoints == ()


def test_packed_prolog_store_logical_and_rotary_logical() -> None:
    """packed_prolog._store_logical and rotary_builders.*_logical emit pure SSA LogicalOpNodes."""
    case = api.compose_case("deepseek-v4.1-flash", _A3, options={
        "admission_mode": _PROBE, "layers": 2, "quant": "w8a8",
    })
    plan = case.model.layer_plans[0]
    store_node = packed_prolog._store_logical(
        prefix="s0.l0", name="kv_store", deps=("s0.l0.kv_norm",), rows=4, plan=plan,
        stage=0, layer=0, requests=("req0",), phase="decode",
    )
    assert isinstance(store_node, LogicalOpNode)
    assert store_node.op_id == "s0.l0.kv_store"
    assert store_node.semantic_kind == "cache_store"
    assert store_node.quant.input_dtype == Slot.of(DTypeCode.BF16)
    assert store_node.execution.attention.cache_kind == Slot.of("mla")
    assert store_node.execution.attention.cache_visible == Slot.of(True)
    assert store_node.execution.attention.packed_cache.present
    assert store_node.execution.attention.packed_cache.value.row_bytes == Slot.of(656)
    assert store_node.execution.moe.shared_owner == Slot.of(False)

    dual_rope = rotary_builders.text_rotary_logical(
        LogicalOpNode(
            op_id="s0.l0.rope", semantic_kind="rotary", layer_idx=0, role="decode",
            logical_inputs=(TensorSpec("x", (4, 16, 64), DTypeCode.BF16, 8192),),
            logical_outputs=(TensorSpec("output", (4, 16, 64), DTypeCode.BF16, 8192),),
            data_deps=(), control_deps=(), quant_role="vector",
            execution=OpExecutionContract(
                attention=OpAttentionContract(rotary_dim=Slot.of(64), head_dim=Slot.of(128)),
                lowering=OpLoweringContract(mode=Slot.of("unchanged_view")),
            ),
        ),
        64, fused=False,
    )
    assert dual_rope.execution.lowering.native_kind == Slot.of(SymbolName("_triton_rope"))
    siso_rope = rotary_builders.text_rotary_logical(
        LogicalOpNode(
            op_id="s0.l0.index_rotary", semantic_kind="rotary", layer_idx=0, role="decode",
            logical_inputs=(TensorSpec("x", (4, 64), DTypeCode.BF16, 512),),
            logical_outputs=(TensorSpec("output", (4, 64), DTypeCode.BF16, 512),),
            data_deps=(), control_deps=(), quant_role="vector",
            execution=OpExecutionContract(attention=OpAttentionContract(rotary_dim=Slot.of(64))),
        ),
        64, fused=False,
    )
    assert siso_rope.execution.lowering.native_kind == Slot.of(SymbolName("_triton_rope_siso"))

    split_nodes = rotary_builders.emit_unfused_mla_rotary_logical(
        prefix="s0.l0", stage=0, layer=0, requests=("req0",), phase="prefill",
        act_dtype="bf16", kv="s0.l0.kv_norm", q_ready="s0.l0.q_b",
        q=8, cache_q=8, post_q_heads=16, rotary_width=64, split_qk=True,
    )
    assert [n.op_id for n in split_nodes] == [
        "s0.l0.q_rotary_pe", "s0.l0.q_rotary", "s0.l0.rotary_pe", "s0.l0.rotary",
    ]
    assert split_nodes[0].semantic_kind == "view" and split_nodes[1].ports.native_tensor_view.present

    joint_nodes = rotary_builders.emit_unfused_mla_rotary_logical(
        prefix="s0.l0", stage=0, layer=0, requests=("req0",), phase="decode",
        act_dtype="bf16", kv="s0.l0.kv_norm", q_ready="s0.l0.q_b",
        q=2, cache_q=2, post_q_heads=16, rotary_width=64, split_qk=False,
    )
    assert len(joint_nodes) == 1 and joint_nodes[0].op_id == "s0.l0.rotary"

    partial_node = rotary_builders.declare_logical(
        prefix="s0.l0", stage=0, layer=0, requests=("req0",), phase="decode",
        dtype="bf16", name="q_rotary", deps=("s0.l0.q_b",),
        tokens=4, heads=16, head_dim=128, rotary_width=64, inverse=False,
    )
    assert partial_node.semantic_kind == "rotary"
    assert partial_node.source_boundary == "kernel"
    assert partial_node.execution.lowering.aclnn_symbol == Slot.of(SymbolName(cann_symbols.InplacePartialRotaryMul))
    assert partial_node.ports.native_tensor_view.present
    assert partial_node.semantics.present and isinstance(partial_node.semantics.value, RotaryPositionalSemantics)
    with pytest.raises(ModelingError, match="partial_rotary_requires_bf16_even_slice_inside_head"):
        rotary_builders.declare_logical(
            prefix="s0.l0", stage=0, layer=0, requests=("req0",), phase="decode",
            dtype="fp16", name="q_rotary", deps=(), tokens=4, heads=16, head_dim=128, rotary_width=64,
        )
