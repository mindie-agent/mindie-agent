# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock Wave II-B3 Step 3a-1A SSA tests for GDN/KDA/Recurrent/AttnRes builders."""

from __future__ import annotations

import ast
from collections.abc import Mapping
from pathlib import Path

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.leaf_specs import (
    CausalConvParams,
    KdaParams,
    RecoverSsmParams,
    RecurrentKernelSpec,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import OpQuantContract
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpLoweringContract,
    OpRecurrentContract,
)
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.op_semantics import CollectiveSemantics
from mindie_agent.sim.ir.total_values import JsonValue, Slot
from mindie_agent.sim.prediction.frontend import (
    attnres_builders,
    gdn_call_builders,
    gdn_linear_builders,
    kda_projection_builders,
    recurrent_linear_builders,
    recurrent_linear_geometry,
)
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.prediction.transforms import activation_quantization_logical
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue
from mindie_agent.sim.schema.workload import RequestView

pytestmark = pytest.mark.tier0

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A5 = "Ascend950DT_9582"
_REPO_ROOT = Path(__file__).resolve().parents[3]
_FRONTEND_DIR = _REPO_ROOT / "mindie_agent" / "sim" / "prediction" / "frontend"
_B3_GDN_KDA_FILES = (
    "gdn_call_builders.py",
    "gdn_linear_builders.py",
    "kda_projection_builders.py",
    "recurrent_linear_builders.py",
    "recurrent_linear_geometry.py",
    "attnres_builders.py",
)
_FORBIDDEN_CORE_KWARGS = frozenset({
    "recipe",
    "semantic_shape",
    "local_shape",
    "padded_shape",
    "launch_shape",
    "shape_override",
    "flops",
    "matrix_flops",
    "vector_ops",
    "mte2_bytes",
    "mte3_bytes",
    "hbm_bytes",
    "link_bytes",
})


def test_b3_gdn_kda_six_files_ast_purity_and_loc_ceiling() -> None:
    """Lock 0 legacy bridge calls, 0 gdn_verify_query_ports, 0 legacy/recipe core logic, and <=900 LOC."""
    assert "gdn_verify_query_ports" not in vars(gdn_call_builders)
    logical_fn_count = 0
    violations: list[str] = []
    for filename in _B3_GDN_KDA_FILES:
        path = _FRONTEND_DIR / filename
        source = path.read_text(encoding="utf-8")
        lines = source.splitlines()
        if len(lines) > 900:
            violations.append(f"{filename}:loc={len(lines)}>900")
        tree = ast.parse(source, filename=filename)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and (
                node.id == "gdn_verify_query_ports"
                or (node.id.startswith("emit_") and node.id.endswith("_bridge"))
            ):
                violations.append(f"{filename}:name:{node.id}")
            elif isinstance(node, ast.Attribute):
                if (
                    node.attr == "gdn_verify_query_ports"
                    or (node.attr.startswith("emit_") and node.attr.endswith("_bridge"))
                ):
                    violations.append(f"{filename}:attr:{node.attr}")
                elif node.attr == "recipe" and not (
                    filename == "recurrent_linear_geometry.py"
                    and isinstance(node.value, ast.Subscript)
                    and isinstance(node.value.value, ast.Name)
                    and node.value.value.id == "hints"
                ):
                    violations.append(f"{filename}:attr:recipe")
        for fn in tree.body:
            if not isinstance(fn, ast.FunctionDef) or not fn.name.endswith("_logical"):
                continue
            logical_fn_count += 1
            for sub in ast.walk(fn):
                if isinstance(sub, ast.Name) and sub.id == "_attnres_work":
                    violations.append(f"{filename}:{fn.name}:name:{sub.id}")
                elif isinstance(sub, ast.Attribute) and sub.attr == "recipe":
                    violations.append(f"{filename}:{fn.name}:attr:recipe")
                elif isinstance(sub, ast.keyword) and sub.arg in _FORBIDDEN_CORE_KWARGS:
                    violations.append(f"{filename}:{fn.name}:kwarg:{sub.arg}")
    assert violations == []
    assert logical_fn_count >= 16


@pytest.mark.parametrize(
    ("role", "params", "expected_family", "expected_shape"),
    [
        ("gating", {"rows": 4, "heads": 16}, "gdn_gating", (4, 16)),
        (
            "conv_prefill",
            {"lengths": [8, 8], "conv_width": 512, "kernel": 4, "input_dtype": "bf16"},
            "conv1d",
            (16, 512),
        ),
        (
            "scan_prefill",
            {"lengths": [64], "k_heads": 16, "v_heads": 32, "k_dim": 128, "v_dim": 128, "chunk": 64},
            "recurrent_scan",
            (64, 32, 128),
        ),
    ],
)
def test_gdn_make_call_logical_emits_typed_ssa_invariants(
    role: str,
    params: Mapping[str, JsonValue],
    expected_family: str,
    expected_shape: tuple[int, ...],
) -> None:
    logical = gdn_call_builders.make_call_logical(role, params)
    assert len(logical.nodes) == 1
    node = logical.nodes[0]
    assert isinstance(node, LogicalOpNode)
    assert node.op_id
    assert node.semantic_kind == expected_family
    assert len(node.logical_outputs) >= 1
    assert node.logical_outputs[0].shape == expected_shape
    assert node.ports.tensor_inputs
    assert node.ports.tensor_outputs
    assert not node.ports.input_shape.present and not node.ports.output_shape.present
    assert logical.ledger_fields


def test_gdn_projection_split_qk_norm_params_and_chunk_port_binding_logical() -> None:
    conv = TensorValue("s0.l0.qkvz", DTypeCode.BF16, TensorLayout.contiguous((4, 256)))
    gate = TensorValue("s0.l0.qkvz", DTypeCode.BF16, TensorLayout.contiguous((4, 128)))
    beta = TensorValue("s0.l0.ba", DTypeCode.BF16, TensorLayout.contiguous((4, 8)))
    alpha = TensorValue("s0.l0.ba", DTypeCode.BF16, TensorLayout.contiguous((4, 8)))
    split_nodes, split_vals = gdn_call_builders.emit_gdn_projection_split_logical(
        prefix="s0.l0", layer_idx=0, role="decode", stage=0, requests=("r0",),
        gdn_layout="interleaved", act_dtype="bf16",
        conv=conv, gate=gate, beta=beta, alpha=alpha,
        tokens=4, channels=256, value_width=128, heads=8,
        caller="decode", decode_caller=OpLoweringContract(caller=Slot.of("ascend_gdn_decode")),
        runtime=None,
    )
    assert len(split_nodes) == 1
    split_node = split_nodes[0]
    assert split_node.semantic_kind == "tensor_copy"
    assert split_node.logical_outputs[0].shape == (4, 400)
    assert len(split_node.ports.tensor_outputs) == 4
    assert tuple(v.output for v in split_vals) == ("mixed_qkv", "z", "beta", "alpha")

    q_val = TensorValue("s0.l0.conv", DTypeCode.BF16, TensorLayout.contiguous((1, 4, 4, 64)))
    k_val = TensorValue("s0.l0.conv", DTypeCode.BF16, TensorLayout.contiguous((1, 4, 4, 64)))
    norm_nodes, norm_ids = gdn_call_builders.emit_decode_qk_norm_logical(
        prefix="s0.l0", layer_idx=0, role="decode", stage=0, requests=("r0",),
        act_dtype="bf16", values=(q_val, k_val), rows=4, keys=4, dk=64,
        caller=OpLoweringContract(caller=Slot.of("ascend_gdn_decode")), name_prefix="",
    )
    assert len(norm_nodes) == 2
    assert norm_ids == ("s0.l0.decode_q_l2norm", "s0.l0.decode_k_l2norm")
    assert all(n.execution.lowering.native_kind == Slot.of(SymbolName("l2norm_fwd")) for n in norm_nodes)

    param_nodes, param_ids = gdn_call_builders.gdn_decode_parameters_logical(
        prefix="s0.l0", layer_idx=0, role="decode", stage=0, requests=("r0",), heads=16,
    )
    assert param_ids == ("s0.l0.gdn_A_log", "s0.l0.gdn_dt_bias")
    assert all(
        n.logical_outputs[0].shape == (16,) and n.logical_outputs[0].dtype == DTypeCode.FP32
        for n in param_nodes
    )

    case = compose_case("qwen3.6-35b-a3b", _A5, options={"layers": 1, "tp": 1, "admission_mode": _PROBE})
    gdn_plan = case.model.layer_plans[0]
    views = (RequestView("r0", 64, 0, False, "prefill"), RequestView("r1", 64, 32, False, "prefill"))
    stage_nodes, out_ids = recurrent_linear_geometry.build_analytical_prefill_views_logical(
        prefix="s0.l0", plan=gdn_plan, model=case.model, stage=0, requests=("r0", "r1"), phase="prefill",
        views=views, normalized="s0.l0.qk_l2norm", gated="s0.l0.delta_gates",
        chunk=64, keys=16, heads=32, dk=128, dv=128, gdn_initial_state="s0.l0.gather_recurrent_state",
    )
    assert len(stage_nodes) == 10
    assert out_ids == ("s0.l0.recurrent_output0", "s0.l0.recurrent_output1")
    assert stage_nodes[0].execution.lowering.native_kind == Slot.of(SymbolName("chunk_scaled_dot_kkt_fwd_kernel"))
    assert stage_nodes[2].execution.lowering.native_kind == Slot.of(SymbolName("recompute_w_u_fwd_kernel"))

    bound = gdn_call_builders.bind_gdn_chunk_ports_logical(
        stage_nodes, prefix="s0.l0", layer_idx=0, role="prefill", stage=0, requests=("r0", "r1"),
        views=views, normalized="s0.l0.qk_l2norm", conv="s0.l0.short_convolution",
        gated="s0.l0.delta_gates", rows=128, keys=16, heads=32, dk=128, dv=128, chunk=64, state_dtype="fp32",
    )
    assert len(bound) == 20
    by_id = {n.op_id: n for n in bound}
    assert by_id["s0.l0.chunk_products0"].ports.primary_output == Slot.of(PortName("a"))
    assert by_id["s0.l0.triangular_solve0"].ports.primary_output == Slot.of(PortName("ai"))
    assert by_id["s0.l0.wy_transform0"].ports.primary_output == Slot.of(PortName("w"))
    assert by_id["s0.l0.recurrent_scan0"].ports.primary_output == Slot.of(PortName("h"))
    with pytest.raises(ModelingError, match="gdn_chunk_stage_sequence_invalid"):
        gdn_call_builders.bind_gdn_chunk_ports_logical(
            stage_nodes[:-1], prefix="s0.l0", layer_idx=0, role="prefill", stage=0, requests=("r0", "r1"),
            views=views, normalized="s0.l0.qk_l2norm", conv="s0.l0.short_convolution",
            gated="s0.l0.delta_gates", rows=128, keys=16, heads=32, dk=128, dv=128, chunk=64, state_dtype="fp32",
        )
    swapped = (stage_nodes[2], stage_nodes[1], stage_nodes[0], *stage_nodes[3:])
    with pytest.raises(ModelingError, match="gdn_chunk_stage_contract_mismatch"):
        gdn_call_builders.bind_gdn_chunk_ports_logical(
            swapped, prefix="s0.l0", layer_idx=0, role="prefill", stage=0, requests=("r0", "r1"),
            views=views, normalized="s0.l0.qk_l2norm", conv="s0.l0.short_convolution",
            gated="s0.l0.delta_gates", rows=128, keys=16, heads=32, dk=128, dv=128, chunk=64, state_dtype="fp32",
        )


def test_recurrent_linear_geometry_linear_output_and_commit_logical() -> None:
    case = compose_case("qwen3.6-35b-a3b", _A5, options={"layers": 1, "tp": 2, "admission_mode": _PROBE})
    plan = case.model.layer_plans[0]
    nodes_tp1, last_tp1 = recurrent_linear_geometry.build_linear_output_logical(
        prefix="s0.l0", plan=plan, model=case.model, stage=0, requests=("r0",), phase="decode",
        deps=("s0.l0.scan",), gate="s0.l0.gate", tokens=4, heads=16, dv=128, tp=1,
    )
    assert len(nodes_tp1) == 2
    assert last_tp1 == "s0.l0.linear_output"
    assert nodes_tp1[0].semantic_kind == "elementwise"
    assert nodes_tp1[1].semantic_kind == "gemm"

    nodes_tp2, last_tp2 = recurrent_linear_geometry.build_linear_output_logical(
        prefix="s0.l0", plan=plan, model=case.model, stage=0, requests=("r0",), phase="decode",
        deps=("s0.l0.scan",), gate="s0.l0.gate", tokens=4, heads=16, dv=128, tp=2,
    )
    assert len(nodes_tp2) == 3
    assert last_tp2 == "s0.l0.linear_reduce"
    assert isinstance(nodes_tp2[2].semantics.value, CollectiveSemantics)
    assert nodes_tp2[2].semantics.value.collective_kind == "allreduce"
    assert nodes_tp2[2].semantics.value.comm_domain == "tp"

    ctx = recurrent_linear_geometry.RecurrentSsaContext("s0.l0", 0, "decode", "decode", 0, ("r0",))
    verify_view = RequestView(
        "r0", 4, 64, True, "decode", state_slot=Slot.of(1), state_version=2,
        draft_proposal_tokens=3, draft_advanced_tokens=3,
        previous_state_publication="s0.l0.prev_commit",
    )
    scan_node = recurrent_linear_geometry._ssa_node(
        ctx, "decode_recurrent_scan", ("s0.l0.conv",), (4, 16, 128, 128),
        family="recurrent_vector", dtype="bf16",
    )
    committed = recurrent_linear_geometry.emit_commit_op_logical(
        scan_node, (verify_view,), prefix="s0.l0", plan=plan, model=case.model, keys=8, heads=16, dk=128, dv=128,
    )
    assert len(committed) == 2
    assert committed[1].op_id == "s0.l0.recover_ssm_commit"
    assert committed[1].data_deps[0] == scan_node.op_id
    assert len(committed[1].data_deps) == 2
    assert committed[1].data_deps[1].startswith("state_input.")
    assert any(p.port == PortName("state") for p in committed[0].ports.tensor_inputs)


def test_gdn_linear_builders_ssa_cores() -> None:
    ctx = recurrent_linear_geometry.RecurrentSsaContext("s0.l0", 0, "prefill", "prefill", 0, ("r0",))
    inputs = (
        TensorValue("s0.l0.q", DTypeCode.BF16, TensorLayout.contiguous((1, 16, 64, 128))),
        TensorValue("s0.l0.k", DTypeCode.BF16, TensorLayout.contiguous((1, 16, 64, 128))),
        TensorValue("s0.l0.v", DTypeCode.BF16, TensorLayout.contiguous((1, 32, 64, 128))),
        TensorValue("s0.l0.g", DTypeCode.FP32, TensorLayout.contiguous((1, 32, 64))),
        TensorValue("s0.l0.b", DTypeCode.BF16, TensorLayout.contiguous((1, 32, 64))),
    )
    prep, state, out = gdn_linear_builders.build_gdn_chunk32_kernels_logical(
        ctx, inputs=inputs, source_values=inputs, gather_id="s0.l0.gather_recurrent_state",
        lengths=(64,), initial=(False,), rows=64, keys=16, heads=32, dk=128, dv=128,
        chunks=2, state_shape=(1, 32, 128, 128),
    )
    assert (prep.semantic_kind, state.semantic_kind, out.semantic_kind) == ("gdn_prepare", "gdn_state", "gdn_output")
    assert prep.source_boundary == state.source_boundary == out.source_boundary == "kernel"
    assert len(prep.ports.tensor_inputs) == 5
    assert state.data_deps == (prep.op_id, "s0.l0.gather_recurrent_state")
    assert out.data_deps == (prep.op_id, state.op_id)

    pcp_nodes = gdn_linear_builders.build_gdn_pcp_prefix_logical(
        ctx, states=("s0.l0.scan0",), lengths=(64,), heads=32, dk=128, dv=128, chunk=64, chunks=1, pcp=2,
    )
    assert len(pcp_nodes) == 4
    assert pcp_nodes[0].sharding.pcp == Slot.of(2)
    assert isinstance(pcp_nodes[1].semantics.value, CollectiveSemantics)
    assert isinstance(pcp_nodes[2].semantics.value, CollectiveSemantics)
    assert pcp_nodes[3].data_deps == (pcp_nodes[1].op_id, pcp_nodes[2].op_id)

    decode_ctx = recurrent_linear_geometry.RecurrentSsaContext("s0.l0", 0, "decode", "decode", 0, ("r0",))
    conv_in = TensorValue("s0.l0.proj", DTypeCode.BF16, TensorLayout.contiguous((2, 8192)))
    conv_params = CausalConvParams(
        8192, 4, has_bias=False, activation="silu", rolling_update=True,
        state_history_slots=3, seq_lengths=(2,),
    )
    (conv_node,) = gdn_linear_builders.build_gdn_decode_conv_logical(
        decode_ctx, conv_input=conv_in, index_producer="s0.l0.idx", rows=2, tokens=2, channels=8192,
        width=4, stride=1, lengths=(2,), slots=(0,), state_write_bytes=32768.0, conv_state_dtype="bf16",
        conv_params=conv_params, cache_indices=(Slot.of(0),), has_initial_state=(True,),
    )
    assert conv_node.semantic_kind == "short_convolution"
    assert conv_node.source_boundary == "kernel"
    assert conv_node.execution.kernels.value.recurrent.value.variant == "causal_conv_update"

    view = RequestView("r0", 2, 64, True, "decode", state_slot=Slot.of(0))
    (scan_node,) = gdn_linear_builders.build_gdn_decode_scan_logical(
        decode_ctx, scan_deps=(conv_node.op_id,), rows=2, tokens=2, keys=16, heads=32, dk=128, dv=128,
        active=(view,), active_lengths=(2,), lengths=(2,), state_dtype="fp32", decay_dtype=DTypeCode.BF16,
        recurrence="arch35_fp32", recover=True, fused=True, norm_ops=1024.0, gate_ops=512.0,
        recover_params=Slot.of(RecoverSsmParams(max_num_seqs=1, record_bytes_per_token=4096)),
        ports=gdn_call_builders.gdn_verify_outputs(2, 2, 32, 128, 128),
    )
    assert scan_node.semantic_kind == "recurrent_vector"
    assert scan_node.logical_outputs[0].shape == (2, 32, 128, 128)
    assert scan_node.execution.lowering.native_kind == Slot.of(SymbolName(gdn_call_builders.GDN_VERIFY_KERNEL))


def test_kda_projection_and_recurrent_linear_builders_ssa_cores() -> None:
    (beta_node,) = kda_projection_builders.build_kda_beta_sigmoid_logical(
        prefix="s0.l0", layer_idx=0, role="decode", stage=0, requests=("r0",),
        cast_producer="s0.l0.beta_cast", tokens=4, heads=16,
    )
    assert beta_node.op_id == "s0.l0.linear_beta_sigmoid"
    assert beta_node.semantic_kind == "sigmoid"
    assert beta_node.logical_outputs[0].dtype == DTypeCode.FP32

    ssa = LogicalGraphBuilder(prefix="s0.l0", layer_idx=0, role="decode", stage=0, requests=("r0",))
    x = ssa.input("x", (4, 128), DTypeCode.BF16, producer=NodeId("s0.l0.norm"))
    ssa.matmul(x, weight_shape=(64, 128), transpose_b=True, name="linear_bfg")
    ssa.matmul(x, weight_shape=(192, 128), transpose_b=True, name="linear_qkv")
    bfg_raw, qkv_raw = ssa.emit_logical_nodes()
    qkv_quant = LogicalOpNode(
        op_id=qkv_raw.op_id, semantic_kind=qkv_raw.semantic_kind, layer_idx=qkv_raw.layer_idx,
        role=qkv_raw.role, logical_inputs=qkv_raw.logical_inputs, logical_outputs=qkv_raw.logical_outputs,
        data_deps=qkv_raw.data_deps, control_deps=qkv_raw.control_deps, quant_role=qkv_raw.quant_role,
        semantics=qkv_raw.semantics, input_producers=qkv_raw.input_producers, ports=qkv_raw.ports,
        quant=OpQuantContract(
            input_dtype=Slot.of(DTypeCode.INT8), weight_dtype=Slot.of(DTypeCode.INT8),
            output_dtype=Slot.of(DTypeCode.BF16), activation_format=Slot.of(DTypeCode.INT8),
            input_format=Slot.of(DTypeCode.INT8), weight_format=Slot.of(DTypeCode.INT8), output_format=Slot.of(DTypeCode.BF16),
            activation_scale_format=Slot.of(DTypeCode.FP32), activation_scale_bytes=Slot.of(16.0),
        ),
        sharding=qkv_raw.sharding, execution=qkv_raw.execution, provenance=qkv_raw.provenance,
        stage=qkv_raw.stage, requests=qkv_raw.requests,
    )
    ann_bfg, ann_qkv_seq, conv_id = kda_projection_builders.lower_kda_projections_logical(
        bfg_raw, qkv_quant, source_dtype="bf16", quantize_logical=activation_quantization_logical,
    )
    assert ann_bfg.stream == "kda_bfg"
    assert len(ann_qkv_seq) == 2
    assert ann_qkv_seq[0].op_id == conv_id and ann_qkv_seq[0].semantic_kind == "quantize"
    assert ann_bfg.op_id in ann_qkv_seq[-1].data_deps
    assert ann_bfg.op_id in ann_qkv_seq[-1].control_deps

    case = compose_case("kimi-k3.1", _A5, options={"layers": 4, "tp": 4, "ep": 4, "admission_mode": _PROBE})
    kda_plan = next(p for p in case.model.layer_plans if p.attention == "kda")
    ctx = recurrent_linear_geometry.RecurrentSsaContext("s0.l0", kda_plan.index, "prefill", "prefill", 0, ("r0",))
    kda_geom = RecurrentKernelSpec(
        variant="kda_chunk_prefill", lengths=(64,), dtype=DTypeCode.BF16, state_dtype=DTypeCode.FP32,
        kda=Slot.of(KdaParams(16, 16, 128, 128, chunk_size=64)),
    )
    kda_exec = OpExecutionContract(
        recurrent=OpRecurrentContract(chunk=Slot.of(64), chunks=Slot.of(1), dk=Slot.of(128), dv=Slot.of(128)),
        kernels=Slot.of(KernelExecutionDeclarations(recurrent=Slot.of(kda_geom))),
    )
    prefill_nodes, prefill_out = recurrent_linear_builders.build_kda_prefill_logical(
        ctx, conv=("s0.l0.conv",), decay="s0.l0.decay", beta="s0.l0.beta", shape=(64, 16, 128, 128),
        execution=kda_exec, geometry=kda_geom, beta_preprocessed=False, native=True,
    )
    assert len(prefill_nodes) == 7
    assert prefill_out == "s0.l0.recurrent_output"
    assert prefill_nodes[0].semantic_kind == "sigmoid"
    assert prefill_nodes[5].source_boundary == "kernel"

    dec_ctx = recurrent_linear_geometry.RecurrentSsaContext("s0.l0", kda_plan.index, "decode", "decode", 0, ("r0",))
    dec_view = RequestView("r0", 1, 32, False, "decode", state_slot=Slot.of(0))
    dec_nodes, dec_out = recurrent_linear_builders.build_kda_decode_logical(
        dec_ctx, deps=("s0.l0.conv", "s0.l0.decay", "s0.l0.beta"), views=(dec_view,),
        plan=kda_plan, model=case.model, implementation=recurrent_linear_geometry.KDA_RECURRENT_ARCH35,
        options={"output_writeback": True}, keys=16, heads=16, dk=128, dv=128, runtime=case.runtime,
    )
    assert len(dec_nodes) == 2
    assert dec_out == "s0.l0.recurrent_write_output"
    assert dec_nodes[0].logical_outputs[0].shape == (1, 16, 128, 128)

    (sc_node,) = recurrent_linear_builders.build_recurrent_short_conv_logical(
        dec_ctx, deps=("s0.l0.proj",), plan=kda_plan, dtype="bf16", tokens=1, channels=6144,
        lengths=(1,), indices=(Slot.of(0),), initial=(True,), decode=True, vector_variant=True,
    )
    assert sc_node.semantic_kind == "elementwise"
    ag_nodes = recurrent_linear_builders.build_recurrent_analytical_gates_logical(
        ctx, kind="kda", dtype="bf16", conv=("s0.l0.conv",), gate_deps=(), decay="s0.l0.decay",
        beta="s0.l0.beta", tokens=64, key_width=2048, keys=16, heads=16, dk=128, batch_chunk_norm=True,
    )
    assert tuple(n.op_id for n in ag_nodes) == ("s0.l0.qk_l2norm", "s0.l0.delta_gates")
    (gen_scan,) = recurrent_linear_builders.build_recurrent_generic_scan_logical(
        dec_ctx, kind="kda", decode=True, native_prefill=False, deps=("s0.l0.conv",),
        shape=(1, 16, 128, 128), dtype="bf16", execution=kda_exec, tokens=1, heads=16, dv=128,
    )
    assert gen_scan.op_id == "s0.l0.recurrent_scan0"
    (pcp_rs,) = recurrent_linear_builders.build_kda_pcp_output_collectives_logical(
        ctx, source_id="s0.l0.linear_output", tokens=64, local_tokens=32, hidden=case.model.hidden_size,
        dtype="bf16", pcp=2, gathered=True, prefill=True, batch_chunk_norm=True,
    )
    assert pcp_rs.semantic_kind == "reduce_scatter"
    assert isinstance(pcp_rs.semantics.value, CollectiveSemantics)


def test_attnres_point_logical_emits_pure_ssa_contracts() -> None:
    case = compose_case("kimi-k3.1", _A5, options={"layers": 4, "tp": 4, "ep": 4, "admission_mode": _PROBE})
    tokens_local, hidden = 4, case.model.hidden_size
    ctx: attnres_builders._AttnResContext = {
        "prefix": "s0.l0.attn_res",
        "stage": 0,
        "layer": 0,
        "requests": ("req",),
        "model": case.model,
        "mode": "prefill",
        "tokens": tokens_local,
        "structure_block": "attention",
        "attnres_shipping_arch": "arch35",
    }
    logical = attnres_builders.attn_res_point_logical(
        ctx, prefix_id="s0.l0.embed", addend_id=None, bank_ids=(None, None),
        valid_blocks=0, write_slot=0, output_norm=True, mix=True, materialize=False,
        tokens_local=tokens_local, bank_capacity=2, block_token_stride=2 * hidden,
    )
    assert len(logical.nodes) == 1
    node = logical.nodes[0]
    assert isinstance(node, LogicalOpNode)
    assert node.op_id == logical.hidden_id
    assert node.semantic_kind == "attn_res_prefix"
    assert node.source_boundary == "kernel"
    assert node.data_deps == ("s0.l0.embed",)
    assert node.logical_outputs[0].shape == (tokens_local, hidden)
    assert node.logical_outputs[0].dtype == DTypeCode.BF16
    assert node.execution.lowering.native_kind == Slot.of(SymbolName(attnres_builders.NATIVE_KIND))
    assert not node.ports.input_shape.present and not node.ports.output_shape.present
    assert logical.bank_ids == (node.op_id, None)
    assert logical.raw_prefix_id == "s0.l0.embed"
    assert logical.materialized_id == node.op_id
