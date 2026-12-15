# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock pure SSA LogicalOpNode tests for prediction/sharding/ rewriters."""
from __future__ import annotations

import math
import re
from dataclasses import replace
from pathlib import Path

from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.frontend.driver import admit_and_compile_step
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, OpFamilyId, PortName
from mindie_agent.sim.ir.domain_types import AxisName
from mindie_agent.sim.ir.graph_rewriter import build_def_use_index
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    LogicalMatrixGeometry,
    LogicalOpAttributes,
    StructureMembership,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpLoweringContract,
    OpMoeContract,
    OpTokenWorkContract,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    MatrixExecutionDeclaration,
    OperandExecutionDeclaration,
)
from mindie_agent.sim.ir.op_semantics import CollectiveSemantics, VectorSemantics
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.sharding import local_tp, sequence_parallel
from mindie_agent.sim.prediction.topology import Topology
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.parallel import LinearShardingPlan
from mindie_agent.sim.schema.workload import RequestView
from mindie_agent.sim.spec.requests import DecodeRequest
from mindie_agent.sim.spec.types import (
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    SimulationSpec,
)
from mindie_agent.sim.spec.types import ParallelSpec as SpecParallelSpec
from tests.sim.hub._fixtures import compose_hub_case

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_SHARDING_DIR = Path(__file__).resolve().parents[3] / "mindie_agent" / "sim" / "prediction" / "sharding"


def _ts(name: str, shape: tuple[int, ...], dt: DTypeCode = DTypeCode.BF16) -> TensorSpec:
    return TensorSpec(name, shape, dt, int(round(math.prod(shape) * dtype_bytes(dt.value))))


def _gemm_node(
    op_id: str, deps: tuple[str, ...], *, m: int, n: int, k: int,
    family: str = "gemm", category: str = "", linear_role: str = "",
    ffn_role: str = "", ffn_cat: str = "", vocab_size: int | None = None,
    layer: int = 0, dt: DTypeCode = DTypeCode.BF16,
    act_dt: DTypeCode | None = None, weight_bytes: float = 0.0,
    subgraphs: tuple[StructureMembership, ...] = (),
) -> LogicalOpNode:
    in_dt = act_dt or dt
    mat = MatrixExecutionDeclaration(quant_category=Slot.of(OpFamilyId(category))) if category else MatrixExecutionDeclaration()
    lowering = OpLoweringContract(
        linear_role=Slot.of(OpFamilyId(linear_role)) if linear_role else Slot(),
        structure_subgraphs=subgraphs,
        structure_subgraph_memberships=subgraphs,
        structure_subgraph_entries=subgraphs,
    )
    moe = OpMoeContract(
        ffn_role=Slot.of(ffn_role) if ffn_role else Slot(),
        ffn_category=Slot.of(ffn_cat) if ffn_cat else Slot(),
    )
    twork = OpTokenWorkContract(vocab_size=Slot.of(vocab_size)) if vocab_size is not None else OpTokenWorkContract()
    ops_decl = OperandExecutionDeclaration(weight_bytes=Slot.of(weight_bytes)) if weight_bytes > 0 else OperandExecutionDeclaration()
    quant = OpQuantContract(
        activation_format=Slot.of(in_dt),
        compute_format=Slot.of(DTypeCode.BF16 if dt == DTypeCode.BF16 else DTypeCode.FP16),
        output_format=Slot.of(DTypeCode.BF16 if dt == DTypeCode.BF16 else DTypeCode.FP16),
        weight_format=Slot.of(DTypeCode.BF16 if dt == DTypeCode.BF16 else DTypeCode.FP16),
    )
    return LogicalOpNode(
        op_id, family, layer, "decode",  # type: ignore[arg-type]
        (_ts("x", (m, k), in_dt),), (_ts("output", (m, n), dt),),
        deps, (), family,  # type: ignore[arg-type]
        input_producers=((0, deps[0], "output"),) if deps else (),
        logical_attrs=LogicalOpAttributes(matrix_geometry=Slot.of(LogicalMatrixGeometry(m, n, k))),
        quant=quant,
        execution=OpExecutionContract(
            lowering=lowering, moe=moe, token_work=twork,
            matrix=Slot.of(mat) if category else Slot(),
            operands=Slot.of(ops_decl) if weight_bytes > 0 else Slot(),
        ),
        stage=0, requests=("r0",),
    )


def _sp_plan(
    *, tokens_global: int, input_rows: int, tp: int = 4, padding: str = "right_to_tp",
    sp_pad_provider: str = "constant_pad_nd", mmrs_fused: bool = False,
    mc2_active_mask_active: bool = False, eager_execution: bool = False,
) -> sequence_parallel.SequenceParallelPlan:
    return sequence_parallel.SequenceParallelPlan(
        implementation=sequence_parallel.IMPLEMENTATION,
        tokens_global=tokens_global, tokens_local=tokens_global // tp,
        cohort_tokens=tokens_global, source_partitions=1,
        tp=tp, ep=tp, dp=1, phases=("decode",), source=(), assumptions=(),
        padding=padding, input_rows=input_rows, valid_global=input_rows,
        sp_scope="stage_entry_all_layers", sp_pad_provider=sp_pad_provider,
        mc2_active_mask_active=mc2_active_mask_active, mmrs_fused=mmrs_fused,
        eager_execution=eager_execution,
    )


def test_sharding_package_zero_recipe_and_cp_zero_opspec_ratchet() -> None:
    for path in sorted(_SHARDING_DIR.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        assert not re.findall(r"\.recipe\b|\brecipe=", text), f"recipe dispatch leaked in {path.name}"
    cp_text = (_SHARDING_DIR / "context_parallel.py").read_text(encoding="utf-8")
    assert not re.findall(r"\bOpSpec\b", cp_text)


def test_sequence_parallel_logical_constructors_and_reshard_bytes() -> None:
    plan = _sp_plan(tokens_global=8, input_rows=5, tp=4, mc2_active_mask_active=True)
    shard = sequence_parallel.input_shard_logical(
        plan=plan, op_id="s0.sp_in", deps=("s0.embed",), stage=0, layer=-1,
        requests=("r0",), phase="decode", width=512, dtype="bf16",
    )
    assert shard.semantic_kind == "pad"
    assert shard.logical_inputs[0].shape == (5, 512)
    assert shard.logical_outputs[0].shape == (2, 512)
    assert shard.logical_attrs.root_storage_shape == Slot.of((8, 512))

    eager_plan = _sp_plan(tokens_global=8, input_rows=8, tp=4, eager_execution=True)
    cloned = sequence_parallel.input_shard_logical(
        plan=eager_plan, op_id="s0.sp_clone", deps=("s0.embed",), stage=0, layer=-1,
        requests=("r0",), phase="decode", width=512, dtype="bf16",
    )
    assert cloned.semantic_kind == "copy"
    assert cloned.logical_outputs[0].shape == (2, 512)

    view_plan = _sp_plan(tokens_global=8, input_rows=8, tp=4, padding="none")
    viewed = sequence_parallel.input_shard_logical(
        plan=view_plan, op_id="s0.sp_view", deps=("s0.embed",), stage=0, layer=-1,
        requests=("r0",), phase="decode", width=512, dtype="bf16",
    )
    assert viewed.semantic_kind == "barrier"
    assert viewed.ports.alias_of == Slot.of(NodeId("s0.embed"))

    trim = sequence_parallel.output_trim_logical(
        plan=plan, op_id="s0.trim", deps=("s0.ag",), stage=0, layer=0,
        requests=("r0",), phase="decode", width=512, dtype="bf16",
    )
    assert trim.logical_inputs[0].shape == (8, 512)
    assert trim.logical_outputs[0].shape == (5, 512)

    ag = sequence_parallel.allgather_logical(
        plan=plan, op_id="s0.ag", deps=("s0.sp_in",), stage=0, layer=0,
        requests=("r0",), phase="decode", width=512, dtype="bf16",
    )
    rs = sequence_parallel.reduce_scatter_logical(
        plan=plan, op_id="s0.rs", deps=("s0.proj",), stage=0, layer=0,
        requests=("r0",), phase="decode", width=512, dtype="bf16",
    )
    expected_wire = plan.directional_remote_link_bytes("allgather", 8, 512, 2)
    assert ag.sharding.wire_bytes == Slot.of(float(expected_wire))
    assert rs.sharding.wire_bytes == Slot.of(float(expected_wire))
    assert ag.semantics == Slot.of(CollectiveSemantics(collective_kind="allgather", comm_domain="tp", ordered_group_ranks=()))
    assert ag.logical_inputs[0].shape == (2, 512)
    assert ag.logical_outputs[0].shape == (8, 512)
    assert rs.logical_inputs[0].shape == (8, 512)
    assert rs.logical_outputs[0].shape == (2, 512)

    ag_mxfp8 = sequence_parallel.allgather_logical(
        plan=plan, op_id="s0.ag_mx", deps=("s0.sp_in",), stage=0, layer=0,
        requests=("r0",), phase="decode", width=512, dtype="mxfp8",
    )
    mx_payload = plan.directional_remote_link_bytes("allgather", 8, 512, 1.0)
    mx_scales = plan.directional_remote_link_bytes("allgather", 8, 16, 1)
    assert ag_mxfp8.sharding.wire_bytes == Slot.of(float(mx_payload + mx_scales))

    mask_pad = sequence_parallel.emit_mc2_mask_pad_logical(
        plan=plan, op_id="s0.mask_pad", deps=("s0.sp_in",), stage=0, layer=0,
        requests=("r0",), phase="decode",
    )
    assert mask_pad is not None
    assert mask_pad.logical_inputs[0].shape == (5,)
    assert mask_pad.logical_outputs[0].shape == (8,)


def test_sequence_parallel_close_output_logical_pad_and_mmrs_fusion() -> None:
    case = compose_hub_case("qwen3-32b", "Ascend910_9382", options={
        "admission_mode": _PROBE, "layers": 1, "tp": 4, "dp": 1, "ep": 1, "quant": "bf16",
    })
    plan_pad = _sp_plan(tokens_global=8, input_rows=5, tp=4, sp_pad_provider="cat_zeros")
    prod = _gemm_node("s0.l0.o_proj", ("s0.l0.attn",), m=5, n=512, k=512, family="o_projection")
    ar = LogicalOpNode(
        "s0.l0.tp_attn", "allreduce", 0, "decode",
        (_ts("output", (5, 512)),), (_ts("output", (5, 512)),),
        ("s0.l0.o_proj",), (), "collective",
        input_producers=((0, "s0.l0.o_proj", "output"),),
        sharding=OpShardingContract(group_axis=Slot.of(AxisName("tp"))),
        stage=0, requests=("r0",),
    )
    rewritten, out_id = sequence_parallel.close_output_logical(
        (prod, ar), "s0.l0.tp_attn", plan=plan_pad, width=512, dtype="bf16", input_rows=5,
    )
    assert out_id == "s0.l0.tp_attn.reduce_scatter"
    assert [n.op_id for n in rewritten] == [
        "s0.l0.o_proj", "s0.l0.tp_attn.reduce_scatter.pad", "s0.l0.tp_attn.reduce_scatter",
    ]
    assert rewritten[1].ports.materialization == Slot.of("cat_zeros")
    assert rewritten[2].logical_outputs[0].shape == (2, 512)
    assert build_def_use_index(rewritten)[NodeId("s0.l0.o_proj")] == (NodeId("s0.l0.tp_attn.reduce_scatter.pad"),)

    plan_mmrs = _sp_plan(tokens_global=8, input_rows=8, tp=4, mmrs_fused=True)
    prod8 = _gemm_node("s0.l0.o_proj", ("s0.l0.attn",), m=8, n=512, k=512, family="o_projection")
    ar8 = replace(ar, logical_inputs=(_ts("output", (8, 512)),), logical_outputs=(_ts("output", (8, 512)),))
    fused_graph, fused_id = sequence_parallel.close_output_logical(
        (prod8, ar8), "s0.l0.tp_attn", plan=plan_mmrs, width=512, dtype="bf16", machine=case.machine,
    )
    assert fused_id == "s0.l0.tp_attn.reduce_scatter"
    assert len(fused_graph) == 1
    fused = fused_graph[0]
    assert fused.semantic_kind == "matmul_reduce_scatter"
    assert fused.logical_outputs[0].shape == (2, 512)
    assert fused.execution.fusion.fused_members == ("s0.l0.o_proj", "s0.l0.tp_attn")
    assert fused.execution.transport.present and fused.execution.transport.value.mc2_contract.present


def test_local_tp_logical_column_shared_gather_row_prequant_and_paired_ffn() -> None:
    case = compose_hub_case("qwen3-32b", "Ascend910_9382", options={
        "admission_mode": _PROBE, "layers": 1, "dp": 2, "tp": 1, "ep": 1, "quant": "bf16",
    })
    parallel = replace(case.runtime.parallel, linear_sharding=LinearShardingPlan((
        ("attention_input", 2), ("attention_output", 2), ("dense_mlp", 2), ("logits", 2),
    )))
    runtime = replace(case.runtime, parallel=parallel)
    norm = LogicalOpNode(
        "s0.l0.norm", "rmsnorm", 0, "decode",
        (_ts("output", (4, 512)),), (_ts("output", (4, 512)),),
        ("iteration_input",), (), "rmsnorm",
        input_producers=((0, "iteration_input", "output"),), stage=0, requests=("r0",),
    )
    q_proj = _gemm_node("s0.l0.q_proj", ("s0.l0.norm",), m=4, n=512, k=512, category="attn.qkv")
    k_proj = _gemm_node("s0.l0.k_proj", ("s0.l0.norm",), m=4, n=512, k=512, category="attn.qkv")
    o_quant = LogicalOpNode(
        "s0.l0.o_quant", "quantize", 0, "decode",
        (_ts("output", (4, 512)),), (_ts("output", (4, 512), DTypeCode.FP8_E4M3),),
        ("s0.l0.q_proj",), (), "quantize",
        input_producers=((0, "s0.l0.q_proj", "output"),),
        quant=OpQuantContract(input_format=Slot.of(DTypeCode.BF16), output_format=Slot.of(DTypeCode.FP8_E4M3)),
        stage=0, requests=("r0",),
    )
    o_proj = _gemm_node("s0.l0.o_proj", ("s0.l0.o_quant",), m=4, n=512, k=512, category="attn.o", act_dt=DTypeCode.FP8_E4M3)
    gate_up = _gemm_node("s0.l0.gate_up", ("s0.l0.o_proj",), m=4, n=1024, k=512, ffn_role="gate_up", ffn_cat="dense_mlp")
    act = LogicalOpNode(
        "s0.l0.swiglu", "activation", 0, "decode",
        (_ts("output", (4, 1024)),), (_ts("output", (4, 512)),),
        ("s0.l0.gate_up",), (), "activation",
        input_producers=((0, "s0.l0.gate_up", "output"),),
        execution=OpExecutionContract(moe=OpMoeContract(ffn_role=Slot.of("activation"), ffn_category=Slot.of("dense_mlp"))),
        stage=0, requests=("r0",),
    )
    down = _gemm_node("s0.l0.down", ("s0.l0.swiglu",), m=4, n=512, k=512, ffn_role="down", ffn_cat="dense_mlp")
    logits = _gemm_node("logits", ("s0.l0.down",), m=4, n=256, k=512, family="logits", linear_role="logits", vocab_size=256, layer=-1)
    tp_gather = LogicalOpNode(
        "logits_gather", "allgather", -1, "decode",
        (_ts("output", (4, 256)),), (_ts("output", (4, 512)),),
        ("logits",), (), "collective",
        input_producers=((0, "logits", "output"),),
        sharding=OpShardingContract(group_axis=Slot.of(AxisName("tp"))),
        stage=0, requests=("r0",),
    )
    sample = LogicalOpNode(
        "sample", "sampling", -1, "decode",
        (_ts("output", (4, 512)),), (_ts("output", (4, 1), DTypeCode.INT32),),
        ("logits_gather",), (), "sampling",
        input_producers=((0, "logits_gather", "output"),), stage=0, requests=("r0",),
    )

    views = {0: (RequestView("r0", 4, 64, True, "decode"),), 1: (RequestView("r1", 2, 64, True, "decode"),)}
    lowered = local_tp.lower_local_projection_tp_logical(
        (norm, q_proj, k_proj, o_quant, o_proj, gate_up, act, down, logits, tp_gather, sample),
        model=case.model, runtime=runtime, machine=case.machine, replica=0, cohort_views=views, scope="body",
    )
    by_id = {n.op_id: n for n in lowered}
    # Shared column gather reused by both q_proj and k_proj
    gathers = [n for n in lowered if n.op_id.endswith(":local_tp:gather") and n.layer_idx == 0 and n.execution.lowering.linear_role == Slot.of(OpFamilyId("attention_input"))]
    assert len(gathers) == 1
    assert by_id["s0.l0.k_proj:local_tp:gemm"].data_deps == (gathers[0].op_id,)
    # Row pre-quantizer atomically relocated after alltoall exchange
    assert "s0.l0.o_proj:local_tp:exchange" in by_id
    assert by_id["s0.l0.o_quant"].data_deps == ("s0.l0.o_proj:local_tp:exchange",)
    assert by_id["s0.l0.o_quant"].logical_outputs[0].shape == (6, 256)
    # Paired Megatron FFN lowered atomically
    assert by_id["s0.l0.gate_up:local_tp:gemm"].logical_attrs.matrix_geometry == Slot.of(LogicalMatrixGeometry(8, 512, 512))
    assert by_id["s0.l0.swiglu"].logical_outputs[0].shape == (8, 256)
    assert by_id["s0.l0.down"].semantic_kind == "reduce_scatter"
    # Logits exit retired trailing tp_gather and rewired downstream sampling directly to logits exit
    assert "logits_gather" not in by_id
    assert by_id["logits"].is_component_exit
    assert by_id["logits"].semantic_kind == "alltoall"
    assert by_id["sample"].data_deps == ("logits",)
    assert by_id["sample"].input_producers == ((0, "logits", "logits"),)
    # Cohort check on cross-DP local_tp collective
    topo = Topology(case.machine, parallel)
    assert local_tp.collective_requires_cohort_logical(by_id["s0.l0.down"], topo)


def test_local_tp_cohort_logical_vocab_alignment_and_idle_synthesis() -> None:
    case = compose_hub_case("qwen3-32b", "Ascend910_9382", options={
        "admission_mode": _PROBE, "layers": 1, "dp": 2, "tp": 1, "ep": 1, "quant": "bf16",
    })
    parallel = replace(case.runtime.parallel, linear_sharding=LinearShardingPlan((("dense_mlp", 2),)))
    runtime = replace(
        case.runtime,
        parallel=parallel,
        sharding_overrides=replace(case.runtime.sharding_overrides, lmhead_tp_size=2),
    )

    def _vocab_graph(rows: int, *, include_mlp: bool) -> tuple[LogicalOpNode, ...]:
        nodes: list[LogicalOpNode] = []
        dep = "iteration_input"
        if include_mlp:
            gu = _gemm_node("s0.l0.gate_up", (dep,), m=rows, n=1024, k=512, ffn_role="gate_up", ffn_cat="dense_mlp")
            act = LogicalOpNode(
                "s0.l0.act", "activation", 0, "decode",
                (_ts("output", (rows, 1024)),), (_ts("output", (rows, 512)),),
                ("s0.l0.gate_up",), (), "activation", input_producers=((0, "s0.l0.gate_up", "output"),),
                execution=OpExecutionContract(moe=OpMoeContract(ffn_role=Slot.of("activation"), ffn_category=Slot.of("dense_mlp"))),
                stage=0, requests=("r0",),
            )
            dn = _gemm_node("s0.l0.down", ("s0.l0.act",), m=rows, n=512, k=512, ffn_role="down", ffn_cat="dense_mlp")
            nodes.extend((gu, act, dn))
            dep = "s0.l0.down"
        ag = LogicalOpNode(
            "logits_hidden_ag", "allgather", -1, "decode",
            (_ts("output", (rows, 512)),), (_ts("output", (rows * 2, 512)),),
            (dep,), (), "collective", input_producers=((0, dep, "output"),),
            sharding=OpShardingContract(group_axis=Slot.of(AxisName("local_tp")), local_tp_width=Slot.of(2)),
            stage=0, requests=("r0",),
        )
        head = replace(
            _gemm_node("logits_head", ("logits_hidden_ag",), m=rows * 2, n=128, k=512, family="logits", linear_role="logits", layer=-1),
            sharding=OpShardingContract(local_tp_applied=Slot.of(True)),
        )
        a2a = local_tp.publish_logits_logical(
            LogicalOpNode(
                "logits_vocab_gather", "alltoall", -1, "decode",
                (_ts("output", (rows * 2, 128)),), (_ts("output", (rows, 256)),),
                ("logits_head",), (), "collective", input_producers=((0, "logits_head", "output"),),
                sharding=OpShardingContract(group_axis=Slot.of(AxisName("local_tp")), local_tp_applied=Slot.of(True)),
                ports=OpPortContract(tensor_inputs=(TensorGeometry(PortName("x"), Slot.of(DTypeCode.BF16), Slot.of((rows * 2, 128))),)),
                stage=0, requests=("r0",),
            ),
            rows=rows, vocab=256, storage_rows=rows, storage_vocab=256,
        )
        nodes.extend((ag, head, a2a))
        return tuple(nodes)

    lowered = local_tp.lower_local_projection_tp_cohort_logical(
        {0: _vocab_graph(4, include_mlp=True), 1: _vocab_graph(1, include_mlp=False)},
        model=case.model, runtime=runtime, machine=case.machine,
    )
    by_r0 = {n.op_id: n for n in lowered[0]}
    by_r1 = {n.op_id: n for n in lowered[1]}
    # Replica 1 vocab head padded to match replica 0's 4 wire rows, replica 0 left unpadded
    assert "logits_head_hidden_pad" not in by_r0
    assert "logits_head_hidden_pad" in by_r1
    assert by_r1["logits_head_hidden_pad"].logical_outputs[0].shape == (4, 512)
    assert by_r1["logits_vocab_gather"].ports.output_layout.value.storage_shape == Slot.of((4, 256))
    # Replica 1 synthesized idle dense MLP block and lowered into matching Local-TP collectives
    assert "s0.l0.gate_up:local_tp:gather" in by_r1
    assert by_r1["s0.l0.down"].semantic_kind == "reduce_scatter"


def test_tp_mc2_overlap_fusion_logical_agmm_and_mmrs_preserve_fusion_contracts() -> None:
    sub = StructureMembership("block0", "dense_mlp")
    ag = LogicalOpNode(
        "s0.l0.ag", "allgather", 0, "decode",
        (_ts("output", (4, 512)),), (_ts("output", (8, 512)),),
        ("s0.l0.norm",), (), "collective",
        input_producers=((0, "s0.l0.norm", "output"),),
        sharding=OpShardingContract(
            group_axis=Slot.of(AxisName("tp")), comm_group_size=Slot.of(2),
            group_ranks=(0, 1), wire_bytes=Slot.of(4096.0),
        ),
        logical_attrs=LogicalOpAttributes(comm_dtype=Slot.of(DTypeCode.BF16)),
        stage=0, requests=("r0",),
    )
    up = _gemm_node("s0.l0.up", ("s0.l0.ag",), m=8, n=512, k=512, family="gate_up_projection", subgraphs=(sub,))
    act = LogicalOpNode(
        "s0.l0.act", "activation", 0, "decode",
        (_ts("output", (8, 512)),), (_ts("output", (8, 512)),),
        ("s0.l0.up",), (), "activation", input_producers=((0, "s0.l0.up", "output"),),
        stage=0, requests=("r0",),
    )
    down = _gemm_node("s0.l0.down", ("s0.l0.act",), m=8, n=512, k=512, family="down_projection", subgraphs=(sub,))
    rs = LogicalOpNode(
        "s0.l0.rs", "reduce_scatter", 0, "decode",
        (_ts("output", (8, 512)),), (_ts("output", (4, 512)),),
        ("s0.l0.down",), (), "collective",
        input_producers=((0, "s0.l0.down", "output"),),
        sharding=OpShardingContract(
            group_axis=Slot.of(AxisName("tp")), comm_group_size=Slot.of(2),
            group_ranks=(0, 1), wire_bytes=Slot.of(4096.0),
        ),
        logical_attrs=LogicalOpAttributes(comm_dtype=Slot.of(DTypeCode.BF16)),
        stage=0, requests=("r0",),
    )
    tail = LogicalOpNode(
        "s0.l0.res", "residual_add", 0, "decode",
        (_ts("output", (4, 512)),), (_ts("output", (4, 512)),),
        ("s0.l0.rs",), (), "residual_add", input_producers=((0, "s0.l0.rs", "output"),),
        stage=0, requests=("r0",),
    )

    fused = local_tp.tp_mc2_overlap_fusion_logical((ag, up, act, down, rs, tail))
    assert [n.op_id for n in fused] == ["s0.l0.up", "s0.l0.act", "s0.l0.down", "s0.l0.res"]
    agmm, mmrs, res = fused[0], fused[2], fused[3]
    assert agmm.semantic_kind == "all_gather_matmul"
    assert agmm.data_deps == ("s0.l0.norm",)
    assert agmm.logical_inputs[0].shape == (4, 512)
    assert agmm.logical_outputs[0].shape == (8, 512)
    assert agmm.execution.fusion.fused_members == ("s0.l0.ag", "s0.l0.up")
    assert agmm.execution.fusion.member_recipes == ("allgather", "gate_up_projection")
    assert agmm.execution.fusion.fusion_boundary.present
    assert agmm.execution.fusion.fusion_boundary.value.implementation == Slot.of("mc2_all_gather_matmul")
    assert agmm.execution.lowering.structure_subgraphs == (sub,)
    assert agmm.execution.lowering.structure_subgraph_memberships == (sub,)
    assert agmm.execution.lowering.structure_subgraph_entries == (sub,)

    assert mmrs.semantic_kind == "matmul_reduce_scatter"
    assert mmrs.logical_outputs[0].shape == (4, 512)
    assert mmrs.execution.fusion.fused_members == ("s0.l0.down", "s0.l0.rs")
    assert mmrs.execution.fusion.member_recipes == ("down_projection", "reduce_scatter")
    assert mmrs.execution.fusion.fusion_boundary.value.implementation == Slot.of("mc2_matmul_reduce_scatter")
    assert res.data_deps == ("s0.l0.down",)
    assert res.input_producers == ((0, "s0.l0.down", "output"),)


def test_local_tp_situ_mxfp_paired_ffn_work_conservation() -> None:
    """Paired FFN MXFP8 quantizer after SiTU preserves SituMxQuant contraction algebra."""
    spec = SimulationSpec(
        model="kimi-k3.1",
        hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=SpecParallelSpec(
            tp=1, dp=4, ep=1,
            linear_sharding=(("dense_mlp", 4), ("attention_output", 4), ("attention_input", 4)),
        ),
        opt=OptimizationSpec(quant="w4a8_mxfp", graph_capture="eager"),
        expert=ExpertOverrides(layers=1),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    resolved_step = resolve_step(scenario, DecodeRequest(bs=8, ctx=128))
    compiled = admit_and_compile_step(resolved_step)
    span_ms = compiled.evaluated_origin.value.summary.step_span_us / 1000.0
    assert span_ms > 0.0
    rank0_nodes = compiled.verified_program.graph.nodes_by_rank[0][1]
    down_quant = next(n for n in rank0_nodes if n.op_id == "s0.l0.down_quant")
    gate_quant = next(n for n in rank0_nodes if n.op_id == "s0.l0.gate_up_quant")
    assert not (down_quant.semantics.present and isinstance(down_quant.semantics.value, VectorSemantics))
    assert gate_quant.semantics.present and isinstance(gate_quant.semantics.value, VectorSemantics)

