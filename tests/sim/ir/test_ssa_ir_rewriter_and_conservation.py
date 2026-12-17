# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock tests for single-SSA LogicalOpNode contracts, type-preserving rewrites, and closed-enum conservation."""
from __future__ import annotations

import re
from dataclasses import fields, replace
from hashlib import sha256
from pathlib import Path
from typing import get_args

import pytest
from mindie_agent.sim.ir import (
    BarrierRole,
    BitAffineIndexMap,
    CacheStoreKind,
    DirectedInputBinding,
    DTypeCode,
    LinearSemantics,
    LogicalModelGraph,
    LogicalOpNode,
    NodeId,
    ParallelTopology,
    PortName,
    PublishedExitObligation,
    ResolvedCheckpointQuant,
    Slot,
    SpeculativeContract,
    StateObligationPlane,
    StateTransitionObligation,
    StepBoundary,
    TensorSpec,
    admit_logical_graph,
    canonical_json_value,
    canonical_sha256,
    derive_source_obligation_ledger,
    parse_barrier_role,
    parse_cache_store_kind,
    parse_state_obligation_plane,
)
from mindie_agent.sim.ir.affine_legalize import AffinePortRealization, AffinePortReference
from mindie_agent.sim.ir.bindings import CacheDtypeBinding, LogicalSourceBinding, ModelingError
from mindie_agent.sim.ir.conservation import (
    DSA_INDEX_CARRY,
    is_dsa_index_carry,
    logical_state_planes,
)
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.graph_rewriter import (
    PortRef,
    build_def_use_index,
    replace_all_uses_with,
    replace_subgraph,
    replace_subgraph_nodes,
    rewire_port_contract,
)
from mindie_agent.sim.ir.op_contracts import (
    ControlEdgeRecord,
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
    PhysicalCaptureDeclaration,
    PortBindingRecord,
)
from mindie_agent.sim.ir.op_domain_contracts import LogicalOpAttributes, TensorGeometry
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
from mindie_agent.sim.ir.op_extended_contracts import LogicalAbiDeclaration
from mindie_agent.sim.ir.provenance import EMPTY_PROVENANCE, OpaqueProvenance
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.json_wire import encode_json

pytestmark = pytest.mark.tier0


def _wire_digest(value: object) -> str:
    return sha256(encode_json(canonical_json_value(value)).encode("utf-8")).hexdigest()


def _model_graph(
    nodes: tuple[LogicalOpNode, ...],
    *,
    published_outputs: tuple[tuple[tuple[int, str], str, str, str, tuple[int, ...]], ...] = (),
    state_effects: tuple[tuple[tuple[int, str], int, StateObligationPlane, int, int, int, int], ...] = (),
) -> LogicalModelGraph:
    cache = CacheDtypeBinding(DTypeCode.BF16, Slot(), Slot(), "", "", False, "ND", "none")
    quant = ResolvedCheckpointQuant("unit-model", Slot(), (), cache)
    topo = ParallelTopology(tp=1, dp=1, ep=1, pp=1, sp=False)
    spec = SpeculativeContract("none", 0, 0.0)
    return LogicalModelGraph(
        "unit-model", quant, topo, "decode", "colocated", 1, 16, 16, spec,
        nodes_by_rank=((0, nodes),),
        state_effects=state_effects,
        published_outputs=published_outputs,
    )


def test_logical_op_node_subcontracts_canonical_wire_and_semantic_factorization() -> None:
    member = LogicalOpNode(
        "l0.member", "rmsnorm", 0, "decode", (), (TensorSpec("out", (4, 64), DTypeCode.BF16, 512),),
        (), (), "norm",
        provenance=OpaqueProvenance.from_diagnostic("member_note", "v1"),
        stage=1, requests=("req-0",), stream="aux", source_boundary="kernel",
    )
    node = LogicalOpNode(
        "l0.fused", "gemm", 0, "decode",
        (TensorSpec("x", (4, 64), DTypeCode.BF16, 512),),
        (TensorSpec("y", (4, 128), DTypeCode.BF16, 1024),),
        ("l0.entry",), (), "linear",
        semantics=Slot.of(LinearSemantics()),
        ports=OpPortContract(primary_output=Slot.of(PortName("y"))),
        quant=OpQuantContract(input_dtype=Slot.of(DTypeCode.BF16), output_dtype=Slot.of(DTypeCode.BF16)),
        sharding=OpShardingContract(tp=Slot.of(2)),
        execution=OpExecutionContract(lowering=OpLoweringContract(launch_count=Slot.of(1))),
        capture=Slot.of(PhysicalCaptureDeclaration(bucket=Slot.of(8))),
        provenance=OpaqueProvenance.from_pairs((("origin", "ssa_builder"),)),
        stage=2,
        requests=("req-0", "req-1"),
        stream="compute_main",
        source_boundary="call",
        contraction_members=(member,),
        speculative_role=Slot.of("target_verify"),
        kv_pointwise_kind=Slot.of("cast_int8"),
    )

    declared_names = {f.name for f in fields(LogicalOpNode)}
    assert all(f.compare for f in fields(LogicalOpNode))
    for banned in ("semantic_shape", "local_shape", "padded_shape", "launch_shape", "flops", "hbm_bytes", "mte2_bytes", "mte3_bytes", "vector_ops", "recipe"):
        assert banned not in declared_names

    assert canonical_sha256(node) == _wire_digest(node)
    assert canonical_sha256(replace(node, provenance=EMPTY_PROVENANCE)) == _wire_digest(replace(node, provenance=EMPTY_PROVENANCE))

    # Provenance affects total structural digest (INV-TOTAL-STRUCTURAL-EQ),
    # while semantic_projection is strictly invariant under outer and nested provenance (INV-SEMANTIC-FACTORIZATION).
    prov_changed = replace(
        node,
        provenance=OpaqueProvenance.from_diagnostic("other", "noise"),
        contraction_members=(replace(member, provenance=OpaqueProvenance.from_diagnostic("member_note", "v2")),),
    )
    assert canonical_sha256(node) != canonical_sha256(prov_changed)
    proj_a = node.semantic_projection()
    proj_b = prov_changed.semantic_projection()
    assert "provenance" not in proj_a
    assert "provenance" not in proj_a["contraction_members"][0]
    assert proj_a == proj_b
    assert canonical_sha256(proj_a) == canonical_sha256(proj_b)

    # Any causal field change changes semantic_projection digest.
    for mutated in (
        replace(node, stage=3),
        replace(node, requests=("req-9",)),
        replace(node, stream="shared_stream"),
        replace(node, source_boundary="kernel"),
        replace(node, speculative_role=Slot.of("draft_step")),
        replace(node, kv_pointwise_kind=Slot.of("round")),
        replace(node, sharding=OpShardingContract(tp=Slot.of(4))),
    ):
        assert canonical_sha256(mutated.semantic_projection()) != canonical_sha256(proj_a)


def test_rewriter_preserves_shape_and_dtype_by_default_and_syncs_on_opt_in() -> None:
    x_spec = TensorSpec("output", (8, 128), DTypeCode.BF16, 8 * 128 * 2)
    sharded_spec = TensorSpec("output", (4, 128), DTypeCode.BF16, 4 * 128 * 2)
    fp8_spec = TensorSpec("output", (8, 128), DTypeCode.FP8_E4M3, 8 * 128)
    y_spec = TensorSpec("output", (8, 128), DTypeCode.BF16, 8 * 128 * 2)

    prod_old = LogicalOpNode("p0", "rmsnorm", 0, "decode", (), (x_spec,), (), (), "norm")
    prod_sharded = LogicalOpNode("p_sharded", "rmsnorm", 0, "decode", (), (sharded_spec,), (), (), "norm")
    prod_fp8 = LogicalOpNode("p_fp8", "quantize", 0, "decode", (), (fp8_spec,), (), (), "quantize")
    consumer = LogicalOpNode(
        "c0", "gemm", 0, "decode", (x_spec,), (y_spec,), ("p0",), (), "linear",
        input_producers=((0, "p0", "output"),),
        logical_attrs=LogicalOpAttributes(source_views=(
            TensorGeometry(PortName("x"), Slot.of(DTypeCode.BF16), Slot.of((8, 128)), producer=Slot.of(NodeId("p0")), producer_port=Slot.of(PortName("output"))),
        )),
        ports=OpPortContract(
            input_bindings=Slot.of((PortBindingRecord(NodeId("p0"), PortName("output")),)),
            tensor_inputs=(
                TensorGeometry(PortName("x"), Slot.of(DTypeCode.BF16), Slot.of((8, 128)), producer=Slot.of(NodeId("p0")), producer_port=Slot.of(PortName("output"))),
            ),
        ),
    )

    # Default preserve_shape=True fails closed on sharding change across replace_all_uses_with & replace_subgraph_nodes.
    with pytest.raises(ModelingError, match="subgraph_redirect_shape_mismatch"):
        replace_all_uses_with((prod_old, prod_sharded, consumer), PortRef(NodeId("p0"), PortName("output")), PortRef(NodeId("p_sharded"), PortName("output")))
    with pytest.raises(ModelingError, match="subgraph_redirect_shape_mismatch"):
        replace_subgraph_nodes((prod_old, consumer), (NodeId("p0"),), (prod_sharded,), {NodeId("p0"): NodeId("p_sharded")})

    # Explicit opt-in preserve_shape=False updates consumer logical_inputs, source_views, and ports.tensor_inputs.
    sharded_nodes, _ = replace_subgraph_nodes(
        (prod_old, consumer), (NodeId("p0"),), (prod_sharded,), {NodeId("p0"): NodeId("p_sharded")},
        preserve_shape=False,
    )
    c_sharded = {n.op_id: n for n in sharded_nodes}["c0"]
    assert c_sharded.logical_inputs[0] == sharded_spec
    assert c_sharded.logical_attrs.source_views[0].shape == Slot.of((4, 128))
    assert c_sharded.ports.tensor_inputs[0].shape == Slot.of((4, 128))
    assert c_sharded.ports.input_bindings == Slot.of((PortBindingRecord(NodeId("p_sharded"), PortName("output")),))

    # Default preserve_dtype=True fails closed on quant dtype change; preserve_dtype=False syncs dtype & logical_bytes.
    with pytest.raises(ModelingError, match="subgraph_redirect_dtype_mismatch"):
        replace_subgraph_nodes((prod_old, consumer), (NodeId("p0"),), (prod_fp8,), {NodeId("p0"): NodeId("p_fp8")})
    fp8_nodes, _ = replace_subgraph_nodes(
        (prod_old, consumer), (NodeId("p0"),), (prod_fp8,), {NodeId("p0"): NodeId("p_fp8")},
        preserve_dtype=False,
    )
    c_fp8 = {n.op_id: n for n in fp8_nodes}["c0"]
    assert c_fp8.logical_inputs[0] == fp8_spec
    assert c_fp8.logical_attrs.source_views[0].dtype == Slot.of(DTypeCode.FP8_E4M3)
    assert c_fp8.ports.tensor_inputs[0].dtype == Slot.of(DTypeCode.FP8_E4M3)

    # Published output shape mismatch fails closed when preserve_shape=True and updates when preserve_shape=False.
    graph = _model_graph((prod_old,), published_outputs=(((0, "p0"), "output", "replica0.exit", "output", (8, 128)),))
    with pytest.raises(ModelingError, match="subgraph_redirect_shape_mismatch"):
        replace_subgraph(graph, (NodeId("p0"),), (prod_sharded,), {NodeId("p0"): NodeId("p_sharded")})
    sharded_graph = replace_subgraph(graph, (NodeId("p0"),), (prod_sharded,), {NodeId("p0"): NodeId("p_sharded")}, preserve_shape=False)
    assert sharded_graph.published_outputs == (((0, "p_sharded"), "output", "replica0.exit", "output", (4, 128)),)


def test_multi_port_payload_scale_conservation() -> None:
    pay = TensorSpec("payload", (8, 128), DTypeCode.FP8_E4M3, 8 * 128)
    scale = TensorSpec("activation_scales", (8, 4), DTypeCode.FP8_E8M0, 8 * 4)
    out = TensorSpec("output", (8, 128), DTypeCode.BF16, 8 * 128 * 2)

    q0 = LogicalOpNode("q0", "quantize", 0, "decode", (), (pay, scale), (), (), "quantize")
    mm = LogicalOpNode(
        "mm", "quant_matmul", 0, "decode", (pay, scale), (out,), ("q0",), (), "linear",
        input_producers=((0, "q0", "payload"), (1, "q0", "activation_scales")),
        ports=OpPortContract(input_bindings=Slot.of((
            PortBindingRecord(NodeId("q0"), PortName("payload")),
            PortBindingRecord(NodeId("q0"), PortName("activation_scales")),
        ))),
    )

    # Replacement missing companion scale port fails closed under node-level redirect.
    q_missing_scale = LogicalOpNode("q_bad", "quantize", 0, "decode", (), (pay,), (), (), "quantize")
    with pytest.raises(ModelingError, match="subgraph_redirect_target_port_invalid"):
        replace_subgraph_nodes((q0, mm), (NodeId("q0"),), (q_missing_scale,), {NodeId("q0"): NodeId("q_bad")})

    # Replacement with wrong companion scale shape fails closed by default.
    bad_scale = TensorSpec("activation_scales", (8, 2), DTypeCode.FP8_E8M0, 8 * 2)
    q_bad_scale = LogicalOpNode("q_bad2", "quantize", 0, "decode", (), (pay, bad_scale), (), (), "quantize")
    with pytest.raises(ModelingError, match="subgraph_redirect_shape_mismatch"):
        replace_subgraph_nodes((q0, mm), (NodeId("q0"),), (q_bad_scale,), {NodeId("q0"): NodeId("q_bad2")})

    # Port-level redirect that maps only payload while removing q0 fails closed on orphaned scale consumer.
    q_fused = LogicalOpNode("q_fused", "rmsnorm_quant", 0, "decode", (), (pay, scale), (), (), "quantize")
    with pytest.raises(ModelingError, match="unmapped_subgraph_output_use"):
        replace_subgraph_nodes(
            (q0, mm), (NodeId("q0"),), (q_fused,),
            {PortRef(NodeId("q0"), PortName("payload")): PortRef(NodeId("q_fused"), PortName("payload"))},
        )

    # Full paired (payload, activation_scales) redirect conserves both ports and passes admit_logical_graph.
    graph = _model_graph(
        (q0, mm),
        published_outputs=(((0, "mm"), "output", "replica0.mm.exit", "output", (8, 128)),),
    )
    rewritten = replace_subgraph(
        graph, (NodeId("q0"),), (q_fused,),
        {
            PortRef(NodeId("q0"), PortName("payload")): PortRef(NodeId("q_fused"), PortName("payload")),
            PortRef(NodeId("q0"), PortName("activation_scales")): PortRef(NodeId("q_fused"), PortName("activation_scales")),
        },
    )
    mm_after = {n.op_id: n for n in rewritten.nodes_by_rank[0][1]}["mm"]
    assert mm_after.input_producers == ((0, "q_fused", "payload"), (1, "q_fused", "activation_scales"))
    assert mm_after.ports.input_bindings == Slot.of((
        PortBindingRecord(NodeId("q_fused"), PortName("payload")),
        PortBindingRecord(NodeId("q_fused"), PortName("activation_scales")),
    ))
    pub = PublishedExitObligation(NodeId("replica0.mm.exit"), PortName("output"), DTypeCode.BF16, (8, 128))
    ledger = replace(derive_source_obligation_ledger("multi-port", StepBoundary("decode", 8, 16, 1, "model"), ()), published_exits=(pub,))
    admit_logical_graph(rewritten, ledger)


def test_affine_port_realization_and_port_contract_edge_conservation() -> None:
    bf16_spec = TensorSpec("output", (4, 16), DTypeCode.BF16, 4 * 16 * 2)
    dst_spec = TensorSpec("buf", (4, 16), DTypeCode.BF16, 4 * 16 * 2)
    dense_bf16 = BitAffineIndexMap((4, 16), 0, (16 * 16, 16), 16)

    src = LogicalOpNode("src", "rmsnorm", 0, "decode", (), (bf16_spec,), (), (), "norm")
    dst = LogicalOpNode("dst", "fill", 0, "decode", (), (dst_spec,), (), (), "vector")
    consumer = LogicalOpNode(
        "copy_op", "copy", 0, "decode", (bf16_spec,), (dst_spec,), ("src",), (), "vector",
        input_producers=((0, "src", "output"),),
        ports=OpPortContract(
            input_bindings=Slot.of((PortBindingRecord(NodeId("src"), PortName("output")),)),
            control_edges=Slot.of((ControlEdgeRecord(NodeId("dst")),)),
            affine_realizations=(
                AffinePortRealization(
                    port_name="output",
                    source=Slot.of(dense_bf16),
                    destination=Slot.of(dense_bf16),
                    required_dtype=DTypeCode.BF16,
                    intent="copy_into",
                    write_target=Slot.of(AffinePortReference("dst", "buf", Slot.of(0))),
                ),
            ),
        ),
    )

    # build_def_use_index discovers port-contract edges (control_edges + write_target) from LogicalOpNode.ports.
    use_idx = build_def_use_index((src, dst, consumer))
    assert NodeId("copy_op") in use_idx[NodeId("dst")]

    # Valid replacement of dst rewires write_target and passes affine conservation checks.
    dst2 = LogicalOpNode("dst2", "fill", 0, "decode", (), (TensorSpec("buf2", (4, 16), DTypeCode.BF16, 4 * 16 * 2),), (), (), "vector")
    rewired, _ = replace_subgraph_nodes(
        (src, dst, consumer), (NodeId("dst"),), (dst2,),
        {PortRef(NodeId("dst"), PortName("buf")): PortRef(NodeId("dst2"), PortName("buf2"))},
    )
    c_after = {n.op_id: n for n in rewired}["copy_op"]
    assert c_after.ports.affine_realizations[0].write_target == Slot.of(AffinePortReference("dst2", "buf2", Slot.of(0)))
    assert c_after.ports.control_edges == Slot.of((ControlEdgeRecord(NodeId("dst2"), "control_deps", Slot.of(NodeId("dst"))),))

    # Removing dst without mapping control_edges or write_target fails closed.
    with pytest.raises(ModelingError, match="unmapped_port_contract_control_edge"):
        rewire_port_contract(consumer.ports, {}, removed_ids=(NodeId("dst"),), available={"src": src})
    with pytest.raises(ModelingError, match="unmapped_affine_write_target"):
        rewire_port_contract(replace(consumer.ports, control_edges=Slot()), {}, removed_ids=(NodeId("dst"),), available={"src": src})

    # Quant transform (BF16 -> FP8) without updating consumer's 16-bit AffinePortRealization.source fails closed.
    src_fp8 = LogicalOpNode("src_fp8", "quantize", 0, "decode", (), (TensorSpec("output", (4, 16), DTypeCode.FP8_E4M3, 4 * 16),), (), (), "quantize")
    with pytest.raises(ModelingError, match="affine_source_elem_bits_mismatch"):
        replace_subgraph_nodes((src, dst, consumer), (NodeId("src"),), (src_fp8,), {NodeId("src"): NodeId("src_fp8")}, preserve_dtype=False)

    # Sharding transform shrinking src below BitAffineIndexMap upper bound fails closed.
    src_small = LogicalOpNode("src_small", "rmsnorm", 0, "decode", (), (TensorSpec("output", (2, 16), DTypeCode.BF16, 2 * 16 * 2),), (), (), "norm")
    with pytest.raises(ModelingError, match="affine_source_out_of_producer_bounds"):
        replace_subgraph_nodes((src, dst, consumer), (NodeId("src"),), (src_small,), {NodeId("src"): NodeId("src_small")}, preserve_shape=False)

    # Non-injective broadcast write destination (stride 0 on extent > 1) fails closed.
    broadcast_dst = BitAffineIndexMap((4, 16), 0, (0, 16), 16)
    bad_write_ports = replace(
        consumer.ports,
        affine_realizations=(replace(consumer.ports.affine_realizations[0], destination=Slot.of(broadcast_dst)),),
    )
    with pytest.raises(ModelingError, match="affine_destination_non_injective_write_target"):
        rewire_port_contract(bad_write_ports, {}, available={"src": src, "dst": dst})

    # copy_into write_target dtype mismatch fails closed.
    dst_fp32 = LogicalOpNode("dst_fp32", "fill", 0, "decode", (), (TensorSpec("buf", (4, 16), DTypeCode.FP32, 4 * 16 * 4),), (), (), "vector")
    with pytest.raises(ModelingError, match="affine_write_target_dtype_mismatch"):
        replace_subgraph_nodes((src, dst, consumer), (NodeId("dst"),), (dst_fp32,), {NodeId("dst"): NodeId("dst_fp32")}, preserve_dtype=False)


def test_conservation_closed_enums_zero_source_recipe() -> None:
    conservation_src = (
        Path(__file__).resolve().parents[3] / "mindie_agent" / "sim" / "ir" / "conservation.py"
    ).read_text(encoding="utf-8")
    assert len(re.findall(r"source_recipe", conservation_src)) == 0

    for token in get_args(CacheStoreKind):
        assert parse_cache_store_kind(token) == token
    for token in get_args(BarrierRole):
        assert parse_barrier_role(token) == token
    for token in get_args(StateObligationPlane):
        assert parse_state_obligation_plane(token) == token
    with pytest.raises(ModelingError, match="invalid_cache_store_kind"):
        parse_cache_store_kind("legacy_bag_value")
    with pytest.raises(ModelingError, match="invalid_barrier_role"):
        parse_barrier_role("legacy_bag_value")

    def _node(kind: str, attrs: LogicalOpAttributes) -> LogicalOpNode:
        return LogicalOpNode("n", kind, 0, "decode", (), (), (), (), "body", logical_attrs=attrs)

    assert logical_state_planes(_node("barrier", LogicalOpAttributes(barrier_role=Slot.of("kv_cache_ready")))) == ("kv_k", "kv_v")
    assert logical_state_planes(_node("cache_store", LogicalOpAttributes(cache_kind=Slot.of("gqa"), cache_store_kind=Slot.of("gqa_kv")))) == ("kv_k", "kv_v")
    assert logical_state_planes(_node("cache_store", LogicalOpAttributes(cache_kind=Slot.of("gqa"), cache_store_kind=Slot.of("gqa_key")))) == ("kv_k",)
    assert logical_state_planes(_node("cache_store", LogicalOpAttributes(cache_kind=Slot.of("gqa"), cache_store_kind=Slot.of("gqa_value")))) == ("kv_v",)
    assert logical_state_planes(_node("cache_store", LogicalOpAttributes(cache_store_kind=Slot.of("keypool_dual")))) == ("dsa_index", "conv")
    assert logical_state_planes(_node("kv_cache_write", LogicalOpAttributes(cache_store_kind=Slot.of("qsa_index_dual")))) == ("dsa_index", "conv")
    assert logical_state_planes(_node("indexer_quant_cache", LogicalOpAttributes(cache_store_kind=Slot.of("region_summary_dual")))) == ("dsa_index", "conv")
    assert logical_state_planes(_node("elementwise", LogicalOpAttributes(state_obligation_planes=("conv",)))) == ("conv",)
    assert logical_state_planes(_node("elementwise", LogicalOpAttributes(native_kind=Slot.of(SymbolName("aclnnCompressor"))))) == ("conv",)
    assert logical_state_planes(_node("elementwise", LogicalOpAttributes(
        abi=Slot.of(LogicalAbiDeclaration(kernel_width=Slot.of(4), state_history_slots=Slot.of(3))),
    ))) == ("conv",)
    from mindie_agent.sim.ir.op_contracts import KvPortGeometry
    assert logical_state_planes(LogicalOpNode(
        "kv_k_port", "cache_store", 0, "decode", (), (), (), (), "cache_store",
        logical_attrs=LogicalOpAttributes(cache_kind=Slot.of("gqa"), kv_plane_count=Slot.of(1)),
        ports=OpPortContract(kv_ports=(KvPortGeometry(PortName("key"), 4, 128, DTypeCode.BF16),)),
    )) == ("kv_k",)
    assert logical_state_planes(LogicalOpNode(
        "kv_v_port", "cache_store", 0, "decode", (), (), (), (), "cache_store",
        logical_attrs=LogicalOpAttributes(cache_kind=Slot.of("gqa"), kv_plane_count=Slot.of(1)),
        ports=OpPortContract(kv_ports=(KvPortGeometry(PortName("value"), 4, 128, DTypeCode.BF16),)),
    )) == ("kv_v",)

    carry_node = _node(
        "view",
        LogicalOpAttributes(
            cache_kind=Slot.of("index_store"),
            cache_store_kind=Slot.of(DSA_INDEX_CARRY),
            abi=Slot.of(LogicalAbiDeclaration(valid_store_rows=Slot.of(0))),
        ),
    )
    assert is_dsa_index_carry(carry_node) is True
    assert logical_state_planes(carry_node) == ("dsa_index",)

    # Non-zero valid_store_rows or absent cache_store_kind must NOT be treated as dsa_index_carry.
    non_carry_rows = replace(
        carry_node,
        logical_attrs=replace(carry_node.logical_attrs, abi=Slot.of(LogicalAbiDeclaration(valid_store_rows=Slot.of(1)))),
    )
    non_carry_unset = replace(
        carry_node,
        logical_attrs=replace(carry_node.logical_attrs, cache_store_kind=Slot()),
    )
    assert is_dsa_index_carry(non_carry_rows) is False
    assert is_dsa_index_carry(non_carry_unset) is False
    assert logical_state_planes(non_carry_unset) == ()

    # Real admit_logical_graph admission with split gqa_key/gqa_value + kv_cache_ready barrier and dsa_index_carry!
    k_store = LogicalOpNode(
        "l0.cache_key", "cache_store", 0, "decode", (), (), (), (), "cache_store",
        logical_attrs=LogicalOpAttributes(cache_kind=Slot.of("gqa"), cache_store_kind=Slot.of("gqa_key")),
    )
    v_store = LogicalOpNode(
        "l0.cache_value", "cache_store", 0, "decode", (), (), (), (), "cache_store",
        logical_attrs=LogicalOpAttributes(cache_kind=Slot.of("gqa"), cache_store_kind=Slot.of("gqa_value")),
    )
    ready = LogicalOpNode(
        "l0.kv_cache_ready", "barrier", 0, "decode", (), (), (), ("l0.cache_key", "l0.cache_value"), "barrier",
        logical_attrs=LogicalOpAttributes(barrier_role=Slot.of("kv_cache_ready")),
    )
    carry_binding = DirectedInputBinding(
        0, 0, Slot.of(0), Slot.of(0), "cache", PortName("dsa_index"), "state_plane",
        NodeId("target.replica0.layer0.dsa_index"), "dsa_index", 0,
        BitAffineIndexMap((16,), 0, (8,), 8),
    )
    carry_live = replace(
        carry_node, op_id="l0.index_store",
        source_bindings=(LogicalSourceBinding(carry_binding, consumer_op_id="l0.index_store"),),
    )
    effects: tuple[tuple[tuple[int, str], int, StateObligationPlane, int, int, int, int], ...] = (
        ((0, "l0.kv_cache_ready"), 0, "kv_k", 128, 32, 0, 1),
        ((0, "l0.kv_cache_ready"), 0, "kv_v", 128, 32, 0, 1),
        ((0, "l0.index_store"), 0, "dsa_index", 64, 0, 0, 1),
    )
    transitions = tuple(StateTransitionObligation(r, lyr, plane, res, w, v0, v1) for (r, _), lyr, plane, res, w, v0, v1 in effects)
    graph = _model_graph((k_store, v_store, ready, carry_live), state_effects=effects)
    ledger = replace(
        derive_source_obligation_ledger("closed-enum-state", StepBoundary("decode", 1, 16, 1, "model"), ()),
        input_bindings=(carry_binding,),
        state_transitions=transitions,
    )
    verified = admit_logical_graph(graph, ledger)
    assert verified.graph is graph


def test_incremental_emission_preserves_wiring_without_replaying_the_prefix() -> None:
    builder = LogicalGraphBuilder(prefix="stage", role="decode")
    source = builder.input("activation", (8, 128), DTypeCode.BF16, producer=NodeId("embedding"))
    normalized = builder.norm(source, name="entry").normed
    prefix = builder.emit_logical_nodes()
    builder.matmul(normalized, name="gate", weight_shape=(32, 128), router=True)
    (gate,) = builder.emit_logical_nodes(start=len(prefix))
    assert gate.input_producers == ((0, "stage.entry", "output"),)
    assert builder.emit_logical_nodes() == (*prefix, gate)
    assert builder.emit_logical_nodes(start=2) == ()
    for invalid in (-1, 3):
        with pytest.raises(ModelingError, match="ssa_invalid_emit_offset"):
            builder.emit_logical_nodes(start=invalid)


@pytest.mark.parametrize("prefix", ("opaque", "draft0.s0.l0"))
def test_router_contract_does_not_need_a_downstream_consumer_or_name(prefix: str) -> None:
    """Each producer knows its role even before routing and gating are emitted."""
    builder = LogicalGraphBuilder(prefix=prefix, role="draft")
    source = builder.input("hidden", (8, 128), DTypeCode.BF16, producer=NodeId("n0"))
    for name, router in (("proj_x", True), ("proj_topk", True), ("other.router", False)):
        builder.matmul(source, name=name, weight_shape=(32, 128), router=router)
    first, second, plain = builder.emit_logical_nodes()
    for node in (first, second):
        assert node.semantic_kind == "router"
        assert node.logical_attrs.linear_role.value.value == "moe.router"
        assert node.input_producers == ((0, "n0", "output"),)
        assert node.logical_outputs[0].shape == (8, 32)
    assert plain.semantic_kind == "gemm"
    assert not plain.logical_attrs.linear_role.present
