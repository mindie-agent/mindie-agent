# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Targeted zero-mock B4 tests for directed KV bindings, 4-layer lowering, and leaf dedup."""

from __future__ import annotations

from dataclasses import replace

import mindie_agent.sim as sim
import pytest
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.frontend import admit_and_compile_step
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.lowering.specs_matrix_attn import attention_spec
from mindie_agent.sim.ir import ResolvedAbiCapability
from mindie_agent.sim.ir.bindings import (
    CacheDtypeBinding,
    DTypeCode,
    ModelingError,
    PortName,
    StoragePoolId,
)
from mindie_agent.sim.ir.conservation import (
    admit_logical_graph,
    derive_directed_port_edges,
    project_kv_paged_params,
    reconcile_attention_node_geometries,
)
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_specs import (
    GBSA_GQA_IMPLEMENTATION,
    AttentionKernelSpec,
    MlaParams,
    PagedAttentionParams,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalTensorLayout
from mindie_agent.sim.ir.tensor_geometry import paged_kv_four_layer_geometry
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.attention.leaf import (
    ATTENTION_LEAF_DESCRIPTOR,
    GBSA_ABI,
)
from mindie_agent.sim.prediction.operators.mla.leaf import MlaPhysics

pytestmark = pytest.mark.tier0

_A5_SKU = "Ascend950DT_9582"


def _port(name: str, shape: tuple[int, ...], dtype: DTypeCode) -> TensorPortContract:
    size = 4 if dtype in {DTypeCode.FP32, DTypeCode.INT32} else 2
    for dim in shape:
        size *= dim
    return TensorPortContract(name, "ND", dtype, shape, shape, size, size)


def _layout(p: TensorPortContract) -> PhysicalTensorLayout:
    return PhysicalTensorLayout(
        p.port_name,
        p.logical_shape,
        p.physical_shape,
        p.storage_format,
        p.dtype,
        p.payload_bytes,
        p.physical_bytes,
    )


def _replace_rank0_node(graph: sim.LogicalModelGraph, op_id: str, new_node: sim.LogicalOpNode) -> sim.LogicalModelGraph:
    updated_ranks = []
    for rank, nodes in graph.nodes_by_rank:
        if rank == 0:
            nodes = tuple(new_node if node.op_id == op_id else node for node in nodes)
        updated_ranks.append((rank, nodes))
    return replace(graph, nodes_by_rank=tuple(updated_ranks))


def _gbsa_op_with_selection(
    *,
    selection_lists: tuple[tuple[int, ...], ...],
    selection_identities: tuple[tuple[str, int, int], ...] = (),
    selection_is_estimated: bool = False,
    q_tokens: int | None = None,
) -> PhysicalKernelOp:
    page_size = 128
    batch = 1
    q_tok = len(selection_lists) if q_tokens is None else q_tokens
    kv_len = 256
    num_q_heads = 16
    num_kv_heads = 2
    head_dim = 128
    paged = PagedAttentionParams(
        page_size=page_size,
        selected_tokens=Slot.of(256),
        block_table=((0, 1),),
        selection_lists=selection_lists,
        selection_identities=selection_identities,
        selection_is_estimated=selection_is_estimated,
    )
    spec = AttentionKernelSpec(
        variant="gqa_decode",
        phase="decode",
        batch_size=batch,
        query_tokens=q_tok,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        v_head_dim=head_dim,
        sequences=((q_tok, kv_len),),
        kv_layout="PA_BBND",
        paged=Slot.of(paged),
    )
    abi = ResolvedAbiCapability(
        GBSA_GQA_IMPLEMENTATION,
        cann_symbols.BlockSparseAttention,
        True,
        EMPTY_SLOT,
        "aclnn",
        "caller",
        EMPTY_SLOT,
        abi_id=GBSA_ABI,
    )
    inputs = (
        _port("query", (q_tok, num_q_heads, head_dim), DTypeCode.BF16),
        _port("sparse_block_idx", (num_kv_heads, q_tok, 2), DTypeCode.INT32),
    )
    outputs = (_port("output", (q_tok, num_q_heads, head_dim), DTypeCode.BF16),)
    return PhysicalKernelOp(
        (0, 0, 0, "gbsa"),
        ("gbsa",),
        "attention",
        abi,
        tuple(_layout(p) for p in inputs),
        tuple(_layout(p) for p in outputs),
        spec,
        0,
        EMPTY_SLOT,
        0,
        "eager",
        (),
        (),
        input_ports=inputs,
        output_ports=outputs,
    )


def test_b4_directed_kv_role_and_edge_variants_rejected_at_admission() -> None:
    """Directed KV edges reject K/V plane swaps even when logical_inputs/input_producers are partial."""
    spec = sim.SimulationSpec(
        model="qwen3-8b",
        hardware=sim.HardwareTarget(sku=_A5_SKU, num_devices=1),
        parallel=sim.ParallelSpec(tp=1, dp=1),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="bf16"),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=4096, max_num_seqs=16),
        expert=sim.ExpertOverrides(layers=1),
        admission_tier="structural_probe",
    )
    step = sim.resolve_step(sim.resolve_scenario(spec), sim.DecodeRequest(bs=1, ctx=257))
    vp = admit_and_compile_step(step).verified_program
    r0_map = {n.op_id: n for n in vp.graph.nodes_by_rank[0][1]}
    store = r0_map["s0.l0.kv_cache_store"]
    attn = r0_map["s0.l0.attn"]

    # Control: clean graph with derived port edges passes admission.
    admitted = admit_logical_graph(vp.graph, vp.ledger, port_edges=derive_directed_port_edges(vp.graph))
    assert admitted.witness_sha256 == vp.witness_sha256

    # Mutation 1: swap producer refs in kv_cache_store.input_producers (K <-> V) while keeping tensor_inputs/specs.
    swapped_ip = ((0, store.input_producers[1][1], store.input_producers[1][2]), (1, store.input_producers[0][1], store.input_producers[0][2]))
    g1 = _replace_rank0_node(vp.graph, store.op_id, replace(store, input_producers=swapped_ip))
    with pytest.raises(ModelingError):
        admit_logical_graph(g1, vp.ledger, port_edges=derive_directed_port_edges(g1))

    # Mutation 2: swap consumer slot roles in tensor_inputs (same bit_offset=0) while keeping producers aligned.
    ti = store.ports.tensor_inputs
    swapped_ti_roles = (replace(ti[0], port=PortName("value")), replace(ti[1], port=PortName("key")))
    g2 = _replace_rank0_node(vp.graph, store.op_id, replace(store, ports=replace(store.ports, tensor_inputs=swapped_ti_roles)))
    with pytest.raises(ModelingError):
        admit_logical_graph(g2, vp.ledger, port_edges=derive_directed_port_edges(g2))

    # Mutation 3: strip positional input_producers while typed/data_deps exist.
    g3 = _replace_rank0_node(vp.graph, attn.op_id, replace(attn, input_producers=()))
    with pytest.raises(ModelingError, match="missing_positional_input_producers"):
        admit_logical_graph(g3, vp.ledger, port_edges=derive_directed_port_edges(g3))


def test_b4_four_layer_lowering_projection_and_estimate_semantics() -> None:
    """Lowering deterministically reconciles port geometries and distinguishes exact vs estimated selection."""
    spec = sim.SimulationSpec(
        model="qwen3-8b",
        hardware=sim.HardwareTarget(sku=_A5_SKU, num_devices=1),
        parallel=sim.ParallelSpec(tp=1, dp=1),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="bf16"),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=4096, max_num_seqs=16),
        expert=sim.ExpertOverrides(layers=1),
        admission_tier="structural_probe",
    )
    step = sim.resolve_step(sim.resolve_scenario(spec), sim.DecodeRequest(bs=1, ctx=257))
    comp = admit_and_compile_step(step)
    vp = comp.verified_program
    attn = next(n for n in vp.graph.nodes_by_rank[0][1] if n.op_id == "s0.l0.attn")

    # Count-only footprint marks selection_is_estimated=True and preserves no exact reuse lists.
    est_paged = project_kv_paged_params(attn)
    assert est_paged.present
    assert est_paged.value.selection_is_estimated is True
    assert est_paged.value.selection_lists == ()

    # Explicit ordered selection_lists + identities project exact non-estimated PagedAttentionParams.
    k_pg = next(pg for pg in attn.port_geometries if pg.port.value == "kv_cache_k")
    v_pg = next(pg for pg in attn.port_geometries if pg.port.value == "kv_cache_v")
    exact_fp = replace(
        k_pg.geometry.step_access_footprint,
        selection_lists=((0, 1, 2),),
        selection_identities=(("pool_k", 11, 0),),
        selection_is_estimated=False,
    )
    exact_attn = replace(
        attn,
        port_geometries=(replace(k_pg, geometry=replace(k_pg.geometry, step_access_footprint=exact_fp)), v_pg),
    )
    exact_paged = project_kv_paged_params(exact_attn)
    assert exact_paged.present
    assert exact_paged.value.selection_is_estimated is False
    assert exact_paged.value.selection_lists == ((0, 1, 2),)
    assert exact_paged.value.selection_identities == (("pool_k", 11, 0),)

    # Conflicting footprint (258 -> 17) must fail during single-source lowering reconciliation.
    bad_geo = paged_kv_four_layer_geometry(
        seq_lens=(17,),
        num_blocks=k_pg.geometry.allocated_storage.num_blocks.value_or(32),
        block_size=128,
        kv_heads=k_pg.geometry.logical.dims[1],
        head_dim=k_pg.geometry.logical.dims[2],
        dtype=k_pg.geometry.logical.dtype,
        access_mode="read",
        pool_id=k_pg.geometry.allocated_storage.pool_id,
    )
    bad_attn = replace(attn, port_geometries=(replace(k_pg, geometry=bad_geo), v_pg))
    with pytest.raises(ModelingError, match="conflicting_kv_port_footprint_sequences"):
        reconcile_attention_node_geometries(bad_attn, require_kv_ports=True)

    # Deleting required KV port_geometries fails lowering instead of silently falling back to contract.
    no_pg_attn = replace(attn, port_geometries=())
    cache_binding = CacheDtypeBinding(
        main_kv_dtype=DTypeCode.BF16,
        prefill_kv_handoff_dtype=EMPTY_SLOT,
        index_cache_dtype=EMPTY_SLOT,
        mamba_ssm_state_dtype=DTypeCode.BF16,
        mamba_conv_state_dtype=DTypeCode.BF16,
        gdn_prefill_checkpoint_enabled=False,
        kv_layout="PA_BNBD",
        fa_quant_mode="none",
    )
    with pytest.raises(ModelingError, match="missing_required_kv_port_geometries"):
        attention_spec(
            no_pg_attn,
            cache_binding,
            vp.graph.parallel,
            EMPTY_SLOT,
            "gqa",
            EMPTY_SLOT,
            "fused_infer_attention_score",
        )

    # Contradictory PagedAttentionParams guards in leaf_specs.
    with pytest.raises(ValueError, match="selection_identities_length_mismatch"):
        PagedAttentionParams(page_size=128, selection_lists=((0, 1),), selection_identities=(("a", 0, 0), ("b", 1, 0)))
    with pytest.raises(ValueError, match="paged_explicit_selection_lists_cannot_be_estimated"):
        PagedAttentionParams(page_size=128, selection_lists=((0, 1),), selection_is_estimated=True)


def test_b4_leaf_gbsa_identity_dedup_and_mla_query_guards() -> None:
    """GBSA deduplicates only within identical (pool_id, seq_id, shared_block_id, offset), never across pools."""
    hw_a5 = resolve_hardware_env(_A5_SKU)
    shared_same_pool = ATTENTION_LEAF_DESCRIPTOR.kernel.build_program(
        _gbsa_op_with_selection(
            selection_lists=((0, 1), (0, 1)),
            selection_identities=(("pool_a", 1, 0), ("pool_a", 1, 0)),
        ),
        hw_a5,
    )
    disjoint_same_pool = ATTENTION_LEAF_DESCRIPTOR.kernel.build_program(
        _gbsa_op_with_selection(
            selection_lists=((0, 1), (2, 3)),
            selection_identities=(("pool_a", 1, 0), ("pool_a", 1, 0)),
        ),
        hw_a5,
    )
    cross_pool_same_offsets = ATTENTION_LEAF_DESCRIPTOR.kernel.build_program(
        _gbsa_op_with_selection(
            selection_lists=((0, 1), (0, 1)),
            selection_identities=(("pool_a", 1, 0), ("pool_b", 1, 0)),
        ),
        hw_a5,
    )
    assert shared_same_pool.total_work.hbm_read_bytes < disjoint_same_pool.total_work.hbm_read_bytes
    assert cross_pool_same_offsets.total_work.hbm_read_bytes == disjoint_same_pool.total_work.hbm_read_bytes

    # Estimated selection never silently deduplicates across queries via empty lists.
    est_prog = ATTENTION_LEAF_DESCRIPTOR.kernel.build_program(
        _gbsa_op_with_selection(selection_lists=(), selection_is_estimated=True, q_tokens=2),
        hw_a5,
    )
    assert est_prog.total_work.hbm_read_bytes >= shared_same_pool.total_work.hbm_read_bytes

    # AttentionKernelSpec & MLA query_tokens mismatch guards stay enforced end-to-end.
    with pytest.raises(ValueError, match="attention_local_query_tokens_mismatch"):
        AttentionKernelSpec(
            variant="mla_decode",
            phase="decode",
            batch_size=1,
            query_tokens=4,
            num_q_heads=16,
            num_kv_heads=1,
            head_dim=576,
            v_head_dim=512,
            sequences=((1, 64),),
            kv_layout="ND",
            mla=Slot.of(MlaParams(kv_lora_rank=512, q_lora_rank=1536, qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=512)),
        )
    mla_spec = AttentionKernelSpec(
        variant="mla_decode",
        phase="decode",
        batch_size=1,
        query_tokens=1,
        num_q_heads=16,
        num_kv_heads=1,
        head_dim=576,
        v_head_dim=512,
        sequences=((1, 64),),
        kv_layout="ND",
        mla=Slot.of(MlaParams(kv_lora_rank=512, q_lora_rank=1536, qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=512)),
    )
    mla_abi = ResolvedAbiCapability("mla_decode", cann_symbols.FusedInferAttentionScore, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT)
    mla_op = PhysicalKernelOp((0, 0, 0, "mla"), ("mla",), "attention", mla_abi, (), (), mla_spec, 0, EMPTY_SLOT, 0, "eager", (), ())
    mla_prog = MlaPhysics().build_program(mla_op, hw_a5)
    assert mla_prog.total_work.hbm_read_bytes > 0

    # Four-layer helper sets selection_is_estimated=True when selection_lists are omitted.
    fp_ok = paged_kv_four_layer_geometry(
        seq_lens=(16,),
        num_blocks=64,
        block_size=128,
        kv_heads=2,
        head_dim=128,
        dtype=DTypeCode.BF16,
        access_mode="read",
        pool_id=Slot.of(StoragePoolId("kv_k")),
    )
    assert fp_ok.step_access_footprint.selection_is_estimated is True
    assert fp_ok.step_access_footprint.selection_lists == ()
