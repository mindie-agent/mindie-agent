# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock unit and counterexample tests for Wave 0 SSA core v2 capabilities."""
from __future__ import annotations

import ast
import inspect
from dataclasses import replace

import pytest
from mindie_agent.sim.ir.bindings import (
    BufferName,
    CacheDtypeBinding,
    DTypeCode,
    ModelingError,
    NodeId,
    PortName,
    RegionId,
    ResolvedCheckpointQuant,
    canonical_sha256,
)
from mindie_agent.sim.ir.conservation import (
    PublishedExitObligation,
    SourceObligationLedger,
    StateTransitionObligation,
    StepBoundary,
    SyntheticMicroGraphBoundary,
    admit_logical_graph,
    verify_state_and_event_invariants,
)
from mindie_agent.sim.ir.logical_graph import (
    CaptureIntentSpec,
    CrossStreamEventSpec,
    EventId,
    LogicalModelGraph,
    LogicalOpNode,
    LogicalStateEffect,
    ParallelTopology,
    PortFourLayerGeometry,
    SpeculativeContract,
    StateAliasSpec,
    StateHandleId,
    StateTransactionOp,
    StateVersionRef,
    StreamId,
    TensorSpec,
    TransactionId,
)
from mindie_agent.sim.ir.provenance import EMPTY_PROVENANCE, OpaqueProvenance
from mindie_agent.sim.ir.tensor_geometry import (
    AbiPhysicalViewGeom,
    AllocatedStorageGeom,
    ExplicitPaddingPlan,
    FourLayerTensorGeometry,
    LogicalTensorGeom,
    StepAccessFootprint,
    derive_divisible_padding,
    paged_kv_four_layer_geometry,
    rotary_sincos_four_layer_geometry,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction import ssa_builder as ssa_builder_mod
from mindie_agent.sim.prediction.ssa_builder import (
    CollectiveParams,
    CompressedCachePlaneSpec,
    DynamicQuantParams,
    LogicalGraphBuilder,
    infer_outputs,
)


def _default_checkpoint_quant() -> ResolvedCheckpointQuant:
    cache = CacheDtypeBinding(DTypeCode.BF16, EMPTY_SLOT, EMPTY_SLOT, "", "", False, "ND", "none")
    return ResolvedCheckpointQuant("ssa_core_v2_test", EMPTY_SLOT, (), cache)


def _make_typed_graph(
    nodes: tuple[LogicalOpNode, ...],
    *,
    state_effects: tuple[LogicalStateEffect, ...] = (),
    published_outputs: tuple[tuple[tuple[int, str], str, str, str, tuple[int, ...]], ...] = (),
) -> LogicalModelGraph:
    """Build a minimal LogicalModelGraph with zero mocks."""
    return LogicalModelGraph(
        model_id="ssa_core_v2_test",
        checkpoint_quant=_default_checkpoint_quant(),
        parallel=ParallelTopology(1, 1, 1, 1, False),
        phase="decode",
        role="colocated",
        batch_size=2,
        prompt_tokens=64,
        context_tokens=192,
        speculative=SpeculativeContract("none", 0, 0.0),
        nodes_by_rank=((0, nodes),),
        state_effects=state_effects,
        published_outputs=published_outputs,
    )


@pytest.mark.tier0
def test_four_layer_geometry_4d_sincos_and_4d_paged_kv_cache() -> None:
    builder = LogicalGraphBuilder(prefix="l0", layer_idx=0, role="decode", stage=0, requests=("r0", "r1"))
    pos = builder.input("positions", (4,), DTypeCode.INT32)
    cos_val, sin_val = builder.rotary(
        pos, mode="sincos_table", rope_dim=64,
        cos_dtype=Slot.of(DTypeCode.FP32), sin_dtype=Slot.of(DTypeCode.FP32), name="rope_tables",
    )
    assert cos_val.layout.shape == (4, 64) and cos_val.dtype is DTypeCode.FP32
    assert sin_val.layout.shape == (4, 64) and sin_val.dtype is DTypeCode.FP32

    # 4D sin/cos with resident max_positions pool vs 4D CANN ABI view (T, 1, 1, D_rope)
    sincos_4d = rotary_sincos_four_layer_geometry(
        tokens=4, rope_dim=64, dtype=DTypeCode.BF16, max_positions=Slot.of(8192),
        pool_id=Slot.of(BufferName("rope_cos_table")),
    )
    assert sincos_4d.logical.dims == (4, 64)
    assert sincos_4d.allocated_storage.pool_dims == (8192, 64)
    assert sincos_4d.abi_physical_view.view_dims == (4, 1, 1, 64)
    assert sincos_4d.step_access_footprint.accessed_dims == (4, 64)
    assert sincos_4d.step_access_footprint.active_tokens == 4

    # 4D paged kv_cache: allocated_storage and abi_physical_view stay fixed at full pool,
    # while step_access_footprint scales strictly linearly with seq_lens!
    kv_step_small = paged_kv_four_layer_geometry(
        seq_lens=(64, 128), num_blocks=4096, block_size=128, kv_heads=1, head_dim=576,
        dtype=DTypeCode.BF16, pool_id=Slot.of(BufferName("l0.mla_kv_pool")),
    )
    kv_step_double = paged_kv_four_layer_geometry(
        seq_lens=(128, 256), num_blocks=4096, block_size=128, kv_heads=1, head_dim=576,
        dtype=DTypeCode.BF16, pool_id=Slot.of(BufferName("l0.mla_kv_pool")),
    )
    assert kv_step_small.allocated_storage.pool_dims == (4096, 128, 1, 576)
    assert kv_step_double.allocated_storage.pool_dims == (4096, 128, 1, 576)
    assert kv_step_small.abi_physical_view.view_dims == (4096, 128, 1, 576)
    assert kv_step_small.abi_physical_view.aliases_full_pool is True
    assert kv_step_small.step_access_footprint.active_tokens == 192
    assert kv_step_double.step_access_footprint.active_tokens == 384
    assert kv_step_small.step_access_footprint.active_blocks == Slot.of(2)
    assert kv_step_double.step_access_footprint.active_blocks == Slot.of(3)
    assert kv_step_double.step_access_footprint.accessed_elements == 2 * kv_step_small.step_access_footprint.accessed_elements
    assert kv_step_double.step_access_footprint.accessed_elements < kv_step_double.allocated_storage.allocated_elements
    # Strictly zero pre-baked cost scalars (AG024)
    for forbidden in ("hbm_bytes", "mte2_bytes", "mte3_bytes", "flops", "vector_ops"):
        assert not hasattr(kv_step_small.step_access_footprint, forbidden)

    q = builder.input("q", (4, 16, 576), DTypeCode.BF16)
    k = builder.input("k", (192, 1, 576), DTypeCode.BF16)
    v = builder.input("v", (192, 1, 512), DTypeCode.BF16)
    out_small = builder.attention(
        q, k, v, kind="paged_mla", v_head_dim=512,
        port_geometries=(
            PortFourLayerGeometry(PortName("k"), "input", kv_step_small),
            PortFourLayerGeometry(PortName("cos"), "input", sincos_4d),
        ),
        name="mla_small",
    )
    out_double = builder.attention(
        q, k, v, kind="paged_mla", v_head_dim=512,
        port_geometries=(PortFourLayerGeometry(PortName("k"), "input", kv_step_double),),
        name="mla_double",
    )
    assert out_small.layout.shape == (4, 16, 512)
    assert out_double.layout.shape == (4, 16, 512)

    nodes = {node.op_id: node for node in builder.emit_logical_nodes()}
    rope_node = nodes["l0.rope_tables"]
    assert len(rope_node.port_geometries) == 2
    assert rope_node.port_geometries[0].geometry.abi_physical_view.view_dims == (4, 1, 1, 64)
    assert rope_node.port_geometries[1].geometry.abi_physical_view.view_dims == (4, 1, 1, 64)
    mla_small_node = nodes["l0.mla_small"]
    mla_double_node = nodes["l0.mla_double"]
    assert mla_small_node.port_geometries[0].geometry == kv_step_small
    assert canonical_sha256(mla_small_node) != canonical_sha256(mla_double_node)

    # Counterexamples: full-pool alias cannot claim dense_contiguous full-pool footprint
    with pytest.raises(ModelingError, match="four_layer_full_pool_alias_forbids_dense_full_pool_footprint"):
        FourLayerTensorGeometry(
            logical=LogicalTensorGeom((128, 1, 576), DTypeCode.BF16),
            allocated_storage=AllocatedStorageGeom((64, 128, 1, 576), DTypeCode.BF16, storage_scope="resident_pool"),
            abi_physical_view=AbiPhysicalViewGeom((64, 128, 1, 576), DTypeCode.BF16, aliases_full_pool=True),
            step_access_footprint=StepAccessFootprint((64, 128, 1, 576), DTypeCode.BF16, "read", "dense_contiguous"),
        )
    with pytest.raises(ModelingError, match="four_layer_active_blocks_exceed_pool"):
        paged_kv_four_layer_geometry(
            seq_lens=(512,), num_blocks=2, block_size=128, kv_heads=1, head_dim=64, dtype=DTypeCode.BF16,
        )


@pytest.mark.tier0
def test_zero_output_nodes_and_heterogeneous_multi_outputs() -> None:
    builder = LogicalGraphBuilder(prefix="l0", layer_idx=0, role="decode", stage=0)
    kv_state = StateHandleId("l0.kv_k")
    builder.declare_state(kv_state, "kv_k", initial_version=0, native_layer_id=Slot.of(0))

    # Zero-output nodes: pure state writeback, inplace fill, sync barrier
    k_new = builder.input("k_new", (4, 8, 128), DTypeCode.BF16)
    slot_map = builder.input("slot_mapping", (4,), DTypeCode.INT32)
    wb_id = builder.state_writeback(
        ((PortName("key"), k_new), (PortName("slot_mapping"), slot_map)),
        state_id=kv_state,
        alias_kind="paged_slot_scatter",
        cache_kind=Slot.of("gqa"),
        backing_pool_id=Slot.of(BufferName("l0.kv_k_pool")),
        indexed_by_port=Slot.of(PortName("slot_mapping")),
        name="kv_scatter_writeback",
    )
    fill_id = builder.inplace_fill((4, 128), DTypeCode.BF16, control_deps=(wb_id,), name="scratch_zero_fill")
    bar_id = builder.sync_barrier(barrier_role="kv_cache_ready", control_deps=(fill_id,), name="kv_ready_barrier")

    # Heterogeneous multi-output 1: Attention main output (BF16) + LSE (FP32)
    q = builder.input("q", (4, 32, 128), DTypeCode.BF16)
    k = builder.input("k", (128, 8, 128), DTypeCode.BF16)
    v = builder.input("v", (128, 8, 128), DTypeCode.BF16)
    attn_out, lse_out = builder.attention(
        q, k, v, kind="attention", return_lse=True, lse_dtype=DTypeCode.FP32,
        control_deps=(bar_id,), name="gqa_attn",
    )
    assert attn_out.dtype is DTypeCode.BF16 and attn_out.layout.shape == (4, 32, 128)
    assert lse_out.dtype is DTypeCode.FP32 and lse_out.layout.shape == (4, 32)

    # Heterogeneous multi-output 2: TurboQuant multi-plane compressed cache + scale
    tq_planes = (
        CompressedCachePlaneSpec(
            port=PortName("k_compressed"), dtype=DTypeCode.INT4, trailing_dims=(8, 64),
            scale_port=Slot.of(PortName("k_scale")), scale_dtype=Slot.of(DTypeCode.FP16), scale_group_size=32,
        ),
        CompressedCachePlaneSpec(
            port=PortName("v_compressed"), dtype=DTypeCode.INT4, trailing_dims=(8, 64),
            scale_port=Slot.of(PortName("v_scale")), scale_dtype=Slot.of(DTypeCode.FP16), scale_group_size=32,
        ),
    )
    k_cmp, k_scl, v_cmp, v_scl = builder.cache_store_multi(
        k_new, kind="kv_compress", compressed_planes=tq_planes, kv_layout="TURBOQUANT_V4", name="turboquant_compress",
    )
    assert (k_cmp.dtype, k_cmp.layout.shape) == (DTypeCode.INT4, (4, 8, 64))
    assert (k_scl.dtype, k_scl.layout.shape) == (DTypeCode.FP16, (4, 8, 2))
    assert (v_cmp.dtype, v_cmp.layout.shape) == (DTypeCode.INT4, (4, 8, 64))
    assert (v_scl.dtype, v_scl.layout.shape) == (DTypeCode.FP16, (4, 8, 2))

    # Heterogeneous multi-output 3: Quant payload + scale + zero_point
    q_inferred = infer_outputs(
        (k_new,), DynamicQuantParams(DTypeCode.INT8, DTypeCode.FP32, group=64, return_zero_point=True),
    )
    assert tuple((o.port.value, o.dtype, o.shape) for o in q_inferred) == (
        ("payload", DTypeCode.INT8, (4, 8, 128)),
        ("activation_scales", DTypeCode.FP32, (4, 8, 2)),
        ("zero_point", DTypeCode.FP32, (4, 8, 2)),
    )

    # Heterogeneous multi-output 4: RoPE apply_qk with distinct GQA head counts (32 vs 8)
    q_rot, k_rot = builder.rotary(q, k_new, mode="apply_qk", name="rope_qk")
    assert q_rot.layout.shape == (4, 32, 128)
    assert k_rot.layout.shape == (4, 8, 128)

    emitted = {node.op_id: node for node in builder.emit_logical_nodes()}
    assert emitted["l0.kv_scatter_writeback"].logical_outputs == ()
    assert emitted["l0.kv_scatter_writeback"].ports.tensor_outputs == ()
    assert len(emitted["l0.kv_scatter_writeback"].state_aliases) == 1
    assert emitted["l0.scratch_zero_fill"].logical_outputs == ()
    assert emitted["l0.kv_ready_barrier"].logical_outputs == ()
    assert emitted["l0.kv_ready_barrier"].logical_attrs.barrier_role == Slot.of("kv_cache_ready")
    assert len(emitted["l0.gqa_attn"].logical_outputs) == 2
    assert len(emitted["l0.turboquant_compress"].logical_outputs) == 4
    assert len(emitted["l0.rope_qk"].logical_outputs) == 2


@pytest.mark.tier0
def test_state_versions_gdn_inplace_and_mtp_verify_rollback() -> None:
    builder = LogicalGraphBuilder(prefix="gdn", layer_idx=2, role="verify", stage=0)
    ssm_id = StateHandleId("l2.gdn_ssm")
    builder.declare_state(ssm_id, "ssm", initial_version=0, native_layer_id=Slot.of(2))

    # Normal committed in-place GDN update (v0 -> v1)
    x = builder.input("x", (4, 16, 128), DTypeCode.BF16)
    alias_0_1 = builder.advance_state_alias(
        ssm_id, alias_kind="recurrent_slot_update", backing_pool_id=Slot.of(BufferName("l2.gdn_pool")),
    )
    (y_base,) = builder.recurrent(x, kind="recurrent_scan", state_aliases=(alias_0_1,), name="gdn_step")
    assert builder.current_state(ssm_id).version == 1

    # MTP verify speculative transaction: begin(v1) -> speculative update(v1 -> v2) -> rollback(v2 -> v1)
    tx_fail = TransactionId("mtp_verify_reject_0")
    tx_beg = builder.begin_state_transaction(tx_fail, ssm_id, control_deps=(NodeId(y_base.producer),), name="tx_begin")
    spec_alias = builder.advance_state_alias(ssm_id, alias_kind="recurrent_slot_update")
    assert spec_alias.input_state.version == 1 and spec_alias.output_state.version == 2
    assert spec_alias.transaction_id == Slot.of(tx_fail)
    (y_spec,) = builder.recurrent(
        y_base, kind="recurrent_scan", state_aliases=(spec_alias,), control_deps=(tx_beg,), name="gdn_spec_verify",
    )
    tx_rb = builder.rollback_state_transaction(
        tx_fail, ssm_id, accepted_tokens=Slot.of(1), control_deps=(NodeId(y_spec.producer),), name="tx_rollback",
    )
    assert builder.current_state(ssm_id).version == 1

    # Post-rollback committed transaction: begin(v1) -> accepted update(v1 -> v2) -> commit(v2)
    tx_ok = TransactionId("mtp_verify_accept_1")
    tx_beg2 = builder.begin_state_transaction(tx_ok, ssm_id, control_deps=(tx_rb,), name="tx2_begin")
    ok_alias = builder.advance_state_alias(ssm_id, alias_kind="recurrent_slot_update")
    (y_ok,) = builder.recurrent(
        y_base, kind="recurrent_scan", state_aliases=(ok_alias,), control_deps=(tx_beg2,), name="gdn_accept_commit",
    )
    builder.commit_state_transaction(
        tx_ok, ssm_id, accepted_tokens=Slot.of(2), control_deps=(NodeId(y_ok.producer),), name="tx2_commit",
    )
    assert builder.current_state(ssm_id).version == 2

    nodes = builder.emit_logical_nodes()
    receipt = verify_state_and_event_invariants(_make_typed_graph(nodes))
    assert receipt.state_handles_verified == 1
    assert receipt.state_aliases_verified == 3
    assert receipt.transactions_rolled_back == 1
    assert receipt.transactions_committed == 1

    # Counterexample 1: unpaired rollback intercepted by conservation.py
    unpaired_rb_node = LogicalOpNode(
        "gdn.rogue_rollback", "state_publish", 2, "verify", (), (), (), (), "state_publish",
        state_transactions=(StateTransactionOp(TransactionId("rogue_tx"), "rollback", ssm_id, "ssm", 0, 0),),
    )
    with pytest.raises(ModelingError, match="unpaired_state_transaction_rollback"):
        verify_state_and_event_invariants(_make_typed_graph((unpaired_rb_node,)))

    # Counterexample 2: unclosed begin intercepted by conservation.py
    unclosed_beg_node = LogicalOpNode(
        "gdn.dangling_begin", "state_publish", 2, "verify", (), (), (), (), "state_publish",
        state_transactions=(StateTransactionOp(TransactionId("dangling_tx"), "begin", ssm_id, "ssm", 0, 0),),
    )
    with pytest.raises(ModelingError, match="unclosed_state_transaction"):
        verify_state_and_event_invariants(_make_typed_graph((unclosed_beg_node,)))

    # Counterexample 3: state version discontinuity (0->1 followed by 2->3 skipping v1)
    v0 = StateVersionRef(ssm_id, "ssm", 0)
    v1 = StateVersionRef(ssm_id, "ssm", 1)
    v2 = StateVersionRef(ssm_id, "ssm", 2)
    v3 = StateVersionRef(ssm_id, "ssm", 3)
    gap_n1 = LogicalOpNode(
        "gdn.u1", "recurrent_scan", 2, "decode", (), (), (), (), "recurrent",
        state_aliases=(StateAliasSpec(v0, v1, "recurrent_slot_update"),),
    )
    gap_n2 = LogicalOpNode(
        "gdn.u2", "recurrent_scan", 2, "decode", (), (), (), (), "recurrent",
        state_aliases=(StateAliasSpec(v2, v3, "recurrent_slot_update"),),
    )
    with pytest.raises(ModelingError, match="state_version_discontinuity"):
        verify_state_and_event_invariants(_make_typed_graph((gap_n1, gap_n2)))


@pytest.mark.tier0
def test_mso_dual_stream_events_and_conservation_counterexamples() -> None:
    builder = LogicalGraphBuilder(prefix="mso", layer_idx=4, role="decode", stage=0)
    main_s = StreamId("main_stream")
    shared_s = StreamId("shared_expert_stream")
    fork_evt = EventId("mso_fork_l4")
    join_evt = EventId("mso_join_l4")

    x = builder.input("hidden", (8, 4096), DTypeCode.BF16)
    norm_out = builder.norm(x, kind="rmsnorm", name="pre_moe_norm").normed
    # Assign main stream to fork record, routed MoE, and join wait
    rec_fork = builder.record_event(
        fork_evt, stream_id=main_s, peer_stream_id=Slot.of(shared_s),
        control_deps=(NodeId(norm_out.producer),), name="record_fork",
    )
    routed_out = builder.matmul(
        norm_out, weight_shape=(4096, 4096), control_deps=(rec_fork,),
        stream=main_s.value, name="routed_moe_branch",
    )

    # Shared expert stream waits for fork, runs concurrently, records join
    wait_fork = builder.wait_event(
        fork_evt, stream_id=shared_s, peer_stream_id=Slot.of(main_s), name="wait_fork",
    )
    shared_out = builder.matmul(
        norm_out, weight_shape=(4096, 4096), control_deps=(wait_fork,),
        stream=shared_s.value, name="shared_expert_mlp",
    )
    rec_join = builder.record_event(
        join_evt, stream_id=shared_s, peer_stream_id=Slot.of(main_s),
        control_deps=(NodeId(shared_out.producer),), name="record_join",
    )

    # Main stream waits for join before merging branches
    wait_join = builder.wait_event(
        join_evt, stream_id=main_s, peer_stream_id=Slot.of(shared_s),
        control_deps=(NodeId(routed_out.producer),), name="wait_join",
    )
    merged = builder.matmul(
        routed_out, weight_shape=(4096, 4096), control_deps=(wait_join,),
        stream=main_s.value, name="post_join_proj",
    )
    builder.add_control_dep(merged, shared_out)
    builder.mark_component_exit(merged)

    nodes = builder.emit_logical_nodes()
    by_id = {node.op_id: node for node in nodes}
    # Strict separation: events have zero fake tensors and zero data_deps
    for evt_name in ("mso.record_fork", "mso.wait_fork", "mso.record_join", "mso.wait_join"):
        ev_node = by_id[evt_name]
        assert ev_node.logical_inputs == () and ev_node.logical_outputs == ()
        assert ev_node.data_deps == ()
        assert len(ev_node.cross_stream_events) == 1
    # Same-stream control_deps stay distinct from SSA data_deps
    assert by_id["mso.shared_expert_mlp"].data_deps == ("mso.pre_moe_norm",)
    assert by_id["mso.shared_expert_mlp"].control_deps == ("mso.wait_fork",)
    assert by_id["mso.record_join"].control_deps == ("mso.shared_expert_mlp",)
    assert rec_join == NodeId("mso.record_join")

    graph = _make_typed_graph(
        nodes,
        published_outputs=(((0, "mso.post_join_proj"), "output", "replica0.exit", "output", (8, 4096)),),
    )
    receipt = verify_state_and_event_invariants(graph)
    assert receipt.cross_stream_event_pairs == 2

    # Full admission verifies liveness of cross-stream record_event -> wait_event without fake data tensors
    boundary = StepBoundary("decode", 8, 192, 2, "subgraph")
    exit_ob = PublishedExitObligation(NodeId("replica0.exit"), PortName("output"), DTypeCode.BF16, (8, 4096))
    ledger = SourceObligationLedger(
        "test_ckpt", boundary, (), "0" * 64,
        published_exits=(exit_ob,),
        formal_boundary=Slot.of(SyntheticMicroGraphBoundary(declared_exits=(exit_ob,))),
    )
    verified = admit_logical_graph(graph, ledger)
    assert verified.graph is graph

    # Counterexample 1: orphan wait_event without matching record_event intercepted by conservation.py
    orphan_wait = LogicalOpNode(
        "mso.orphan_wait", "event", 4, "decode", (), (), (), (), "event", stream=shared_s.value,
        cross_stream_events=(CrossStreamEventSpec(EventId("missing_evt"), "wait_event", shared_s, Slot.of(main_s)),),
    )
    with pytest.raises(ModelingError, match="orphan_wait_event"):
        verify_state_and_event_invariants(_make_typed_graph((orphan_wait,)))

    # Counterexample 2: cross-stream deadlock cycle intercepted by conservation.py
    e1, e2 = EventId("dl_e1"), EventId("dl_e2")
    dl_nodes = (
        LogicalOpNode("dl.s1_wait_e2", "event", 0, "decode", (), (), (), (), "event", stream=main_s.value,
                      cross_stream_events=(CrossStreamEventSpec(e2, "wait_event", main_s),)),
        LogicalOpNode("dl.s1_rec_e1", "event", 0, "decode", (), (), (), (), "event", stream=main_s.value,
                      cross_stream_events=(CrossStreamEventSpec(e1, "record_event", main_s),)),
        LogicalOpNode("dl.s2_wait_e1", "event", 0, "decode", (), (), (), (), "event", stream=shared_s.value,
                      cross_stream_events=(CrossStreamEventSpec(e1, "wait_event", shared_s),)),
        LogicalOpNode("dl.s2_rec_e2", "event", 0, "decode", (), (), (), (), "event", stream=shared_s.value,
                      cross_stream_events=(CrossStreamEventSpec(e2, "record_event", shared_s),)),
    )
    with pytest.raises(ModelingError, match="cross_stream_event_deadlock"):
        verify_state_and_event_invariants(_make_typed_graph(dl_nodes))

    # Counterexample 3: event disguised as fake data tensor intercepted by conservation.py
    fake_tensor = TensorSpec("fake_evt_token", (1,), DTypeCode.INT32, 4)
    disguised_evt = LogicalOpNode(
        "mso.fake_evt", "event", 4, "decode", (), (fake_tensor,), (), (), "event", stream=main_s.value,
        cross_stream_events=(CrossStreamEventSpec(fork_evt, "record_event", main_s),),
    )
    with pytest.raises(ModelingError, match="cross_stream_event_disguised_as_tensor"):
        verify_state_and_event_invariants(_make_typed_graph((disguised_evt,)))


@pytest.mark.tier0
def test_indivisible_reduce_scatter_and_sp_explicit_padding() -> None:
    builder = LogicalGraphBuilder(prefix="sp", layer_idx=0, role="prefill", stage=0)
    x = builder.input("hidden", (30, 4096), DTypeCode.BF16)

    # Default pad_policy="forbid" continues failing closed on indivisible token counts
    with pytest.raises(ModelingError, match="ssa_reduce_scatter_indivisible"):
        builder.collective(x, kind="reduce_scatter", axis="tp", group_size=4, dim=0, name="rs_forbid")

    # Explicit padding derives padded_extent=32, pad_after=2, local_padded_extent=8
    rs_out = builder.collective(
        x, kind="reduce_scatter", axis="tp", group_size=4, dim=0, pad_policy="explicit_pad", name="rs_padded",
    )
    assert rs_out.layout.shape == (8, 4096)

    # Follow with SP AllGather preserving valid_extent=30 vs padded_extent=32
    ag_out = builder.collective(
        rs_out, kind="allgather", axis="tp", group_size=4, dim=0, valid_extent=Slot.of(30), name="ag_padded",
    )
    assert ag_out.layout.shape == (32, 4096)

    nodes = {node.op_id: node for node in builder.emit_logical_nodes()}
    rs_plan = nodes["sp.rs_padded"].padding_plan.value
    assert rs_plan == ExplicitPaddingPlan(
        axis=0, valid_extent=30, padded_extent=32, pad_after=2, alignment=4, local_padded_extent=Slot.of(8),
    )
    assert rs_plan.has_padding is True
    ag_plan = nodes["sp.ag_padded"].padding_plan.value
    assert ag_plan.valid_extent == 30 and ag_plan.padded_extent == 32 and ag_plan.pad_after == 2

    # Mismatched explicit padding plan fails closed
    bad_plan = derive_divisible_padding(29, 4, axis=0)
    with pytest.raises(ModelingError, match="ssa_reduce_scatter_padding_plan_mismatch"):
        infer_outputs((x,), CollectiveParams("reduce_scatter", "tp", group_size=4, dim=0, padding_plan=Slot.of(bad_plan)))


@pytest.mark.tier0
def test_capture_intent_separated_from_post_abi_verification() -> None:
    builder = LogicalGraphBuilder(prefix="cap", layer_idx=0, role="decode", stage=0)
    x = builder.input("x", (8, 512), DTypeCode.BF16)
    outside = builder.matmul(x, weight_shape=(512, 512), name="outside_eager")
    with builder.capture_region(
        "aclgraph_piecewise", capture_region_id=Slot.of(RegionId("decode_block_0")), allow_fallback_eager=True,
    ) as intent:
        assert intent.verification_state == "unverified_frontend_intent"
        inside = builder.matmul(outside, weight_shape=(512, 512), name="inside_piecewise")
    after = builder.matmul(inside, weight_shape=(512, 512), name="after_region")
    assert after.layout.shape == (8, 512)

    nodes = {node.op_id: node for node in builder.emit_logical_nodes()}
    assert nodes["cap.outside_eager"].capture_intent == EMPTY_SLOT
    assert nodes["cap.outside_eager"].capture == EMPTY_SLOT
    in_node = nodes["cap.inside_piecewise"]
    assert in_node.capture_intent == Slot.of(CaptureIntentSpec(
        capture_mode="aclgraph_piecewise",
        capture_region_id=Slot.of(RegionId("decode_block_0")),
        allow_fallback_eager=True,
    ))
    # Final post-ABI PhysicalCaptureDeclaration remains unset by frontend capture_intent
    assert in_node.capture == EMPTY_SLOT
    assert nodes["cap.after_region"].capture_intent == EMPTY_SLOT


@pytest.mark.tier0
def test_provenance_purity_and_independent_obligation_boundary() -> None:
    # Builder must NEVER expose self-certification methods or import admission/ledger internals
    for forbidden_method in (
        "emit_cache_commit", "register_satisfied_obligation", "certify_obligations",
        "mark_obligation_satisfied", "admit", "self_admit",
    ):
        assert not hasattr(LogicalGraphBuilder, forbidden_method)
    tree = ast.parse(inspect.getsource(ssa_builder_mod))
    imported_names = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    assert imported_names.isdisjoint({"SourceObligationLedger", "admit_logical_graph", "derive_source_obligation_ledger"})

    builder = LogicalGraphBuilder(prefix="sec", layer_idx=0, role="decode", stage=0)
    kv_state = StateHandleId("l0.kv_k")
    builder.declare_state(kv_state, "kv_k", initial_version=0, native_layer_id=Slot.of(0))
    k_in = builder.input("k", (4, 8, 128), DTypeCode.BF16)
    builder.state_writeback(((PortName("key"), k_in),), state_id=kv_state, alias_kind="paged_slot_scatter", name="kv_write")
    (node,) = builder.emit_logical_nodes()

    # Provenance is strictly empty; diagnostic explanations never pollute LogicalOpNode.provenance
    assert node.provenance == EMPTY_PROVENANCE
    with_note = replace(node, provenance=OpaqueProvenance.from_diagnostic("explain", "external-note"))
    assert canonical_sha256(node.semantic_projection()) == canonical_sha256(with_note.semantic_projection())

    # Builder's state_writeback cannot bypass independent SourceObligationLedger verification
    effect: LogicalStateEffect = ((0, "sec.kv_write"), 0, "kv_k", 4096, 512, 0, 1)
    graph = _make_typed_graph((node,), state_effects=(effect,))
    boundary = StepBoundary("decode", 4, 4, 1, "subgraph")
    empty_ledger = SourceObligationLedger(
        "test_ckpt", boundary, (), "0" * 64,
        formal_boundary=Slot.of(SyntheticMicroGraphBoundary()),
    )
    with pytest.raises(ModelingError, match="logical_obligation_bijection_mismatch:state_transitions"):
        admit_logical_graph(graph, empty_ledger)

    # Matching independently derived ledger admits cleanly
    matching_ledger = SourceObligationLedger(
        "test_ckpt", boundary, (), "0" * 64,
        state_transitions=(StateTransitionObligation(0, 0, "kv_k", 4096, 512, 0, 1),),
        formal_boundary=Slot.of(SyntheticMicroGraphBoundary()),
    )
    admitted = admit_logical_graph(graph, matching_ledger)
    assert admitted.graph is graph
