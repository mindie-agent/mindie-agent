# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Offline zero-mock Slice 07 veto tests: capability scope, U(s,r), FSM, causal overlap, and stage progression."""

from __future__ import annotations

import ast
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent.contracts.comm_fusion import (
    COMM_FUSION_PLAN_SCHEMA,
    CommFusionPlan,
    ControlMessage,
    ControlMessageKind,
    DeviceTimeInterval,
    FabricBackend,
    MessageKey,
    PeerHandshakeOffer,
    ProtocolStage,
    RuntimeProtocolEvent,
    SlotState,
    SlotStateCounts,
    TokenRouteAssignment,
    TransferDirection,
    dumps_comm_fusion_plan,
    loads_comm_fusion_plan,
)
from mindie_agent.kernel.comm_fusion import (
    DualDieProtocolSession,
    PeerChannelStateMachine,
    ProtocolViolationError,
    audit_runtime_protocol_events,
    build_handshake_offers_from_route,
    compute_causal_overlap,
    compute_deepep_record_bytes,
    compute_route_conservation,
    dry_run_comm_fusion_plan,
    evaluate_stage_progression,
    merge_rank_protocol_event_logs,
    minimal_dedup_counterexample_plans,
    overlap_payload_passes_milestone,
    require_backend_available,
    resolve_fabric_capability_matrix,
    static_fabric_capabilities,
    summarize_slowest_rank_latencies,
    verify_prelaunch_handshake,
)
from mindie_agent.kernel.target_kit.comm_fusion_bench import (
    audit_live_worker_channel_receipts,
    audit_stage_protocol_histories,
    bf16_chunk_reference_value,
    compute_low_bit_symmetric_scale,
    low_bit_quantization_error_budget,
    probe_local_fabric_capabilities,
    quantize_bf16_value_symmetric_int8,
    resolve_allocated_dies_sku_and_topology,
    verify_matched_low_bit_workload,
)

# ---------------------------------------------------------------------------
# 1. Independent UBMEM / URMA / HCOMM Capability Scope & Import Purity
# ---------------------------------------------------------------------------


def test_comm_fusion_bench_import_stays_torch_npu_free_and_rejects_unavailable_backend() -> None:
    """Control-plane import of comm_fusion_bench stays torch_npu-free and fails closed on unavailable fabric."""
    repo_root = Path(__file__).resolve().parents[2]
    out = subprocess.check_output(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import mindie_agent.contracts.comm_fusion; "
                "import mindie_agent.kernel.comm_fusion; "
                "import mindie_agent.kernel.target_kit.comm_fusion_bench; "
                "bad = [m for m in ('torch', 'torch_npu') if m in sys.modules]; "
                "assert not bad, f'leaked runtime modules: {bad}'; "
                "print('CLEAN')"
            ),
        ],
        cwd=str(repo_root),
        text=True,
        timeout=20,
    )
    assert out.strip() == "CLEAN"

    # Offline static capability matrix on A5 vs A3.
    a5_offline = probe_local_fabric_capabilities(sku="Ascend950DT_9582", offline=True)
    assert a5_offline.for_backend(FabricBackend.UBMEM).hardware_supported is True
    assert a5_offline.for_backend(FabricBackend.URMA).hardware_supported is True
    assert a5_offline.for_backend(FabricBackend.HCOMM).hardware_supported is True
    assert a5_offline.for_backend(FabricBackend.UBMEM).runtime_available is False
    assert a5_offline.recommended_first_slice_backend is None

    # A3 (Ascend910_9362 / 9382) lacks Ascend950 UBMEM and URMA hardware support.
    a3_offline = probe_local_fabric_capabilities(sku="Ascend910_9362", offline=True)
    assert a3_offline.for_backend(FabricBackend.UBMEM).hardware_supported is False
    assert a3_offline.for_backend(FabricBackend.UBMEM).probe_status == "hardware_unsupported"
    assert a3_offline.for_backend(FabricBackend.URMA).hardware_supported is False
    assert a3_offline.for_backend(FabricBackend.HCOMM).hardware_supported is True

    # Rejects claiming an unavailable fabric is ready or conflating UBMEM with HCOMM.
    with pytest.raises(ValueError, match="hardware-unsupported"):
        resolve_fabric_capability_matrix(
            sku="Ascend910_9362",
            topology="2die_sio",
            visible_die_count=2,
            runtime_probes={FabricBackend.UBMEM: (True, "forged")},
        )

    a5_hcomm_only = resolve_fabric_capability_matrix(
        sku="Ascend950DT_9582",
        topology="2die_ub",
        visible_die_count=2,
        runtime_probes={
            FabricBackend.UBMEM: (False, "libubmem.so absent"),
            FabricBackend.URMA: (False, "liburma.so absent"),
            FabricBackend.HCOMM: (True, "HCCL 2die_ub verified"),
        },
    )
    assert a5_hcomm_only.recommended_first_slice_backend is FabricBackend.HCOMM
    assert require_backend_available(a5_hcomm_only, FabricBackend.HCOMM).runtime_available is True
    with pytest.raises(ValueError, match="unavailable at runtime"):
        require_backend_available(a5_hcomm_only, FabricBackend.UBMEM)
    with pytest.raises(ValueError, match="unavailable at runtime"):
        require_backend_available(a5_hcomm_only, FabricBackend.URMA)

    # Family aliases like "A5" or "A3" are strictly forbidden in capability queries.
    with pytest.raises(ValueError, match="exact canonical SKU"):
        static_fabric_capabilities("A5")
    with pytest.raises(ValueError, match="exact canonical SKU"):
        probe_local_fabric_capabilities(sku="A3", offline=True)


# ---------------------------------------------------------------------------
# 2. Veto Test: Routing Conservation U(s, r) Minimal Counterexample & Witnesses
# ---------------------------------------------------------------------------


def test_routing_conservation_minimal_counterexample_and_deepep_witnesses() -> None:
    """Veto: identical expert counts (2) & remote rows (2) yield different deduplicated wire packets (1 vs 2)."""
    plan_a, plan_b = minimal_dedup_counterexample_plans(hidden_dim=7168, dtype="bf16", phase="cold_dispatch")

    # Both plans touch the exact same 4 experts once each and expand exactly 2 remote rows on edge (0 -> 1).
    assert plan_a.total_remote_expanded_rows == 2
    assert plan_b.total_remote_expanded_rows == 2
    assert plan_a.total_local_expanded_rows == 2
    assert plan_b.total_local_expanded_rows == 2
    assert plan_a.expanded_rows_matrix == ((2, 2), (0, 0))
    assert plan_b.expanded_rows_matrix == ((2, 2), (0, 0))

    # Yet deduplicated remote wire packet count U(0, 1) is 1 in Plan A vs 2 in Plan B!
    assert plan_a.total_remote_wire_packets == 1
    assert plan_b.total_remote_wire_packets == 2
    assert plan_a.send_counts_matrix == ((0, 1), (0, 0))
    assert plan_b.send_counts_matrix == ((0, 2), (0, 0))
    assert plan_a.dedup_savings_packets == 1
    assert plan_b.dedup_savings_packets == 0

    edge_a_01 = plan_a.edge(0, 1)
    edge_b_01 = plan_b.edge(0, 1)
    assert edge_a_01.remote_wire_packets == 1 and edge_a_01.combine_return_packets == 1
    assert edge_a_01.last_matching_lane_by_token == ((1, 1),)
    assert edge_b_01.remote_wire_packets == 2 and edge_b_01.combine_return_packets == 2
    assert edge_b_01.last_matching_lane_by_token == ((0, 1), (1, 1))
    assert edge_b_01.wire_transfer_bytes == 2 * edge_a_01.wire_transfer_bytes

    # Self-traffic consumes local copy/reorder cost and zero wire bytes.
    edge_a_00 = plan_a.edge(0, 0)
    assert edge_a_00.is_local is True
    assert edge_a_00.remote_wire_packets == 0
    assert edge_a_00.wire_transfer_bytes == 0
    assert edge_a_00.local_reorder_bytes == 2 * 7168 * 2

    # Exact DeepEP-Ascend witness sizes at H=7168, k=6.
    assert compute_deepep_record_bytes(hidden_dim=7168, top_k=6, dtype="fp8", phase="cold_dispatch", scale_packs_16b=112)[3] == 7488
    assert compute_deepep_record_bytes(hidden_dim=7168, top_k=6, dtype="bf16", phase="cold_dispatch", scale_packs_16b=0)[3] == 14432
    assert compute_deepep_record_bytes(hidden_dim=7168, top_k=6, dtype="fp8", phase="cached_dispatch", scale_packs_16b=112)[3] == 7424
    assert compute_deepep_record_bytes(hidden_dim=7168, top_k=6, dtype="bf16", phase="cached_dispatch", scale_packs_16b=0)[3] == 14368
    assert compute_deepep_record_bytes(hidden_dim=7168, top_k=6, dtype="bf16", phase="combine", scale_packs_16b=0)[3] == 14368


# ---------------------------------------------------------------------------
# 3. Veto Tests: Valid Asymmetric Routing, Empty Peer, & Handshake Rejection
# ---------------------------------------------------------------------------


def test_asymmetric_routing_with_empty_peer_completes_cleanly() -> None:
    """Veto: valid asymmetric routing (5 packets 0->1, 0 packets 1->0) completes cleanly without hang."""
    route = compute_route_conservation(
        world_size=2,
        expert_to_rank=(0, 0, 1, 1),
        assignments=tuple(
            TokenRouteAssignment(src_rank=0, token_idx=i, expert_ids=(0, 2))
            for i in range(5)
        ),
        top_k=2,
        hidden_dim=512,
        dtype="bf16",
        phase="cold_dispatch",
    )
    assert route.send_counts_matrix == ((0, 5), (0, 0))

    caps = resolve_fabric_capability_matrix(
        sku="Ascend950DT_9582",
        topology="2die_ub",
        visible_die_count=2,
        runtime_probes={FabricBackend.HCOMM: (True, "verified")},
    )
    offers = build_handshake_offers_from_route(
        route,
        group_epoch=7,
        rank_map=(0, 1),
        backend=FabricBackend.HCOMM,
        sku="Ascend950DT_9582",
        direction=TransferDirection.UNIDIRECTIONAL,
        slot_capacity_bytes=route.record_bytes_per_packet,
        credit_depth=2,
        reserved_control_slots=2,
    )
    hs = verify_prelaunch_handshake(offers, capabilities=caps, required_payload_bytes=route.record_bytes_per_packet)
    assert hs.accepted is True
    assert hs.is_asymmetric is True
    assert hs.empty_peer_edges == ((1, 0),)

    session = DualDieProtocolSession(
        offers=offers,
        capabilities=caps,
        required_payload_bytes=route.record_bytes_per_packet,
    )
    audits = session.execute_all_edges_pipelined(payload_bytes=route.record_bytes_per_packet)
    assert len(audits) == 2

    audit_01 = next(a for a in audits if (a.src, a.dst) == (0, 1))
    audit_10 = next(a for a in audits if (a.src, a.dst) == (1, 0))
    assert audit_01.drained_clean is True and audit_01.memory_safe_to_deregister is True
    assert audit_01.sent_count == audit_01.arrived_count == audit_01.consumed_count == audit_01.returned_credit_count == 5
    assert audit_01.final_slot_counts.free == 2
    assert audit_10.expected_packets == 0
    assert audit_10.empty_peer_completed is True
    assert audit_10.control_messages_delivered == 1
    assert audit_10.drained_clean is True and audit_10.memory_safe_to_deregister is True


def test_prelaunch_handshake_rejects_transpose_epoch_capacity_and_control_violations() -> None:
    """Veto: send_counts != transpose(recv_counts), epoch/capacity/registration mismatches reject fail-closed."""
    base_0 = PeerHandshakeOffer(
        rank=0,
        world_size=2,
        group_epoch=3,
        rank_map=(0, 1),
        protocol_version=1,
        backend=FabricBackend.HCOMM,
        sku="Ascend950DT_9582",
        direction=TransferDirection.DISPATCH,
        dtype="bf16",
        layout="row_major",
        slot_capacity_bytes=4096,
        credit_depth=2,
        reserved_control_slots=2,
        send_counts=(0, 4),
        recv_counts=(0, 2),
        memory_registered=True,
        registration_scope="2die_ub",
        completion_probe_ok=True,
    )
    base_1 = PeerHandshakeOffer(
        rank=1,
        world_size=2,
        group_epoch=3,
        rank_map=(0, 1),
        protocol_version=1,
        backend=FabricBackend.HCOMM,
        sku="Ascend950DT_9582",
        direction=TransferDirection.DISPATCH,
        dtype="bf16",
        layout="row_major",
        slot_capacity_bytes=4096,
        credit_depth=2,
        reserved_control_slots=2,
        send_counts=(2, 0),
        recv_counts=(4, 0),
        memory_registered=True,
        registration_scope="2die_ub",
        completion_probe_ok=True,
    )
    assert verify_prelaunch_handshake((base_0, base_1)).accepted is True

    # 1. send_counts != transpose(recv_counts)
    bad_transpose = replace(base_1, recv_counts=(3, 0))
    res_t = verify_prelaunch_handshake((base_0, bad_transpose))
    assert res_t.accepted is False
    assert any("send_recv_transpose_mismatch" in r for r in res_t.reasons)

    # 2. Epoch mismatch
    bad_epoch = replace(base_1, group_epoch=4)
    res_e = verify_prelaunch_handshake((base_0, bad_epoch))
    assert res_e.accepted is False
    assert any("epoch_mismatch" in r for r in res_e.reasons)

    # 3. Capacity exceeded
    res_cap = verify_prelaunch_handshake((base_0, base_1), required_payload_bytes=8192)
    assert res_cap.accepted is False
    assert any("capacity_exceeded" in r for r in res_cap.reasons)

    # 4. Missing reserved control channel
    no_ctrl_0 = replace(base_0, reserved_control_slots=0)
    no_ctrl_1 = replace(base_1, reserved_control_slots=0)
    res_ctrl = verify_prelaunch_handshake((no_ctrl_0, no_ctrl_1))
    assert res_ctrl.accepted is False
    assert any("reserved_control_channel_missing" in r for r in res_ctrl.reasons)

    # 5. Unregistered memory & failed completion probe
    bad_reg = replace(base_1, memory_registered=False, completion_probe_ok=False)
    res_reg = verify_prelaunch_handshake((base_0, bad_reg))
    assert res_reg.accepted is False
    assert any("memory_not_registered" in r for r in res_reg.reasons)
    assert any("completion_probe_failed" in r for r in res_reg.reasons)

    # 6. Missing rank
    res_missing = verify_prelaunch_handshake((base_0,))
    assert res_missing.accepted is False
    assert any("missing_ranks" in r for r in res_missing.reasons)


# ---------------------------------------------------------------------------
# 4. Veto Tests: Slot/Credit FSM, Stale ACK, Cross-Epoch, & Reserved Control
# ---------------------------------------------------------------------------


def test_slot_credit_fsm_invariants_stale_ack_cross_epoch_and_deadlock_prevention() -> None:
    """Veto: sum(states)==depth, stale ACK & cross-epoch rejected, reserved control breaks credit saturation."""
    with pytest.raises(ValueError, match="slot conservation invariant violated"):
        SlotStateCounts(free=1, reserved=1, in_flight=0, ready=0, consuming=0, depth=3)

    ch = PeerChannelStateMachine(
        epoch=10,
        src=0,
        dst=1,
        direction=TransferDirection.DISPATCH,
        depth=2,
        slot_capacity_bytes=2048,
        expected_packets=4,
        reserved_control_slots=2,
    )
    assert ch.counts() == SlotStateCounts(free=2, reserved=0, in_flight=0, ready=0, consuming=0, depth=2)

    k0 = MessageKey(epoch=10, src=0, dst=1, direction=TransferDirection.DISPATCH, sequence=0)
    k1 = MessageKey(epoch=10, src=0, dst=1, direction=TransferDirection.DISPATCH, sequence=1)
    k2 = MessageKey(epoch=10, src=0, dst=1, direction=TransferDirection.DISPATCH, sequence=2)
    k3 = MessageKey(epoch=10, src=0, dst=1, direction=TransferDirection.DISPATCH, sequence=3)

    # Saturate ALL 2 data slots so available_credits == 0 (free == 0).
    ch.acquire_credit(k0, payload_bytes=1024)
    ch.post_send(k0)
    ch.mark_source_reusable(k0)
    ch.deliver_arrival(k0)
    ch.begin_consume(k0)

    ch.acquire_credit(k1, payload_bytes=1024)
    ch.post_send(k1)
    assert ch.available_credits == 0
    assert ch.counts() == SlotStateCounts(free=0, reserved=0, in_flight=1, ready=0, consuming=1, depth=2)

    # Data path is 100% saturated: acquiring a 3rd credit must reject with NO_DATA_CREDIT.
    with pytest.raises(ProtocolViolationError, match="NO_DATA_CREDIT"):
        ch.acquire_credit(k2, payload_bytes=1024)

    # Cross-epoch arrival & ACK must be rejected fail-closed!
    stale_epoch_key = MessageKey(epoch=9, src=0, dst=1, direction=TransferDirection.DISPATCH, sequence=1)
    with pytest.raises(ProtocolViolationError, match="CROSS_EPOCH_REJECTED"):
        ch.deliver_arrival(stale_epoch_key)
    with pytest.raises(ProtocolViolationError, match="CROSS_EPOCH_REJECTED"):
        ch.complete_consume_and_return_credit(stale_epoch_key)

    # Premature/invalid ACK for slot 1 (currently IN_FLIGHT, not CONSUMING) must be rejected!
    with pytest.raises(ProtocolViolationError, match="STALE_OR_INVALID_ACK"):
        ch.complete_consume_and_return_credit(k1)

    # Reserved control channel breaks saturation deadlock even when free==0!
    ev_ret = ch.complete_consume_and_return_credit(k0, via_reserved_control=True)
    assert ev_ret.to_state is SlotState.FREE
    assert ch.available_credits == 1
    assert ch.pending_control_messages == 1
    polled_k0 = ch.poll_control()
    assert polled_k0 is not None
    assert polled_k0.kind is ControlMessageKind.CREDIT_RETURN and polled_k0.sequence == 0
    assert ch.counts() == SlotStateCounts(free=1, reserved=0, in_flight=1, ready=0, consuming=0, depth=2)

    # Duplicate/stale ACK for already retired k0 must be rejected!
    with pytest.raises(ProtocolViolationError, match="STALE_ACK_REJECTED"):
        ch.complete_consume_and_return_credit(k0)

    # Now slot 0 is free -> seq 2 can reuse slot 0 cleanly!
    ch.acquire_credit(k2, payload_bytes=1024)
    ch.post_send(k2)
    ch.deliver_arrival(k1)
    ch.begin_consume(k1)
    ch.complete_consume_and_return_credit(k1, via_reserved_control=True)
    ch.deliver_arrival(k2)
    ch.begin_consume(k2)
    ch.complete_consume_and_return_credit(k2, via_reserved_control=True)
    # Control ring depth is 2 -> drain before 3rd credit return so FIFO never overflows.
    drained_mid = ch.drain_control()
    assert [m.sequence for m in drained_mid] == [1, 2]

    # Complete final packet k3.
    ch.acquire_credit(k3, payload_bytes=1024)
    ch.post_send(k3)
    ch.deliver_arrival(k3)
    ch.begin_consume(k3)
    ch.complete_consume_and_return_credit(k3, via_reserved_control=True)

    # While CREDIT_RETURN for k3 is still pending, channel is NOT drained_clean!
    undrained_audit = ch.audit()
    assert undrained_audit.drained_clean is False
    assert undrained_audit.memory_safe_to_deregister is False
    assert any("undrained_control_messages" in r for r in undrained_audit.reasons)

    drained_final = ch.drain_control()
    assert len(drained_final) == 1 and drained_final[0].sequence == 3

    audit = ch.audit()
    assert audit.drained_clean is True
    assert audit.memory_safe_to_deregister is True
    assert audit.rejected_cross_epoch == 2
    assert audit.rejected_stale_acks == 2
    assert audit.control_messages_delivered == 4
    assert all(
        ev.counts_after.free
        + ev.counts_after.reserved
        + ev.counts_after.in_flight
        + ev.counts_after.ready
        + ev.counts_after.consuming
        == 2
        for ev in ch.transitions
    )


def test_reserved_control_fifo_preservation_and_guaranteed_abort_under_saturation() -> None:
    """Veto: credit return preserves pre-queued control FIFO order and abort_epoch never drops EPOCH_ABORT."""
    ch = PeerChannelStateMachine(
        epoch=14,
        src=0,
        dst=1,
        direction=TransferDirection.DISPATCH,
        depth=2,
        slot_capacity_bytes=2048,
        expected_packets=4,
        reserved_control_slots=2,
    )
    k0 = MessageKey(epoch=14, src=0, dst=1, direction=TransferDirection.DISPATCH, sequence=0)
    k1 = MessageKey(epoch=14, src=0, dst=1, direction=TransferDirection.DISPATCH, sequence=1)

    # Saturate 100% of data slots so free == 0.
    ch.acquire_credit(k0, payload_bytes=1024)
    ch.post_send(k0)
    ch.deliver_arrival(k0)
    ch.begin_consume(k0)
    ch.acquire_credit(k1, payload_bytes=1024)
    ch.post_send(k1)
    assert ch.available_credits == 0

    # Pre-queue an unrelated control message (DRAIN_ACK) before credit return.
    pre_ctrl = ControlMessage(
        kind=ControlMessageKind.DRAIN_ACK,
        epoch=14,
        src=0,
        dst=1,
        direction=TransferDirection.DISPATCH,
        sequence=99,
    )
    ch.enqueue_control(pre_ctrl)
    assert ch.pending_control_messages == 1

    # Credit return under 100% data saturation enqueues behind DRAIN_ACK without popping it!
    ch.complete_consume_and_return_credit(k0, via_reserved_control=True)
    assert ch.available_credits == 1
    assert ch.pending_control_messages == 2

    # Control FIFO is now 100% full (2 / 2): abort_epoch must STILL preserve EPOCH_ABORT via emergency slot!
    abort_msg = ch.abort_epoch("control_ring_full_emergency")
    assert abort_msg.kind is ControlMessageKind.EPOCH_ABORT
    assert ch.pending_control_messages == 3

    drained = ch.drain_control()
    assert len(drained) == 3
    assert drained[0] == pre_ctrl
    assert drained[1].kind is ControlMessageKind.CREDIT_RETURN and drained[1].sequence == 0
    assert drained[2].kind is ControlMessageKind.EPOCH_ABORT
    assert ch.pending_control_messages == 0
    assert ch.poll_control() is None


def test_aborted_channel_forbids_memory_deregistration_until_drained() -> None:
    """Veto: aborting an epoch with in-flight slots marks memory_safe_to_deregister=False."""
    ch = PeerChannelStateMachine(
        epoch=5,
        src=0,
        dst=1,
        direction=TransferDirection.UNIDIRECTIONAL,
        depth=2,
        slot_capacity_bytes=1024,
        expected_packets=2,
        reserved_control_slots=2,
    )
    k0 = MessageKey(epoch=5, src=0, dst=1, direction=TransferDirection.UNIDIRECTIONAL, sequence=0)
    ch.acquire_credit(k0, payload_bytes=512)
    ch.post_send(k0)
    abort_msg = ch.abort_epoch("peer_timeout")
    assert abort_msg.kind is ControlMessageKind.EPOCH_ABORT
    assert ch.unsettled_sequences() == (0,)
    audit = ch.audit()
    assert audit.aborted is True
    assert audit.memory_safe_to_deregister is False
    assert audit.drained_clean is False
    # New sends after abort are rejected fail-closed.
    k1 = MessageKey(epoch=5, src=0, dst=1, direction=TransferDirection.UNIDIRECTIONAL, sequence=1)
    with pytest.raises(ProtocolViolationError, match="CHANNEL_ABORTED"):
        ch.acquire_credit(k1, payload_bytes=512)


def test_reserved_control_channel_rejects_cross_epoch_and_wrong_peer() -> None:
    """Control channel enforces strict epoch & peer/dir match and rejects empty-peer misuse."""
    ch = PeerChannelStateMachine(
        epoch=4,
        src=1,
        dst=0,
        direction=TransferDirection.UNIDIRECTIONAL,
        depth=2,
        slot_capacity_bytes=1024,
        expected_packets=0,
        reserved_control_slots=1,
    )
    with pytest.raises(ProtocolViolationError, match="CROSS_EPOCH_EMPTY_PEER_REJECTED"):
        ch.complete_empty_peer(epoch=3)
    with pytest.raises(ProtocolViolationError, match="CROSS_EPOCH_CONTROL_REJECTED"):
        ch.enqueue_control(
            ControlMessage(
                kind=ControlMessageKind.EMPTY_PEER_DONE,
                epoch=3,
                src=1,
                dst=0,
                direction=TransferDirection.UNIDIRECTIONAL,
                sequence=0,
            )
        )
    # Sending data on a 0-packet peer fails closed.
    k0 = MessageKey(epoch=4, src=1, dst=0, direction=TransferDirection.UNIDIRECTIONAL, sequence=0)
    with pytest.raises(ProtocolViolationError, match="EMPTY_PEER_DATA_REJECTED"):
        ch.acquire_credit(k0, payload_bytes=64)
    # Clean empty-peer completion succeeds once; duplicate rejected; drained_clean waits for control poll.
    done = ch.complete_empty_peer(epoch=4)
    assert done.kind is ControlMessageKind.EMPTY_PEER_DONE
    assert ch.pending_control_messages == 1
    assert ch.audit().drained_clean is False
    with pytest.raises(ProtocolViolationError, match="DUPLICATE_EMPTY_PEER_COMPLETION"):
        ch.complete_empty_peer(epoch=4)
    polled = ch.poll_control()
    assert polled == done
    assert ch.audit().drained_clean is True
    assert ch.audit().control_messages_delivered == 1


def _build_observed_pipelined_events(
    *,
    epoch: int,
    num_chunks: int,
    depth: int,
    payload_bytes: int,
    include_empty_peer: bool = True,
    empty_peer_epoch: int | None = None,
) -> tuple[list[RuntimeProtocolEvent], list[RuntimeProtocolEvent]]:
    """Build realistic rank-0 (sender) and rank-1 (receiver) observed runtime event logs."""
    r0: list[RuntimeProtocolEvent] = []
    r1: list[RuntimeProtocolEvent] = []
    slot_owner: list[int | None] = [None] * depth
    ts0 = 100
    ts1 = 200
    for c in range(num_chunks):
        slot = c % depth
        prev_c = slot_owner[slot]
        if prev_c is not None:
            r0.append(
                RuntimeProtocolEvent(
                    kind="credit_returned",
                    epoch=epoch,
                    src=0,
                    dst=1,
                    direction=TransferDirection.UNIDIRECTIONAL,
                    sequence=prev_c,
                    rank=0,
                    timestamp_ns=ts0,
                    slot_idx=prev_c % depth,
                )
            )
            ts0 += 50
        for kind, dt in (("credit_acquired", 0), ("send_accepted", 10), ("src_reusable", 40)):
            r0.append(
                RuntimeProtocolEvent(
                    kind=kind,  # type: ignore[arg-type]
                    epoch=epoch,
                    src=0,
                    dst=1,
                    direction=TransferDirection.UNIDIRECTIONAL,
                    sequence=c,
                    rank=0,
                    timestamp_ns=ts0 + dt,
                    payload_bytes=payload_bytes,
                    slot_idx=slot,
                )
            )
        ts0 += 60
        r1.append(
            RuntimeProtocolEvent(
                kind="dst_readable",
                epoch=epoch,
                src=0,
                dst=1,
                direction=TransferDirection.UNIDIRECTIONAL,
                sequence=c,
                rank=1,
                timestamp_ns=ts1,
                payload_bytes=payload_bytes,
                slot_idx=slot,
            )
        )
        r1.append(
            RuntimeProtocolEvent(
                kind="compute_started",
                epoch=epoch,
                src=0,
                dst=1,
                direction=TransferDirection.UNIDIRECTIONAL,
                sequence=c,
                rank=1,
                timestamp_ns=ts1 + 20,
                slot_idx=slot,
            )
        )
        r1.append(
            RuntimeProtocolEvent(
                kind="compute_completed",
                epoch=epoch,
                src=0,
                dst=1,
                direction=TransferDirection.UNIDIRECTIONAL,
                sequence=c,
                rank=1,
                timestamp_ns=ts1 + 80,
                slot_idx=slot,
                parity_ok=True,
            )
        )
        ts1 += 100
        slot_owner[slot] = c

    tail_start = max(0, num_chunks - depth)
    for tail_c in range(tail_start, num_chunks):
        r0.append(
            RuntimeProtocolEvent(
                kind="credit_returned",
                epoch=epoch,
                src=0,
                dst=1,
                direction=TransferDirection.UNIDIRECTIONAL,
                sequence=tail_c,
                rank=0,
                timestamp_ns=ts0,
                slot_idx=tail_c % depth,
            )
        )
        ts0 += 50

    if include_empty_peer:
        r0.append(
            RuntimeProtocolEvent(
                kind="empty_peer_done",
                epoch=epoch if empty_peer_epoch is None else empty_peer_epoch,
                src=1,
                dst=0,
                direction=TransferDirection.UNIDIRECTIONAL,
                sequence=0,
                rank=0,
                timestamp_ns=ts0,
            )
        )
    return r0, r1


def test_audit_live_worker_channel_receipts_fails_closed_on_dropped_or_stale_receipts() -> None:
    """R27 Veto: live auditor replays actual observed runtime events and catches ordering/epoch/ACK defects."""
    # 15-field rows for 2-die unidirectional 0->1 (4 chunks) and 1->0 (0 empty peer), epoch=7.
    row_r0 = [0, 2, 7, 1, 0, 1, 0, 4, 0, 0, 4096, 2, 2, 1, 1]
    row_r1 = [1, 2, 7, 1, 0, 1, 0, 0, 4, 0, 4096, 2, 2, 1, 1]
    caps = resolve_fabric_capability_matrix(
        sku="Ascend950DT_9582",
        topology="2die_ub",
        visible_die_count=2,
        runtime_probes={FabricBackend.HCOMM: (True, "HCCL 2die_ub verified")},
    )

    r0_ok, r1_ok = _build_observed_pipelined_events(epoch=7, num_chunks=4, depth=2, payload_bytes=2048)
    merged_ok = merge_rank_protocol_event_logs(r0_ok, r1_ok)

    # 1. Clean runtime-observed event stream passes both edges.
    hs_ok, audits_ok = audit_live_worker_channel_receipts(
        handshake_rows=(row_r0, row_r1),
        runtime_events=merged_ok,
        payload_bytes=2048,
        backend=FabricBackend.HCOMM,
        sku="Ascend950DT_9582",
        direction=TransferDirection.UNIDIRECTIONAL,
        dtype="bf16",
        layout="row_major",
        registration_scope="2die_ub",
        capabilities=caps,
    )
    assert hs_ok.accepted is True
    assert len(audits_ok) == 2
    assert all(a.drained_clean and a.memory_safe_to_deregister for a in audits_ok)
    assert audits_ok[1].empty_peer_completed is True

    # 2. Out-of-order arrival defect preserving final count=4 (seq=1 arrives before seq=0) IS CAUGHT!
    r1_ooo = [*r1_ok[3:6], *r1_ok[0:3], *r1_ok[6:]]
    _, audits_ooo = audit_live_worker_channel_receipts(
        handshake_rows=(row_r0, row_r1),
        runtime_events=merge_rank_protocol_event_logs(r0_ok, r1_ooo),
        payload_bytes=2048,
        backend=FabricBackend.HCOMM,
        sku="Ascend950DT_9582",
        direction=TransferDirection.UNIDIRECTIONAL,
        dtype="bf16",
        layout="row_major",
        registration_scope="2die_ub",
        capabilities=caps,
    )
    assert audits_ooo[0].aborted is True
    assert audits_ooo[0].drained_clean is False
    assert audits_ooo[0].rejected_invalid_sequence >= 1
    assert any("OUT_OF_ORDER_OR_UNKNOWN_ARRIVAL" in r for r in audits_ooo[0].reasons)

    # 3. Missing credit-return ACK for final chunk fails edge (0->1) fail-closed.
    r0_missing_ack = [e for e in r0_ok if not (e.kind == "credit_returned" and e.sequence == 3)]
    _, audits_drop = audit_live_worker_channel_receipts(
        handshake_rows=(row_r0, row_r1),
        runtime_events=merge_rank_protocol_event_logs(r0_missing_ack, r1_ok),
        payload_bytes=2048,
        backend=FabricBackend.HCOMM,
        sku="Ascend950DT_9582",
        direction=TransferDirection.UNIDIRECTIONAL,
        dtype="bf16",
        layout="row_major",
        registration_scope="2die_ub",
        capabilities=caps,
    )
    assert audits_drop[0].drained_clean is False and audits_drop[0].memory_safe_to_deregister is False
    assert audits_drop[1].drained_clean is True

    # 4. Stale/duplicate credit-return ACK (seq=0 ACKed twice) fails edge (0->1) fail-closed.
    r0_dup_ack = [
        replace(e, sequence=0, slot_idx=0) if (e.kind == "credit_returned" and e.sequence == 1) else e
        for e in r0_ok
    ]
    _, audits_dup_ack = audit_live_worker_channel_receipts(
        handshake_rows=(row_r0, row_r1),
        runtime_events=merge_rank_protocol_event_logs(r0_dup_ack, r1_ok),
        payload_bytes=2048,
        backend=FabricBackend.HCOMM,
        sku="Ascend950DT_9582",
        direction=TransferDirection.UNIDIRECTIONAL,
        dtype="bf16",
        layout="row_major",
        registration_scope="2die_ub",
        capabilities=caps,
    )
    assert audits_dup_ack[0].aborted is True
    assert audits_dup_ack[0].drained_clean is False
    assert audits_dup_ack[0].rejected_stale_acks >= 1

    # 5. Cross-epoch credit-return ACK (epoch=99 instead of 7) fails edge (0->1) fail-closed.
    r0_bad_epoch_ack = [
        replace(e, epoch=99) if (e.kind == "credit_returned" and e.sequence == 0) else e
        for e in r0_ok
    ]
    _, audits_bad_epoch = audit_live_worker_channel_receipts(
        handshake_rows=(row_r0, row_r1),
        runtime_events=merge_rank_protocol_event_logs(r0_bad_epoch_ack, r1_ok),
        payload_bytes=2048,
        backend=FabricBackend.HCOMM,
        sku="Ascend950DT_9582",
        direction=TransferDirection.UNIDIRECTIONAL,
        dtype="bf16",
        layout="row_major",
        registration_scope="2die_ub",
        capabilities=caps,
    )
    assert audits_bad_epoch[0].aborted is True
    assert audits_bad_epoch[0].drained_clean is False
    assert audits_bad_epoch[0].rejected_cross_epoch >= 1

    # 6. Missing empty-peer control event fails edge (1->0) fail-closed.
    r0_no_empty, r1_no_empty = _build_observed_pipelined_events(
        epoch=7, num_chunks=4, depth=2, payload_bytes=2048, include_empty_peer=False
    )
    _, audits_no_empty = audit_live_worker_channel_receipts(
        handshake_rows=(row_r0, row_r1),
        runtime_events=merge_rank_protocol_event_logs(r0_no_empty, r1_no_empty),
        payload_bytes=2048,
        backend=FabricBackend.HCOMM,
        sku="Ascend950DT_9582",
        direction=TransferDirection.UNIDIRECTIONAL,
        dtype="bf16",
        layout="row_major",
        registration_scope="2die_ub",
        capabilities=caps,
    )
    assert audits_no_empty[0].drained_clean is True
    assert audits_no_empty[1].empty_peer_completed is False
    assert audits_no_empty[1].drained_clean is False

    # 7. Stale/wrong-epoch empty-peer control receipt (epoch=99) aborts edge (1->0) fail-closed.
    r0_stale_empty, r1_stale_empty = _build_observed_pipelined_events(
        epoch=7, num_chunks=4, depth=2, payload_bytes=2048, include_empty_peer=True, empty_peer_epoch=99
    )
    _, audits_stale_empty = audit_live_worker_channel_receipts(
        handshake_rows=(row_r0, row_r1),
        runtime_events=merge_rank_protocol_event_logs(r0_stale_empty, r1_stale_empty),
        payload_bytes=2048,
        backend=FabricBackend.HCOMM,
        sku="Ascend950DT_9582",
        direction=TransferDirection.UNIDIRECTIONAL,
        dtype="bf16",
        layout="row_major",
        registration_scope="2die_ub",
        capabilities=caps,
    )
    assert audits_stale_empty[1].aborted is True
    assert audits_stale_empty[1].drained_clean is False
    assert audits_stale_empty[1].memory_safe_to_deregister is False
    assert audits_stale_empty[1].rejected_cross_epoch >= 1

    # 8. Out-of-range spurious live send event (seq=4 >= expected 4) aborts edge (0->1) without clamping.
    r0_overflow, r1_overflow = _build_observed_pipelined_events(epoch=7, num_chunks=5, depth=2, payload_bytes=2048)
    _, audits_overflow = audit_live_worker_channel_receipts(
        handshake_rows=(row_r0, row_r1),
        runtime_events=merge_rank_protocol_event_logs(r0_overflow, r1_overflow),
        payload_bytes=2048,
        backend=FabricBackend.HCOMM,
        sku="Ascend950DT_9582",
        direction=TransferDirection.UNIDIRECTIONAL,
        dtype="bf16",
        layout="row_major",
        registration_scope="2die_ub",
        capabilities=caps,
    )
    assert audits_overflow[0].aborted is True
    assert audits_overflow[0].drained_clean is False

    # 9. Mismatched live HCCL handshake transpose rows reject before auditing channels.
    bad_row_r1 = [1, 2, 7, 1, 0, 1, 0, 0, 3, 0, 4096, 2, 2, 1, 1]
    hs_bad, audits_bad = audit_live_worker_channel_receipts(
        handshake_rows=(row_r0, bad_row_r1),
        runtime_events=merged_ok,
        payload_bytes=2048,
        backend=FabricBackend.HCOMM,
        sku="Ascend950DT_9582",
        direction=TransferDirection.UNIDIRECTIONAL,
        dtype="bf16",
        layout="row_major",
        registration_scope="2die_ub",
        capabilities=caps,
    )
    assert hs_bad.accepted is False
    assert audits_bad == ()


# ---------------------------------------------------------------------------
# 5. Veto Tests: Causal Overlap (Zero-Overlap Honest 0%) & Stage Progression
# ---------------------------------------------------------------------------


def test_causal_overlap_zero_genuine_violation_and_clock_domain_guards() -> None:
    """Veto: zero-overlap trace honestly reports 0%; causal violation excluded; mixed clocks rejected."""
    domain = "npu:1:event_elapsed_ns"

    # 1. Strictly serial trace -> 0% overlap (never fabricated!).
    serial_ivs = (
        DeviceTimeInterval("comm_0", 1, "comm", domain, 0, 500, "c0"),
        DeviceTimeInterval("comm_1", 1, "comm", domain, 500, 1000, "c1"),
        DeviceTimeInterval("comp_0", 1, "compute", domain, 1000, 1600, "c0", ("comm_0",)),
        DeviceTimeInterval("comp_1", 1, "compute", domain, 1600, 2200, "c1", ("comm_1",)),
    )
    rep_zero = compute_causal_overlap(serial_ivs, rank=1, baseline_serial_us=2.2, overlapped_e2e_us=2.2)
    assert rep_zero.causal_intersection_ns == 0
    assert rep_zero.raw_intersection_ns == 0
    assert rep_zero.overlap_fraction_of_min == 0.0
    assert rep_zero.overlap_fraction_of_comm == 0.0
    assert rep_zero.zero_overlap is True
    assert rep_zero.verdict == "zero_overlap"

    # 2. Genuine causally independent overlap: comm_1 [500, 1000) overlaps comp_0 [500, 1200) -> 500 ns.
    ovl_ivs = (
        DeviceTimeInterval("comm_0", 1, "comm", domain, 0, 500, "c0"),
        DeviceTimeInterval("comp_0", 1, "compute", domain, 500, 1200, "c0", ("comm_0",)),
        DeviceTimeInterval("comm_1", 1, "comm", domain, 500, 1000, "c1"),
        DeviceTimeInterval("comp_1", 1, "compute", domain, 1200, 1900, "c1", ("comm_1",)),
    )
    rep_gain = compute_causal_overlap(ovl_ivs, rank=1, baseline_serial_us=2.4, overlapped_e2e_us=1.9)
    assert rep_gain.comm_union_ns == 1000
    assert rep_gain.compute_union_ns == 1400
    assert rep_gain.causal_intersection_ns == 500
    assert rep_gain.causal_violation_ns == 0
    assert rep_gain.overlap_fraction_of_min == pytest.approx(0.5)
    assert rep_gain.overlap_fraction_of_comm == pytest.approx(0.5)
    assert rep_gain.verdict == "genuine_overlap_with_e2e_gain"

    # Performance regression (overlapped slower than baseline despite local overlap) is explicitly distinct!
    rep_regressed = compute_causal_overlap(ovl_ivs, rank=1, baseline_serial_us=1.8, overlapped_e2e_us=1.9)
    assert rep_regressed.causal_intersection_ns == 500
    assert rep_regressed.protocol_correct is True
    assert rep_regressed.overlap_observed is True
    assert rep_regressed.wall_time_improved is False
    assert rep_regressed.performance_regressed is True
    assert rep_regressed.overlap_milestone_passed is False
    assert rep_regressed.verdict == "performance_regression"
    assert overlap_payload_passes_milestone(rep_regressed.to_dict()) is False

    # Local concurrency with neutral E2E wall time (no regression) is distinct from regression and gain!
    rep_local_neutral = compute_causal_overlap(ovl_ivs, rank=1, baseline_serial_us=1.9, overlapped_e2e_us=1.9)
    assert rep_local_neutral.causal_intersection_ns == 500
    assert rep_local_neutral.wall_time_improved is False
    assert rep_local_neutral.performance_regressed is False
    assert rep_local_neutral.verdict == "local_concurrency_no_e2e_gain"
    assert rep_local_neutral.overlap_milestone_passed is True
    assert overlap_payload_passes_milestone(rep_local_neutral.to_dict()) is True
    assert overlap_payload_passes_milestone(rep_zero.to_dict()) is False
    assert overlap_payload_passes_milestone(rep_gain.to_dict()) is True

    # 3. Dependent overlap (synchronization bug: comp_0 reads before comm_0 ends) -> causal_violation!
    buggy_ivs = (
        DeviceTimeInterval("comm_0", 1, "comm", domain, 0, 500, "c0"),
        DeviceTimeInterval("comp_0", 1, "compute", domain, 300, 900, "c0", ("comm_0",)),
    )
    rep_bug = compute_causal_overlap(buggy_ivs, rank=1)
    assert rep_bug.raw_intersection_ns == 200
    assert rep_bug.causal_intersection_ns == 0
    assert rep_bug.causal_violation_ns == 200
    assert rep_bug.verdict == "causal_violation"

    # 3b. Disjoint consumer-before-producer (comp_0 finishes before comm_0 even starts!) -> causal_violation!
    disjoint_bug_ivs = (
        DeviceTimeInterval("comm_0", 1, "comm", domain, 400, 800, "c0"),
        DeviceTimeInterval("comp_0", 1, "compute", domain, 100, 200, "c0", ("comm_0",)),
    )
    rep_disjoint_bug = compute_causal_overlap(disjoint_bug_ivs, rank=1)
    assert rep_disjoint_bug.raw_intersection_ns == 0
    assert rep_disjoint_bug.causal_intersection_ns == 0
    assert rep_disjoint_bug.causal_violation_ns == 700
    assert rep_disjoint_bug.verdict == "causal_violation"

    # 3c. Transitive causal violation (comm_0 -> comp_0 -> comp_1 where comp_1 starts during comm_0!).
    transitive_bug_ivs = (
        DeviceTimeInterval("comm_0", 1, "comm", domain, 0, 500, "c0"),
        DeviceTimeInterval("comp_0", 1, "compute", domain, 500, 700, "c0", ("comm_0",)),
        DeviceTimeInterval("comp_1", 1, "compute", domain, 300, 900, "c0", ("comp_0",)),
    )
    rep_trans = compute_causal_overlap(transitive_bug_ivs, rank=1)
    assert rep_trans.raw_intersection_ns == 200
    assert rep_trans.causal_intersection_ns == 0
    assert rep_trans.causal_violation_ns == 400
    assert rep_trans.verdict == "causal_violation"

    # 3d. Unknown depends_on target and cyclic dependency graphs are rejected fail-closed!
    with pytest.raises(ValueError, match="unknown depends_on target"):
        compute_causal_overlap(
            (
                DeviceTimeInterval("comm_0", 1, "comm", domain, 0, 500, "c0"),
                DeviceTimeInterval("comp_0", 1, "compute", domain, 500, 900, "c0", ("missing_producer",)),
            ),
            rank=1,
        )
    with pytest.raises(ValueError, match="cyclic causal dependency"):
        compute_causal_overlap(
            (
                DeviceTimeInterval("a", 1, "comm", domain, 0, 500, "c0", ("b",)),
                DeviceTimeInterval("b", 1, "compute", domain, 500, 900, "c0", ("a",)),
            ),
            rank=1,
        )

    # 4. Cross-rank or mixed-clock comparisons are forbidden!
    with pytest.raises(ValueError, match="cross-rank interval mixing forbidden"):
        compute_causal_overlap(
            (
                DeviceTimeInterval("comm_0", 0, "comm", "npu:0:event_elapsed_ns", 0, 500),
                DeviceTimeInterval("comp_0", 1, "compute", domain, 100, 600),
            ),
            rank=1,
        )
    with pytest.raises(ValueError, match="mixed clock domains"):
        compute_causal_overlap(
            (
                DeviceTimeInterval("comm_0", 1, "comm", "npu:1:clock_a", 0, 500),
                DeviceTimeInterval("comp_0", 1, "compute", "npu:1:clock_b", 100, 600),
            ),
            rank=1,
        )


def test_slowest_rank_p50_p95_and_three_stage_separation() -> None:
    """Verify slowest-rank P50/P95 after full drain and strict BF16 sync -> overlap -> low-bit separation."""
    domain = "npu:1:event_elapsed_ns"
    serial_rep = compute_causal_overlap(
        (
            DeviceTimeInterval("comm_0", 1, "comm", domain, 0, 500, "c0"),
            DeviceTimeInterval("comp_0", 1, "compute", domain, 500, 1000, "c0", ("comm_0",)),
        ),
        rank=1,
        baseline_serial_us=210.0,
        overlapped_e2e_us=210.0,
    )
    ovl_rep = compute_causal_overlap(
        (
            DeviceTimeInterval("comm_0", 1, "comm", domain, 0, 500, "c0"),
            DeviceTimeInterval("comp_0", 1, "compute", domain, 500, 1200, "c0", ("comm_0",)),
            DeviceTimeInterval("comm_1", 1, "comm", domain, 500, 1000, "c1"),
            DeviceTimeInterval("comp_1", 1, "compute", domain, 1200, 1900, "c1", ("comm_1",)),
        ),
        rank=1,
        baseline_serial_us=210.0,
        overlapped_e2e_us=145.0,
    )
    lb_rep = compute_causal_overlap(
        (
            DeviceTimeInterval("comm_0", 1, "comm", domain, 0, 300, "c0"),
            DeviceTimeInterval("comp_0", 1, "compute", domain, 300, 900, "c0", ("comm_0",)),
            DeviceTimeInterval("comm_1", 1, "comm", domain, 300, 600, "c1"),
            DeviceTimeInterval("comp_1", 1, "compute", domain, 900, 1500, "c1", ("comm_1",)),
        ),
        rank=1,
        baseline_serial_us=210.0,
        overlapped_e2e_us=114.0,
    )

    sync = summarize_slowest_rank_latencies(
        stage=ProtocolStage.SYNC_BASELINE,
        dtype="bf16",
        per_trial_rank_us=((180.0, 200.0), (190.0, 210.0), (220.0, 195.0), (185.0, 205.0), (195.0, 240.0)),
        full_group_drained=True,
        overlap_reports=(serial_rep,),
    )
    # Per-trial slowest rank values: [200, 210, 220, 205, 240] -> sorted [200, 205, 210, 220, 240]
    assert sync.slowest_rank_p50_us == pytest.approx(210.0)
    assert sync.slowest_rank_p95_us == pytest.approx(236.0)
    assert sync.wire_transport_proxy is False

    ovl = summarize_slowest_rank_latencies(
        stage=ProtocolStage.OVERLAP_ENABLED,
        dtype="bf16",
        per_trial_rank_us=((130.0, 140.0), (135.0, 145.0), (140.0, 150.0), (132.0, 142.0), (138.0, 160.0)),
        full_group_drained=True,
        overlap_reports=(ovl_rep,),
    )
    low_bit = summarize_slowest_rank_latencies(
        stage=ProtocolStage.LOW_BIT_CUTOVER,
        dtype="fp8",
        per_trial_rank_us=((100.0, 110.0), (102.0, 112.0), (105.0, 115.0), (104.0, 114.0), (108.0, 125.0)),
        full_group_drained=True,
        overlap_reports=(lb_rep,),
    )
    assert low_bit.wire_transport_proxy is True

    route, _ = minimal_dedup_counterexample_plans(hidden_dim=512, dtype="bf16")
    offers = build_handshake_offers_from_route(
        route,
        group_epoch=1,
        rank_map=(0, 1),
        backend=FabricBackend.HCOMM,
        sku="Ascend950DT_9582",
        direction=TransferDirection.UNIDIRECTIONAL,
        slot_capacity_bytes=route.record_bytes_per_packet,
        credit_depth=2,
    )
    session = DualDieProtocolSession(offers=offers, required_payload_bytes=route.record_bytes_per_packet)
    audits = session.execute_all_edges_pipelined(payload_bytes=route.record_bytes_per_packet)

    prog = evaluate_stage_progression(
        sku="Ascend950DT_9582",
        topology="2die_ub",
        backend=FabricBackend.HCOMM,
        direction=TransferDirection.UNIDIRECTIONAL,
        world_size=2,
        group_epoch=1,
        route_conservation=route,
        handshake=session.handshake,
        channel_audits=audits,
        sync_baseline_bf16=sync,
        overlap_enabled_bf16=ovl,
        low_bit_cutover=low_bit,
        low_bit_channel_audits=audits,
        numerical_parity_bf16_ok=True,
        numerical_parity_low_bit_ok=True,
    )
    assert prog.passed is True
    assert prog.protocol_correct is True
    assert prog.causal_overlap_observed is True
    assert prog.performance_improved is True
    assert prog.performance_regressed is False
    assert prog.verdict == "overlap_gain_verified"
    assert prog.overlap_speedup_x == pytest.approx(210.0 / 145.0)
    assert prog.low_bit_incremental_speedup_x == pytest.approx(145.0 / 114.0)
    assert prog.low_bit_vs_sync_speedup_x == pytest.approx(210.0 / 114.0)

    # R28 Veto 1: Fully serialized execution (0ns overlap) with regression (100us -> 125us, 0.8x) MUST FAIL!
    sync_100 = summarize_slowest_rank_latencies(
        stage=ProtocolStage.SYNC_BASELINE,
        dtype="bf16",
        per_trial_rank_us=((95.0, 100.0), (96.0, 100.0), (98.0, 100.0)),
        full_group_drained=True,
        overlap_reports=(serial_rep,),
    )
    serial_regressed_ovl = summarize_slowest_rank_latencies(
        stage=ProtocolStage.OVERLAP_ENABLED,
        dtype="bf16",
        per_trial_rank_us=((120.0, 125.0), (121.0, 125.0), (122.0, 125.0)),
        full_group_drained=True,
        overlap_reports=(
            compute_causal_overlap(
                (
                    DeviceTimeInterval("comm_0", 1, "comm", domain, 0, 500, "c0"),
                    DeviceTimeInterval("comp_0", 1, "compute", domain, 500, 1000, "c0", ("comm_0",)),
                ),
                rank=1,
                baseline_serial_us=100.0,
                overlapped_e2e_us=125.0,
            ),
        ),
    )
    prog_serial_reg = evaluate_stage_progression(
        sku="Ascend950DT_9582",
        topology="2die_ub",
        backend=FabricBackend.HCOMM,
        direction=TransferDirection.UNIDIRECTIONAL,
        world_size=2,
        group_epoch=1,
        route_conservation=route,
        handshake=session.handshake,
        channel_audits=audits,
        sync_baseline_bf16=sync_100,
        overlap_enabled_bf16=serial_regressed_ovl,
        numerical_parity_bf16_ok=True,
    )
    assert prog_serial_reg.protocol_correct is True
    assert prog_serial_reg.causal_overlap_observed is False
    assert prog_serial_reg.performance_improved is False
    assert prog_serial_reg.performance_regressed is True
    assert prog_serial_reg.verdict == "zero_overlap"
    assert prog_serial_reg.passed is False
    assert "overlap_stage_zero_causal_overlap" in prog_serial_reg.failure_reasons
    assert any("overlap_performance_regression" in r for r in prog_serial_reg.failure_reasons)

    # R28 Veto 2: Serialized execution (0ns overlap) even without regression MUST FAIL overlap milestone!
    serial_neutral_ovl = summarize_slowest_rank_latencies(
        stage=ProtocolStage.OVERLAP_ENABLED,
        dtype="bf16",
        per_trial_rank_us=((95.0, 100.0), (96.0, 100.0), (98.0, 100.0)),
        full_group_drained=True,
        overlap_reports=(serial_rep,),
    )
    prog_zero_ovl = evaluate_stage_progression(
        sku="Ascend950DT_9582",
        topology="2die_ub",
        backend=FabricBackend.HCOMM,
        direction=TransferDirection.UNIDIRECTIONAL,
        world_size=2,
        group_epoch=1,
        route_conservation=route,
        handshake=session.handshake,
        channel_audits=audits,
        sync_baseline_bf16=sync_100,
        overlap_enabled_bf16=serial_neutral_ovl,
        numerical_parity_bf16_ok=True,
    )
    assert prog_zero_ovl.protocol_correct is True
    assert prog_zero_ovl.causal_overlap_observed is False
    assert prog_zero_ovl.performance_regressed is False
    assert prog_zero_ovl.verdict == "zero_overlap"
    assert prog_zero_ovl.passed is False

    # R28 Veto 3: Positive overlap that still regresses E2E wall time MUST FAIL as performance_regression!
    pos_ovl_regressed = summarize_slowest_rank_latencies(
        stage=ProtocolStage.OVERLAP_ENABLED,
        dtype="bf16",
        per_trial_rank_us=((120.0, 125.0), (121.0, 125.0), (122.0, 125.0)),
        full_group_drained=True,
        overlap_reports=(ovl_rep,),
    )
    prog_pos_reg = evaluate_stage_progression(
        sku="Ascend950DT_9582",
        topology="2die_ub",
        backend=FabricBackend.HCOMM,
        direction=TransferDirection.UNIDIRECTIONAL,
        world_size=2,
        group_epoch=1,
        route_conservation=route,
        handshake=session.handshake,
        channel_audits=audits,
        sync_baseline_bf16=sync_100,
        overlap_enabled_bf16=pos_ovl_regressed,
        numerical_parity_bf16_ok=True,
    )
    assert prog_pos_reg.protocol_correct is True
    assert prog_pos_reg.causal_overlap_observed is True
    assert prog_pos_reg.performance_regressed is True
    assert prog_pos_reg.verdict == "performance_regression"
    assert prog_pos_reg.passed is False

    # Cannot conflate low-bit dtype into Stage 2 (overlap_enabled_bf16 must be BF16!).
    bad_ovl_int8 = summarize_slowest_rank_latencies(
        stage=ProtocolStage.OVERLAP_ENABLED,
        dtype="int8",
        per_trial_rank_us=((100.0, 110.0), (105.0, 112.0)),
        full_group_drained=True,
    )
    with pytest.raises(ValueError, match="overlap_enabled_bf16 must stay BF16"):
        evaluate_stage_progression(
            sku="Ascend950DT_9582",
            topology="2die_ub",
            backend=FabricBackend.HCOMM,
            direction=TransferDirection.UNIDIRECTIONAL,
            world_size=2,
            group_epoch=1,
            route_conservation=route,
            handshake=session.handshake,
            channel_audits=audits,
            sync_baseline_bf16=sync,
            overlap_enabled_bf16=bad_ovl_int8,
            numerical_parity_bf16_ok=True,
        )


def test_comm_fusion_plan_roundtrip_and_offline_dry_run() -> None:
    """CommFusionPlan round-trips via deterministic JSON and validates offline via dry_run_comm_fusion_plan."""
    plan = CommFusionPlan(
        sku="Ascend950DT_9582",
        backend=FabricBackend.HCOMM,
        direction=TransferDirection.UNIDIRECTIONAL,
        world_size=2,
        group_epoch=2,
        rank_map=(0, 1),
        expert_to_rank=(0, 0, 1, 1),
        assignments=(
            TokenRouteAssignment(src_rank=0, token_idx=0, expert_ids=(0, 1)),
            TokenRouteAssignment(src_rank=0, token_idx=1, expert_ids=(2, 3)),
        ),
        top_k=2,
        hidden_dim=1024,
        ffn_dim=512,
        dtype="bf16",
        low_bit_dtype="int8",
        phase="cold_dispatch",
        scale_packs_16b=0,
        slot_capacity_bytes=4096,
        credit_depth=2,
        reserved_control_slots=2,
    )
    text = dumps_comm_fusion_plan(plan)
    loaded = loads_comm_fusion_plan(text)
    assert loaded == plan and loaded.schema == COMM_FUSION_PLAN_SCHEMA

    dry = dry_run_comm_fusion_plan(loaded)
    assert dry["passed"] is True
    rc_dict = dry["route_conservation"]
    assert isinstance(rc_dict, dict)
    assert rc_dict["total_remote_wire_packets"] == 1
    assert rc_dict["total_remote_expanded_rows"] == 2

    # Unsupported hardware fabric (UBMEM on Ascend910_9362) fails closed in dry-run!
    bad_plan = replace(plan, sku="Ascend910_9362", backend=FabricBackend.UBMEM)
    dry_bad = dry_run_comm_fusion_plan(bad_plan)
    assert dry_bad["passed"] is False
    bad_reasons = dry_bad["failure_reasons"]
    assert isinstance(bad_reasons, list)
    assert any("backend_hardware_unsupported" in str(r) for r in bad_reasons)


def test_r43_low_bit_workload_quantizes_exact_bf16_source_past_chunk_31() -> None:
    """R43 Veto: low-bit cutover quantizes the exact BF16 source workload even for num_chunks > 31 (e.g. 36)."""
    num_chunks = 36
    scale = compute_low_bit_symmetric_scale(num_chunks)
    bf16_refs = [bf16_chunk_reference_value(c) for c in range(num_chunks)]
    assert bf16_refs[31] == pytest.approx(4.0)
    assert bf16_refs[35] == pytest.approx(4.5)

    # Quantize exact BF16 source and dequantize back; every chunk 0..35 matches within declared budget.
    quant_codes = [quantize_bf16_value_symmetric_int8(val, scale) for val in bf16_refs]
    # Adjacent chunks remain distinct (preventing silent slot aliasing across all 36 chunks).
    assert len(set(quant_codes)) == num_chunks
    dequant_outputs = [float(q) * scale for q in quant_codes]

    ok_int8, proxy_int8, scale_int8, max_err_int8 = verify_matched_low_bit_workload(
        num_chunks=num_chunks,
        low_bit_dtype="int8",
        observed_dequant_outputs=dequant_outputs,
    )
    assert ok_int8 is True
    assert proxy_int8 is False
    assert scale_int8 == pytest.approx(scale)
    assert max_err_int8 <= 0.5 * scale + 1e-12

    # Wire-proxy distinction stays explicit for fp8.
    ok_fp8, proxy_fp8, _scale_fp8, _max_err_fp8 = verify_matched_low_bit_workload(
        num_chunks=num_chunks,
        low_bit_dtype="fp8",
        observed_dequant_outputs=dequant_outputs,
    )
    assert ok_fp8 is True
    assert proxy_fp8 is True

    # Old c % 31 divergence at chunk 31 (0.125 instead of 4.0) MUST fail parity against BF16 reference!
    diverged_outputs = [
        (float((c % 31) + 1) * 0.125) if c >= 31 else dequant_outputs[c]
        for c in range(num_chunks)
    ]
    assert abs(diverged_outputs[31] - bf16_refs[31]) > low_bit_quantization_error_budget(bf16_refs[31], scale)
    ok_div, _proxy_div, _scale_div, err_div = verify_matched_low_bit_workload(
        num_chunks=num_chunks,
        low_bit_dtype="int8",
        observed_dequant_outputs=diverged_outputs,
    )
    assert ok_div is False
    assert err_div == pytest.approx(4.5 - 0.625)


def test_r29_comm_fusion_bench_resolves_exact_allocated_pair_topology_and_rejects_sku_override() -> None:
    """R29 Veto: non-UB pair on a machine with UB elsewhere is NOT classified as 2die_ub; SKU override rejected."""
    four_die_smi = (
        "| npu-smi 26.2.0 Version: 26.2.0 |\n"
        "| NPU Name      | Health    | Power(W) Temp(C) |\n"
        "| Bus-Id        | AICore(%) | HBM-Usage(MB)    |\n"
        "+===============+===========+=================+\n"
        "| 0 Ascend950DT | OK        | 390.0 48        |\n"
        "| 0000:C1:00.0  | 0         | 4860 / 98304    |\n"
        "+===============+===========+=================+\n"
        "| 1 Ascend950DT | OK        | 391.0 49        |\n"
        "| 0000:C2:00.0  | 0         | 4862 / 98304    |\n"
        "+===============+===========+=================+\n"
        "| 2 Ascend950DT | OK        | 392.0 47        |\n"
        "| 0000:C3:00.0  | 0         | 4864 / 98304    |\n"
        "+===============+===========+=================+\n"
        "| 3 Ascend950DT | OK        | 393.0 48        |\n"
        "| 0000:C4:00.0  | 0         | 4866 / 98304    |\n"
        "+===============+===========+=================+\n"
    )
    mixed_topo = (
        "        NPU0  NPU1  NPU2  NPU3\n"
        "NPU0    X     UB    HCCS  HCCS\n"
        "NPU1    UB    X     HCCS  HCCS\n"
        "NPU2    HCCS  HCCS  X     HCCS\n"
        "NPU3    HCCS  HCCS  HCCS  X\n"
    )
    # Pair (0, 1) has exact bidirectional UB link -> 2die_ub.
    sku_ub, topo_ub, dies_ub = resolve_allocated_dies_sku_and_topology(four_die_smi, mixed_topo, (0, 1))
    assert sku_ub == "Ascend950DT_9582"
    assert topo_ub == "2die_ub"
    assert dies_ub == (0, 1)

    # Pair (2, 3) on the SAME machine has HCCS, NOT UB -> MUST report 2die_hccs (never 2die_ub)!
    sku_hccs, topo_hccs, dies_hccs = resolve_allocated_dies_sku_and_topology(four_die_smi, mixed_topo, (2, 3))
    assert sku_hccs == "Ascend950DT_9582"
    assert topo_hccs == "2die_hccs"
    assert dies_hccs == (2, 3)

    # Cross-pair (0, 2) also has HCCS, NOT UB!
    _, topo_cross, _ = resolve_allocated_dies_sku_and_topology(four_die_smi, mixed_topo, (0, 2))
    assert topo_cross == "2die_hccs"

    # Single allocated die -> 1die (never 2die_ub!).
    _, topo_1die, _ = resolve_allocated_dies_sku_and_topology(four_die_smi, mixed_topo, (0,))
    assert topo_1die == "1die"

    # User-supplied explicit_sku CANNOT override observed hardware SKU!
    with pytest.raises(RuntimeError, match="contradicts observed hardware SKU"):
        resolve_allocated_dies_sku_and_topology(
            four_die_smi, mixed_topo, (0, 1), explicit_sku="Ascend910_9362"
        )

    # Asymmetric link matrix cell fails closed.
    asym_topo = (
        "        NPU0  NPU1\n"
        "NPU0    X     UB\n"
        "NPU1    HCCS  X\n"
    )
    with pytest.raises(RuntimeError, match="asymmetric npu-smi topo link"):
        resolve_allocated_dies_sku_and_topology(four_die_smi, asym_topo, (0, 1))

    # Runtime protocol event auditor also catches direct chunk parity failure without count synthesis.
    offers = build_handshake_offers_from_route(
        compute_route_conservation(
            world_size=2,
            expert_to_rank=(0, 0, 1, 1),
            assignments=(TokenRouteAssignment(src_rank=0, token_idx=0, expert_ids=(0, 2)),),
            top_k=2,
            hidden_dim=128,
            dtype="bf16",
        ),
        group_epoch=1,
        rank_map=(0, 1),
        backend=FabricBackend.HCOMM,
        sku="Ascend950DT_9582",
        direction=TransferDirection.UNIDIRECTIONAL,
        slot_capacity_bytes=4096,
        credit_depth=2,
    )
    r0_e, r1_e = _build_observed_pipelined_events(epoch=1, num_chunks=1, depth=2, payload_bytes=256)
    r1_bad_parity = [replace(ev, parity_ok=False) if ev.kind == "compute_completed" else ev for ev in r1_e]
    _, parity_audits = audit_runtime_protocol_events(
        offers=offers,
        runtime_events=merge_rank_protocol_event_logs(r0_e, r1_bad_parity),
        required_payload_bytes=256,
    )
    assert parity_audits[0].aborted is True
    assert parity_audits[0].drained_clean is False
    assert any("CHUNK_PARITY_FAILED" in r for r in parity_audits[0].reasons)

    # Credit-return ACK arriving on chunk 0 BEFORE receiver compute_completed MUST abort (even when set is empty!).
    r1_no_complete = [ev for ev in r1_e if ev.kind != "compute_completed"]
    _, early_ack_audits = audit_runtime_protocol_events(
        offers=offers,
        runtime_events=merge_rank_protocol_event_logs(r0_e, r1_no_complete),
        required_payload_bytes=256,
    )
    assert early_ack_audits[0].aborted is True
    assert early_ack_audits[0].drained_clean is False
    assert any("ACK_BEFORE_COMPUTE_COMPLETED" in r for r in early_ack_audits[0].reasons)


def test_r2_13_timed_wire_protocol_equivalence_and_independent_low_bit_stage_audit() -> None:
    """R2-13: timed overlap & low-bit trials execute the exact same wire protocol (headers + ACKs + empty-peer),
    host event recording never alters wire execution, and BOTH overlap & low-bit stages are audited independently."""
    # 1. Structural AST proof on _run_pipelined_overlap_once in comm_fusion_bench.py:
    #    ZERO wire broadcasts (hdr_bufs / ack_bufs / empty_peer_ctrl_buf / dist.broadcast) may be gated by
    #    `if record_protocol_events:`; and unconditional wire broadcasts MUST exist outside logging branches!
    bench_path = (
        Path(__file__).resolve().parents[2]
        / "mindie_agent"
        / "kernel"
        / "target_kit"
        / "comm_fusion_bench.py"
    )
    tree = ast.parse(bench_path.read_text(encoding="utf-8"), filename=str(bench_path))
    target_fn: ast.FunctionDef | None = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_run_pipelined_overlap_once":
            target_fn = node
            break
    assert target_fn is not None, "_run_pipelined_overlap_once not found in comm_fusion_bench.py"

    def _expr_mentions_record_flag(expr: ast.AST) -> bool:
        return any(isinstance(n, ast.Name) and n.id == "record_protocol_events" for n in ast.walk(expr))

    def _broadcast_arg_names(stmt: ast.AST) -> list[str]:
        found: list[str] = []
        for call in ast.walk(stmt):
            if (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and call.func.attr == "broadcast"
                and call.args
            ):
                arg0 = call.args[0]
                names = [n.id for n in ast.walk(arg0) if isinstance(n, ast.Name)]
                found.append(names[0] if names else "<expr>")
        return found

    gated_broadcasts: list[str] = []
    for sub in ast.walk(target_fn):
        if isinstance(sub, ast.If) and _expr_mentions_record_flag(sub.test):
            for body_stmt in sub.body:
                gated_broadcasts.extend(_broadcast_arg_names(body_stmt))
    assert gated_broadcasts == [], (
        f"R2-13 violation: wire broadcasts MUST NOT be gated by record_protocol_events, found {gated_broadcasts}"
    )

    all_broadcasts = _broadcast_arg_names(target_fn)
    assert "hdr_bufs" in all_broadcasts, f"expected unconditional hdr_bufs broadcast, got {all_broadcasts}"
    assert "ack_bufs" in all_broadcasts, f"expected unconditional ack_bufs broadcast, got {all_broadcasts}"
    assert "empty_peer_ctrl_buf" in all_broadcasts, (
        f"expected unconditional empty_peer_ctrl_buf broadcast, got {all_broadcasts}"
    )

    # 2. Independent stage protocol auditing via audit_stage_protocol_histories + evaluate_stage_progression:
    domain = "npu:1:event_elapsed_ns"
    serial_rep = compute_causal_overlap(
        (
            DeviceTimeInterval("comm_0", 1, "comm", domain, 0, 500, "c0"),
            DeviceTimeInterval("comp_0", 1, "compute", domain, 500, 1000, "c0", ("comm_0",)),
        ),
        rank=1,
        baseline_serial_us=210.0,
        overlapped_e2e_us=210.0,
    )
    ovl_rep = compute_causal_overlap(
        (
            DeviceTimeInterval("comm_0", 1, "comm", domain, 0, 500, "c0"),
            DeviceTimeInterval("comp_0", 1, "compute", domain, 500, 1200, "c0", ("comm_0",)),
            DeviceTimeInterval("comm_1", 1, "comm", domain, 500, 1000, "c1"),
            DeviceTimeInterval("comp_1", 1, "compute", domain, 1200, 1900, "c1", ("comm_1",)),
        ),
        rank=1,
        baseline_serial_us=210.0,
        overlapped_e2e_us=145.0,
    )
    lb_rep = compute_causal_overlap(
        (
            DeviceTimeInterval("comm_0", 1, "comm", domain, 0, 300, "c0"),
            DeviceTimeInterval("comp_0", 1, "compute", domain, 300, 900, "c0", ("comm_0",)),
            DeviceTimeInterval("comm_1", 1, "comm", domain, 300, 600, "c1"),
            DeviceTimeInterval("comp_1", 1, "compute", domain, 900, 1500, "c1", ("comm_1",)),
        ),
        rank=1,
        baseline_serial_us=210.0,
        overlapped_e2e_us=114.0,
    )
    route, _ = minimal_dedup_counterexample_plans(hidden_dim=128, dtype="bf16")
    # Build matching 15-field handshake rows for 1-chunk unidirectional (0 -> 1), world_size=2, epoch=1, proto=1.
    handshake_rows = [
        [0, 2, 1, 1, 0, 1, 0, 1, 0, 0, 4096, 2, 2, 1, 1],
        [1, 2, 1, 1, 0, 1, 0, 0, 1, 0, 4096, 2, 2, 1, 1],
    ]
    r0_bf16, r1_bf16 = _build_observed_pipelined_events(epoch=1, num_chunks=1, depth=2, payload_bytes=256)
    r0_lb, r1_lb = _build_observed_pipelined_events(epoch=1, num_chunks=1, depth=2, payload_bytes=128)
    bf16_events = merge_rank_protocol_event_logs(r0_bf16, r1_bf16)
    lb_clean_events = merge_rank_protocol_event_logs(r0_lb, r1_lb)

    hs_ok, ovl_audits, lb_audits = audit_stage_protocol_histories(
        handshake_rows=handshake_rows,
        overlap_bf16_events=bf16_events,
        bf16_payload_bytes=256,
        low_bit_events=lb_clean_events,
        low_bit_dtype="int8",
        low_bit_payload_bytes=128,
        backend=FabricBackend.HCOMM,
        sku="Ascend950DT_9582",
        direction=TransferDirection.UNIDIRECTIONAL,
        layout="row_major",
        registration_scope="2die_ub",
    )
    assert hs_ok.accepted is True
    assert all(a.drained_clean and not a.aborted for a in ovl_audits)
    assert all(a.drained_clean and not a.aborted for a in lb_audits)

    sync = summarize_slowest_rank_latencies(
        stage=ProtocolStage.SYNC_BASELINE,
        dtype="bf16",
        per_trial_rank_us=((200.0, 210.0), (205.0, 215.0)),
        full_group_drained=True,
        overlap_reports=(serial_rep,),
    )
    ovl = summarize_slowest_rank_latencies(
        stage=ProtocolStage.OVERLAP_ENABLED,
        dtype="bf16",
        per_trial_rank_us=((140.0, 145.0), (142.0, 148.0)),
        full_group_drained=True,
        overlap_reports=(ovl_rep,),
        wire_protocol_active=True,
        channel_audits=ovl_audits,
    )
    lb = summarize_slowest_rank_latencies(
        stage=ProtocolStage.LOW_BIT_CUTOVER,
        dtype="int8",
        per_trial_rank_us=((110.0, 114.0), (112.0, 116.0)),
        full_group_drained=True,
        overlap_reports=(lb_rep,),
        wire_protocol_active=True,
        channel_audits=lb_audits,
    )

    # 2a. Clean BF16 + clean low-bit audits pass and serialize both audit tuples cleanly.
    prog_ok = evaluate_stage_progression(
        sku="Ascend950DT_9582",
        topology="2die_ub",
        backend=FabricBackend.HCOMM,
        direction=TransferDirection.UNIDIRECTIONAL,
        world_size=2,
        group_epoch=1,
        route_conservation=route,
        handshake=hs_ok,
        channel_audits=ovl_audits,
        sync_baseline_bf16=sync,
        overlap_enabled_bf16=ovl,
        low_bit_cutover=lb,
        low_bit_channel_audits=lb_audits,
        numerical_parity_bf16_ok=True,
        numerical_parity_low_bit_ok=True,
    )
    assert prog_ok.passed is True
    assert prog_ok.protocol_correct is True
    assert len(prog_ok.low_bit_channel_audits) == len(lb_audits)
    assert prog_ok.to_dict()["overlap_enabled_bf16"]["wire_protocol_active"] is True
    assert prog_ok.to_dict()["low_bit_cutover"]["wire_protocol_active"] is True

    # 2b. Veto: missing low_bit_channel_audits when low_bit_cutover is present MUST fail closed!
    lb_no_audits = summarize_slowest_rank_latencies(
        stage=ProtocolStage.LOW_BIT_CUTOVER,
        dtype="int8",
        per_trial_rank_us=((110.0, 114.0), (112.0, 116.0)),
        full_group_drained=True,
        overlap_reports=(lb_rep,),
        wire_protocol_active=True,
    )
    prog_missing_lb_audit = evaluate_stage_progression(
        sku="Ascend950DT_9582",
        topology="2die_ub",
        backend=FabricBackend.HCOMM,
        direction=TransferDirection.UNIDIRECTIONAL,
        world_size=2,
        group_epoch=1,
        route_conservation=route,
        handshake=hs_ok,
        channel_audits=ovl_audits,
        sync_baseline_bf16=sync,
        overlap_enabled_bf16=ovl,
        low_bit_cutover=lb_no_audits,
        numerical_parity_bf16_ok=True,
        numerical_parity_low_bit_ok=True,
    )
    assert prog_missing_lb_audit.passed is False
    assert prog_missing_lb_audit.protocol_correct is False
    assert "low_bit_stage_missing_channel_audits" in prog_missing_lb_audit.failure_reasons

    # 2c. Veto: corrupted low-bit ACK/protocol history fails even when BF16 overlap audit is 100% clean!
    r0_lb_corrupt = [ev for ev in r0_lb if ev.kind != "credit_returned"]
    _, _, lb_bad_audits = audit_stage_protocol_histories(
        handshake_rows=handshake_rows,
        overlap_bf16_events=bf16_events,
        bf16_payload_bytes=256,
        low_bit_events=merge_rank_protocol_event_logs(r0_lb_corrupt, r1_lb),
        low_bit_dtype="int8",
        low_bit_payload_bytes=128,
        backend=FabricBackend.HCOMM,
        sku="Ascend950DT_9582",
        direction=TransferDirection.UNIDIRECTIONAL,
        layout="row_major",
        registration_scope="2die_ub",
    )
    assert any(not a.drained_clean for a in lb_bad_audits)
    prog_bad_lb = evaluate_stage_progression(
        sku="Ascend950DT_9582",
        topology="2die_ub",
        backend=FabricBackend.HCOMM,
        direction=TransferDirection.UNIDIRECTIONAL,
        world_size=2,
        group_epoch=1,
        route_conservation=route,
        handshake=hs_ok,
        channel_audits=ovl_audits,
        sync_baseline_bf16=sync,
        overlap_enabled_bf16=ovl,
        low_bit_cutover=lb,
        low_bit_channel_audits=lb_bad_audits,
        numerical_parity_bf16_ok=True,
        numerical_parity_low_bit_ok=True,
    )
    assert prog_bad_lb.passed is False
    assert prog_bad_lb.protocol_correct is False
    assert any("low_bit_channel_not_drained" in r for r in prog_bad_lb.failure_reasons)

    # 2d. Veto: wire_protocol_active=False on overlap OR low-bit stage MUST fail closed!
    ovl_inactive = summarize_slowest_rank_latencies(
        stage=ProtocolStage.OVERLAP_ENABLED,
        dtype="bf16",
        per_trial_rank_us=((140.0, 145.0), (142.0, 148.0)),
        full_group_drained=True,
        overlap_reports=(ovl_rep,),
        wire_protocol_active=False,
        channel_audits=ovl_audits,
    )
    prog_ovl_inactive = evaluate_stage_progression(
        sku="Ascend950DT_9582",
        topology="2die_ub",
        backend=FabricBackend.HCOMM,
        direction=TransferDirection.UNIDIRECTIONAL,
        world_size=2,
        group_epoch=1,
        route_conservation=route,
        handshake=hs_ok,
        channel_audits=ovl_audits,
        sync_baseline_bf16=sync,
        overlap_enabled_bf16=ovl_inactive,
        numerical_parity_bf16_ok=True,
    )
    assert prog_ovl_inactive.passed is False
    assert prog_ovl_inactive.protocol_correct is False
    assert "overlap_stage_wire_protocol_disabled" in prog_ovl_inactive.failure_reasons

    lb_inactive = summarize_slowest_rank_latencies(
        stage=ProtocolStage.LOW_BIT_CUTOVER,
        dtype="int8",
        per_trial_rank_us=((110.0, 114.0), (112.0, 116.0)),
        full_group_drained=True,
        overlap_reports=(lb_rep,),
        wire_protocol_active=False,
        channel_audits=lb_audits,
    )
    prog_lb_inactive = evaluate_stage_progression(
        sku="Ascend950DT_9582",
        topology="2die_ub",
        backend=FabricBackend.HCOMM,
        direction=TransferDirection.UNIDIRECTIONAL,
        world_size=2,
        group_epoch=1,
        route_conservation=route,
        handshake=hs_ok,
        channel_audits=ovl_audits,
        sync_baseline_bf16=sync,
        overlap_enabled_bf16=ovl,
        low_bit_cutover=lb_inactive,
        low_bit_channel_audits=lb_audits,
        numerical_parity_bf16_ok=True,
        numerical_parity_low_bit_ok=True,
    )
    assert prog_lb_inactive.passed is False
    assert prog_lb_inactive.protocol_correct is False
    assert "low_bit_stage_wire_protocol_disabled" in prog_lb_inactive.failure_reasons
