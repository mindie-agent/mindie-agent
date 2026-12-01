# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed MoE transport physics and its registry descriptor."""

from collections import Counter
from dataclasses import dataclass, replace
from itertools import pairwise
from math import ceil
from typing import cast

from mindie_agent.sim.ir import ResolvedHardwareEnv
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TheoreticalLowerBound,
    UrmaQueueEntry,
    UrmaQueueTrace,
)
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    LeafExecutionProgram,
    LeafStageSpec,
    MemoryFootprintDelta,
    NativePeerProtocolSpec,
    PipeCapTerm,
    ResourceWorkTerms,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import MoeDispatchKernelSpec
from mindie_agent.sim.ir.physical_plan import HcclCommGroup, PhysicalKernelOp
from mindie_agent.sim.prediction.program.stages import NativeProgram
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.schema.common import align_up, dtype_bytes

_DEEP_EP = frozenset({"moe_deepep_low_latency", "moe_deepep_normal"})
_COLLECTIVES = frozenset({"moe_alltoallv", "moe_alltoall", "moe_allgather_dispatch", "moe_reducescatter_combine"})
_MX4 = frozenset({"mxfp4", "mx_fp4", "mxfp4_e2m1"})
_MX8 = frozenset({"mxfp8", "mx_fp8", "mxfp8_e4m3"})


def _payload_row(spec, dtype, local_tokens):
    if dtype in _MX4 | _MX8:
        blocks = ceil(spec.hidden_size / 32)
        return blocks * (16 if dtype in _MX4 else 32), blocks
    scales = spec.activation_scale_bytes
    if scales and (not local_tokens or scales % local_tokens):
        raise ValueError("moe_transport_non_integral_scale_row")
    return ceil(spec.hidden_size * dtype_bytes(dtype)), scales // local_tokens if scales else 0


@dataclass(frozen=True, slots=True)
class _RankTraffic:
    sent: tuple[int, ...]
    received: tuple[int, ...]
    local: int
    reductions: int = 0

    def exchange(self, stage, row_bytes, link, *, reductions=()):
        sent, received = sum(self.sent), sum(self.received)
        wire = max(sent, received) * row_bytes
        read = (sent + self.local) * row_bytes
        write = (received + self.local) * row_bytes
        caps, startup = link.service(wire, max((*self.sent, *self.received), default=0) * row_bytes)
        return LeafStageSpec(stage, ResourceWorkTerms(
            aiv_ops_by_dtype=reductions, hbm_read_bytes=read, hbm_write_bytes=write, hccl_bytes=wire,
        ), latency_ms=startup, caps=caps)


@dataclass(frozen=True, slots=True)
class _Link:
    peak: float = 0.0
    rate: float = 0.0
    pair_rate: float = 0.0
    startup: float = 0.0

    def service(self, wire, max_peer):
        if not wire:
            return (), 0.0
        if not self.rate:
            raise ValueError("moe_transport_missing_fabric_binding")
        rate = min(self.rate, wire * self.pair_rate / max_peer) if self.pair_rate else self.rate
        return (PipeCapTerm("hccl", rate),), self.startup


def _link(hw: ResolvedHardwareEnv, group: HcclCommGroup | None, deep: bool) -> _Link:
    if group is None or group.fabric_tier is None:
        return _Link()
    tier = hw.fabric.tier(group.fabric_tier) if hw.fabric else None
    overlay = next((row for row in hw.links if row.fabric_tier == group.fabric_tier), None)
    if tier is None and overlay is None:
        raise ValueError(f"moe_transport_unknown_fabric_tier:{group.fabric_tier}")
    peak = group.effective_rank_peak_gbps or (
        (overlay.physical_peak_gbps or overlay.bw_gbps) if overlay else tier.aggregate_physical_peak_gbps(len(group.ranks))
    )
    if tier:
        single_rate = tier.service_bw_gbps
        rate = peak * single_rate / tier.physical_peak_gbps
        propagation = tier.latency_us + tier.switch_hops * tier.switch_hop_latency_us
    else:
        single_rate = rate = overlay.bw_gbps
        propagation = overlay.latency_us
    primitive = "P19_direct_peer_window" if deep else "P18_hccl_collective_band"
    metric = "peer_bytes_per_s" if deep else "link_bytes_per_s"
    band = hw.primitive_band(primitive, metric, mode=group.fabric_tier)
    if band is not None:
        measured = band / 1e9
        rate *= min(1.0, measured / single_rate)
        single_rate = min(single_rate, measured)
    startup = hw.primitive_band(primitive, "status_sync_ns" if deep else "startup_blocked_ns", mode=group.fabric_tier)
    pair_rate = single_rate * (tier.rails if tier else 1) if group.link_semantics == "per_pair" else 0.0
    return _Link(peak, min(peak, rate) * 1e6, pair_rate * 1e6, max(propagation / 1e3, (startup or 0) / 1e6))


def _routed_traffic(spec: MoeDispatchKernelSpec, rank: int, peers: int) -> _RankTraffic:
    routing = spec.routing
    deep = spec.variant in _DEEP_EP
    combine = spec.stage == "combine"
    if routing is None or not routing.ordered_routes:
        if peers > 1 and (spec.tokens or (routing and routing.global_routed_tokens)):
            raise ValueError("moe_transport_requires_ordered_routes")
        local = routing.local_received_tokens if routing else spec.tokens
        return _RankTraffic((0,) * peers, (0,) * peers, local)

    outgoing, incoming, token_destinations = Counter(), Counter(), Counter()
    seen = set()
    local = reductions = 0
    for route in routing.ordered_routes:
        src, dst = route.source_rank, route.destination_rank
        if rank not in (src, dst):
            continue
        if deep:
            key = src, route.token_index, dst
            if key in seen:
                reductions += int(combine and dst == rank)
                continue
            seen.add(key)
            if combine and src == rank:
                token_destinations[route.token_index] += 1
        if src == dst:
            local += 1
        elif src == rank:
            outgoing[dst] += 1
        else:
            incoming[src] += 1
    sent, received = (incoming, outgoing) if combine else (outgoing, incoming)
    reductions += sum(count - 1 for count in token_destinations.values())
    return _RankTraffic(tuple(sent[i] for i in range(peers)), tuple(received[i] for i in range(peers)), local, reductions)


def _deep_queue(op, spec, group, traffic, row, link):
    # URMA WQEs reserve four 64 B blocks and encode up to six 32 B data descriptors.
    # UBMEM peer copies bypass SQ/CQ submission.
    urma = group.transport == "URMA"
    submissions = []
    drains = []
    for peer_index, count in enumerate(traffic.sent):
        if not count:
            continue
        peer = group.ranks[peer_index]
        if not urma:
            submissions.append(UrmaQueueEntry(peer, peer, 0, 1, 1, peer, count * row, "UBMEM"))
            continue
        completion_count = ceil(count / 6)
        drains.append((peer, completion_count))
        for batch, start in enumerate(range(0, count, 6)):
            rows = min(6, count - start)
            submissions.append(UrmaQueueEntry(peer, peer, 4 * batch, ceil((48 + 32 * rows) / 64), 4, peer, rows * row))
    return NativePeerProtocolSpec(
        "urma_peer" if urma else "ubmem_peer", group.ranks, op.occurrence_key[2], row,
        max(1, len(submissions)), link.startup, spec.status_bytes, spec.comm_quant_mode,
        spec.independent_buffers, UrmaQueueTrace(tuple(submissions), tuple(drains)),
        incoming_peer_ranks=tuple(peer for peer, count in zip(group.ranks, traffic.received, strict=True) if count),
    )


def _deep_stages(op, spec, group, traffic, payload, scales, link):
    routing = spec.routing
    if routing is None:
        raise ValueError("deepep_requires_routing_realization")
    top_k = routing.top_k
    cached = any(port.port_name == "cached_handle" for port in op.input_ports)
    if spec.stage == "combine":
        row = 2 * spec.hidden_size + align_up(4 * top_k, 32)
        if group and group.transport == "URMA" and 16 * (len(group.ranks) - 1) * ceil(spec.tokens / 8) + 4 > 65536:
            raise ValueError("deepep_combine_sq_capacity_exceeded")
    else:
        metadata_bytes = 4 * top_k if cached else align_up(8 * top_k, 32) + 4 * top_k + 4
        row = payload + align_up(scales, 32) + align_up(metadata_bytes, 32)
    exchange = traffic.exchange("peer_arrival", row, link)
    work = exchange.work
    native = _deep_queue(op, spec, group, traffic, row, link) if group and work.hccl_bytes else None
    submissions = native.queue_trace.submissions if native and group.transport == "URMA" else ()
    issue = LeafStageSpec("issue_done", ResourceWorkTerms(hbm_read_bytes=work.hbm_read_bytes,
                                                        hbm_write_bytes=64 * sum(entry.wqebb_count for entry in submissions)))
    arrival = replace(exchange, work=ResourceWorkTerms(hccl_bytes=work.hccl_bytes))
    drain = LeafStageSpec("drain_done", ResourceWorkTerms(hbm_read_bytes=64 * len(submissions)))
    reductions = (("bf16", traffic.reductions * spec.hidden_size),) if traffic.reductions else ()
    consumer = LeafStageSpec("consumer_ready", ResourceWorkTerms(hbm_write_bytes=work.hbm_write_bytes,
                                                                  aiv_ops_by_dtype=reductions), keep_empty=True)
    return (issue, arrival, drain, consumer), native


def _stages(op, spec, hw):
    group = op.hccl_group
    routing = spec.routing
    peers = len(group.ranks) if group else routing.ep_world_size if routing else 1
    rank = group.ranks.index(op.occurrence_key[2]) if group else 0
    if routing and peers != routing.ep_world_size:
        raise ValueError("moe_transport_ep_group_mismatch")
    if routing and (spec.is_draft_model or routing.is_draft_layer) and routing.routing_policy == "source_force_eplb":
        raise ValueError("moe_transport_draft_force_eplb_realization")
    deep = spec.variant in _DEEP_EP
    link = _link(hw, group, deep)
    combining = spec.stage == "combine"
    dtype = spec.combine_dtype if combining else spec.dispatch_dtype
    payload, scales = _payload_row(spec, dtype, routing.local_input_tokens if routing else spec.tokens)
    if combining:
        scales = scales if dtype in _MX4 | _MX8 else 0
    if spec.variant in {"moe_allgather_dispatch", "moe_reducescatter_combine"}:
        rows = tuple(0 if index == rank else spec.tokens for index in range(peers))
        traffic = _RankTraffic(rows, rows, spec.tokens)
        nreduce = sum(rows) * spec.hidden_size if combining else 0
        precision = cast(ComputePrecision, {"bfloat16": "bf16", "float16": "fp16"}.get(dtype, dtype))
        reductions = ((precision, nreduce),) if nreduce else ()
        stage = traffic.exchange(spec.variant, payload + scales, link, reductions=reductions)
        # AllGather reads its local shard once. ReduceScatter reads the full input
        # and writes only its local reduced shard.
        local_bytes = spec.tokens * (payload + scales)
        stage = replace(stage, work=replace(stage.work,
            hbm_read_bytes=stage.work.hbm_read_bytes if combining else local_bytes,
            hbm_write_bytes=local_bytes if combining else stage.work.hbm_write_bytes,
        ))
        return (stage,), None, link

    traffic = _routed_traffic(spec, rank, peers)
    if deep:
        stages, native = _deep_stages(op, spec, group, traffic, payload, scales, link)
        return stages, native, link
    if spec.variant == "moe_alltoallv" and not combining and routing and peers > 1:
        counts = tuple(int(peer != rank) for peer in range(peers))
        hist = _RankTraffic(counts, counts, 1).exchange("expert_counts_allgather", 4 * routing.num_physical_experts, link)
        # AllGather reads the local count vector once even though all EP peers receive it.
        hist = replace(hist, work=replace(hist.work, hbm_read_bytes=4 * routing.num_physical_experts))
        scale_stage = (traffic.exchange("scales_alltoallv", scales, link),) if scales else ()
        return (hist, *scale_stage, traffic.exchange("values_alltoallv", payload, link)), None, link
    return (traffic.exchange(spec.stage, payload + scales, link),), None, link


class MoeTransportLeaf:
    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        if op.spec.kind != "moe_dispatch":
            raise ValueError("moe_transport_requires_dispatch_spec")
        spec = op.spec
        if spec.variant not in _COLLECTIVES | _DEEP_EP or spec.stage not in {"dispatch", "combine"}:
            raise ValueError(f"moe_transport_unsupported_variant:{spec.variant}:{spec.stage}")
        stages, native, link = _stages(op, spec, hw)
        edges = tuple(SyncEdge(left.stage_id, right.stage_id) for left, right in pairwise(stages))
        work = ResourceWorkTerms(
            aiv_ops_by_dtype=tuple(term for stage in stages for term in stage.work.aiv_ops_by_dtype),
            hbm_read_bytes=sum(stage.work.hbm_read_bytes for stage in stages),
            hbm_write_bytes=sum(stage.work.hbm_write_bytes for stage in stages),
            hccl_bytes=sum(stage.work.hccl_bytes for stage in stages),
        )
        arch = hw.microarch
        read_rate = arch.hbm_read_gbps if arch else hw.hbm_peak_gbps
        write_rate = arch.hbm_write_gbps if arch else hw.hbm_peak_gbps
        alpha = arch.hbm_rw_alpha if arch else 1.0
        read, write = work.hbm_read_bytes / (read_rate * 1000), work.hbm_write_bytes / (write_rate * 1000)
        hbm = max(read + alpha * write, write + alpha * read)
        vector = work.vector_time_us(dict(hw.vector_peaks_tflops))
        wire = work.hccl_bytes / (link.peak * 1000) if work.hccl_bytes else 0.0
        capture = op.capture_eligibility or CaptureEligibility(
            op.capture_mode != "eager", op.capture_mode,
            "aclgraph_replay" if op.capture_mode != "eager" else "eager_host_dispatch",
        )
        abi = op.abi_binding
        lineage = CaptureAndCalibrationLineage(
            op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol,
            "HCCL" if work.hccl_bytes else "AIV", capture,
            TheoreticalLowerBound(vector, hbm, wire, l_star_us=max(vector, hbm, wire)),
            hw.primitive_binding.manifest_sha256, abi.upstream_source_ref,
        )
        return LeafExecutionProgram(
            op.occurrence_key, op.family, abi.implementation_id, "native_peer" if native else "dag", work, lineage,
            op.stream_overlap or StreamOverlapContract(op.stream_id, "comm_hccl_ep_mc2"),
            emitted_ports=op.output_ports, stages=stages, sync_edges=edges, native_peer=native,
            memory_delta=MemoryFootprintDelta(workspace_peak_bytes=op.workspace_bytes,
                l2_miss_bytes=int(work.total_hbm_bytes), hbm_read_bytes=int(work.hbm_read_bytes),
                hbm_write_bytes=int(work.hbm_write_bytes)),
        )


@dataclass(frozen=True, slots=True)
class _PeerPhase:
    name: str


class _NativePeerExecution:
    """Launch the queue's ordered phases and gate the drain on directed peer arrivals."""

    def __init__(self, protocol, stages, buses):
        self.protocol = protocol
        self.stages = stages
        self.buses = buses
        self.names = {}
        self.peer_count = len(protocol.peer_ranks)
        self.frames = Counter()
        for entry in protocol.queue_trace.submissions:
            peer = protocol.peer_ranks.index(entry.peer_rank)
            self.frames[peer] += entry.payload_bytes // protocol.chunk_bytes
        self.link_by_phase = {"payload_exchange": dict(stages[1].work)} if self.frames else {}
        self.phases = (_PeerPhase("payload_exchange"),)

    def frames_for(self, rank):
        return self.frames.items()

    def payload_basis_for(self, rank):
        return "ordered_route_witness" if self.frames else "zero_outbound"

    def start(self, engine, name, ready, **kwargs):
        return self.start_with_handles(engine, name, ready, **kwargs)[0]

    def start_with_handles(self, engine, name, ready, *, launch=None, send_placeholders=None, **_):
        protocol = self.protocol
        for bus in self.buses:
            engine.add_hbm_bus(bus)
        placeholders = send_placeholders if send_placeholders is not None else {}
        rank = protocol.peer_ranks.index(protocol.local_rank)
        issue, transfer, drain, consumer = self.stages
        names = dict(launch.resource_names) if launch is not None else self.names

        def submit(stage, after):
            return engine.submit(
                f"{name}:{stage.name}", {names.get(pipe, pipe): work for pipe, work in stage.work.items()},
                after=after, latency=stage.latency, owner=name, deliveries=stage.deliveries,
                caps={names.get(pipe, pipe): cap for pipe, cap in stage.caps.items()},
            )

        issued = submit(issue, (ready,))
        arrival = submit(transfer, (issued,))
        for peer in self.frames:
            if event := placeholders.get((rank, peer, "payload_exchange")):
                engine.on_complete(arrival, lambda _, event=event: engine.resolve(event), native_hook=True)
        incoming = tuple(
            placeholders[key] for peer in protocol.incoming_peer_ranks
            if (key := (protocol.peer_ranks.index(peer), rank, "payload_exchange")) in placeholders
        )
        drained = submit(drain, (arrival, *incoming))
        done = submit(consumer, (drained,))
        return done, {"start": ready, "phase_complete": {"payload_exchange": arrival}}


def bind_native_peer(program: LeafExecutionProgram, hw: ResolvedHardwareEnv) -> NativeProgram:
    protocol = program.native_peer
    if protocol is None or protocol.queue_trace is None or protocol.protocol_kind not in {"urma_peer", "ubmem_peer"}:
        raise ValueError("moe_transport_requires_peer_queue")
    lowered = lower_leaf_program(replace(program, execution_kind="dag"), hw)
    execution = _NativePeerExecution(protocol, lowered.program.stages, lowered.buses)
    work = Counter()
    for stage in execution.stages:
        work.update(stage.work)
    return NativeProgram(execution, tuple(work.items()))


MOE_TRANSPORT_DESCRIPTOR = LeafKernelDescriptor(
    "moe_transport", frozenset({"moe_dispatch"}),
    frozenset({"moe_transport_alltoallv", "moe_transport_alltoall", "moe_transport_allgather",
               "moe_transport_reduce_scatter", "deepep_dispatch", "deepep_combine"}),
    MoeTransportLeaf(),
    frozenset({"shared_expert_multistream_overlap", "sequence_parallel", "enable_shared_expert_dp",
               "eplb", "force_eplb", "deepep"}),
    upstream_sources=("vllm_ascend/ops/fused_moe/token_dispatcher.py", "DeepEP-Ascend EPBuffer"),
)
