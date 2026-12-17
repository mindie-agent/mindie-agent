# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Device companion expansion, buffer aggregation, capture eligibility, rank reuse, and sealing."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from math import ceil, isfinite, prod
from typing import Literal

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.hub import abi_resolver as _ar
from mindie_agent.sim.hub import graph_rewrite as _gr
from mindie_agent.sim.ir import bindings as _b
from mindie_agent.sim.ir import conservation as _cs
from mindie_agent.sim.ir import domain_types as _dom
from mindie_agent.sim.ir import hub_contracts as _hc
from mindie_agent.sim.ir import leaf_linkage as _ll
from mindie_agent.sim.ir import leaf_program as _lp
from mindie_agent.sim.ir import leaf_specs as _ls
from mindie_agent.sim.ir import logical_graph as _lg
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir import op_semantics as _os
from mindie_agent.sim.ir import physical_plan as _pp
from mindie_agent.sim.ir import subgraph_conservation as _sc
from mindie_agent.sim.ir.memory_ledger import ResidentMemoryLedger
from mindie_agent.sim.ir.total_values import EMPTY_SLOT as _ES
from mindie_agent.sim.ir.total_values import JsonObject, Slot
from mindie_agent.sim.prediction.collectives import ports as _cports
from mindie_agent.sim.prediction.collectives.moe_transport import bind_moe_transport_logical
from mindie_agent.sim.prediction.operators.collectives import fabric_physics as _fp_phys
from mindie_agent.sim.prediction.operators.sparse_indexer.leaf import bind_quant_indexer_reduction
from mindie_agent.sim.prediction.operators.triton import ALL_TRITON_IMPLEMENTATION_IDS
from mindie_agent.sim.prediction.runtime import host_submission as _hs
from mindie_agent.sim.prediction.topology import Topology
from mindie_agent.sim.primitives.loader import load_primitives
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.schema.abi import AbiQueryKey, resolve_l1_backend_kind
from mindie_agent.sim.schema.common import ModelingError as _ME
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.datapath import datapath_for_devices
from mindie_agent.sim.schema.device_input import MemoryAccessSpec, StarsSpec
from mindie_agent.sim.schema.hardware import Device
from mindie_agent.sim.schema.json_wire import encode_json, is_json_object
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.runtime_contracts import Software
from mindie_agent.sim.schema.workload import RecoverSsmBoundary, RequestView

from . import contractions as _ct
from . import kernel_spec as _ks
from . import physical_inputs as _pi
from . import semantics as _sm
from . import specs_matrix_attn as _sma
from . import types as _t
from . import values as _v
from .types import HwEnv, Node, Ports, Requests, unslot


class _ReplayMode(StrEnum):
    FULL = "full"
    PIECEWISE = "piecewise"


class _RopeKey(StrEnum):
    MROPE_INTERLEAVED = "mrope_interleaved"
    MROPE_SECTION = "mrope_section"
    NORMALIZATION = "normalization"
    ROPE_PARAMETERS = "rope_parameters"


class _Attention(StrEnum):
    GDN = "gdn"


class _RopeVariant(StrEnum):
    MROPE_3D = "mrope_3d"


class _Binding(StrEnum):
    IDEAL_HARDWARE_PRIMITIVE = "ideal_hardware_primitive"


class _Feature(StrEnum):
    DCP_QUERY_GATHER = "universal_dcp_query_gather"


class _Arch(StrEnum):
    A5 = "A5"


class _Execution(StrEnum):
    NATIVE_PEER = "native_peer"


class _Core(StrEnum):
    MIX_AIC = "MIX_AIC"


class _PrimitiveMode(StrEnum):
    DISABLED = "disabled"
    BUNDLED = "bundled"


class _QuantMode(StrEnum):
    DEFAULT = "default"


class _StreamDomain(StrEnum):
    COMPUTE_SHARED_EXPERT = "compute_shared_expert"


_MUTATING_STATE_ACTIONS = frozenset({"write", "read_write", "write_candidate", "commit", "rollback",})
CapMode = Literal["eager", "aclgraph_full", "aclgraph_piecewise"]


def capture_mode(op: Node, replay_scope: str) -> CapMode:
    cap = _t.node_capture(op)
    is_cap = op.semantic_kind != _pp.PhysicalFamily.BARRIER.value and cap.graph_captured.value_or(replay_scope == _ReplayMode.FULL)
    mode: CapMode = ("aclgraph_full" if replay_scope == _ReplayMode.FULL else "aclgraph_piecewise") if is_cap else "eager"
    return cap.mode.value_or(mode) if cap.segment.present else mode


def kda_capture_eligibility(node: Node, scope: str) -> _ll.CaptureEligibility:
    cap, ex = _t.node_capture(node), node.execution
    prog = unslot(ex.lowering.program_execution)
    writes = prog is not None and any(a in _MUTATING_STATE_ACTIONS for a in prog.state_effects)
    blocker = (
        cap.capture_blocker.value_or("")
        or ("capture_ineligible" if cap.capture_ineligible.value_or(False) or not ex.memory.pointer_stable.value_or(True) else "")
        or ("host_control_flow_sync" if cap.synchronizes_host else "")
        or ("state_write" if writes and scope == _ReplayMode.PIECEWISE else "")
    )
    tv = unslot(ex.attention.attention_tensor_view)
    upd = cap.requires_mutable_task_update.value_or(False) or (
        node.semantic_kind in {_pp.PhysicalFamily.ATTENTION.value, _pp.PhysicalFamily.GQA.value} and node.role == _pp.AnalysisPhase.DECODE.value and tv is not None and tv.block_table.present
    )
    ok = not blocker
    mode: _ll.CaptureMode = "aclgraph_full" if scope == _ReplayMode.FULL else "aclgraph_piecewise"
    return _ll.CaptureEligibility(
        ok, mode if ok else "eager", "aclgraph_replay" if ok else "eager_host_dispatch",
        requires_d2h_sync=cap.requires_d2h_sync.value_or(False), blocker_reason=blocker,
        requires_mutable_task_update=ok and upd and scope == _ReplayMode.FULL,
    )


def companion_parent_id(op: _pp.PhysicalKernelOp) -> str:
    if op.family == _pp.PhysicalFamily.AICPU_COMM.value:
        return op.occurrence_key[-1].removesuffix(".aicpu_comm")
    if op.abi_binding.aclnn_symbol == _t.ROPE_PRECOMPUTE_SYMBOL:
        return op.occurrence_key[-1].removesuffix(".rope_precompute")
    return _gr.affine_parent_id(op)


def uses_1d_text_rope(model: ModelSpec) -> bool:
    rope = model.lowering_hints.rope_parameters
    if model.vision.present or model.mrope_section.present or (rope.present and (rope.value.mrope_section.present or rope.value.mrope_interleaved)):
        return False
    # The catalog distinguishes a declared false interleave flag from an absent flag.
    for key, value in model.catalog_facts:
        if key == _RopeKey.MROPE_INTERLEAVED or (key == _RopeKey.MROPE_SECTION and value):
            return False
        if is_json_object(value):
            if key == _RopeKey.NORMALIZATION and "v_norm" in value and value["v_norm"]:
                return False
            if key == _RopeKey.ROPE_PARAMETERS and (_RopeKey.MROPE_INTERLEAVED in value or (_RopeKey.MROPE_SECTION in value and value[_RopeKey.MROPE_SECTION])):
                return False
    return model.attention != _Attention.GDN and not any(ly.attention == _Attention.GDN or ly.q_output_gate or ly.v_norm for ly in model.layer_plans)


def kernel_companions(kernel: _pp.PhysicalKernelOp, hw: HwEnv, *, uses_1d_text_rope: bool) -> Iterator[_pp.PhysicalKernelOp]:
    rep, stg, rank, oid = kernel.occurrence_key
    abi, spec, sem = kernel.abi_binding, kernel.spec, unslot(kernel.semantics)
    is_mr = isinstance(sem, _os.RotaryPositionalSemantics) and (sem.rope_variant == _RopeVariant.MROPE_3D.value or len(sem.section_dims) > 1)
    basis: Literal["theoretical_hardware_envelope", "caller_unverified"] = (
        "theoretical_hardware_envelope" if abi.binding_origin == _Binding.IDEAL_HARDWARE_PRIMITIVE.value else "caller_unverified"
    )
    match spec:
        case _ls.VectorNormKernelSpec() if (
            hw.soc_arch == _Arch.A5 and uses_1d_text_rope and not is_mr
            and (abi.aclnn_symbol == _t.SPLIT_QKV_ROPE_SIMT
                 or (abi.aclnn_symbol == _t.SPLIT_QKV_SHARED_ABI and kernel.capture_mode != _pp.PlanCaptureMode.EAGER.value and spec.variant == _pp.KernelVariant.SPLIT_QKV_RMSNORM_ROPE.value))
        ):
            ex_p = next((p for p in kernel.input_ports if p.port_name in _ls.ROTARY_COEFFICIENT_PORTS), None)
            rot = unslot(spec.rotary)
            qp = next((p for p in kernel.output_ports if p.port_name in {_pp.PhysicalPort.QUERY, _pp.PhysicalPort.OUT_Q}), None)
            w = rot.rotary_dim if rot else (spec.head_dim or (qp.logical_shape[-1] if qp else spec.width))
            q_r = prod(qp.physical_shape) // rot.head_dim if qp and rot else spec.rows
            sh, dt = (ex_p.physical_shape, ex_p.dtype) if ex_p else ((q_r, w), spec.input_dtype)
            dc, sz, buf, cid = _t.dt_code(dt), ceil(prod(sh) * dtype_bytes(dt)), f"r{rank}:rope_coefficients", f"{oid}.rope_precompute"
            yield _pp.PhysicalKernelOp(
                (rep, stg, rank, cid), (), "vector",
                _b.ResolvedAbiCapability(
                    cann_symbols.Cast, _t.ROPE_PRECOMPUTE_SYMBOL, True, _ES, "triton",
                    abi.binding_origin, _ES, upstream_source_ref=abi.upstream_source_ref,
                    abi_verification_basis=basis, l1_backend=resolve_l1_backend_kind("triton"),
                ),
                (_pp.PhysicalTensorLayout(buf, sh, sh, "ND", dc, sz, sz),),
                (_pp.PhysicalTensorLayout(f"{cid}.cos_sin_table", sh, sh, "ND", dc, sz, sz),),
                _ls.VectorNormKernelSpec(variant="rope_precompute", input_dtype=dt, output_dtype=dt),
                0, _ES, kernel.stream_id, kernel.capture_mode, (), kernel.control_deps,
                (_ll.TensorPortContract("cos_sin_table", "ND", dc, sh, sh, sz, sz, producer_op_id=buf, producer_port_name="cos_sin_table", producer_kind="persistent_buffer", producer_rank=rank),),
                (_ll.TensorPortContract("cos_sin_table", "ND", dc, sh, sh, sz, sz),),
                capture_eligibility=kernel.capture_eligibility, semantics=kernel.semantics, logical_attrs=kernel.logical_attrs,)
            kernel = replace(kernel, control_deps=(*kernel.control_deps, cid))
        case _ls.CollectiveKernelSpec() if kernel.hccl_group.present:
            exp = _fp_phys.resolve_aicpu_kernel_expansion(kernel, hw)
            if exp.companion_kernel and exp.mode and exp.collective:
                grp, cid, ov = kernel.hccl_group.value, f"{oid}.aicpu_comm", unslot(kernel.stream_overlap)
                c_ov = Slot.of(replace(ov, wait_events=tuple(w for w in ov.wait_events if not w.wait_stage), signal_events=())) if ov else _ES
                p_ov = Slot.of(replace(ov, wait_events=tuple(w for w in ov.wait_events if w.wait_stage))) if ov else _ES
                yield _pp.PhysicalKernelOp(
                    (rep, stg, rank, cid), (), "aicpu_comm",
                    _b.ResolvedAbiCapability(
                        "aicpu_comm_companion", exp.companion_kernel, True, _ES, "hccl",
                        abi.binding_origin, _ES, upstream_source_ref=abi.upstream_source_ref,
                        abi_verification_basis=basis, hccl_expansion_mode=Slot.of(exp.mode), device_kernel_expansion=(exp.companion_kernel,),), (), (),
                    _ls.AicpuCommKernelSpec(collective=exp.collective, comm_axis=spec.comm_axis, comm_domain=grp.group_id,
                        group_ranks=grp.ranks, stream_kind="aicpu_comm", payload_bytes=spec.payload_bytes,
                        dtype=spec.dtype, transfers=(), eager_unfold_event_count=exp.eager_unfold_event_count,),
                    0, kernel.hccl_group, kernel.stream_id, kernel.capture_mode, (), _t.dedupe_str((*kernel.data_deps, *kernel.control_deps)),
                    stream_overlap=c_ov, capture_eligibility=kernel.capture_eligibility, semantics=kernel.semantics, logical_attrs=kernel.logical_attrs,)
                n_abi = replace(abi, device_kernel_expansion=(exp.substitute_primary_kernel,)) if exp.substitute_primary_kernel else abi
                kernel = replace(kernel, abi_binding=n_abi, spec=replace(spec, aicpu_launch_externalized=True), control_deps=(*kernel.control_deps, cid), stream_overlap=p_ov,)
    yield kernel


def symmetric_receive_buffers(kernels: Mapping[int, Sequence[_pp.PhysicalKernelOp]]) -> tuple[_pp.PersistentBufferSpec, ...]:
    caps: dict[tuple[int, str], int] = defaultdict(int)
    for ops in kernels.values():
        for k in ops:
            sp = k.spec
            if not isinstance(sp, _ls.MoeDispatchKernelSpec) or not sp.symmetric_recv_buffer_bytes or not sp.variant.startswith(("mc2_", "megamoe_", "dispatch_ffn_combine")):
                continue
            grp = unslot(k.hccl_group)
            gid, ranks = (grp.group_id, grp.ranks) if grp else ("local", (k.occurrence_key[2],))
            for r in ranks:
                caps[r, gid] = max(caps[r, gid], ceil(sp.symmetric_recv_buffer_bytes))
    return tuple(_pp.PersistentBufferSpec(
            f"megamoe_symbuf:{gid}:r{r}", "megamoe_symbuf", r,
            _pp.PhysicalTensorLayout("megamoe_symbuf", (sz,), (sz,), "ND", _b.DTypeCode.UINT8, sz, sz),
        ) for (r, gid), sz in sorted(caps.items()))


def receipt_owned_buffers(kernels: Mapping[int, Sequence[_pp.PhysicalKernelOp]]) -> tuple[_pp.PersistentBufferSpec, ...]:
    bufs: dict[tuple[int, str], _pp.PersistentBufferSpec] = {}
    for rank, ops in kernels.items():
        for op in ops:
            for pt, lay in zip(op.input_ports, op.inputs, strict=True):
                if (
                    pt.producer_kind == _pp.ProducerKind.PERSISTENT_BUFFER.value
                    and pt.producer_rank in {-1, rank} and (role := _pi.persistent_port_role(pt.port_name, pt.producer_op_id, rank)) is not None):
                    key = (rank, pt.producer_op_id)
                    if key not in bufs or bufs[key].layout.physical_bytes < lay.physical_bytes:
                        bufs[key] = _pp.PersistentBufferSpec(pt.producer_op_id, role, rank, lay)
    return tuple(bufs[k] for k in sorted(bufs))


@dataclass(frozen=True, slots=True)
class CompiledRank:
    replica: int
    nodes: tuple[Node, ...]
    logical: tuple[Node, ...]
    requests: Requests
    prepared: _v.RankInputs
    kernels: tuple[_pp.PhysicalKernelOp, ...]


def rebase_stream(overlap: _ll.StreamOverlapContract, src: int, dst: int) -> _ll.StreamOverlapContract:
    if not (overlap.wait_events or overlap.signal_events):
        return overlap
    p0, p1 = f"r{src}:", f"r{dst}:"
    return replace(overlap, wait_events=tuple(replace(e, event_id=p1 + e.event_id.removeprefix(p0)) for e in overlap.wait_events),
        signal_events=tuple(replace(e, event_id=p1 + e.event_id.removeprefix(p0)) for e in overlap.signal_events),)


def reuse_rank(
    tpl: CompiledRank, replica: int, nodes: tuple[Node, ...], logical: tuple[Node, ...],
    requests: Requests, topology: Topology, hw: HwEnv, *, rank_invariant_ep_owner: bool = False
) -> Slot[dict[str, _pp.PhysicalKernelOp]]:
    if len(tpl.requests) != len(requests) or not all(_t.same_rank_value(o, replace(n, request_id=o.request_id)) for o, n in zip(tpl.requests, requests, strict=True)):
        return _ES
    req_ids = {o.request_id: n.request_id for o, n in zip(tpl.requests, requests, strict=True)}
    dst_ids = set(req_ids.values())
    if (
        len(req_ids) != len(requests) or len(dst_ids) != len(requests) or len(tpl.logical) != len(logical)
        or len(tpl.nodes) != len(nodes) or any(p is not n and p != n for p, n in zip(tpl.logical, logical, strict=True))
    ):
        return _ES
    ops: dict[str, Node] = {}
    for old, new in zip(tpl.nodes, nodes, strict=True):
        if len(old.requests) != len(new.requests):
            return _ES
        for prev_id, next_id in zip(old.requests, new.requests, strict=True):
            if prev_id in req_ids:
                if req_ids[prev_id] != next_id:
                    return _ES
            elif prev_id in dst_ids or prev_id != next_id:
                return _ES
        cmp = replace(new, requests=old.requests, provenance=old.provenance)
        if rank_invariant_ep_owner and old.semantic_kind == new.semantic_kind == _pp.PhysicalFamily.GROUPED_GEMM.value and old.sharding.ep_rank != new.sharding.ep_rank:
            cmp = replace(cmp, sharding=replace(cmp.sharding, ep_rank=old.sharding.ep_rank))
        if old is not cmp and old != cmp:
            return _ES
        ops[new.op_id] = new
    rebound, src_rep = dict[str, _pp.PhysicalKernelOp](), tpl.replica
    r_by_stg = {st: topology.ranks(replica, st)[0] for st in {k.occurrence_key[1] for k in tpl.kernels}}
    for k in tpl.kernels:
        _, stg, src_r, oid = k.occurrence_key
        dst_r = r_by_stg[stg]
        if k.family == _pp.PhysicalFamily.CACHE_TRANSFER.value:
            continue
        if k.hccl_group.present:
            node = ops[oid]
            grp = _v.communication_group(topology, replica, node, hw, owner_rank=dst_r, comm_axis="" if _t.node_link_bytes(node) else "dcp")
            if not grp.present or replace(grp.value, comm_quant_mode=k.hccl_group.value.comm_quant_mode) != k.hccl_group.value:
                continue
        chg = src_r != dst_r
        if chg and any(p.producer_kind == _pp.ProducerKind.PERSISTENT_BUFFER.value for p in k.input_ports):
            continue
        in_p, in_l = k.input_ports, k.inputs
        ov = Slot.of(rebase_stream(k.stream_overlap.value, src_rep, replica)) if k.stream_overlap.present else _ES
        rebound[oid] = replace(k, occurrence_key=(replica, stg, dst_r, oid), inputs=in_l, input_ports=in_p, stream_overlap=ov)
    return Slot.of(rebound)


@dataclass(frozen=True, slots=True)
class SuperKernelTransaction:
    transaction_id: str
    direction: Literal["read", "write"]
    bytes: int
    producer: _lg.LogicalNodeKey
    consumers: tuple[_lg.LogicalNodeKey, ...]
    version: int
    coherence_domain: _b.ValidatedDomainId


@dataclass(frozen=True, slots=True, kw_only=True)
class SealedSuperKernelProgram(_pp.SealedRegionProgram):
    abi: _ar.SuperKernelAbiBinding
    dcci_writeback_bytes: Slot[int]

    def canonical_fields(self, encode: _b.CanonicalValueEncoder) -> JsonObject:
        fields = _pp.SealedRegionProgram.canonical_fields(self, encode)
        fields.update(abi=encode(self.abi), dcci_writeback_bytes=encode(self.dcci_writeback_bytes))
        return fields


def _superkernel_traffic(phases: tuple[_lp.LeafExecutionProgram, ...], txs: Mapping[str, SuperKernelTransaction]) -> frozenset[str]:
    delivered: defaultdict[str, float] = defaultdict(float)
    for ph in phases:
        for st, cnt in ph.stage_runs():
            amts: defaultdict[str, float] = defaultdict(float)
            for term in st.deliveries:
                if term.counter_id in txs:
                    tx = txs[term.counter_id]
                    if term.amount <= 0 or not isfinite(term.amount):
                        raise _ME(f"superkernel_invalid_delivery:{term.counter_id}")
                    delivered[term.counter_id] += term.amount * cnt
                    amts[tx.direction] += term.amount
            for d, raw in (("read", st.work.hbm_read_bytes), ("write", st.work.hbm_write_bytes)):
                act = sum(a.dram_service_bytes for a in st.hbm_accesses if a.direction == d) if st.hbm_accesses else raw
                if act != amts[d]:
                    raise _ME(f"superkernel_unbound_hbm_transaction:{ph.occurrence_key}:{st.stage_id}:{d}")
    for tid, amt in delivered.items():
        if amt != txs[tid].bytes:
            raise _ME(f"superkernel_transaction_bytes_mismatch:{tid}")
    return frozenset(delivered)


def _superkernel_elimination_peak(
    op: _pp.PhysicalKernelOp, abi: _ar.SuperKernelAbiBinding, hw: HwEnv,
    phases: tuple[_lp.LeafExecutionProgram, ...], unfused: tuple[_lp.LeafExecutionProgram, ...],
    txs: tuple[SuperKernelTransaction, ...]
) -> int:
    wits, peak = abi.region.eliminations, max(p.memory_delta.l2_working_set_bytes for p in phases)
    if not (wits or unfused or txs):
        return peak
    by_id = {tx.transaction_id: tx for tx in txs}
    if tuple(p.occurrence_key for p in unfused) != tuple(p.occurrence_key for p in phases):
        raise _ME("superkernel_unfused_phase_identity_mismatch")
    if len(by_id) != len(txs):
        raise _ME("superkernel_duplicate_transaction_id")
    old, new = _superkernel_traffic(unfused, by_id), _superkernel_traffic(phases, by_id)
    if old - new != {w.transaction_id for w in wits} or old | new != by_id.keys():
        raise _ME("superkernel_elimination_inventory_mismatch")
    arch = hw.microarch.value
    cap, pos = int(arch.l2_bytes * arch.l2_effective_fraction), {m: i for i, m in enumerate(abi.region.members)}
    resv = [p.memory_delta.l2_working_set_bytes for p in phases]
    l2_dem = [sum(st.work.l2_bytes * c for st, c in p.stage_runs()) for p in phases]
    res_del: list[defaultdict[str, float]] = []
    for ph in phases:
        d: defaultdict[str, float] = defaultdict(float)
        for st, c in ph.stage_runs():
            for t in st.deliveries:
                d[t.counter_id] += t.amount * c
        res_del.append(d)
    residences: set[str] = set()
    for w in wits:
        tx = by_id[w.transaction_id]
        if tx.producer not in pos or any(m not in pos for m in tx.consumers):
            raise _ME(f"superkernel_elimination_identity_mismatch:{tx.transaction_id}")
        pi, ci = pos[tx.producer], tuple(pos[m] for m in tx.consumers)
        if (
            not ci or min(ci) <= pi or w.producer.value_or((-1, "")) != tx.producer
            or w.consumers != tx.consumers or w.version != tx.version or w.bytes != tx.bytes
            or not w.coherence_domain.present or w.coherence_domain.value != tx.coherence_domain
            or tx.coherence_domain.value != f"die:{op.occurrence_key[2]}:l2"
        ):
            raise _ME(f"superkernel_elimination_identity_mismatch:{tx.transaction_id}")
        if (
            w.life_lo > pi or not max(ci) <= w.life_hi < len(phases) or w.capacity_bytes > cap
            or w.replacement_residence_id in residences or w.replacement_residence_id in by_id
        ):
            raise _ME(f"superkernel_elimination_residence_mismatch:{tx.transaction_id}")
        residences.add(w.replacement_residence_id)
        for idx in (pi, *ci):
            l2_dem[idx] -= w.bytes
            if l2_dem[idx] < 0:
                raise _ME(f"superkernel_replacement_l2_service_required:{tx.transaction_id}")
            if res_del[idx][w.replacement_residence_id] != w.bytes:
                raise _ME(f"superkernel_replacement_delivery_mismatch:{tx.transaction_id}")
        for idx in range(w.life_lo, w.life_hi + 1):
            resv[idx] += w.bytes
    peak = max(resv)
    if peak > cap:
        raise _ME(f"superkernel_simultaneous_l2_capacity_exceeded:{peak}:{cap}")
    return peak


def superkernel_dcci_phase(op: _pp.PhysicalKernelOp, last: _lp.LeafExecutionProgram, writeback_bytes: int, floor_ms: float) -> _lp.LeafExecutionProgram:
    work = _lp.ResourceWorkTerms(l2_bytes=writeback_bytes, hbm_write_bytes=writeback_bytes)
    return _lp.LeafExecutionProgram(
        op.occurrence_key, op.family, op.abi_binding.implementation_id, "dag", work,
        replace(
            last.lineage, occurrence_key=op.occurrence_key, family=op.family,
            implementation_id=op.abi_binding.implementation_id,
            aclnn_symbol=op.abi_binding.aclnn_symbol, source_logical_ids=op.source_logical_ids,
        ),
        _ll.StreamOverlapContract(op.stream_id, last.stream_overlap.stream_domain),
        stages=(_lp.LeafStageSpec(_ar.DCCI_AFTER_KERNEL_END, work=work, latency_ms=floor_ms, keep_empty=True),),
    )


def _sk_pm(sigs: _t.AbiPorts, ports: Ports) -> bool:
    return len(sigs) == len(ports) and all(
        (s.role, s.dtype, s.shape, s.layout) == (p.port_name, _t.abi_dtype(p.dtype), p.logical_shape, _t.declared_abi_layout(p.storage_format))
        for s, p in zip(sigs, ports, strict=True)
    )


def seal_superkernel_region(
    op: _pp.PhysicalKernelOp, hw: HwEnv, phases: tuple[_lp.LeafExecutionProgram, ...], *,
    unfused: tuple[_lp.LeafExecutionProgram, ...] = (), transactions: tuple[SuperKernelTransaction, ...] = (),
    dcci_writeback_bytes: Slot[int] = _ES, phase_handoffs_ms: Slot[tuple[float, ...]] = _ES
) -> SealedSuperKernelProgram:
    """INV-FUSION-EQUIVALENCE requires the same versioned deliveries, legal eliminations and DCCI."""
    # INV-FUSION-EQUIV ties the sealed ABI to the unfused transactions.
    abi = op.abi_binding
    if not isinstance(abi, _ar.SuperKernelAbiBinding) or op.family != _ar.SUPERKERNEL_FAMILY:
        _ar.superkernel_capability_gap(op.family, "superkernel_verified_abi_required", entry="phase_lowering")
    rep, stg, die, _ = op.occurrence_key
    mems = tuple((p.occurrence_key[0], p.occurrence_key[3]) for p in phases)
    errors = (
        (abi.query.soc_arch != hw.soc_arch or abi.query.sku_id.lower() != hw.canonical_sku.lower()
         or not _sk_pm(abi.query.operands, op.input_ports) or not _sk_pm(abi.query.outputs, op.output_ports)
         or len(op.inputs) != len(op.input_ports) or len(op.outputs) != len(op.output_ports),
         "superkernel_phase_abi_binding_mismatch"),
        (not phases or mems != abi.region.members or tuple(m[1] for m in mems) != op.source_logical_ids
         or any(p.occurrence_key != (rep, stg, die, p.occurrence_key[3]) or p.execution_kind == _Execution.NATIVE_PEER.value for p in phases),
         "superkernel_phase_membership_mismatch"),
        (any(p.stream_overlap.wait_events or p.stream_overlap.signal_events for p in phases), "superkernel_phase_stream_events_require_region_boundary_binding"),
        (any(p.total_work.total_aic_flops > 0 for p in phases) != (abi.core_type == _Core.MIX_AIC)
         or not any(p.total_work.total_aiv_ops > 0 for p in phases),
         f"superkernel_phase_core_mismatch:{abi.core_type}"),
    )
    if (err := next((msg for bad, msg in errors if bad), "")) != "":
        raise _ME(err)
    fl_ms = _ar.superkernel_dcci_floor(hw, abi.aclnn_symbol, abi.core_type, dcci_enabled=abi.dcci_enabled)
    if abi.dcci_enabled:
        if (not dcci_writeback_bytes.present or type(dcci_writeback_bytes.value) is not int or not 0 <= dcci_writeback_bytes.value <= hw.microarch.value.l2_bytes):
            _ar.superkernel_capability_gap(_ar.DCCI_AFTER_KERNEL_END, "superkernel_dcci_writeback_evidence_required", entry="phase_lowering")
    elif dcci_writeback_bytes.present:
        raise _ME("superkernel_unexpected_dcci_writeback")
    l2_pk = _superkernel_elimination_peak(op, abi, hw, phases, unfused, transactions)
    if l2_pk > hw.microarch.value.l2_bytes * hw.microarch.value.l2_effective_fraction:
        raise _ME(f"superkernel_simultaneous_l2_capacity_exceeded:{l2_pk}")
    if phase_handoffs_ms.present and len(phase_handoffs_ms.value) != len(phases):
        raise _ME("superkernel_handoff_phase_count_mismatch")
    if abi.dcci_enabled:
        phases = (*phases, superkernel_dcci_phase(op, phases[-1], dcci_writeback_bytes.value, fl_ms))
        if phase_handoffs_ms.present:
            phase_handoffs_ms = Slot.of((*phase_handoffs_ms.value, 0.0))
    return SealedSuperKernelProgram(
        phases, handoff_ms=0.0, phase_handoffs_ms=phase_handoffs_ms,
        memory_delta=_lp.MemoryFootprintDelta(l2_working_set_bytes=l2_pk),
        abi=abi, dcci_writeback_bytes=dcci_writeback_bytes,
    )


def _seal_mem(a: MemoryAccessSpec) -> _pp.ReplayPhysicsRecord:
    return _pp.ReplayPhysicsRecord(
        a.sector_bytes,
        tuple(_pp.ReplayBurstPenalty(r.domain, r.min_stride_bytes, r.max_stride_bytes, r.penalty_bytes, r.evidence_id) for r in a.burst_turn_penalty),
        a.l2_line_bytes, a.l2_sector_bytes, a.hbm_burst_granule_bytes, a.hbm_scatter_row_open_bytes,
    )


def _seal_stars(s: StarsSpec) -> _pp.ReplayStars:
    return _pp.ReplayStars(s.queue_scope, s.queue_depth, s.lanes, s.issue_interval_us, s.first_issue_us, s.release_policy, s.evidence_id)


def _seal_ssm(b: RecoverSsmBoundary) -> _pp.ReplaySsmBoundary:
    return _pp.ReplaySsmBoundary(b.null_block_id, b.source_state_idx.entries, b.final_state_idx, b.boundary_state_idx, b.boundary_tokens)


def seal_request_view(v: RequestView) -> _pp.ReplayRequestView:
    return _pp.ReplayRequestView(
        v.request_id, v.q_len, v.context, v.samples, op_enums.parse_execution_phase(v.phase), v.prefix_tokens,
        v.priority, v.padding, op_enums.parse_execution_phase(v.semantic_phase) if v.semantic_phase else "",
        v.execution_mode, v.media_encoded, v.draft_verify, v.draft_prepare, v.draft_proposal_tokens,
        v.draft_accepted_tokens, v.draft_advanced_tokens, v.prompt_tokens, v.global_q_len, v.query_ranges,
        _pp.ReplayPrefixIdentity(v.prefix_identity.cache_key, v.prefix_identity.generation),
        v.padded_q_len, v.padded_seq_len, v.state_version, v.state_slot, v.state_generation,
        v.previous_state_publication, v.next_draft_proposal_tokens, v.mamba_block_table,
        v.recover_ssm_boundary.map(_seal_ssm), v.draft_acceptance_resolved,
    )


def seal_die_physics(devices: tuple[Device, ...]) -> tuple[_pp.SealedDiePhysics, ...]:
    classes, out = dict[tuple[Hashable, ...], int](), list[_pp.SealedDiePhysics]()
    for dev in devices:
        cls = classes.setdefault(dev.resource_signature, len(classes))
        (_, dp), hier = datapath_for_devices((dev,)), dev.physical_mechanisms.memory_hierarchy
        out.append(_pp.SealedDiePhysics(
            dev.rank, dev.node, dev.package, cls, str(dp.arch_id),
            int(hier.l2_capacity_bytes * min(hier.l2_effective_fraction, 1.0)),
            hier.l2_capacity_bytes, hier.write_allocate,
            dp.memory_access.map(_seal_mem), dp.stars_spec.map(_seal_stars),
        ))
    return tuple(out)


def seal_execution(
    plan: _pp.PhysicalKernelPlan, graph: _t.Graph, topo: Topology, rt: Software,
    base: ResidentMemoryLedger, views: Mapping[int, Requests], *,
    scope: Literal["model", "body", "subgraph"], primitive_table: Slot[PrimitiveTable] = _ES,
    logical_boundary: tuple[str, tuple[tuple[int, str], ...]] | None = None
) -> _pp.SealedExecutionEnvelope:
    hw, mach, par = plan.hardware_env, topo.machine, topo.parallel
    blk = graph.checkpoint_quant.cache_state_abi.kv_block_size_tokens
    p_blks = max((sum(ceil((v.context + v.q_len) / blk) for v in reqs if not v.padding) for reqs in views.values()), default=0)
    bn = base.bottleneck_die
    kv_b = sum(p.allocated_hbm_bytes for p in bn.state_planes.planes if p.plane in {_pp.CachePlane.GQA_KV, _pp.CachePlane.MLA_LATENT, _pp.CachePlane.INDEX_K})
    sub = _hs.submission_policy_for(rt.submission)
    r_io = rt.model_runner_v2 and not sub.device_only
    xfers = tuple(
        (rep, _pp.SealedRunnerTransfers(tr.index_bytes, tr.query_offsets_bytes, tr.logits_offsets_bytes, tr.state_bytes))
        for rep, reqs in sorted(views.items()) if r_io and reqs and all(v.phase == _pp.AnalysisPhase.DECODE.value for v in reqs)
        for tr in (_hs.RunnerTransfers.for_decode(rt, reqs),)
    )
    h_rates = tuple(_dom.HostDmaRateEntry(_dom.ResourceKey(r.name), r.rate) for r in _cports.host_dma_resources_for_dies(mach, mach.dies)) if xfers else ()
    h_paths = (
        tuple((d.rank, tuple(_cports.host_transfer_demand(mach, d, "h2d", 1)), tuple(_cports.host_transfer_demand(mach, d, "d2h", 1))) for d in mach.dies)
        if xfers else ()
    )
    cap: CapMode = "aclgraph_full" if rt.graph_capture_mode == _ReplayMode.FULL else ("aclgraph_piecewise" if rt.graph_capture_mode == _ReplayMode.PIECEWISE else "eager")
    prim = hw.primitive_binding
    tbl = None
    if prim.mode != _PrimitiveMode.DISABLED.value:
        if primitive_table.present:
            tbl = primitive_table.value
        elif prim.mode == _PrimitiveMode.BUNDLED.value:
            tbl = load_primitives(prim.sku_id)
    pl_sha, roots = logical_boundary if logical_boundary is not None else (
        graph.graph_payload_sha256,
        graph.boundary_roots if graph.nodes_by_rank or not plan.replay_context.present else plan.replay_context.value.logical_op_ids,
    )
    sg_sha = plan.subgraph_demand.value.ledger_sha256 if plan.subgraph_demand.present else ""
    pre_sha = plan.pre_contraction_demand.value.ledger_sha256 if plan.pre_contraction_demand.present else ""
    p_sha, p_prov, p_json = (
        (tbl.envelope_sha256, _hc.canonical_sha256(tbl.provenance.to_dict()), encode_json(tbl.to_envelope_dict()))
        if tbl is not None else (prim.manifest_sha256, prim.manifest_sha256, "")
    )
    return _pp.SealedExecutionEnvelope(
        _pp.ReplayScopeSpec(step_scope=scope),
        _pp.SealedPlacementPhysics(
            hw.env_sha256, len(mach.dies), sum(d.hbm_bytes for d in mach.dies), _hc.canonical_sha256(hw.fabric),
            seal_die_physics(mach.dies),
            tuple(((rep, st), topo.ranks(rep, st)) for rep in range(par.external_dp * par.dp) for st in range(par.pp)),
            len({d.rank // hw.die_count_per_node for d in mach.dies}), h_rates, h_paths,
        ),
        _pp.SealedRunnerSchedule(
            cap, "device_only" if sub.device_only else "framework",
            len({op.stream_id for _, ks in plan.kernels_by_rank for op in ks}), sub, r_io, xfers,
            _hs.requires_pre_replay_sync(rt, "aclgraph_full", draft=False),
            _hs.requires_pre_replay_sync(rt, "aclgraph_full", draft=True),
        ),
        _pp.SealedCapacityState(rt.gpu_memory_utilization, p_blks if kv_b else 0, ceil(kv_b / p_blks) if p_blks else 0, bn.weights.resident_hbm_total_bytes, Slot.of(base),),
        _pp.SealedPrimitiveSupply(p_sha, p_prov, len(prim.bands), p_json),
        _hc.canonical_sha256(tuple(sorted({(op.family, op.abi_binding.implementation_id) for _, ks in plan.kernels_by_rank for op in ks}))),
        logical_roots=roots, logical_graph_payload_sha256=pl_sha, subgraph_demand_sha256=sg_sha, pre_contraction_demand_sha256=pre_sha,
    ).with_port_bindings(plan.logical_graph_sha256, _pp.executable_port_bindings(plan.kernels_by_rank))


def seal_compiled_plan(
    program: _cs.VerifiedLogicalProgram, k_map: Mapping[int, Sequence[_pp.PhysicalKernelOp]],
    k_by_r: tuple[tuple[int, tuple[_pp.PhysicalKernelOp, ...]], ...],
    sg_dem: _sc.SubgraphDemandLedger, pre_dem: Slot[_sc.SubgraphDemandLedger],
    aliases: tuple[_pp.StructuralAliasWitness, ...], hw: HwEnv, policy: _t.Policy, *,
    resource_fusion: bool, rewrite_names: tuple[str, ...], plan_digest: str,
    regions: tuple[_pp.PhysicalRegionMembership, ...], feature_plan: _t.FeatSlot,
    persistent_buffers: tuple[_pp.PersistentBufferSpec, ...],
) -> _pp.PhysicalKernelPlan:
    graph = program.graph
    plan = _pp.PhysicalKernelPlan(
        _lg.logical_boundary_sha256(program.graph_payload_sha256, graph.boundary_roots), hw, policy.stack_id,
        _hc.canonical_sha256((plan_digest, resource_fusion, rewrite_names)), k_by_r, regions,
        (*symmetric_receive_buffers(k_map), *receipt_owned_buffers(k_map), *persistent_buffers),
        feature_plan=feature_plan, subgraph_demand=Slot.of(sg_dem),
        pre_contraction_demand=pre_dem, structural_aliases=aliases,
    )
    plan.verify_work_conservation()
    return plan


def _seal_cache_commit(
    op: Node, spec: _ls.CacheCommitKernelSpec, out_p: Ports, out_lays: tuple[_pp.PhysicalTensorLayout, ...],
    topology: Topology, replica: int, c_grp: _t.CommSlot,
) -> tuple[_ls.CacheCommitKernelSpec, Ports, tuple[_pp.PhysicalTensorLayout, ...]]:
    if (len(out_p) == 1 and spec.state_plane == _pp.CachePlane.INDEX_K.value and spec.index_write_kind == _pp.KernelVariant.QUANTIZE.value
            and spec.cache_dtype == _b.DTypeCode.FP8_E4M3 and spec.scale_plane == _pp.ScaleFormat.PER_TOKEN_FP32.value):
        # A packed state owns both E4M3 data and FP32 scales. Count accessed rows, not pool capacity.
        scale_bytes = spec.tokens * spec.scale_bytes_per_token
        scales = _ll.ScalePlane(spec.scale_plane, _b.DTypeCode.FP32, "", (spec.tokens, 1), scale_bytes, spec.index_payload_width)
        out_p = (replace(out_p[0], scales=scales),)
        out_lays = (replace(out_lays[0], scale_bytes=scale_bytes),)
    elif op.semantic_kind == _pp.PhysicalFamily.CACHE_TRANSFER.value:
        spec = _sma.cache_transfer(op, spec, topology, replica, c_grp)
    elif op.semantic_kind in _t.OFFLOAD_DIRECTIONS:
        spec = _sma.host_cache_transfer(op, spec, c_grp.value, _t.OFFLOAD_DIRECTIONS[op.semantic_kind])
    return spec, out_p, out_lays


def seal_kernel_op(
    op: Node, node: Node, abi: _t.AbiCap, spec: _ls.LeafKernelSpec, query: AbiQueryKey | None,
    q_bind: _t.QuantBind, ly: LayerPlan | None, ins: _t.Values, outs: _t.Values, in_p: Ports, out_p: Ports,
    c_grp: _t.CommSlot, vec_s: _t.VecSlot, cap_m: CapMode, data: tuple[str, ...], ctrls: tuple[str, ...],
    srcs: tuple[str, ...], *, replica: int, rank: int, stream_id: int, prepared: _v.RankInputs,
    prepared_replica: int, by_id: _t.NodesById, graph: _t.Graph, hw: HwEnv, topology: Topology,
    runtime: Software, vocab_size: int, ideal: bool, stack_state: Slot[_dom.SealedStackState],
) -> _pp.PhysicalKernelOp:
    in_p = _pi.tag_port_producer_kinds(_pi.bind_matrix_scale_ports(op, spec, in_p, ins), ins, op, rank, by_id)
    nat_sc = (*_pi.fused_expert_scale_ports(op, spec, q_bind, ly), *_pi.prolog_scale_ports(op, spec, query))
    if (
        not c_grp.present and isinstance(spec, _ls.AttentionKernelSpec) and spec.variant == _pp.KernelVariant.MLA_DECODE.value
        and spec.cp.present and spec.cp.value.dcp_degree > 1 and _Feature.DCP_QUERY_GATHER.value in abi.active_feature_flags
    ):
        c_grp = _v.communication_group(topology, replica, op, hw, owner_rank=rank, comm_axis="dcp")
    out_lays = _v.physical_layouts(outs)
    match spec:
        case _ls.CacheCommitKernelSpec():
            spec, out_p, out_lays = _seal_cache_commit(op, spec, out_p, out_lays, topology, replica, c_grp)
        case _ls.SparseIndexerKernelSpec() if not ideal:
            spec = bind_quant_indexer_reduction(spec, abi, hw.microarch.value)
        case _ls.MoeDispatchKernelSpec():
            transport = bind_moe_transport_logical(op, runtime, abi)
            mode = transport.comm_quant_mode
            spec = replace(spec, comm_quant_mode=mode if mode != _QuantMode.DEFAULT.value else 0)
    ov = rebase_stream(prepared.overlaps[op.op_id], prepared_replica, replica) if prepared_replica != replica else prepared.overlaps[op.op_id]
    lin = _gr.contraction_features(op.semantic_kind, srcs)
    if ov.stream_domain == _StreamDomain.COMPUTE_SHARED_EXPERT.value:
        lin += ("shared_expert_multistream_overlap",)
    nat_lays = tuple(
        _pp.PhysicalTensorLayout(
            pt.port_name, pt.logical_shape, pt.physical_shape, pt.storage_format,
            _t.dt_code(pt.dtype), pt.payload_bytes, pt.physical_bytes, pt.scale_bytes,
        ) for pt in nat_sc
    )
    in_lays = (*(replace(tl, scale_bytes=pt.scale_bytes) for tl, pt in zip(_v.physical_layouts(ins), in_p, strict=True)), *nat_lays)
    epi = unslot(op.quant.matrix_epilogue)
    cap_el = (
        Slot.of(kda_capture_eligibility(op, "full" if cap_m == _pp.PlanCaptureMode.ACLGRAPH_FULL.value else "piecewise"))
        if isinstance(spec, _ls.RecurrentKernelSpec) and spec.kda.present and cap_m != _pp.PlanCaptureMode.EAGER.value else _ES
    )
    fe_c_dt = op.quant.compute_dtype.text_or(op.quant.compute_format.text_or(_t.node_dtype(op)))
    fe_dts: tuple[_b.DTypeCode | Literal[""], _b.DTypeCode | Literal[""]] = (
        (_b.parse_optional_dtype_code(fe_c_dt), _b.parse_optional_dtype_code(q_bind.ffn_shared_weight))
        if op.execution.moe.megamoe_geometry.present else ("", "")
    )
    sem_s = (
        vec_s if vec_s.present else _sm.algebraic_semantics(
            op, graph.checkpoint_quant.cache_state_abi, ly,
            vocab_size, graph.speculative.num_speculative_tokens, comm_group=c_grp,
        )
    )
    out_runs = tuple(
        _pp.OutputAddressRunBinding(_cs.PortName(pt.port_name), _v.node_output_address_runs(op, pt.port_name, pt.logical_shape, pt.dtype, pt.payload_bytes),) for pt in out_p
    )
    k_op = _pp.PhysicalKernelOp(
        (replica, op.stage, rank, op.op_id), srcs, node.semantic_kind if _t.is_vision_attention(op) else op.semantic_kind, abi,
        in_lays, out_lays, spec, ceil(_t.kernels(op).workspace_bytes.value_or(0.0) or 0),
        c_grp, stream_id, cap_m, data, ctrls,
        (*(_pi.local_producer(pt, op, rank, by_id, prepared) for pt in in_p), *nat_sc), out_p,
        Slot.of(ov), feature_lineage_ids=lin, capture_eligibility=cap_el, semantics=sem_s,
        logical_attrs=_ct.updated_attrs(op, node, spec), fused_expert_geometry=op.execution.moe.megamoe_geometry,
        fused_expert_compute_dtypes=fe_dts, matrix_epilogue_ops_per_element=epi.operations_per_output if epi is not None else 0,
        output_address_runs=out_runs,
    )
    k_op.validate_executable_abi(allow_ideal=ideal)
    k_op = _v.seal_affine_inputs(k_op, prepared.affine)
    if abi.implementation_id in ALL_TRITON_IMPLEMENTATION_IDS:
        k_op = _ks.bind_triton_profile(k_op, op, stack_state)
    return k_op
