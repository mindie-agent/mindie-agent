# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Capability-gated CANN npugraph_ex SuperKernel scope fusion over physical plans."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TypeVar

from mindie_agent.sim.catalog import subgraph_obligations as sub_ob
from mindie_agent.sim.hub import abi_resolver as abi_mod
from mindie_agent.sim.hub import evaluator as eval_mod
from mindie_agent.sim.hub.lowering import SealedSuperKernelProgram
from mindie_agent.sim.ir import (
    bindings,
    feature_plan,
    hub_contracts,
    leaf_linkage,
    leaf_program,
    logical_graph,
    op_enums,
    physical_plan,
    subgraph_conservation,
    total_values,
)
from mindie_agent.sim.schema import abi as abi_schema

_K = TypeVar("_K")
_V = TypeVar("_V")
_STATIC = frozenset({"RmsNorm", "AddRmsNormBias", "AddRmsNormDynamicQuant", "AddRmsNormDynamicQuantV2", "InterleaveRope", "AscendQuantV2", "DynamicQuant", "SwiGlu", "SwiGluQuant", "ScatterNdUpdateSk", "ScatterPaKvCache", "LightningIndexer", "SparseFlashAttentionVllm", "KvQuantSparseFlashAttention", "TransposeBatchMatMul", "MlaPrologV3", "MlaPrologV3WeightNz"})
_MSO_STATIC = frozenset({"MatMulV3", "MoeGatingTopK", "MoeDistributeDispatchV2", "GroupedMatmulSwigluQuant", "GroupedMatmulSwigluQuantV2", "GroupedMatmul", "MoeDistributeCombineV2", "DequantSwigluQuant"})
_NORMS = frozenset({"RmsNorm", "AddRmsNormBias"})
_SCALE_PORTS = ("activation_scales", "per_token_scale", "pertoken_scale", "activation_scale", "scale")
_COMM_PAIR_NORM_OFFSETS = (2, 3)
_MOE_OPROJ_LOOKAHEAD = 3
_PAIR_TAG_DEFAULT = 0
_PAIR_TAG_START = 1
_PAIR_TAG_END = 2
_PAIR_TAG_STANDALONE_CSK = 3
_PAIR_END_SCAN_WINDOW = 5


def _or(table: Mapping[_K, _V], key: _K, default: _V) -> _V:
    if key in table:
        return table[key]
    return default


def _sym(kernel: physical_plan.PhysicalKernelOp, *, last: bool = False) -> str:
    exp = kernel.abi_binding.device_kernel_expansion
    return (exp[-1] if exp else "") if last else (exp[0] if len(exp) == 1 else "")


def _events(op: physical_plan.PhysicalKernelOp) -> tuple[bool, bool]:
    if not op.stream_overlap.present:
        return False, False
    ov = op.stream_overlap.value
    return bool(ov.wait_events), bool(ov.signal_events)


def _comm_sk_pair_norm(kernels: Sequence[physical_plan.PhysicalKernelOp], idx: int, *, mso: bool) -> int:
    """Return norm/add index for AIV-HCCL ``hcom_reduceScatter_`` -> ``(norm|Add, hcom_allGather_) -> (MlaPreprocess|RmsNorm)``, or ``-1``."""
    if mso or kernels[idx].capture_mode == "eager" or _sym(kernels[idx]) != "hcom_reduceScatter_":
        return -1
    prev_s = _sym(kernels[idx - 1], last=True) if idx > 0 else ""
    if prev_s not in {"PadV3", "QuantBatchMatmulV3", "GroupedMatmul"}:
        return -1
    for off in _COMM_PAIR_NORM_OFFSETS:
        ni = idx + off
        if ni + 2 < len(kernels) and _sym(kernels[ni]) in (_NORMS | {"Add"}) and _sym(kernels[ni + 1]) == "hcom_allGather_" and _sym(kernels[ni + 2]) in {"MlaPreprocess", "RmsNorm"}:
            mid = tuple(_sym(kernels[k]) for k in range(idx + 1, ni))
            if "muls_add_kernel" in mid and set(mid) <= {"muls_add_kernel", "MoeDistributeCombineV2"}:
                return ni
    return -1


def _is_comm_sk(kernels: Sequence[physical_plan.PhysicalKernelOp], idx: int, *, mso: bool, first_moe_oproj: int = -1) -> bool:
    if mso or kernels[idx].capture_mode == "eager":
        return False
    sym, prev_s, next_s = _sym(kernels[idx]), _sym(kernels[idx - 1], last=True) if idx > 0 else "", _sym(kernels[idx + 1]) if idx + 1 < len(kernels) else ""
    next2, next3 = (_sym(kernels[idx + 2]) if idx + 2 < len(kernels) else ""), (_sym(kernels[idx + 3]) if idx + 3 < len(kernels) else "")
    if sym == "hcom_allReduce_" and prev_s == "QuantBatchMatmulV3" and next_s in _NORMS:
        return True
    if sym != "hcom_reduceScatter_":
        return False
    return (
        _comm_sk_pair_norm(kernels, idx, mso=mso) >= 0
        or idx == first_moe_oproj
        or (prev_s in {"PadV3", "QuantBatchMatmulV3"} and (next_s == "MemSet" or (next_s in _NORMS and next2 == "hcom_allGather_" and next3 == "DynamicQuant")))
    )


def _bind_scale(port: leaf_linkage.TensorPortContract, names: Mapping[str, str]) -> leaf_linkage.TensorPortContract:
    return replace(port, scales=replace(port.scales, bound_port=names[port.scales.bound_port])) if port.scales.bound_port in names else port


def _fuse_group(members: tuple[physical_plan.PhysicalKernelOp, ...], *, stream_id: int, ext_consumed: frozenset[tuple[str, str]], hw: hub_contracts.ResolvedHardwareEnv, snapshot: hub_contracts.CannAbiSnapshot, resolver: abi_mod.DefaultAbiCapabilityResolver, leaf_registry: hub_contracts.LeafFamilyRegistry) -> tuple[physical_plan.PhysicalKernelOp, SealedSuperKernelProgram, dict[tuple[bindings.OccurrenceKey, str], str], dict[tuple[bindings.OccurrenceKey, int], tuple[int, str]]]:
    anchor, mids = members[-1], {m.occurrence_key[-1] for m in members}
    phases: list[leaf_program.LeafExecutionProgram] = []
    for member in members:
        lowered = eval_mod.lower_physical_kernel(member, hw, leaf_registry)
        src = eval_mod._bind_fabric(hw, member, lowered, {})[1].source
        fext = tuple(t for st, _ in src.stage_runs() for t in st.work.extended if t.fabric.present)
        if fext and not any(t.fabric.present for t in src.total_work.extended):
            src = replace(src, total_work=replace(src.total_work, hccl_bytes=0, extended=(*src.total_work.extended, *fext)))
        phases.append(replace(src, stream_overlap=replace(src.stream_overlap, wait_events=(), signal_events=())))
    core: abi_mod.SuperKernelCore = "MIX_AIC" if any(p.total_work.total_aic_flops > 0 for p in phases) else "AI_VECTOR_CORE"
    role, motif = ("mix", "superkernel_mix_aic") if core == "MIX_AIC" else ("aiv", "superkernel_aiv")
    region = logical_graph.SuperKernelRegionSpec(f"sk:{anchor.occurrence_key[-1]}", tuple((m.occurrence_key[0], m.occurrence_key[-1]) for m in members), "npugraph_ex", "SuperKernel", dcci_after_kernel_end=total_values.Slot.of(()), compiler_receipt_sha256=total_values.Slot.of(bindings.canonical_sha256(tuple(m.kernel_sha256 for m in members))))
    query = abi_schema.AbiQueryKey.create(hw.soc_arch, hw.canonical_sku, "SuperKernel", motif, "target", "none", "shipping", (abi_schema.OperandPortSig(role, "bf16", "ND", False, (1,), "dense", (), "none", ()),), (abi_schema.OperandPortSig("out", "bf16", "ND", False, (1,), "dense", (), "none", ()),), "local", 1, "none", 1, "none", "none", "none", (), False, False, 0, 0, 0, 0, 0, "none", False, 1, "none", False, 1, False, frozenset(), abi_mod.release_for(snapshot).raw_version)
    abi = resolver.resolve_superkernel(region=region, core_type=core, hw=hw, snapshot=snapshot, query=query)
    in_p: list[leaf_linkage.TensorPortContract] = []
    in_l: list[physical_plan.PhysicalTensorLayout] = []
    out_p: list[leaf_linkage.TensorPortContract] = []
    out_l: list[physical_plan.PhysicalTensorLayout] = []
    out_r: list[physical_plan.OutputAddressRunBinding] = []
    in_rm: dict[tuple[bindings.OccurrenceKey, int], tuple[int, str]] = {}
    out_rm: dict[tuple[bindings.OccurrenceKey, str], str] = {}
    seen_in: set[str] = set()
    seen_out: set[str] = set()
    orig_runs = {(m.occurrence_key[-1], b.port.value): b.runs for m in members for b in m.output_address_runs}
    for mi, m in enumerate(members):
        oid = m.occurrence_key[-1]
        mn: dict[str, str] = {}
        mo: dict[str, str] = {}
        miu: dict[str, str] = {}
        me: list[tuple[int, leaf_linkage.TensorPortContract, physical_plan.PhysicalTensorLayout, str]] = []
        mk: list[tuple[leaf_linkage.TensorPortContract, physical_plan.PhysicalTensorLayout, str, bool]] = []
        mik: list[tuple[leaf_linkage.TensorPortContract, physical_plan.PhysicalTensorLayout, str]] = []
        for idx, (port, lay) in enumerate(zip(m.input_ports, m.inputs, strict=True)):
            if port.producer_op_id not in mids:
                pn = port.port_name if port.port_name not in seen_in else f"m{mi}_{idx}:{port.port_name}"
                seen_in.add(pn)
                mn[port.port_name] = pn
                me.append((idx, port, lay, pn))
        in_rm.update({(m.occurrence_key, idx): (len(in_p) + off, pn) for off, (idx, _, _, pn) in enumerate(me)})
        in_p.extend(_bind_scale(replace(port, port_name=pn, onchip_ub_resident=port.onchip_ub_resident or m is not anchor), mn) for _, port, _, pn in me)
        in_l.extend(lay for _, _, lay, _ in me)
        kb = {p.scales.bound_port for p in m.output_ports if p.scales.bound_port and (m is anchor or (oid, p.port_name) in ext_consumed or p.scale_bytes > 0)}
        for oi, (port, lay) in enumerate(zip(m.output_ports, m.outputs, strict=True)):
            ext = m is anchor or (oid, port.port_name) in ext_consumed
            if ext or (mi == 0 and oi == 0) or port.scale_bytes > 0 or port.port_name in kb:
                pn = port.port_name if (m is anchor and port.port_name not in seen_out) else f"m{mi}:{port.port_name}"
                seen_out.add(pn)
                mo[port.port_name] = pn
                mk.append((port, lay, pn, ext))
        out_p.extend(_bind_scale(replace(port, port_name=pn, onchip_ub_resident=port.onchip_ub_resident or not ext or (m is not anchor and port.scale_bytes > 0)), mo) for port, _, pn, ext in mk)
        out_l.extend(lay for _, lay, _, _ in mk)
        out_rm.update({(m.occurrence_key, port.port_name): pn for port, _, pn, _ in mk})
        out_r.extend(physical_plan.OutputAddressRunBinding(bindings.PortName(pn), orig_runs[(oid, port.port_name)]) for port, _, pn, _ in mk if (oid, port.port_name) in orig_runs)
        ib = {p.scales.bound_port for p in m.input_ports if p.producer_op_id in mids and p.scale_bytes > 0 and p.scales.bound_port}
        for ii, (port, lay) in enumerate(zip(m.input_ports, m.inputs, strict=True)):
            if port.producer_op_id in mids and (port.scale_bytes > 0 or port.port_name in ib or port.port_name in _SCALE_PORTS):
                pn = f"m{mi}i{ii}:{port.port_name}" if (port.scale_bytes > 0 or port.port_name in ib) else next((c for c in _SCALE_PORTS if c not in seen_out), f"m{mi}i{ii}:{port.port_name}")
                seen_out.add(pn)
                miu[port.port_name] = pn
                mik.append((port, lay, pn))
        out_p.extend(_bind_scale(replace(port, port_name=pn, producer_op_id="", producer_port_name="", onchip_ub_resident=True), miu) for port, _, pn in mik)
        out_l.extend(lay for _, lay, _ in mik)
    base = next((m.stream_overlap.value for m in members if m.stream_overlap.present), None)
    ov: total_values.Slot[leaf_linkage.StreamOverlapContract] = total_values.EMPTY_SLOT
    if base is not None:
        ws_e, ss_e = tuple(e for m in members if m.stream_overlap.present for e in m.stream_overlap.value.wait_events), tuple(e for m in members if m.stream_overlap.present for e in m.stream_overlap.value.signal_events)
        inner = {e.event_id for e in ws_e} & {e.event_id for e in ss_e}
        ew, es = tuple(replace(e, consumer_stream_id=stream_id, consumer_domain=base.stream_domain, wait_stage="") for e in ws_e if e.event_id not in inner), tuple(replace(e, producer_op_id=anchor.occurrence_key[-1], producer_stream_id=stream_id, producer_domain=base.stream_domain, signal_stage="") for e in ss_e if e.event_id not in inner)
        ov = total_values.Slot.of(replace(base, stream_id=stream_id, wait_events=ew, signal_events=es)) if (ew or es) else total_values.EMPTY_SLOT
    d_deps, spec = tuple(dict.fromkeys((d for m in members for d in m.data_deps if d not in mids), False)), next((m.spec for m in members if m.spec.kind == "matrix" and m.spec.variant == "grouped_swiglu_quant"), None) or next((m.spec for m in members if (m.spec.kind == "attention" and m.spec.prolog.present) or (m.spec.kind == "matrix" and m.spec.grouped.present)), anchor.spec)
    fused = replace(anchor, spec=spec, family=op_enums.parse_kernel_family(abi_mod.SUPERKERNEL_FAMILY), abi_binding=abi, stream_id=stream_id, source_logical_ids=tuple(dict.fromkeys((s for m in members for s in m.source_logical_ids), False)), inputs=tuple(in_l), outputs=tuple(out_l), input_ports=tuple(in_p), output_ports=tuple(out_p), data_deps=d_deps, control_deps=tuple(dict.fromkeys((d for m in members for d in m.control_deps if d not in mids and d not in d_deps), False)), stream_overlap=ov, workspace_bytes=max(m.workspace_bytes for m in members), implicit_weight_scale_bytes=sum(m.implicit_weight_scale_bytes for m in members), hccl_group=next((m.hccl_group for m in members if m.hccl_group.present), total_values.EMPTY_SLOT), region_members=members, floating_transpose_precision=total_values.EMPTY_SLOT, output_address_runs=tuple(out_r))
    return fused, SealedSuperKernelProgram(tuple(phases), handoff_ms=0.0, memory_delta=leaf_program.MemoryFootprintDelta(), abi=abi, dcci_writeback_bytes=total_values.EMPTY_SLOT), out_rm, in_rm


def apply_superkernel_scope_fusion(plan: physical_plan.PhysicalKernelPlan, *, hw: hub_contracts.ResolvedHardwareEnv, snapshot: hub_contracts.CannAbiSnapshot, feature_plan: feature_plan.ResolvedFeaturePlan, abi_resolver: abi_mod.DefaultAbiCapabilityResolver, leaf_registry: hub_contracts.LeafFamilyRegistry, stack_revision: str) -> physical_plan.PhysicalKernelPlan:
    """Fuse eligible CANN static kernels and AIV collectives into verified SuperKernel scopes."""
    if "enable_super_kernel" not in feature_plan.enabled_feature_ids or hw.soc_arch not in {"A3", "A5"} or "SuperKernel" not in snapshot.available_symbols or feature_plan.capture.raw_eager_baseline:
        return plan
    mso, mso_p253 = feature_plan.moe.multistream_overlap_shared_expert, (abi_mod.release_for(snapshot).raw_version == "9.3.0.P253" or "P253" in stack_revision) and feature_plan.moe.multistream_overlap_shared_expert
    sealed, lineage, in_rm, out_rm, ranks = dict(plan.sealed_region_programs), {}, {}, {}, []
    def is_static(op: physical_plan.PhysicalKernelOp) -> bool:
        s = _sym(op)
        return bool(s) and op.capture_mode != "eager" and not (mso_p253 and s == "DynamicQuant" and op.stream_id != 0) and (s in _STATIC or (not mso_p253 and s in _MSO_STATIC))
    for rank, kernels in plan.kernels_by_rank:
        comm_st, groups, paired_norms, comm_pairs, i = max((k.stream_id for k in kernels), default=0) + 1, [], set(), {}, 0
        first_moe_oproj = next((idx for idx in range(len(kernels) - _MOE_OPROJ_LOOKAHEAD) if not mso and kernels[idx].capture_mode != "eager" and _sym(kernels[idx]) == "hcom_reduceScatter_" and (_sym(kernels[idx - 1], last=True) if idx > 0 else "") in {"PadV3", "QuantBatchMatmulV3"} and _sym(kernels[idx + 1]) in _NORMS and _sym(kernels[idx + 2]) == "MatMulV3" and _sym(kernels[idx + 3]) == "hcom_allGather_"), -1)
        for idx in range(len(kernels)):
            if (ni := _comm_sk_pair_norm(kernels, idx, mso=mso)) >= 0:
                paired_norms.add(ni)
                comm_pairs[idx] = ni
        while i < len(kernels):
            k = kernels[i]
            if _is_comm_sk(kernels, i, mso=mso, first_moe_oproj=first_moe_oproj) or not (is_static(k) or i in paired_norms):
                is_csk = _is_comm_sk(kernels, i, mso=mso, first_moe_oproj=first_moe_oproj)
                groups.append((comm_st if is_csk else -1, [k], _PAIR_TAG_START if i in comm_pairs else (_PAIR_TAG_STANDALONE_CSK if is_csk and i != first_moe_oproj else _PAIR_TAG_DEFAULT)))
                i += 1
            else:
                is_paired, run, (_, k_sig), i = i in paired_norms, [k], _events(k), i + 1
                while i < len(kernels) and not k_sig:
                    nxt = kernels[i]
                    nw, ns = _events(nxt)
                    mla_ag = is_paired and _sym(nxt) == "hcom_allGather_" and nxt.capture_mode != "eager" and i + 1 < len(kernels) and _sym(kernels[i + 1]) in {"MlaPreprocess", "RmsNorm"}
                    if nw or nxt.stream_id != k.stream_id or nxt.occurrence_key[1] != k.occurrence_key[1] or nxt.capture_mode != k.capture_mode or _is_comm_sk(kernels, i, mso=mso, first_moe_oproj=first_moe_oproj) or not (is_static(nxt) or mla_ag):
                        break
                    run, i = [*run, nxt], i + 1
                    if mla_ag or ns:
                        break
                is_pair_end = is_paired and _sym(run[-1]) == "hcom_allGather_" and i < len(kernels) and _sym(kernels[i]) in {"MlaPreprocess", "RmsNorm"}
                groups.append((comm_st if is_pair_end else k.stream_id, run, _PAIR_TAG_END if is_pair_end else _PAIR_TAG_DEFAULT))
        og = {m.occurrence_key[-1]: gi for gi, (_, ms, _) in enumerate(groups) for m in ms}
        ext = {(p.producer_op_id, p.producer_port_name) for gi, (_, ms, _) in enumerate(groups) for m in ms for p in m.input_ports if p.producer_op_id in og and og[p.producer_op_id] != gi} | {(w.producer[-1], w.producer_port) for w in plan.structural_aliases if w.producer[2] == rank}
        id_map, key_by_id, new_ops, pair_tags = {}, {k.occurrence_key[-1]: k.occurrence_key for k in kernels}, [], []
        for st, ms, ptag in groups:
            if st < 0:
                new_ops.append(ms[0])
                pair_tags.append(0)
            else:
                fused, sp, rm, irm = _fuse_group(tuple(ms), stream_id=st, ext_consumed=frozenset(ext), hw=hw, snapshot=snapshot, resolver=abi_resolver, leaf_registry=leaf_registry)
                sealed[fused.occurrence_key], new_ops, pair_tags = sp, [*new_ops, fused], [*pair_tags, ptag]
                out_rm.update(rm)
                in_rm.update(irm)
                lineage.update({m.occurrence_key: fused.occurrence_key for m in ms})
                id_map.update({m.occurrence_key[-1]: fused.occurrence_key[-1] for m in ms})
        rewired = [replace(op, data_deps=tuple(dict.fromkeys((_or(id_map, d, d) for d in op.data_deps if _or(id_map, d, d) != op.occurrence_key[-1]), False)), control_deps=tuple(dict.fromkeys((_or(id_map, d, d) for d in op.control_deps if _or(id_map, d, d) != op.occurrence_key[-1] and _or(id_map, d, d) not in {_or(id_map, x, x) for x in op.data_deps}), False)), input_ports=tuple(replace(p, producer_op_id=id_map[p.producer_op_id], producer_port_name=_or(out_rm, (key_by_id[p.producer_op_id], p.producer_port_name), p.producer_port_name)) if p.producer_op_id in id_map else p for p in op.input_ports)) for op in new_ops]
        j = 0
        while j < len(rewired):
            if rewired[j].stream_id != comm_st:
                j += 1
            else:
                start = j
                if pair_tags[j] == _PAIR_TAG_START:
                    end_i = next((p for p in range(j + 1, min(len(rewired), j + _PAIR_END_SCAN_WINDOW)) if rewired[p].stream_id == comm_st and pair_tags[p] == _PAIR_TAG_END), j)
                    j = end_i + 1
                else:
                    while j < len(rewired) and rewired[j].stream_id == comm_st:
                        j += 1
                    end_i = j - 1
                deps = set(rewired[start].data_deps)
                fork_i = next((p for p in range(start - 1, -1, -1) if rewired[p].stream_id == 0 and rewired[p].occurrence_key[-1] in deps), -1)
                if fork_i < 0:
                    fork_i = next((p for p in range(start - 1, -1, -1) if rewired[p].stream_id == 0), -1)
                if pair_tags[start] == _PAIR_TAG_STANDALONE_CSK and fork_i > 0 and _sym(rewired[fork_i], last=True) == "PadV3" and rewired[fork_i - 1].stream_id == 0 and _sym(rewired[fork_i - 1]) == "QuantBatchMatmulV3":
                    fork_i -= 1
                for src_i, dst_i, eid in ((fork_i, start, f"sk_fork:r{rank}:{start}"), (end_i, next((p for p in range(end_i + 1, len(rewired)) if rewired[p].stream_id == 0), -1), f"sk_join:r{rank}:{end_i}")):
                    if src_i >= 0 and dst_i >= 0:
                        so = rewired[src_i].stream_overlap.value if rewired[src_i].stream_overlap.present else leaf_linkage.StreamOverlapContract(rewired[src_i].stream_id, "compute")
                        do = rewired[dst_i].stream_overlap.value if rewired[dst_i].stream_overlap.present else leaf_linkage.StreamOverlapContract(rewired[dst_i].stream_id, "compute")
                        rewired[src_i] = replace(rewired[src_i], stream_overlap=total_values.Slot.of(replace(so, signal_events=(*so.signal_events, leaf_linkage.StreamEventHandle(eid, rewired[src_i].occurrence_key[-1], rewired[src_i].stream_id, so.stream_domain)))))
                        rewired[dst_i] = replace(rewired[dst_i], stream_overlap=total_values.Slot.of(replace(do, wait_events=(*do.wait_events, leaf_linkage.StreamWaitHandle(eid, rewired[dst_i].stream_id, do.stream_domain)))))
        ranks.append((rank, tuple(rewired)))
    if not lineage:
        return plan
    by_rank = tuple(ranks)
    demand: total_values.Slot[subgraph_conservation.SubgraphDemandLedger] = total_values.EMPTY_SLOT
    if plan.subgraph_demand.present:
        live = {k.occurrence_key: k for _, ks in by_rank for k in ks}
        oidx = {k: {p.port_name: i for i, p in enumerate(live[k].output_ports)} for k in set(lineage.values()) if k in live}
        by_r = {((e.replica, e.pp_stage, e.die, e.source_id), e.semantic_role): e for e in plan.subgraph_demand.value.entries}
        proj: list[subgraph_conservation.SubgraphDemandEntry] = []
        for _, ks in plan.kernels_by_rank:
            for k in ks:
                occ, tgt = k.occurrence_key, live[_or(lineage, k.occurrence_key, k.occurrence_key)]
                old_id, new_id, src_id = occ[-1], tgt.occurrence_key[-1], tgt.subgraph_source_key[-1]
                proj.extend(replace(by_r[(k.subgraph_source_key, f"{old_id}:{t}")], source_id=src_id) for t in ("compute", "cache_epilogue") if (k.subgraph_source_key, f"{old_id}:{t}") in by_r)
                proj.extend(replace(by_r[(k.subgraph_source_key, f"{old_id}:input:{i}:{p.port_name}")], source_id=src_id, semantic_role=f"{new_id}:input:{in_rm[(occ, i)][0]}:{in_rm[(occ, i)][1]}") if occ in lineage else by_r[(k.subgraph_source_key, f"{old_id}:input:{i}:{p.port_name}")] for i, p in enumerate(k.input_ports) if (k.subgraph_source_key, f"{old_id}:input:{i}:{p.port_name}") in by_r and (occ not in lineage or (occ, i) in in_rm))
                proj.extend(replace(by_r[(k.subgraph_source_key, f"{old_id}:output:{i}:{p.port_name}")], source_id=src_id, semantic_role=f"{new_id}:output:{oidx[tgt.occurrence_key][out_rm[(occ, p.port_name)]]}:{out_rm[(occ, p.port_name)]}") if occ in lineage else by_r[(k.subgraph_source_key, f"{old_id}:output:{i}:{p.port_name}")] for i, p in enumerate(k.output_ports) if (k.subgraph_source_key, f"{old_id}:output:{i}:{p.port_name}") in by_r and (occ not in lineage or (occ, p.port_name) in out_rm))
        demand = total_values.Slot.of(subgraph_conservation.SubgraphDemandLedger.from_entries(tuple(proj)))
    frozen = sub_ob.project_frozen_subgraph_demand(plan.pre_contraction_demand, plan.kernels_by_rank, by_rank, lineage_remap=lineage, output_remap=out_rm)
    env = total_values.Slot.of(replace(plan.execution_envelope.value.with_port_bindings(plan.logical_graph_sha256, physical_plan.executable_port_bindings(by_rank)), subgraph_demand_sha256=demand.value.ledger_sha256 if demand.present else "", pre_contraction_demand_sha256=frozen.value.ledger_sha256 if frozen.present else "")) if plan.execution_envelope.present else total_values.EMPTY_SLOT
    return replace(plan, kernels_by_rank=by_rank, execution_envelope=env, subgraph_demand=demand, pre_contraction_demand=frozen, sealed_region_programs=tuple(sealed.items()), structural_aliases=tuple(replace(w, producer=_or(lineage, w.producer, w.producer), producer_port=_or(out_rm, (w.producer, w.producer_port), w.producer_port)) for w in plan.structural_aliases))
