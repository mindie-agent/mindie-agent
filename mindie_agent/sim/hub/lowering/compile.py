# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Top-level pure-SSA rank compilation and PhysicalKernelPlan assembly.

[Role] Compile LogicalOpNode streams directly into ABI-verified PhysicalKernelPlan records.
[Invariants] Strictly pure LogicalOpNode with zero sibling private imports and zero lambdas.
[Timeouts & Locks] Synchronous in-memory compilation pipeline with no locks.
[Side-Effect Policy] Returns immutable PhysicalKernelPlan records without mutating inputs.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import replace
from math import prod
from types import MappingProxyType
from typing import Final, Literal, TypeAlias

from mindie_agent.contracts.stage_e_admission import StackReleasePin
from mindie_agent.sim import ir as _ir
from mindie_agent.sim.catalog import subgraph_obligations as _so
from mindie_agent.sim.catalog.draft_spec import optional_draft_spec
from mindie_agent.sim.catalog.obligation_deriver import derive_subgraph_demand_ledger
from mindie_agent.sim.hub import abi_resolver as _ar
from mindie_agent.sim.hub import graph_rewrite as _gr
from mindie_agent.sim.hub.lowering.ssa_ops import (
    MX32_SCALE_GROUP,
    bind_mc2_call_logical,
    materialize_sp_padding_ops_logical,
    swiglu_boundary_logical,
)
from mindie_agent.sim.ir import leaf_specs as _ls
from mindie_agent.sim.ir import logical_graph as _lg
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir import op_semantics as _os
from mindie_agent.sim.ir import physical_plan as _pp
from mindie_agent.sim.ir import subgraph_conservation as _sc
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.mla.leaf import PCP_SPARSE_PREFILL
from mindie_agent.sim.prediction.operators.mla_prolog.leaf import _layer_rotary_dim
from mindie_agent.sim.prediction.rewrite import RewrittenStep
from mindie_agent.sim.prediction.topology import Topology
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.runtime_contracts import Case

from . import abi_query as _aq
from . import contractions as _ct
from . import kernel_spec as _ks
from . import physical_inputs as _pi
from . import seal as _sl
from . import semantics as _sm
from . import types as _t
from . import values as _v
from .types import RANK_2, RANK_3, Graph, HwEnv, Node, lookup_or, unslot

_DemandSlot: TypeAlias = Slot[_sc.SubgraphDemandLedger]
_PrimSlot: TypeAlias = Slot[PrimitiveTable]
_Bufs: TypeAlias = tuple[_pp.PersistentBufferSpec, ...]
_ReqViews: TypeAlias = Mapping[int, _t.Requests]
_RankNodes: TypeAlias = tuple[tuple[int, tuple[Node, ...]], ...]
_Scope: TypeAlias = Literal["model", "body", "subgraph"]

_EMPTY_MAP: Final[Mapping[str, str]] = MappingProxyType({})


def compile_rank(
    replica: int, logical: tuple[Node, ...], hw: HwEnv, policy: _t.Policy, snap: _t.AbiSnap,
    resolver: _t.PlanAbiResolver, graph: Graph, topology: Topology, feat: _t.FeatSlot,
    case: Case, requests: _t.Requests, *, prepared: _v.RankInputs,
    prepared_replica: int, reused: Mapping[str, _pp.PhysicalKernelOp] = MappingProxyType({}),
    native_logical: bool = False, link_scopes: Mapping[str, str] = _EMPTY_MAP,
) -> Iterator[_pp.PhysicalKernelOp]:
    """Resolve ABIs and assemble the executable PhysicalKernelOp stream purely from LogicalOpNode."""
    quant, ideal = graph.checkpoint_quant, policy.stack_id == StackReleasePin.IDEAL_TARGET.value
    log_by_id, nodes = {n.op_id: n for n in logical}, prepared.affine.nodes
    by_id, draft = {n.op_id: n for n in nodes}, None
    if any(n.role == "draft" for n in nodes):
        method = next(
            (n.execution.speculation.draft_mode.value for n in nodes
             if n.role == "draft" and n.execution.speculation.draft_mode.present),
            graph.speculative.method,
        )
        draft = optional_draft_spec(case.model, "mtp" if method == "none" else method)
    layer_b = {b.layer_idx: b for b in quant.layer_bindings}
    vals, edges, s_ids = prepared.values, prepared.edges, prepared.stream_ids
    exec_e, scope = prepared.executable_edges, prepared.replay_scope
    for op in nodes:
        if op.op_id not in exec_e:
            continue
        if (cached := reused.get(op.op_id)) is not None:
            yield cached
            continue
        if (glue := prepared.affine_glue.get(op.op_id)) is not None:
            op = _gr.materialize_affine_op_logical(op, glue, vals[op.op_id])
        tr = prepared.affine.transfers.get(op.op_id)
        d_op = draft if draft is not None and op.role == "draft" else None
        lys = d_op.layer_plans if d_op is not None else case.model.layer_plans
        ly = lys[op.layer_idx] if not _t.is_vision_op(op) and 0 <= op.layer_idx < len(lys) else None
        d_rot = (
            (d_op.qk_rope_head_dim if d_op.attention_kind == "mla" and d_op.qk_rope_head_dim
             else _layer_rotary_dim(d_op, op.layer_idx, d_op.head_dim))
            if d_op is not None else 0
        )
        op = _ct.enrich_node_for_compile(op, by_id, case, ly, d_op is not None, d_rot)
        data, ctrls = exec_e[op.op_id]
        srcs = _t.node_source_ids(op)
        base_n = next((log_by_id[s] for s in srcs if s in log_by_id), None) or _ct.standalone_logical_node(op, quant.cache_state_abi)
        if (
            native_logical and op.op_id in log_by_id and glue is None
            and not op.contraction_members and base_n.op_id == op.op_id
            and len(srcs) <= 1 and op.execution.lowering == base_n.execution.lowering
            and op.logical_attrs.materialization_reason == base_n.logical_attrs.materialization_reason
        ):
            node = replace(base_n, data_deps=data, control_deps=ctrls) if (data != base_n.data_deps or ctrls != base_n.control_deps) else base_n
            if not node.logical_attrs.abi.present and op.execution.lowering.kernel.present:
                # Frontend native vectors (e.g. dcp_output_pack) bind their Triton symbol on
                # lowering.kernel; project the SourceLogicalAbi so the resolver can select it.
                node = replace(node, logical_attrs=replace(node.logical_attrs, abi=_sm.logical_attributes(op, quant.cache_state_abi).abi))
        else:
            la = replace(_sm.logical_attributes(op, quant.cache_state_abi), iteration_attention_join_rows=base_n.logical_attrs.iteration_attention_join_rows)
            sk = op_enums.parse_kernel_family(_sm.semantic_kind(op))
            node = replace(base_n, op_id=op.op_id, data_deps=data, control_deps=ctrls, semantic_kind=sk, logical_attrs=la)
        ins, outs = prepared.affine.inputs.get(op.op_id), vals[op.op_id]
        if ins is None:
            ins = _v.resolve_inputs(op, edges[op.op_id][0], vals, by_id)
        rank = topology.ranks(replica, op.stage)[0]
        ins = _pi.compile_physical_inputs(op, ins, graph, rank, case, d_op, requests, by_id, prepared, tr, ideal=ideal)
        in_p, out_p = tuple(_v.tensor_ports(ins, inputs=True)), tuple(_v.tensor_ports(outs))
        c_grp = _v.communication_group(topology, replica, op, hw, owner_rank=rank, link_scope=lookup_or(link_scopes, op.op_id, ""))
        mat, sh = _t.is_matrix(node.semantic_kind, op), _t.node_shape(op)
        # Routing and the fused MegaMoE call use the launch row count. Every
        # projected operand must actually have that storage in abi_ports.
        l_r = sh[0] if sh and (_t.is_route_unpack_op(op) or op.execution.moe.megamoe_geometry.present) else 0
        # A captured TP sum reduces the whole launch bucket. Logical request rows
        # remain on the SSA values, and abi_ports checks the actual allocations.
        if node.semantic_kind in {"allreduce", "tp_allreduce"} and _t.axis(op) == "tp" and op.capture.present:
            capture = op.capture.value
            if capture.graph_captured.value_or(False):
                l_r = capture.graph_physical_query_rows.value_or(0)
        in_lr = l_r or (out_p[0].logical_shape[0] if node.semantic_kind == "mul" and len(out_p) == 1 and len(out_p[0].logical_shape) == RANK_2 else 0)
        abi_in = tuple(_v.abi_ports(ins, in_p, matrix_inputs=mat, launch_rows=in_lr))
        md, nd, kd = _t.typed_matrix_mnk(op, op.semantic_kind) if mat else (0, 0, 0)
        non_g = mat and md > 0 and nd > 0 and kd > 0 and op.semantic_kind not in {"grouped_gemm", "grouped_moe"}
        if non_g and op.capture.present and any(
            p.role not in _t.MATRIX_AUXILIARY_ROLES | {"weight"} and p.shape == ((kd, md) if _t.matrix_transposes(op)[0] else (md, kd))
            for p in abi_in
        ):
            l_r = md
        abi_out = tuple(_v.abi_ports(outs, out_p, launch_rows=l_r, launch_cols=nd if non_g else 0))
        q_node = replace(op, semantic_kind=node.semantic_kind, logical_attrs=node.logical_attrs, data_deps=node.data_deps, control_deps=node.control_deps)
        query = unslot(_aq.build_abi_query(q_node, hw, snap, graph, c_grp, abi_in, abi_out, by_id, ideal=ideal))
        lay = quant.cache_state_abi.kv_layout if op.semantic_kind in {"attention", "gqa"} else _t.node_layout(op)
        abi_n, sp_pre = node, _t.sparse_mla_prefill(op)
        if query is not None and sp_pre and query.abi_id == PCP_SPARSE_PREFILL:
            abi_n = replace(node, semantic_kind="pcp_sparse_mla_prefill")
        elif query is not None and query.abi_id == "_swiglustep_kernel":
            query = replace(query, activation_kind="none")
        if swiglu_boundary_logical(op).text_or("") == "grouped_epilogue" and op.quant.weight_layout.present:
            lay, abi_n = op.quant.weight_layout.value, replace(abi_n, logical_attrs=replace(abi_n.logical_attrs, program_kind=EMPTY_SLOT))
        q_bind = _pi.occurrence_quant(op, layer_b, case, draft=d_op, layer=ly)
        if node.semantic_kind == "mc2_protocol":
            nq = bind_mc2_call_logical(query, op, by_id, case.model, case.runtime.parallel)
            if nq is not None and nq is not query:
                query = nq
                if not _t.is_ep_combine_op(op):
                    abi_n = replace(abi_n, logical_attrs=replace(abi_n.logical_attrs, comm_quant_mode=Slot.of(max(0, query.dispatch_quant_mode))))
        raw_s = unslot(op.semantics)
        vec_d = raw_s if isinstance(raw_s, _os.VectorSemantics) else None
        abi = _ct.resolve_op_abi(op, abi_n, query, tr, vec_d, hw, policy, snap, resolver, feat, q_bind, ly, lay, ins, in_p, abi_out, out_p, ideal)
        op, abi, c_grp, ins, in_p, rot_c = _ct.finalize_op_abi(op, abi, query, vec_d, c_grp, hw, prepared, ins, in_p, sh, sp_pre=sp_pre, ideal=ideal)
        cap_m = _sl.capture_mode(op, scope)
        vec_s = Slot.of(_ct.affine_vector_semantics(tr, in_p, out_p)) if tr is not None else _ct.bound_vector(op, abi, in_p, out_p, outs, case.model.norm_eps)
        spec: _ls.LeafKernelSpec = (
            replace(_gr.affine_leaf_spec(tr), vector_terms=vec_s) if tr is not None
            else _ks.build_kernel_spec(
                op, graph, abi, outs, Slot.of(case), requests, feature_plan=feat, comm_group=c_grp,
                runtime_env=hw.runtime_env, layer=_t.slot_opt(ly), inputs=ins,
                rotary_coefficient_dtype=rot_c, values=vals, vector=vec_s, by_id=by_id,
            )
        )
        if spec.kind == "vector_norm" and spec.variant == "ssa" and spec.vector_terms.present and tr is None:
            abi = replace(abi, implementation_id="ssa_vector")
        yield _sl.seal_kernel_op(
            op, node, abi, spec, query, q_bind, ly, ins, outs, in_p, out_p, c_grp, vec_s, cap_m,
            data, ctrls, srcs, replica=replica, rank=rank, stream_id=s_ids[op.stream or "main"],
            prepared=prepared, prepared_replica=prepared_replica, by_id=by_id,
            graph=graph, hw=hw, topology=topology, case=case, ideal=ideal,
        )


def logical_program_nodes(entries: Iterable[tuple[int, tuple[Node, ...]]]) -> _RankNodes:
    """Accept native Stage-2 SSA LogicalOpNode streams directly."""
    return tuple((int(replica), tuple(nodes)) for replica, nodes in entries)


def _fused_expert_source_members_logical(fused: Node) -> tuple[Node, ...]:
    geo, out = fused.execution.moe.megamoe_geometry.value, list[Node]()
    for member in fused.contraction_members:
        slot_kind = member.execution.moe.expert_slot_weight_kind.text_or("")
        if slot_kind in {"gate_up", "down"} and (geo.gmm1_msd_w4a8 if slot_kind == "gate_up" else geo.gmm2_msd_w4a8):
            mx = unslot(member.execution.matrix)
            m_sh = (mx.matrix_shape.value_or(()) if mx is not None else ()) or _t.typed_matrix_mnk(member)
            rw = unslot(member.execution.lowering.resource_work)
            base = (
                sum(fl for _, fl in rw.aic_flops) if rw is not None and rw.aic_flops
                else (float(_t.FLOPS_PER_MAC * prod(m_sh)) if len(m_sh) == RANK_3 else 0.0)
            )
            flops = base * _t.MSD_W4A8_FLOP_MULTIPLIER
            upd_rw = replace(rw or _ir.ResourceWorkTerms(), aic_flops=(("int4", flops),))
            upd_ex = replace(member.execution, lowering=replace(member.execution.lowering, resource_work=Slot.of(upd_rw)))
            wb = member.quant.weight_block
            upd_q = (
                replace(member.quant, weight_block=Slot.of((1, _pi.FUSED_MOE_MSD_SCALE_GROUP)))
                if wb.value_or(()) in {(), (1, 1)} else member.quant
            )
            member = replace(member, execution=upd_ex, quant=upd_q)
        out.append(member)
    return tuple(out)


def _hydrate_contracted_members_logical(
    nodes: tuple[Node, ...], phase: _ir.StepPhase, cache: _t.CacheAbi,
) -> tuple[Node, ...]:
    by_id = {n.op_id: n for n in nodes}
    values = {n.op_id: _v.produced_values_for(n, by_id) for n in nodes}
    out: list[Node] = []
    for node in nodes:
        role = node.role
        members = _hydrate_contracted_members_logical(node.contraction_members, phase, cache) if node.contraction_members else ()
        proj = _ct.project_logical_node(
            node, by_id, values, cache, role=role, layer=None, vocab=0, spec_tokens=0,
            join_rows=EMPTY_SLOT, explicit_cast=False, members=members,
        )
        out.append(replace(
            proj, quant_role=node.quant_role, ports=node.ports, quant=node.quant,
            sharding=node.sharding, execution=node.execution,
        ))
    return tuple(out)


def _normalize_demand_nodes(nodes: tuple[Node, ...]) -> tuple[Node, ...]:
    """Normalize folded SSA contracts to canonical demand-derivation inputs."""
    out: list[Node] = []
    for n in nodes:
        ex, q = n.execution, n.quant
        if _pp.is_shared_dequant_swiglu(ex.matrix) and not ex.matrix.value.matrix_shape.present and len(sh := _t.node_shape(n)) == RANK_2:
            ex = replace(ex, matrix=Slot.of(replace(ex.matrix.value, matrix_shape=Slot.of(sh))))
        if q.weight_storage_format.present and q.weight_storage_format.value.scale_elem_bits == 0:
            q = replace(q, weight_storage_format=EMPTY_SLOT)
        if q.source_dtype.present and not q.input_dtype.present and not q.input_format.present:
            q = replace(q, input_dtype=q.source_dtype)
        out.append(replace(n, execution=ex, quant=q) if (ex is not n.execution or q is not n.quant) else n)
    return tuple(out)


def _freeze_sources_logical(
    graph: Graph, executable: _RankNodes, source_nodes: _RankNodes, topology: Topology, hw: HwEnv,
) -> _sc.SubgraphDemandLedger:
    if source_nodes:
        snap = tuple(
            (rep, _ct.bind_floating_mla_transpose_bmm(rep, ns, hw))
            if any(
                (n.ports.native_tensor_view.present or n.execution.lowering.native_implementation.present)
                and n.quant.precision_abi_signature.present
                for n in ns
            ) else (rep, ns)
            for rep, ns in source_nodes
        )
    else:
        snap = executable
    expanded, recovered = list[tuple[int, tuple[Node, ...]]](), dict[tuple[int, str], Node]()
    for rep, ns in snap:
        if not (members := tuple(m for n in ns for m in n.contraction_members)):
            expanded.append((rep, ns))
            continue
        flat = tuple(m for n in ns for m in (_fused_expert_source_members_logical(n) if n.contraction_members else (n,)))
        m_ids = {m.op_id for m in members}
        hydrated = _hydrate_contracted_members_logical(flat, graph.phase, graph.checkpoint_quant.cache_state_abi)
        recovered.update({(rep, n.op_id): n for n in hydrated if n.op_id in m_ids})
        expanded.append((rep, flat))
    expanded = [(rep, _normalize_demand_nodes(ns)) for rep, ns in expanded]
    owners = {(rep, n.stage) for rep, ns in expanded for n in ns}
    prologs = frozenset(
        (rep, s) for rep, ns in executable for n in ns
        if n.execution.fusion.fusion_role.text_or("") == "mla_prolog" for s in _t.node_source_ids(n)
    )
    frozen = _so.freeze_pre_contraction_demand(
        graph, expanded, die_by_replica_stage={o: topology.ranks(*o)[0] for o in owners},
        contracted_nodes=recovered, fused_members=frozenset(recovered), prolog_members=prologs,
    )
    programs: dict[tuple[int, str], tuple[_os.VectorTermBinding, ...]] = {}
    for rep, ns in expanded:
        by_id = {n.op_id: n for n in ns}
        for node in ns:
            decl = unslot(node.semantics)
            if isinstance(decl, _os.VectorSemantics):
                programs[rep, node.op_id] = decl.terms
            elif node.semantic_kind == "quantize" and len(node.data_deps) == 1 and node.data_deps[0] in by_id:
                src = by_id[node.data_deps[0]]
                up, sh = unslot(src.semantics), _t.node_shape(node)
                sc, grp = node.quant.activation_scale_shape, node.quant.activation_group_size.value_or(0)
                if (
                    isinstance(up, _os.VectorSemantics) and up.situ.present and sc.present
                    and grp == MX32_SCALE_GROUP and sh and sh[-1] % (RANK_2 * grp) == 0
                    and node.quant.activation_scale_format.text_or("") == "fp8_e8m0"
                ):
                    o_dt = _sm.semantic_dtype(node.quant.output_format.text_or(_t.node_dtype(node)))
                    programs[rep, node.op_id] = _ls.mx_quant_terms(
                        "input", sh, sc.value, o_dt, grp, input_dtype=_sm.semantic_dtype(_t.node_dtype(src)),
                    )
    if not programs:
        return frozen
    patched: list[_sc.SubgraphDemandEntry] = []
    for item in frozen.entries:
        if (terms := programs.get((item.replica, item.source_id))) is None or item.semantic_role != f"{item.source_id}:compute":
            patched.append(item)
            continue
        vec = tuple(
            _sc.SemanticWorkItem(
                f"{item.source_id}:{k}:{dt}", k, dt, amt, ("aiv_simd", "aiv_simt"),
                replica=item.replica, pp_stage=item.pp_stage, die=item.die,
            ) for (k, dt), amt in _pp.vector_semantic_work(terms).items()
        )
        cube = tuple(w for w in item.semantic_work if w.kind in _sc.CUBE_WORK_KINDS)
        patched.append(replace(item, required_aiv_ops=sum(w.logical_ops for w in vec), semantic_work=(*cube, *vec)))
    return _sc.SubgraphDemandLedger.from_entries(tuple(patched), lineage=frozen.lineage)


def _compile_plan_logical(
    program: _ir.VerifiedLogicalProgram,
    request_views: _ReqViews, case: Case, hw: HwEnv, policy: _t.Policy, snap: _t.AbiSnap,
    resolver: _t.PlanAbiResolver, *, resource_fusion: bool, rewrite_names: tuple[str, ...],
    plan_digest: str, scope: _Scope, rewritten: Slot[RewrittenStep] = EMPTY_SLOT,
    demand_snapshot: _DemandSlot = EMPTY_SLOT, source_nodes: _RankNodes = (),
    link_scopes_by_replica: Mapping[int, Mapping[str, str]] = MappingProxyType({}),
    feature_plan: _t.FeatSlot = EMPTY_SLOT, reuse_ranks: bool = True,
    rank_invariant_ep_owner: bool = False, primitive_table: _PrimSlot = EMPTY_SLOT,
    persistent_buffers: _Bufs = (),
) -> _pp.PhysicalKernelPlan:
    graph, topology = program.graph, Topology(case.machine, case.runtime.parallel)
    witnesses: dict[tuple[int, str], _pp.FloatingTransposePrecision] = {}
    sources = tuple((rep, _ct.bind_floating_mla_transpose_bmm(rep, ns, hw, witnesses)) for rep, ns in graph.nodes_by_rank)
    if not demand_snapshot.present:
        demand_snapshot = Slot.of(_freeze_sources_logical(graph, sources, source_nodes, topology, hw))
    logical, k_map = dict(graph.nodes_by_rank), defaultdict[int, list[_pp.PhysicalKernelOp]](list)
    dem_srcs, aff_dems, aliases = list[tuple[int, tuple[Node, ...]]](), list[_sc.SubgraphDemandEntry](), list[_pp.StructuralAliasWitness]()
    tpls: dict[tuple[int, tuple[tuple[int, int], ...]], _sl.CompiledRank] = {}
    use_1d_rope, fp_val = hw.soc_arch == "A5" and _sl.uses_1d_text_rope(case.model), unslot(feature_plan)
    nat_fus = (
        resource_fusion and hw.soc_arch == snap.soc_arch
        and policy.stack_id not in {"raw-eager", StackReleasePin.IDEAL_TARGET.value}
        and not policy.caller_pins and (fp_val is None or fp_val.feature_track != "eager")
    )
    sinkhorn = _gr.native_hc_iterations(case.model, snap, _ar.resolve_abi_registry()) if nat_fus else {}
    txt_g = nat_fus and _gr.text_gated_admitted(snap)
    g_ab = (_ar.grouped_swiglu_abi(hw.soc_arch), _ar.grouped_swiglu_abi(hw.soc_arch, weight_dtype="int4"))
    g_syms = frozenset(a.symbol for a in g_ab if a is not None and a.symbol in snap.available_symbols)
    c_ok = case.runtime.environment_declaration.package_state("cann_ops_transformer") is not False
    do_gsw = nat_fus and fp_val is not None and fp_val.fusions.gmm_swiglu_quant and c_ok and bool(g_syms)
    cmb_n = nat_fus and "_hc_combine_norm_kernel" in snap.available_symbols
    for rep, r_nodes in sources:
        log_n = logical[rep]
        r_nodes = materialize_sp_padding_ops_logical(r_nodes)
        if nat_fus and hw.soc_arch == "A5":
            r_nodes = _ct.bind_situ_mx(r_nodes, snap, case.model)
        if do_gsw:
            r_nodes = _ct.bind_grouped_swiglu(r_nodes, hw, snap, graph, g_syms)
        r_nodes = _gr.rewrite_hyper_connections_logical(r_nodes, sinkhorn, text_gated=txt_g, combine_norm=cmb_n)
        reqs, t_aff = lookup_or(request_views, rep, ()), any(n.ports.affine_realizations for n in r_nodes)
        key = (len(r_nodes), tuple((v.q_len, v.context) for v in reqs))
        tpl = None if t_aff else tpls.get(key)
        reused = (
            _sl.reuse_rank(tpl, rep, r_nodes, log_n, reqs, topology, hw, rank_invariant_ep_owner=rank_invariant_ep_owner)
            if tpl is not None else EMPTY_SLOT
        )
        prep, prep_r = (tpl.prepared, tpl.replica) if tpl is not None and reused.present else (_v.prepare_rank_inputs(rep, r_nodes), rep)
        aliases.extend(_v.structural_aliases(rep, r_nodes, prep, topology))
        compiled = (
            tuple(reused.value.values()) if reused.present and len(reused.value) == len(prep.executable_edges)
            else tuple(compile_rank(
                rep, log_n, hw, policy, snap, resolver, graph, topology, feature_plan, case, reqs,
                prepared=prep, prepared_replica=prep_r, reused=reused.value_or({}),
                native_logical=True, link_scopes=lookup_or(link_scopes_by_replica, rep, _EMPTY_MAP),
            ))
        )
        if reuse_ranks and tpl is None and not t_aff:
            tpls[key] = _sl.CompiledRank(rep, r_nodes, log_n, reqs, prep, compiled)
        exec_n = tuple(n for n in prep.affine.nodes if n.op_id in prep.executable_edges)
        dem_srcs.append((rep, _normalize_demand_nodes(exec_n)))
        aff_dems.extend(_v.affine_transfer_demands(rep, prep.affine, topology))
        src_by_id = {n.op_id: n for n in prep.affine.nodes}
        for k in compiled:
            _, stage, die, oid = k.occurrence_key
            k = _pi.bind_implicit_weight_scale(k, src_by_id[oid])
            # Replica graphs can share an AllGather template. Resolve its
            # local bank in physical EP order after any template reuse.
            s = k.spec
            if s.kind == "moe_routing" and 0 < (bank := s.expert_range_end - s.expert_range_start) < s.num_experts:
                owner = next(g.index(die) for g in topology.groups("ep", rep, stage) if die in g)
                k = replace(k, spec=replace(s, expert_range_start=owner * bank, expert_range_end=(owner + 1) * bank))
            if (w := witnesses.get((rep, oid))) is not None:
                k = replace(k, floating_transpose_precision=Slot.of(w))
            k_map[die].extend(_sl.kernel_companions(k, hw, uses_1d_text_rope=use_1d_rope))
    k_by_r = tuple((r, tuple(ks)) for r, ks in sorted(k_map.items()))
    sg_dem = derive_subgraph_demand_ledger(graph, dem_srcs, (k for _, grp in k_by_r for k in grp))
    if aff_dems and demand_snapshot.present:
        f = demand_snapshot.value
        demand_snapshot = Slot.of(_sc.SubgraphDemandLedger.from_entries((*f.entries, *aff_dems), lineage=f.lineage))
    return _sl.seal_compiled_plan(
        program, k_map, k_by_r, sg_dem, _so.project_frozen_subgraph_demand(demand_snapshot, (), k_by_r),
        tuple(aliases), request_views, case, hw, policy, resource_fusion=resource_fusion, rewrite_names=rewrite_names,
        plan_digest=plan_digest, scope=scope, rewritten=rewritten, feature_plan=feature_plan,
        primitive_table=primitive_table, persistent_buffers=persistent_buffers,
    )


def _same_stage2_node(left: Node, right: Node) -> bool:
    # Only instance provenance and request identity can differ. Dataclass
    # equality includes all causal fields, including future port contracts.
    return left is right or replace(
        left, native_layer_id=right.native_layer_id, source_bindings=right.source_bindings,
        provenance=right.provenance, requests=right.requests,
    ) == right


def project_logical_nodes(
    nodes: Iterable[Node], phase: _ir.StepPhase, cache: _t.CacheAbi, *,
    model: ModelSpec | None = None, speculative_tokens: int = 0, bind_iteration_joins: bool = False,
) -> Iterator[Node]:
    """Hydrate raw Stage-2 SSA nodes into Stage-2.5 admitted LogicalOpNodes."""
    raw = tuple(nodes)
    by_id = {n.op_id: n for n in raw}
    values = {n.op_id: _v.produced_values_for(n, by_id) for n in raw}
    layers, attn_rows = ({ly.index: ly for ly in model.layer_plans} if model is not None else {}), dict[str, int]()
    for node in raw:
        role: _lg.LogicalRole = node.role if node.role else phase
        join_r: Slot[int] = EMPTY_SLOT
        if bind_iteration_joins:
            vals = values[node.op_id]
            op_r = vals[0]["logical_shape"][0] if (vals and vals[0]["logical_shape"]) else (_t.node_shape(node)[0] if _t.node_shape(node) else 0)
            if node.semantic_kind == "attention":
                attn_rows[node.op_id] = node.execution.attention.query_rows.value_or(op_r)
            elif (
                node.semantic_kind == "output_projection" and len(node.data_deps) > 1
                and all(d in attn_rows for d in node.data_deps) and (rows := sum(attn_rows[d] for d in node.data_deps)) == op_r
            ):
                join_r = Slot.of(rows)
        members = (
            tuple(project_logical_nodes(node.contraction_members, phase, cache, model=model, speculative_tokens=speculative_tokens))
            if node.contraction_members else ()
        )
        proj = _ct.project_logical_node(
            node, by_id, values, cache, role=role, layer=None if role == "draft" else layers.get(node.layer_idx),
            vocab=model.vocab_size if model is not None else 0, spec_tokens=speculative_tokens, join_rows=join_r,
            members=members,
        )
        qr = node.execution.lowering.structure_role.value if node.execution.lowering.structure_role.present else node.quant_role
        yield replace(proj, quant_role=qr)


def project_logical_ranks(
    entries: Iterable[tuple[int, tuple[Node, ...]]], phase: _ir.StepPhase, cache: _t.CacheAbi, *,
    model: ModelSpec, speculative_tokens: int, bind_iteration_joins: bool = False,
) -> Iterator[tuple[int, tuple[Node, ...]]]:
    """Share projected Stage-2.5 SSA nodes across structurally identical DP replicas."""
    tpls: dict[int, tuple[tuple[Node, ...], tuple[Node, ...]]] = {}
    for rep, nodes in entries:
        if (tpl := tpls.get(len(nodes))) is not None and all(_same_stage2_node(o, n) for o, n in zip(tpl[0], nodes, strict=True)):
            yield rep, tpl[1]
            continue
        projected = tuple(project_logical_nodes(
            nodes, phase, cache, model=model, speculative_tokens=speculative_tokens, bind_iteration_joins=bind_iteration_joins,
        ))
        tpls.setdefault(len(nodes), (nodes, projected))
        yield rep, projected


def compile_logical_program(
    program: _ir.VerifiedLogicalProgram, case: Case, hw: HwEnv, policy: _t.Policy, snap: _t.AbiSnap,
    resolver: _t.PlanAbiResolver, *, request_views: _ReqViews = MappingProxyType({}), scope: _Scope = "model",
    resource_fusion: bool = False, rewrite_names: tuple[str, ...] = (), demand_snapshot: _DemandSlot = EMPTY_SLOT,
    source_nodes: _RankNodes = (), rewritten: Slot[RewrittenStep] = EMPTY_SLOT,
    plan_digest: str = "", link_scopes_by_replica: Mapping[int, Mapping[str, str]] = MappingProxyType({}),
    feature_plan: _t.FeatSlot = EMPTY_SLOT, reuse_ranks: bool = True, rank_invariant_ep_owner: bool = False,
    primitive_table: _PrimSlot = EMPTY_SLOT, persistent_buffers: _Bufs = (),
) -> _pp.PhysicalKernelPlan:
    """Native Stage-3 SSA compiler entry accepting VerifiedLogicalProgram directly."""
    eff_digest = plan_digest or program.graph.lowering_binding_sha256
    return _compile_plan_logical(
        program, request_views, case, hw, policy, snap, resolver,
        resource_fusion=resource_fusion, rewrite_names=rewrite_names, plan_digest=eff_digest,
        scope=scope, rewritten=rewritten, demand_snapshot=demand_snapshot, source_nodes=source_nodes,
        link_scopes_by_replica=link_scopes_by_replica, feature_plan=feature_plan, reuse_ranks=reuse_ranks,
        rank_invariant_ep_owner=rank_invariant_ep_owner, primitive_table=primitive_table,
        persistent_buffers=persistent_buffers,
    )
