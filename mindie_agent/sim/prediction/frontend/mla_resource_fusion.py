# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Bind declared MLA prolog / fused compressor SSA subgraphs and local cache traffic."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from graphlib import TopologicalSorter
from math import prod
from typing import TYPE_CHECKING

from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, PortName, domain_id_text
from mindie_agent.sim.ir.domain_types import NodeId, OpFamilyId
from mindie_agent.sim.ir.feature_plan import CaptureSegmentKey
from mindie_agent.sim.ir.graph_rewriter import PortRef, SubgraphRewriteSession
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import PortBindingRecord
from mindie_agent.sim.ir.op_domain_contracts import (
    FusionBoundaryDeclaration,
    FusionPhaseDeclaration,
    TensorGeometry,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction import fusion_regions as fr
from mindie_agent.sim.prediction.frontend.packed_prolog import PROFILE as PACKED_PROFILE
from mindie_agent.sim.prediction.frontend.packed_prolog import validate_view
from mindie_agent.sim.prediction.frontend.packed_prolog import view as packed_view
from mindie_agent.sim.prediction.structure_groups import declared_mla_prolog
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.json_wire import JsonValue, project_json

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.frontend.packed_prolog import _PackedDeclaration
    from mindie_agent.sim.prediction.structure_groups import _MlaPrologView

RECIPE = "declared_native_fusion"
_ROLE = "mla_prolog"
_COMPRESSOR_ROLE = "compressor"
_ROLES = frozenset({_ROLE, _COMPRESSOR_ROLE})
_ARCH35_PROFILE = "mla_prolog_arch35_split_m_n_ae923905"
_PROFILES = frozenset({"preserve_workspaces", PACKED_PROFILE, _ARCH35_PROFILE})
_INPUT_NORM_PORT = PortName("input_norm_weight")
_INPUT_NORM_PORTS = frozenset({"input_norm", "input_norm_weight", "weight_input_norm", "rmsnorm_gamma_input"})
_WEIGHTED_NORM_FAMILIES = frozenset({"rmsnorm", "rmsnorm_quant", "add_rmsnorm", "add_rmsnorm_quant", "layernorm"})
_STATIC_PROLOG_QUANT_KIND = "AscendQuantV2"


def _absorbable_static_prolog_quant_logical(member: LogicalOpNode, *, prolog_role: bool) -> bool:
    return (
        prolog_role and member.semantic_kind == "quantize" and member.source_boundary == "kernel"
        and not fr.node_has_collective(member)
        and domain_id_text(member.execution.lowering.native_kind) == _STATIC_PROLOG_QUANT_KIND
    )


def _validate_packed_prolog_view(view: _MlaPrologView) -> None:
    expected = packed_view(view.latent_rank, view.rope_width, query_format=view.token_dtype, cache_dtype=view.cache_dtype)
    declaration: _PackedDeclaration = {
        "latent_rank": view.latent_rank, "rope_width": view.rope_width,
        "token_dtype": view.token_dtype, "cache_dtype": view.cache_dtype,
        "projection_weight_dtypes": view.projection_weight_dtypes,
        "absorbed_weight_dtype": view.absorbed_weight_dtype,
        "norm_dtype": view.norm_dtype, "query_norm_dtype": view.query_norm_dtype,
    }
    if view.packed_cache.present and project_json(view.packed_cache.value.to_dict()) == project_json(expected):
        declaration["packed_cache"] = expected
    validate_view(declaration)


def _profile(options: Mapping[str, JsonValue]) -> str:
    roles = options.get("roles")
    if (not isinstance(roles, (tuple, list)) or not roles or len(set(roles)) != len(roles)
            or not set(roles) <= _ROLES or options.get("program_profiles") or options.get("program_options")):
        raise ModelingError("native_fusion_requires_typed_leaf_for_selected_roles")
    traffic = options.get("traffic_profile", "preserve_workspaces")
    if isinstance(traffic, Mapping):
        traffic = traffic.get(_ROLE, "preserve_workspaces")
    if not isinstance(traffic, str) or traffic not in _PROFILES:
        raise ModelingError("native_fusion_traffic_profile_unknown")
    return traffic


def _prolog_input_views_logical(
    members: Sequence[LogicalOpNode], member_ids: Mapping[str, int],
) -> tuple[tuple[TensorGeometry, ...], tuple[TensorGeometry, ...]]:
    tensor_inputs: dict[TensorGeometry, None] = {}
    source_views: dict[TensorGeometry, None] = {}
    for member in members:
        ports, call = member.ports, member.execution.lowering.native_call
        declared = (*ports.tensor_inputs, *ports.source_views, *(call.value.inputs if call.present else ()))
        input_norms = tuple(v for v in declared if v.port.value in _INPUT_NORM_PORTS)
        pw = member.execution.pointwise
        is_entry_norm = member.semantic_kind in _WEIGHTED_NORM_FAMILIES and all(dep not in member_ids for dep in member.data_deps)
        absorbs_norm = pw.norm_has_weight.value_or(member.semantic_kind in _WEIGHTED_NORM_FAMILIES) and (
            is_entry_norm or any(
                o.family.present and o.family.value.value in _WEIGHTED_NORM_FAMILIES and o.scope == Slot.of("attention")
                for o in member.execution.fusion.fused_origin_scopes
            )
        )
        if absorbs_norm and not input_norms:
            gamma = next((v for v in declared if v.port.value in {"gamma", "weight"}), None)
            if gamma is None:
                sh = fr.node_primary_shape(member)
                width = pw.reduction_width.value_or(sh[-1] if sh else 0)
                dt = member.quant.norm_weight_dtype.value_or(fr.node_primary_dtype(member))
                gamma = TensorGeometry(_INPUT_NORM_PORT, Slot.of(dt), Slot.of((width,)), producer=Slot.of(NodeId(member.op_id)))
            input_norms = (replace(gamma, port=_INPUT_NORM_PORT),)
        for v in input_norms:
            source_views[v] = None
            tensor_inputs[replace(v, producer=EMPTY_SLOT, producer_port=EMPTY_SLOT) if domain_id_text(v.producer) in member_ids else v] = None
        for v in ports.tensor_inputs:
            prod = domain_id_text(v.producer)
            if prod and prod not in member_ids and v.port.value not in _INPUT_NORM_PORTS:
                tensor_inputs[v] = None
    return tuple(tensor_inputs), tuple(source_views)


def _node_consumed_ports(node: LogicalOpNode, target_ids: set[str], by_id: Mapping[str, LogicalOpNode]) -> list[tuple[str, str]]:
    uses: list[tuple[str, str]] = []
    bound: set[str] = set()
    for b in node.ports.input_bindings.value_or(()):
        pid = b.producer.value
        if pid in target_ids and pid in by_id and by_id[pid].logical_outputs:
            spec = fr.node_output_spec(by_id[pid], b.port.value) or by_id[pid].logical_outputs[0]
            pair = (pid, spec.name)
            if pair not in uses:
                uses.append(pair)
            bound.add(pid)
    for _, pid, port in node.input_producers:
        if pid in target_ids and pid not in bound and pid in by_id and by_id[pid].logical_outputs:
            spec = fr.node_output_spec(by_id[pid], port) or by_id[pid].logical_outputs[0]
            pair = (pid, spec.name)
            if pair not in uses:
                uses.append(pair)
            bound.add(pid)
    for dep in node.data_deps:
        if dep in target_ids and dep not in bound and dep in by_id and by_id[dep].logical_outputs:
            pair = (dep, by_id[dep].logical_outputs[0].name)
            if pair not in uses:
                uses.append(pair)
    return uses


def _external_outputs_logical(
    nodes: Sequence[LogicalOpNode], members: Sequence[LogicalOpNode], public_outputs: Sequence[str], *,
    by_id: Mapping[str, LogicalOpNode] | None = None, users_by_prod: Mapping[str, Sequence[str]] | None = None,
    pos: Mapping[str, int] | None = None,
) -> tuple[tuple[tuple[str, str, str, TensorSpec], ...], tuple[str, ...]]:
    by_id = by_id if by_id is not None else {n.op_id: n for n in nodes}
    member_ids = {m.op_id for m in members}
    specs: list[tuple[str, str]] = []
    consumed_members: set[str] = set()
    if users_by_prod is not None and pos is not None:
        outside_ids = sorted(
            {u for m in members for u in (users_by_prod.get(m.op_id) or ()) if u not in member_ids and u in pos},
            key=pos.__getitem__,
        )
        outside_nodes: Sequence[LogicalOpNode] = tuple(by_id[u] for u in outside_ids)
    else:
        outside_nodes = tuple(n for n in nodes if n.op_id not in member_ids)
    for node in outside_nodes:
        for pair in _node_consumed_ports(node, member_ids, by_id):
            consumed_members.add(pair[0])
            if pair not in specs:
                specs.append(pair)
    public_refs: set[tuple[str, str]] = set()
    for entry in public_outputs:
        mid, out_p = entry.rsplit(".", 1) if "." in entry else (entry, "output")
        if mid in member_ids:
            public_refs.add((mid, out_p))
            if (mid, out_p) not in specs:
                specs.append((mid, out_p))
    internal_used = {pid for m in members for pid, _ in _node_consumed_ports(m, member_ids - {m.op_id}, by_id)}
    for m in members:
        if any(p[0] == m.op_id for p in public_refs) or m.op_id in consumed_members or m.op_id in internal_used:
            continue
        for s in m.logical_outputs:
            if (m.op_id, s.name) not in specs:
                specs.append((m.op_id, s.name))
    if (
        len(specs) >= 2
        and specs[0][0] in by_id and by_id[specs[0][0]].semantic_kind in _WEIGHTED_NORM_FAMILIES
        and specs[1][0] in by_id and by_id[specs[1][0]].semantic_kind not in _WEIGHTED_NORM_FAMILIES
        and specs[1][1] == "output"
    ):
        specs[0], specs[1] = specs[1], specs[0]
    counts: dict[str, int] = {}
    for _, out_name in specs:
        counts[out_name] = counts.get(out_name, 0) + 1
    seen: dict[str, int] = {}
    resolved: list[tuple[str, str, str, TensorSpec]] = []
    for mid, out_name in specs:
        spec = fr.node_output_spec(by_id[mid], out_name) if mid in by_id else None
        if spec is None:
            continue
        if counts[out_name] == 1:
            port = out_name
        else:
            ordinal = fr.lookup_or(seen, out_name, 0)
            seen[out_name] = ordinal + 1
            port = f"{out_name}__{ordinal}"
        resolved.append((mid, out_name, port, spec))
    ext_member_ids = tuple(dict.fromkeys((mid for mid, _, _, _ in resolved), False))
    return tuple(resolved), ext_member_ids


def _mlapo_output_port(member: LogicalOpNode, anchor: LogicalOpNode) -> str:
    """Map each externally used SSA value to the corresponding SFA return."""
    if member is anchor:
        return "q_out"
    if member.semantic_kind in _WEIGHTED_NORM_FAMILIES:
        return "norm"
    if member.semantic_kind in {"cache_store", "kv_store", "kv_cache_write", "kv_compress_epilog"}:
        return "kv_cache_out"
    if member.semantic_kind in {"elementwise", "rotary"}:
        return "q_rope_out"
    raise ModelingError(f"mlapo_output_source_unsupported:{member.op_id}")


def _bind_mlapo_cache_planes(session: SubgraphRewriteSession, fused: LogicalOpNode) -> None:
    """A combined cache write now exposes independently addressed Ckv and Kr."""
    for cid in session.users_of(fused.op_id):
        node = session.by_id[cid]
        bindings = node.ports.input_bindings.value_or(())
        ports = {b.port.value for b in bindings if b.producer.value == fused.op_id}
        if "kv_cache_out" in ports and "kr_cache_out" not in ports:
            extra = PortBindingRecord(NodeId(fused.op_id), PortName("kr_cache_out"))
            updated = replace(node.ports, input_bindings=Slot.of((*bindings, extra)))
            at = session.pos[cid]
            session.splice(at, at, (replace(node, ports=updated),))


def _capture_segment_key_logical(node: LogicalOpNode) -> CaptureSegmentKey | None:
    if not node.capture.present:
        return None
    cap = node.capture.value
    if cap.segment.present:
        return cap.segment.value
    seg_ord = cap.segment_ordinal
    if type(seg_ord) is int and seg_ord != 0:
        return CaptureSegmentKey("body", "body", seg_ord)
    if isinstance(seg_ord, str) and seg_ord:
        return (
            CaptureSegmentKey("body", "body", int(seg_ord)) if seg_ord.isdecimal()
            else CaptureSegmentKey("body", seg_ord, 0)
        )
    return None


def _validate_capture_uniform_logical(members: Sequence[LogicalOpNode]) -> None:
    captured = tuple(m.capture.value.graph_captured if m.capture.present else EMPTY_SLOT for m in members)
    if captured and not all(v == captured[0] for v in captured):
        raise ModelingError("native_fusion_crosses_graph_capture_boundary")
    keys = tuple(_capture_segment_key_logical(m) for m in members)
    if keys and not all(k == keys[0] for k in keys):
        raise ModelingError("native_fusion_crosses_graph_capture_boundary")
    cap_val = captured[0].value if captured and captured[0].present else None
    ord_val = keys[0].local_segment_ordinal if keys and isinstance(keys[0], CaptureSegmentKey) else None
    if (cap_val is not None and type(cap_val) is not bool) or (
        ord_val is not None and (type(ord_val) is not int or ord_val < 0)
    ):
        raise ModelingError("native_fusion_invalid_capture_assignment")


def _canonicalize_fusion_consumers(
    session: SubgraphRewriteSession, members: Sequence[LogicalOpNode], *, bind_bare_deps: bool,
) -> None:
    member_ids = {m.op_id for m in members}
    valid_ports = {
        m.op_id: (m.logical_outputs[0].name, {s.name for s in m.logical_outputs} | {f"{m.op_id}.{s.name}" for s in m.logical_outputs})
        for m in members if m.logical_outputs
    }
    if not valid_ports:
        return
    consumers = {cid for mid in valid_ports for cid in session.users_of(mid) if cid not in member_ids}
    for cid in consumers:
        if (consumer := session.by_id.get(cid)) is None:
            continue
        changed = False
        new_prods = consumer.input_producers
        if consumer.input_producers:
            prods_list: list[tuple[int, str, str]] = []
            for idx, pid, pname in consumer.input_producers:
                if (info := valid_ports.get(pid)) is not None and pname not in info[1]:
                    prods_list.append((idx, pid, info[0]))
                    changed = True
                else:
                    prods_list.append((idx, pid, pname))
            if changed:
                new_prods = tuple(prods_list)
        new_ports = consumer.ports
        binds_list: list[PortBindingRecord] = []
        b_changed = False
        if consumer.ports.input_bindings.present:
            for rec in consumer.ports.input_bindings.value:
                if (info := valid_ports.get(rec.producer.value)) is not None and rec.port.value not in info[1]:
                    binds_list.append(PortBindingRecord(rec.producer, PortName(info[0])))
                    b_changed = True
                else:
                    binds_list.append(rec)
        member_data_deps = [dep for dep in consumer.data_deps if dep in valid_ports]
        if bind_bare_deps or len(member_data_deps) > 1:
            ctrl_only = set(consumer.control_deps) | {e.predecessor.value for e in consumer.ports.control_edges.value_or(())}
            if not consumer.ports.input_bindings.present and new_prods:
                binds_list = [
                    PortBindingRecord(
                        NodeId(pid),
                        PortName(
                            spec.name
                            if pid in session.by_id and (spec := fr.node_output_spec(session.by_id[pid], pname)) is not None
                            else pname
                        ),
                    )
                    for _, pid, pname in new_prods
                ]
            bound_producers = {rec.producer.value for rec in binds_list}
            for dep in member_data_deps:
                if dep not in bound_producers and dep not in ctrl_only:
                    binds_list.append(PortBindingRecord(NodeId(dep), PortName(valid_ports[dep][0])))
                    bound_producers.add(dep)
                    b_changed = True
        if b_changed:
            new_ports = replace(consumer.ports, input_bindings=Slot.of(tuple(binds_list)))
            changed = True
        if changed:
            cpos = session.pos[cid]
            session.splice(cpos, cpos, (replace(consumer, input_producers=new_prods, ports=new_ports),))


def lower_native_fusions_logical(
    nodes: Sequence[LogicalOpNode], runtime: Software, options: Mapping[str, JsonValue],
    *, public_outputs: tuple[str, ...] = (), binding_required: bool = True,
) -> tuple[LogicalOpNode, ...]:
    """Contract declared MLA prolog / compressor SSA subgraphs via ``ir.graph_rewriter``."""
    work = tuple(nodes)
    profile = _profile(options)
    selected = options["roles"]
    groups = tuple(
        (group, members) for group, _, members in fr.resolve_subgraph_groups_logical(work)
        if isinstance(selected, (tuple, list)) and group.role.text_or("") in selected
    )
    eligible = tuple(
        (group, members) for group, members in groups
        if (fields := group.canonical_fields(project_json)) and ("native_fusion_eligible" not in fields or fields["native_fusion_eligible"] is not False)
    )
    if not eligible:
        if not binding_required or groups or runtime.parallel.pp > 1 or all(
            n.role == "draft" or n.semantic_kind == "native_fusion" for n in work
        ):
            return work
        raise ModelingError(f"native_fusion_selected_roles_unmatched:{_ROLE}")
    by_id = {n.op_id: n for n in work}
    users_by_prod = fr.node_users_map(work)
    pos = {n.op_id: i for i, n in enumerate(work)}
    claimed: set[str] = set()
    rewrites: list[tuple[tuple[LogicalOpNode, ...], LogicalOpNode, tuple[tuple[PortRef, PortRef] | tuple[NodeId, NodeId], ...], dict[str, str], bool]] = []
    for group, members in eligible:
        prolog_role = group.role.text_or("") == _ROLE
        anchor = members[-1] if prolog_role else next((n for n in members if n.execution.lowering.native_kind.present), members[-1])
        members = members if prolog_role else members[members.index(anchor):]
        ids = {n.op_id: i for i, n in enumerate(members)}
        if ids.keys() & claimed:
            raise ModelingError("native_fusion_selected_groups_overlap")
        if len({(n.stage, n.role, n.stream) for n in members}) != 1:
            raise ModelingError("native_fusion_crosses_stage_phase_or_stream")
        _validate_capture_uniform_logical(members)
        if any((n.source_boundary and not _absorbable_static_prolog_quant_logical(n, prolog_role=prolog_role)) or fr.node_has_collective(n) for n in members):
            raise ModelingError("native_fusion_source_call_or_collective_requires_own_plan")
        prolog = declared_mla_prolog(group) if prolog_role else EMPTY_SLOT
        if prolog_role and profile in {PACKED_PROFILE, _ARCH35_PROFILE}:
            if not prolog.present:
                raise ModelingError("native_fusion_tensor_view_invalid")
            if profile == PACKED_PROFILE:
                _validate_packed_prolog_view(prolog.value)
        ext_vals, ext_member_ids = _external_outputs_logical(
            work, members, public_outputs, by_id=by_id, users_by_prod=users_by_prod, pos=pos,
        )
        key = group.key
        op_id = key + ".native"
        deps = tuple(dict.fromkeys((dep for n in members for dep in n.data_deps if dep not in ids), False))
        ctrl_deps = tuple(dict.fromkeys((dep for n in members for dep in n.control_deps if dep not in ids), False))
        lowering = replace(anchor.execution.lowering, structure_subgraphs=(), structure_subgraph_entries=(), structure_subgraph_memberships=())
        attention, quant = anchor.execution.attention, anchor.quant
        if prolog.present and prolog.value.call.present:
            pv = prolog.value
            attention = replace(attention, attention_contract=pv.call)
            lowering = replace(lowering, native_kind=Slot.of(pv.call.value.abi), native_implementation=EMPTY_SLOT, program_kind=EMPTY_SLOT)
            w_meta = quant.int8_weight_metadata
            if not w_meta.present:
                w_meta = next((m.quant.int8_weight_metadata for m in members if m.quant.int8_weight_metadata.text_or("") == "scale_offset"), w_meta)
            quant = replace(
                quant, weight_dtype=Slot.of(DTypeCode(pv.projection_weight_dtypes[0])),
                norm_parameter_dtype=Slot.of(DTypeCode(pv.norm_dtype)),
                query_dtype=Slot.of(DTypeCode(pv.query_norm_dtype)),
                kv_cache_dtype=Slot.of(DTypeCode(pv.cache_dtype)), int8_weight_metadata=w_meta,
            )
        out_geos = tuple(TensorGeometry(PortName(port), Slot.of(spec.dtype), Slot.of(spec.shape)) for _, _, port, spec in ext_vals)
        out_specs = tuple(replace(spec, name=port) for _, _, port, spec in ext_vals)
        call = lowering.native_call
        if call.present and "MlaPreprocess" in call.value.native_kinds:
            out_geos = call.value.outputs
            out_specs = tuple(
                TensorSpec(g.port.value, g.shape.value, g.dtype.value, round(prod(g.shape.value) * dtype_bytes(g.dtype.value)))
                for g in out_geos
            )
            ext_vals = tuple((mid, old, _mlapo_output_port(by_id[mid], anchor), spec) for mid, old, _, spec in ext_vals)
        returns = tuple(spec.name for spec in out_specs)
        inputs_v, norm_v = _prolog_input_views_logical(members, ids)
        kept_anchor_inputs = (
            v for v in anchor.ports.tensor_inputs
            if domain_id_text(v.producer) not in ids and v.port.value not in _INPUT_NORM_PORTS
        )
        in_views = tuple(dict.fromkeys((*kept_anchor_inputs, *inputs_v), False))
        src_views = (*(v for v in anchor.ports.source_views if domain_id_text(v.producer) not in ids and v.port.value not in _INPUT_NORM_PORTS), *norm_v)
        in_specs: list[TensorSpec] = []
        in_prods: list[tuple[int, str, str]] = []
        in_bindings: list[PortBindingRecord] = []
        seen_in: set[tuple[str, str]] = set()
        for m in members:
            for _, pid, port in m.input_producers:
                if pid not in ids and (pid, port) not in seen_in and pid in by_id:
                    spec = fr.node_output_spec(by_id[pid], port)
                    if spec is not None:
                        in_prods.append((len(in_specs), pid, spec.name))
                        in_specs.append(spec)
                        in_bindings.append(PortBindingRecord(NodeId(pid), PortName(spec.name)))
                        seen_in.add((pid, port))
        family: op_enums.KernelFamily = "native_fusion" if prolog_role else anchor.semantic_kind
        impl_tag = RECIPE if prolog_role else anchor.semantic_kind
        fusion = replace(
            anchor.execution.fusion, fusion_group_key=Slot.of(key),
            fusion_role=Slot.of(op_enums.parse_fusion_role(_ROLE)) if prolog_role else anchor.execution.fusion.fusion_role,
            fusion_semantic_ids=tuple(ids), member_recipes=tuple(m.semantic_kind for m in members),
            fusion_external_outputs=ext_member_ids,
            fusion_boundary=Slot.of(FusionBoundaryDeclaration(
                implementation=Slot.of(impl_tag), replaced_occurrences=tuple(ids),
                external_outputs=ext_member_ids, output_ports=tuple(PortName(p) for p in returns),
            )),
            fusion_phases=tuple(
                FusionPhaseDeclaration(
                    name=m.op_id, source_id=Slot.of(NodeId(m.op_id)), family=Slot.of(OpFamilyId(m.semantic_kind)),
                    phase=Slot.of(op_enums.parse_fusion_phase(m.role)), ordinal=Slot.of(i), shape=Slot.of(fr.node_primary_shape(m)),
                )
                for i, m in enumerate(members)
            ),
        )
        fused = replace(
            anchor, op_id=op_id, semantic_kind=family, data_deps=deps, control_deps=ctrl_deps,
            logical_inputs=tuple(in_specs), input_producers=tuple(in_prods), logical_outputs=out_specs,
            source_boundary="kernel",
            ports=replace(
                anchor.ports, tensor_outputs=out_geos, native_tensor_view=EMPTY_SLOT,
                tensor_inputs=in_views, source_views=src_views,
                input_bindings=Slot.of(tuple(in_bindings)) if in_bindings else anchor.ports.input_bindings,
            ),
            execution=replace(anchor.execution, lowering=lowering, attention=attention, fusion=fusion), quant=quant,
        )
        out_pairs: list[tuple[PortRef, PortRef] | tuple[NodeId, NodeId]] = [
            (PortRef(NodeId(mid), PortName(old_p)), PortRef(NodeId(op_id), PortName(new_p)))
            for mid, old_p, new_p, _ in ext_vals
        ]
        ret_set = set(returns)
        renamed_mids = {mid for mid, old_p, new_p, _ in ext_vals if old_p != new_p}
        for mid in ext_member_ids:
            if mid not in renamed_mids and mid in by_id and all(s.name in ret_set for s in by_id[mid].logical_outputs):
                out_pairs.append((NodeId(mid), NodeId(op_id)))
        aliases = dict.fromkeys(ids, op_id)
        claimed.update(ids)
        rewrites.append((members, fused, tuple(out_pairs), aliases, prolog_role))
    if rewrites:
        session = SubgraphRewriteSession(work)
        for members, fused, out_map, aliases, _ in rewrites:
            cur = session.by_id
            cur_m = tuple(cur[m.op_id] for m in members if m.op_id in cur)
            if len(cur_m) != len(members):
                continue
            m_ids = {m.op_id for m in cur_m}
            bind_bare = len(fused.logical_outputs) > 1 or any(
                isinstance(old_k, PortRef) and isinstance(new_v, PortRef) and old_k.port != new_v.port
                for old_k, new_v in out_map
            )
            _canonicalize_fusion_consumers(session, cur_m, bind_bare_deps=bind_bare)
            cur_deps = tuple(dict.fromkeys((dep for m in cur_m for dep in m.data_deps if dep not in m_ids), False))
            cur_fused = replace(fused, data_deps=cur_deps)
            fr.apply_subgraph_rewrite_session(
                session, cur_m, (cur_fused,), out_map, preserve_shape=False, preserve_dtype=False, execution_aliases=aliases,
            )
            call = fused.execution.lowering.native_call
            if call.present and "MlaPreprocess" in call.value.native_kinds:
                _bind_mlapo_cache_planes(session, fused)
        work = session.result()
    if not any(pr for _, _, _, _, pr in rewrites):
        return work
    by_id = {n.op_id: n for n in work}
    order = TopologicalSorter({k: tuple(d for d in n.data_deps if d in by_id) for k, n in by_id.items()})
    return tuple(by_id[k] for k in order.static_order())
