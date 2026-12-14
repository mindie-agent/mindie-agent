# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""SSA hyper-connection, QKV Norm+RoPE, KDA L2Norm, and GDN overlap passes."""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import replace
from types import MappingProxyType

from mindie_agent.sim.ir import (
    leaf_specs,
    op_domain_contracts,
    op_execution_contracts,
    physical_plan,
)
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import OpFamilyId, ResourceKey, SymbolName
from mindie_agent.sim.ir.graph_rewriter import PortRef, SubgraphRewriteSession, build_def_use_index
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import PortBindingRecord
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.op_semantics import RotaryPositionalSemantics
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.json_wire import project_json

from .fusion_regions import (
    apply_subgraph_rewrite_session,
    fold_fusion_execution_logical,
    lookup_or,
    node_capture,
    node_has_collective,
    node_matrix_shape,
    node_output_spec,
    node_primary_dtype,
    node_primary_shape,
    node_users_map,
)
from .structure_groups import declared_group_outputs

MHC_DEFAULT_CUTOFF_ROWS = 72
LOWRANK_HC_DEFAULT_MULT = 4
NO_PORTS: Mapping[str, str | dict[str, str]] = MappingProxyType({})
COEFFICIENT_FUSION_RECIPE = "hc_coefficients_fused"
COEFFICIENT_FUSION_DTYPE = "fp32"
HC_SCALE_PARAMETERS = 3
QKV_PORTS = ("query", "key", "value", "gate")
_HC_PRE_MEMBERS = 6
_HC_POST_DEPS = 3
_PAIR_RANK = 2
_MATRIX_RANK = 3
_QKV_FUSED_IMPL, _TEXTGR, _HC_COMBINE_NORM_IMPL = "split_qkv_rmsnorm_mrope_fused", "text_gated_residual", "hc_combine_norm"
_QKV_1D_KERNEL = SymbolName("split_qkv_rmsnorm_rope_kernel")
_L2NORM_OPS_PER_ELEM = 5
_L2NORM_SYMBOL = Slot.of(SymbolName("l2norm_fwd"))
_CHUNK_PRODUCTS_SYMBOLS = frozenset({
    SymbolName("chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra"),
    SymbolName("chunk_scaled_dot_kkt_fwd_kernel"),
})
_RECURRENT_CONSUMER_FAMILIES = frozenset({"recurrent_local", "recurrent_scan", "recurrent_output"})
_GDN_BA_CATEGORY = Slot.of(ResourceKey("gdn.beta_alpha"))
_GDN_SPLIT_CATEGORIES = frozenset({ResourceKey("gdn.b"), ResourceKey("gdn.a")})
_HC_PRE_ROLES = ("values_fp32", "inverse_rms", "affine", "sinkhorn", "pre_mix")


def _spec(name: str, shape: tuple[int, ...], dtype: DTypeCode) -> TensorSpec:
    return TensorSpec(name, shape, dtype, round(math.prod(shape) * dtype_bytes(dtype.value)) if shape else 0)


def _node_inputs_for_deps(
    deps: tuple[str, ...], bindings: tuple[PortBindingRecord, ...], by_id: Mapping[str, LogicalOpNode],
) -> tuple[tuple[TensorSpec, ...], tuple[tuple[int, str, str], ...]]:
    inputs, producers, bound = list[TensorSpec](), list[tuple[int, str, str]](), set[str]()
    for rec in bindings:
        if (prod := by_id.get(rec.producer.value)) is not None and (spec := node_output_spec(prod, rec.port.value) or node_output_spec(prod)) is not None:
            producers.append((len(inputs), prod.op_id, spec.name))
            inputs.append(spec)
            bound.add(prod.op_id)
    for dep in deps:
        if dep not in bound and (prod := by_id.get(dep)) is not None and (spec := node_output_spec(prod)) is not None:
            producers.append((len(inputs), prod.op_id, spec.name))
            inputs.append(spec)
    return tuple(inputs), tuple(producers)


def _dep_ordered_inputs(
    deps: tuple[str, ...], bindings: tuple[PortBindingRecord, ...], by_id: Mapping[str, LogicalOpNode],
) -> tuple[tuple[TensorSpec, ...], tuple[tuple[int, str, str], ...]]:
    inputs, producers = list[TensorSpec](), list[tuple[int, str, str]]()
    for dep in deps:
        if (prod := by_id.get(dep)) is None:
            continue
        pnames = tuple(rec.port.value for rec in bindings if rec.producer.value == dep) or ("",)
        for pname in pnames:
            if (spec := (node_output_spec(prod, pname) if pname else node_output_spec(prod)) or node_output_spec(prod)) is not None:
                producers.append((len(inputs), prod.op_id, spec.name))
                inputs.append(spec)
    return tuple(inputs), tuple(producers)


def _is_hc_norm_node(node: LogicalOpNode) -> bool:
    pw = node.execution.pointwise
    return node.semantic_kind == "rmsnorm" and pw.hc_mult.present and pw.hidden_size.present and pw.norm_weight_offset.value_or(0.0) == 1.0


def hc_down_logical_shape_logical(down: LogicalOpNode) -> tuple[int, ...]:
    """Derive unpadded logical ``(rows, width, k)`` from typed SSA ports and matrix contracts."""
    matrix_shape = node_matrix_shape(down)
    k_dim = (
        down.ports.tensor_inputs[0].shape.value[-1]
        if down.ports.tensor_inputs and down.ports.tensor_inputs[0].shape.present and down.ports.tensor_inputs[0].shape.value
        else (matrix_shape[-1] if len(matrix_shape) == _MATRIX_RANK else 0)
    )
    for sh in (
        down.ports.tensor_outputs[0].shape.value if down.ports.tensor_outputs and down.ports.tensor_outputs[0].shape.present else (),
        down.ports.output_layout.value.shape.value if down.ports.output_layout.present and down.ports.output_layout.value.shape.present else (),
    ):
        if len(sh) == _PAIR_RANK and k_dim:
            return (sh[0], sh[1], k_dim)
    return matrix_shape


def _hc_pre_input_geometry(
    prod_shape: tuple[int, ...], branches: int, hidden: int, fallback_rows: int,
) -> tuple[int, tuple[int, int, int]]:
    """Derive explicit ``[M, C, H]`` input geometry from producer edge without double-dividing ``C``."""
    expanded = branches * hidden
    actual_m = fallback_rows
    if prod_shape:
        if len(prod_shape) >= _MATRIX_RANK and prod_shape[-_PAIR_RANK:] == (branches, hidden):
            actual_m = math.prod(prod_shape[:-_PAIR_RANK])
        elif len(prod_shape) >= _PAIR_RANK and prod_shape[-1] in {expanded, hidden}:
            actual_m = math.prod(prod_shape[:-1])
        elif len(prod_shape) == 1 and expanded > 0 and prod_shape[0] % expanded == 0:
            actual_m = prod_shape[0] // expanded
    if actual_m <= 0:
        actual_m = fallback_rows
    return actual_m, (actual_m, branches, hidden)


def fuse_native_hyper_connections_logical(
    nodes: tuple[LogicalOpNode, ...], sinkhorn_iters: Mapping[int, int],
) -> tuple[LogicalOpNode, ...]:
    """Contract closed HcPre regions into one SSA node and bind coefficients to HcPost."""
    work = tuple(nodes)
    by_id, def_use = {n.op_id: n for n in work}, build_def_use_index(work)
    ctrl_srcs = {dep for n in work for dep in n.control_deps}
    pending: list[tuple[tuple[LogicalOpNode, ...], LogicalOpNode, LogicalOpNode, str, bool]] = []
    claimed: set[str] = set()
    for mix in work:
        if (mix.execution.pointwise.hc_role != Slot.of("pre_mix") or node_primary_dtype(mix) != DTypeCode.BF16
                or mix.layer_idx not in sinkhorn_iters or mix.role == "draft"):
            continue
        decl = next((g for g in mix.execution.lowering.structure_subgraphs if g.role.text_or("") == "hc_pre"), None)
        if decl is None or len(decl.member_ids) != _HC_PRE_MEMBERS or any(m.value not in by_id or m.value in claimed for m in decl.member_ids):
            continue
        members = tuple(by_id[m.value] for m in decl.member_ids)
        values, project, inverse_rms, affine, sinkhorn, tail = members
        roles = tuple(n.execution.pointwise.hc_role.text_or("") for n in (values, inverse_rms, affine, sinkhorn, tail))
        if roles != _HC_PRE_ROLES or project.semantic_kind != "gemm" or tail.op_id != mix.op_id:
            continue
        constituents = {n.op_id for n in members}
        post_ids = {cid.value for cid in lookup_or(def_use, NodeId(sinkhorn.op_id), ())} - constituents
        proj_shape = node_matrix_shape(project)
        if len(post_ids) != 1 or len(values.data_deps) != 1 or len(proj_shape) != _MATRIX_RANK:
            continue
        post, (residual,), mix_cap = by_id[next(iter(post_ids))], values.data_deps, node_capture(mix)
        if (post.execution.pointwise.hc_role != Slot.of("post_mix") or node_primary_dtype(post) != node_primary_dtype(mix)
                or len(post.data_deps) != _HC_POST_DEPS or post.data_deps[1] != residual or post.data_deps[2] != sinkhorn.op_id
                or tuple(p.port.value for p in post.ports.input_bindings.value_or(()) if p.producer.value == sinkhorn.op_id) != ("post", "comb")
                or mix.data_deps != (residual, sinkhorn.op_id)
                or (project.data_deps, inverse_rms.data_deps, affine.data_deps, sinkhorn.data_deps) != ((values.op_id,), (values.op_id,), (project.op_id, inverse_rms.op_id), (affine.op_id,))
                or any(cid.value not in constituents for n in members[:-2] for cid in lookup_or(def_use, NodeId(n.op_id), ()))
                or any(n.source_boundary or node_has_collective(n) or n.published_call_output_port.present or n.is_component_exit
                       or n.ports.control_edges.present or n.op_id in ctrl_srcs for n in members[:-1])
                or any((n.stage, n.role, n.stream, node_capture(n).segment, node_capture(n).graph_captured)
                       != (mix.stage, mix.role, mix.stream, mix_cap.segment, mix_cap.graph_captured) for n in members)):
            continue
        rows, mixed, expanded = proj_shape
        hidden, branches = post.execution.pointwise.hidden_size.value_or(0), post.execution.pointwise.hc_mult.value_or(0)
        post_shape = node_primary_shape(post)
        if (not rows or not hidden or not branches or expanded != hidden * branches
                or mixed != (_PAIR_RANK + branches) * branches
                or post_shape not in {(rows, expanded), (rows, branches, hidden)}):
            continue
        res_bind = tuple(p for p in values.ports.input_bindings.value_or((PortBindingRecord(NodeId(residual), PortName("output")),)) if p.producer.value == residual)
        in_specs, in_prods = _node_inputs_for_deps((residual,), res_bind, by_id)
        prod_shape = in_specs[0].shape if in_specs else ()
        actual_m, hc_in_shape = _hc_pre_input_geometry(prod_shape, branches, hidden, rows)
        mix_dt = node_primary_dtype(mix)
        in_name = in_specs[0].name if in_specs else f"{residual}.output"
        in_dt = in_specs[0].dtype if in_specs else mix_dt
        explicit_in_specs = (_spec(in_name, hc_in_shape, in_dt), *in_specs[1:])
        x_geom = op_domain_contracts.TensorGeometry(PortName("x"), Slot.of(in_dt), Slot.of(hc_in_shape))
        out_sh, post_sh, comb_sh = (actual_m, hidden), (actual_m, branches), (actual_m, branches, branches)
        execution = fold_fusion_execution_logical(mix, members, implementation=physical_plan.HC_PRE_FUSED)
        kernel = leaf_specs.HyperConnKernelSpec(
            variant="mhc_fused_native", tokens=actual_m, hidden_size=hidden, dtype=mix_dt,
            mhc=Slot.of(leaf_specs.MhcParams(branches, mixed, sinkhorn_iters[mix.layer_idx])),
        )
        fused_mix = replace(
            mix, logical_inputs=explicit_in_specs, data_deps=(residual,), input_producers=in_prods,
            logical_outputs=(_spec("output", out_sh, mix_dt), _spec("post", post_sh, DTypeCode.FP32), _spec("comb", comb_sh, DTypeCode.FP32)),
            ports=replace(mix.ports, input_bindings=Slot.of(res_bind), tensor_inputs=(x_geom,), tensor_outputs=(
                op_domain_contracts.TensorGeometry(PortName("output"), Slot.of(mix_dt), Slot.of(out_sh)),
                op_domain_contracts.TensorGeometry(PortName("post"), Slot.of(DTypeCode.FP32), Slot.of(post_sh)),
                op_domain_contracts.TensorGeometry(PortName("comb"), Slot.of(DTypeCode.FP32), Slot.of(comb_sh)),
            )),
            execution=replace(
                execution, pointwise=replace(
                    execution.pointwise, hidden_size=Slot.of(hidden), hc_mult=Slot.of(branches),
                    hc_role=Slot.of("pre_fused"),
                ),
                kernels=Slot.of(replace(execution.kernels.value_or(KernelExecutionDeclarations()), hyper_connection=Slot.of(kernel))),
            ),
        )
        post_ports = tuple(p for p in post.ports.input_bindings.value_or(()) if p.producer.value != sinkhorn.op_id)
        if not any(p.producer.value == residual for p in post_ports):
            post_ports = (*post_ports, PortBindingRecord(NodeId(residual), PortName("output")))
        upd_post = replace(
            post, execution=replace(post.execution, pointwise=replace(post.execution.pointwise, hc_role=Slot.of("post_fused"))),
            ports=replace(post.ports, input_bindings=Slot.of((*post_ports, PortBindingRecord(NodeId(sinkhorn.op_id), PortName("post")), PortBindingRecord(NodeId(sinkhorn.op_id), PortName("comb"))))),
        )
        claimed.update(constituents)
        pending.append((members, fused_mix, upd_post, sinkhorn.op_id, actual_m == rows))
    if not pending:
        return work
    post_updates = {post.op_id: post for _, _, post, _, _ in pending}
    session = SubgraphRewriteSession(tuple(lookup_or(post_updates, n.op_id, n) for n in work))
    for members, fused_mix, _, sinkhorn_id, same_rows in pending:
        out_map = {
            PortRef(NodeId(fused_mix.op_id), PortName("output")): PortRef(NodeId(fused_mix.op_id), PortName("output")),
            PortRef(NodeId(sinkhorn_id), PortName("post")): PortRef(NodeId(fused_mix.op_id), PortName("post")),
            PortRef(NodeId(sinkhorn_id), PortName("comb")): PortRef(NodeId(fused_mix.op_id), PortName("comb")),
        }
        apply_subgraph_rewrite_session(
            session, members, (fused_mix,), out_map, preserve_shape=same_rows,
            execution_aliases={m.op_id: fused_mix.op_id for m in members[:-1]},
        )
    return session.result()


def _bind_hc_combine_norm_logical(nodes: Sequence[LogicalOpNode]) -> tuple[LogicalOpNode, ...]:
    work = tuple(nodes)
    by_id = {n.op_id: n for n in work}
    ctrl_srcs = {edge.predecessor.value for n in work for edge in n.ports.control_edges.value_or(())}
    consumed, matches = set[str](), list[tuple[LogicalOpNode, LogicalOpNode, LogicalOpNode]]()
    for norm in work:
        if not _is_hc_norm_node(norm) or node_primary_dtype(norm) != DTypeCode.BF16 or len(norm.data_deps) != 1:
            continue
        combine = by_id.get(norm.data_deps[0])
        if (combine is None or combine.execution.pointwise.hc_role != Slot.of("combine") or combine.op_id in consumed
                or len(combine.data_deps) != _MATRIX_RANK or combine.op_id in ctrl_srcs or combine.ports.control_edges.present
                or combine.ports.published_call_output.present or combine.ports.component_exit.value_or(False)
                or combine.source_boundary or (norm_sh := node_primary_shape(norm)) != node_primary_shape(combine)
                or len(norm_sh) != _PAIR_RANK
                or (combine.stage, combine.role, combine.stream, node_capture(combine).segment)
                != (norm.stage, norm.role, norm.stream, node_capture(norm).segment)):
            continue
        pw, dt = norm.execution.pointwise, node_primary_dtype(norm)
        spec = leaf_specs.HyperConnKernelSpec(variant="mhc_post_mix", tokens=norm_sh[0], hidden_size=pw.hidden_size.value, dtype=dt, mhc=Slot.of(leaf_specs.MhcParams(pw.hc_mult.value)))
        execution = fold_fusion_execution_logical(norm, (combine, norm), implementation=_HC_COMBINE_NORM_IMPL)
        geometry = tuple(op_domain_contracts.TensorGeometry(PortName(p), Slot.of(dt), Slot.of(norm_sh)) for p in ("norm", "combined"))
        fused = replace(
            norm, semantic_kind="mhc", data_deps=combine.data_deps, control_deps=combine.control_deps,
            logical_inputs=combine.logical_inputs, input_producers=combine.input_producers,
            logical_outputs=tuple(_spec(p, norm_sh, dt) for p in ("norm", "combined")),
            ports=replace(norm.ports, input_bindings=combine.ports.input_bindings, tensor_outputs=geometry),
            execution=replace(
                execution, pointwise=replace(execution.pointwise, hc_role=Slot.of("combine_norm")),
                kernels=Slot.of(replace(execution.kernels.value_or(KernelExecutionDeclarations()), hyper_connection=Slot.of(spec))),
            ),
        )
        matches.append((combine, norm, fused))
        consumed.add(combine.op_id)
    if not matches:
        return work
    session = SubgraphRewriteSession(work)
    for combine, norm, fused in matches:
        cur = session.by_id
        if combine.op_id not in cur or norm.op_id not in cur:
            continue
        cur_comb = cur[combine.op_id]
        cur_fused = replace(
            fused, data_deps=cur_comb.data_deps, control_deps=cur_comb.control_deps,
            logical_inputs=cur_comb.logical_inputs, input_producers=cur_comb.input_producers,
            ports=replace(fused.ports, input_bindings=cur_comb.ports.input_bindings),
        )
        c_out = cur_comb.logical_outputs[0].name if cur_comb.logical_outputs else "output"
        n_out = cur[norm.op_id].logical_outputs[0].name if cur[norm.op_id].logical_outputs else "output"
        apply_subgraph_rewrite_session(
            session, (cur_comb, cur[norm.op_id]), (cur_fused,),
            {PortRef(NodeId(norm.op_id), PortName(n_out)): PortRef(NodeId(cur_fused.op_id), PortName("norm")),
             PortRef(NodeId(combine.op_id), PortName(c_out)): PortRef(NodeId(cur_fused.op_id), PortName("combined"))},
            execution_aliases={combine.op_id: cur_fused.op_id},
        )
    return session.result()


def rewrite_hyper_connections_logical(
    nodes: Sequence[LogicalOpNode], iterations: Mapping[int, int], *, text_gated: bool, combine_norm: bool,
) -> tuple[LogicalOpNode, ...]:
    """Rewrite native mHC, text-gated residual, and combine-norm patterns on SSA ``LogicalOpNode``s."""
    work = fuse_native_hyper_connections_logical(tuple(nodes), iterations) if iterations else tuple(nodes)
    if not any(n.execution.pointwise.hc_role == Slot.of("gate_mix") for n in work):
        return work
    if not text_gated:
        return _bind_hc_combine_norm_logical(work) if combine_norm else work
    by_id, users = {n.op_id: n for n in work}, node_users_map(work)
    ctrl_srcs = {edge.predecessor.value for n in work for edge in n.ports.control_edges.value_or(())}
    rewrites: list[tuple[tuple[LogicalOpNode, ...], LogicalOpNode, str | None, str, str, str]] = []
    for anchor in work:
        dt = node_primary_dtype(anchor)
        if anchor.execution.pointwise.hc_role != Slot.of("gate_mix") or dt not in {DTypeCode.BF16, DTypeCode.FP16}:
            continue
        group = next((g for g in anchor.execution.lowering.structure_subgraphs if g.role.text_or("") == "hc_pre"), None)
        if group is None or len(group.member_ids) != 5 or any(m.value not in by_id for m in group.member_ids):
            continue
        members = tuple(by_id[m.value] for m in group.member_ids)
        norm, down, silu, up, mix = members
        gate = down.execution.pointwise.hc_role == Slot.of("lowrank_down_inject")
        up_sh, mix_cap = node_matrix_shape(up), node_capture(mix)
        roles = tuple(n.execution.pointwise.hc_role.text_or("") for n in (down, silu, up, mix))
        expected = ("lowrank_down_inject" if gate else "lowrank_head_down", "lowrank_silu", "lowrank_up" if gate else "lowrank_head_up", "gate_mix")
        if (not _is_hc_norm_node(norm) or roles != expected or mix.op_id != anchor.op_id
                or len(norm.data_deps) != 1 or len(up_sh) != _MATRIX_RANK
                or (down.data_deps, silu.data_deps, up.data_deps, mix.data_deps) != ((norm.op_id,), (down.op_id,), (silu.op_id,), (norm.op_id, up.op_id))
                or any(n.source_boundary or node_has_collective(n) or n.op_id in ctrl_srcs or n.ports.control_edges.present
                       or n.ports.published_call_output.present or n.ports.component_exit.value_or(False)
                       or (n.stage, n.role, n.stream, node_capture(n).segment, node_capture(n).graph_captured)
                       != (mix.stage, mix.role, mix.stream, mix_cap.segment, mix_cap.graph_captured) for n in members[:4])):
            continue
        if any(set(lookup_or(users, m.op_id, ())) != exp for m, exp in ((norm, {down.op_id, mix.op_id}), (silu, {up.op_id}), (up, {mix.op_id}))):
            continue
        (residual,), post_ids = norm.data_deps, set(lookup_or(users, down.op_id, ())) - {silu.op_id}
        if len(post_ids) != int(gate):
            continue
        post = by_id[next(iter(post_ids))] if gate else None
        if post is not None and (post.execution.pointwise.hc_role != Slot.of("combine") or post.data_deps[1:] != (residual, down.op_id)):
            continue
        rows, expanded, rank = up_sh
        hidden, streams = norm.execution.pointwise.hidden_size.value_or(0), norm.execution.pointwise.hc_mult.value_or(0)
        if (min(rows, hidden, streams, rank) <= 0 or expanded != hidden * streams
                or hc_down_logical_shape_logical(down) != (rows, rank + streams * gate, expanded)
                or node_primary_shape(norm) != (rows, expanded) or node_primary_shape(mix) != (rows, hidden)):
            continue
        spec = leaf_specs.HyperConnKernelSpec(variant="text_gated_residual", tokens=rows, hidden_size=hidden, dtype=dt,
                                              text_gated=Slot.of(leaf_specs.TextGatedResidualParams(streams, expanded, rank, gate)))
        _, _, _, _, gates = physical_plan.text_gated_arithmetic(spec)
        execution = fold_fusion_execution_logical(mix, members, implementation=_TEXTGR)
        outs: tuple[op_domain_contracts.TensorGeometry, ...] = (op_domain_contracts.TensorGeometry(PortName("output"), Slot.of(dt), Slot.of((rows, hidden))),)
        specs: tuple[TensorSpec, ...] = (_spec("output", (rows, hidden), dt),)
        if gate:
            outs += (op_domain_contracts.TensorGeometry(PortName("inject"), Slot.of(dt), Slot.of((rows, gates))),)
            specs += (_spec("inject", (rows, gates), dt),)
        fused = replace(
            mix, data_deps=norm.data_deps, control_deps=norm.control_deps,
            logical_inputs=norm.logical_inputs, input_producers=norm.input_producers, logical_outputs=specs,
            ports=replace(mix.ports, input_bindings=norm.ports.input_bindings, tensor_outputs=outs),
            execution=replace(
                execution, pointwise=replace(norm.execution.pointwise, hc_role=Slot.of("text_gated_residual")),
                kernels=Slot.of(replace(execution.kernels.value_or(KernelExecutionDeclarations()), hyper_connection=Slot.of(spec))),
            ),
        )
        m_out = mix.logical_outputs[0].name if mix.logical_outputs else "output"
        d_out = down.logical_outputs[0].name if down.logical_outputs else "output"
        rewrites.append((members, fused, post.op_id if post is not None else None, down.op_id, m_out, d_out))
    if not rewrites:
        return work
    session = SubgraphRewriteSession(work)
    for members, fused, post_id, down_id, m_out, d_out in rewrites:
        cur = session.by_id
        if any(m.op_id not in cur for m in members):
            continue
        cur_norm = cur[members[0].op_id]
        cur_fused = replace(
            fused, data_deps=cur_norm.data_deps, control_deps=cur_norm.control_deps,
            logical_inputs=cur_norm.logical_inputs, input_producers=cur_norm.input_producers,
            ports=replace(fused.ports, input_bindings=cur_norm.ports.input_bindings),
        )
        out_map = {PortRef(NodeId(cur_fused.op_id), PortName(m_out)): PortRef(NodeId(cur_fused.op_id), PortName("output"))}
        if post_id is not None:
            out_map[PortRef(NodeId(down_id), PortName(d_out))] = PortRef(NodeId(cur_fused.op_id), PortName("inject"))
        apply_subgraph_rewrite_session(
            session, tuple(cur[m.op_id] for m in members), (cur_fused,), out_map,
            preserve_shape=False, execution_aliases={m.op_id: cur_fused.op_id for m in members[:-1]},
        )
        if post_id is not None and (p_idx := session.pos.get(post_id)) is not None:
            pn = session.nodes[p_idx]
            p_binds = (
                *(b for b in pn.ports.input_bindings.value_or(()) if b.producer.value != cur_fused.op_id),
                PortBindingRecord(NodeId(cur_fused.op_id), PortName("inject")),
            )
            p_ins, p_prods = _dep_ordered_inputs(pn.data_deps, p_binds, session.by_id)
            session.splice(p_idx, p_idx, (replace(
                pn, logical_inputs=p_ins, input_producers=p_prods,
                ports=replace(pn.ports, input_bindings=Slot.of(p_binds)),
                execution=replace(pn.execution, pointwise=replace(pn.execution.pointwise, hc_role=Slot.of("final_collapse_mix"))),
            ),))
    return session.result()


def _collect_pre_mix_rewrites(
    node: LogicalOpNode, by_id: Mapping[str, LogicalOpNode], users: Mapping[str, list[str]], captured: bool,
    max_rows: int, stream_rewrites: dict[str, str],
    pending: list[tuple[tuple[LogicalOpNode, ...], LogicalOpNode, dict[PortRef, PortRef], bool]], claimed: set[str],
) -> None:
    ready_id, sinkhorn = node.data_deps[0], by_id.get(node.data_deps[1])
    affine = by_id.get(sinkhorn.data_deps[0]) if sinkhorn and sinkhorn.data_deps else None
    if sinkhorn is None or affine is None or len(affine.data_deps) < _PAIR_RANK:
        return
    proj, inv_rms = by_id.get(affine.data_deps[0]), by_id.get(affine.data_deps[1])
    vals = by_id.get(proj.data_deps[0]) if proj and proj.data_deps else None
    if proj is None or inv_rms is None or vals is None or vals.data_deps != (ready_id,):
        return
    coeff_stream = "mhc_aux" if captured else node.stream
    for coeff in (vals, proj, inv_rms, affine, sinkhorn):
        stream_rewrites[coeff.op_id] = coeff_stream
    mix_users = lookup_or(users, node.op_id, [])
    norm_node = by_id.get(mix_users[0]) if len(mix_users) == 1 else None
    if (norm_node is not None and norm_node.semantic_kind in {"rmsnorm", "rmsnorm_quant"}
            and norm_node.stage == node.stage and norm_node.stream == node.stream
            and node.op_id not in claimed and norm_node.op_id not in claimed):
        fused_deps = tuple(dict.fromkeys((ready_id, affine.op_id), False))
        in_specs, in_prods = _node_inputs_for_deps(fused_deps, (), by_id)
        fused_norm = replace(
            norm_node, data_deps=fused_deps, logical_inputs=in_specs, input_producers=in_prods,
            execution=fold_fusion_execution_logical(norm_node, (node, norm_node)),
        )
        out_map = {PortRef(NodeId(norm_node.op_id), PortName(s.name)): PortRef(NodeId(norm_node.op_id), PortName(s.name)) for s in norm_node.logical_outputs}
        claimed.update((node.op_id, norm_node.op_id))
        pending.append(((node, norm_node), fused_norm, out_map, True))
    if max_rows == 0:
        coeff_nodes = (vals, proj, inv_rms, affine, sinkhorn)
        if (set(lookup_or(users, vals.op_id, ())) == {proj.op_id, inv_rms.op_id} and users.get(proj.op_id) == [affine.op_id]
                and users.get(inv_rms.op_id) == [affine.op_id] and users.get(affine.op_id) == [sinkhorn.op_id]
                and not any(item.source_boundary or item.op_id in claimed for item in coeff_nodes)):
            in_specs, in_prods = _node_inputs_for_deps(vals.data_deps, vals.ports.input_bindings.value_or(()), by_id)
            fused_coeff = replace(
                sinkhorn, semantic_kind=proj.semantic_kind, data_deps=vals.data_deps, logical_inputs=in_specs,
                input_producers=in_prods, stream=coeff_stream, logical_attrs=proj.logical_attrs,
                execution=fold_fusion_execution_logical(proj, coeff_nodes, implementation=COEFFICIENT_FUSION_RECIPE),
            )
            out_map = {PortRef(NodeId(sinkhorn.op_id), PortName(s.name)): PortRef(NodeId(sinkhorn.op_id), PortName(s.name)) for s in sinkhorn.logical_outputs}
            if affine.logical_outputs and sinkhorn.logical_outputs:
                out_map[PortRef(NodeId(affine.op_id), PortName(affine.logical_outputs[0].name))] = PortRef(NodeId(sinkhorn.op_id), PortName(sinkhorn.logical_outputs[0].name))
            claimed.update(item.op_id for item in coeff_nodes)
            pending.append((coeff_nodes, fused_coeff, out_map, False))


def _try_collect_lowrank_ideal(
    node: LogicalOpNode, hc_norm: LogicalOpNode, hc_down: LogicalOpNode, hc_silu: LogicalOpNode, hc_up: LogicalOpNode,
    *, by_id: Mapping[str, LogicalOpNode], users: Mapping[str, list[str]],
    pending: list[tuple[tuple[LogicalOpNode, ...], LogicalOpNode, dict[PortRef, PortRef], bool]], claimed: set[str],
) -> bool:
    chain = (hc_norm, hc_down, hc_silu, hc_up, node)
    if (any(item.source_boundary or item.op_id in claimed for item in chain)
            or not (set(lookup_or(users, hc_norm.op_id, ())) <= {hc_down.op_id, node.op_id}
                    and users.get(hc_silu.op_id) == [hc_up.op_id] and users.get(hc_up.op_id) == [node.op_id])):
        return False
    in_specs, in_prods = _node_inputs_for_deps(hc_norm.data_deps, hc_norm.ports.input_bindings.value_or(()), by_id)
    fused = replace(node, data_deps=hc_norm.data_deps, logical_inputs=in_specs, input_producers=in_prods, execution=fold_fusion_execution_logical(node, chain))
    primary_out = node.logical_outputs[0].name if node.logical_outputs else "output"
    out_map = {PortRef(NodeId(node.op_id), PortName(primary_out)): PortRef(NodeId(node.op_id), PortName(primary_out))}
    if hc_down.logical_outputs:
        out_map[PortRef(NodeId(hc_down.op_id), PortName(hc_down.logical_outputs[0].name))] = PortRef(NodeId(node.op_id), PortName(primary_out))
    claimed.update(item.op_id for item in chain)
    pending.append((chain, fused, out_map, False))
    return True


def mhc_boundary_fusion_overlap_logical(
    nodes: Sequence[LogicalOpNode], source_dtype: str, *, max_rows: int = 0, require_captured: bool = False,
) -> tuple[LogicalOpNode, ...]:
    """Fuse ``hc_pre_mix + rmsnorm`` / ideal chains and overlap coefficients in SSA."""
    del source_dtype
    work = tuple(nodes)
    by_id, users = {n.op_id: n for n in work}, node_users_map(work)
    stream_rewrites, claimed = dict[str, str](), set[str]()
    pending: list[tuple[tuple[LogicalOpNode, ...], LogicalOpNode, dict[PortRef, PortRef], bool]] = []
    for node in work:
        role = node.execution.pointwise.hc_role.text_or("")
        if role not in {"pre_mix", "gate_mix"} or len(node.data_deps) != _PAIR_RANK:
            continue
        captured = node_capture(node).graph_captured.value_or(False)
        if require_captured and not captured:
            continue
        shape = node_primary_shape(node)
        if max_rows > 0 and node.execution.attention.query_rows.value_or(shape[0] if shape else 0) > max_rows:
            continue
        if role == "pre_mix":
            _collect_pre_mix_rewrites(node, by_id, users, captured, max_rows, stream_rewrites, pending, claimed)
        else:
            hc_norm, hc_up = by_id.get(node.data_deps[0]), by_id.get(node.data_deps[1])
            hc_silu = by_id.get(hc_up.data_deps[0]) if hc_up and hc_up.data_deps else None
            hc_down = by_id.get(hc_silu.data_deps[0]) if hc_silu and hc_silu.data_deps else None
            if hc_norm is None or hc_up is None or hc_silu is None or hc_down is None:
                continue
            if max_rows == 0 and _try_collect_lowrank_ideal(node, hc_norm, hc_down, hc_silu, hc_up, by_id=by_id, users=users, pending=pending, claimed=claimed):
                continue
            aux = "mhc_aux" if captured else node.stream
            stream_rewrites[hc_silu.op_id] = stream_rewrites[hc_up.op_id] = aux
    if not pending and not stream_rewrites:
        return work
    if stream_rewrites:
        work = tuple(replace(n, stream=stream_rewrites[n.op_id]) if n.op_id in stream_rewrites else n for n in work)
    if not pending:
        return work
    session = SubgraphRewriteSession(work)
    for members, rep, out_map, strict in pending:
        cur = session.by_id
        cur_m = tuple(cur[m.op_id] for m in members if m.op_id in cur)
        if len(cur_m) == len(members):
            apply_subgraph_rewrite_session(
                session, cur_m, (rep,), out_map, preserve_shape=strict, preserve_dtype=strict,
                execution_aliases={m.op_id: rep.op_id for m in members if m.op_id != rep.op_id},
            )
    return session.result()


def _qkv_declared_outputs_logical(members: Sequence[LogicalOpNode], key: str) -> tuple[op_domain_contracts.TensorGeometry, ...]:
    for m in members:
        for group in m.execution.lowering.structure_subgraphs:
            if group.key == key:
                outs = declared_group_outputs(group) or m.ports.tensor_outputs
                return tuple(o for o in outs if o.port.value in QKV_PORTS and o.shape.present)
    return ()


def _is_mrope_qkv_group_logical(members: Sequence[LogicalOpNode], key: str) -> bool:
    for m in members:
        if m.semantics.present and isinstance(m.semantics.value, RotaryPositionalSemantics) and (
            m.semantics.value.rope_variant == "mrope_3d" or len(m.semantics.value.section_dims) > 1
        ):
            return True
        for group in m.execution.lowering.structure_subgraphs:
            if group.key == key:
                sel = group.canonical_fields(project_json).get("selection")
                if isinstance(sel, Mapping) and sel.get("implementation") == "split_qkv_rmsnorm_mrope_kernel":
                    return True
    return False


def _qkv_source_index_logical(
    nodes: Sequence[LogicalOpNode], group_member_ids: Mapping[str, frozenset[str]],
) -> dict[str, dict[str, tuple[str, ...]]]:
    member_to_anchors: dict[str, list[str]] = defaultdict(list)
    for anchor_id, member_ids in group_member_ids.items():
        for mid in member_ids:
            member_to_anchors[mid].append(anchor_id)
    consumer_sources: dict[str, dict[str, tuple[str, ...]]] = {}
    for node in nodes:
        by_anchor: dict[str, list[str]] = {}
        for rec in node.ports.input_bindings.value_or(()):
            for anchor_id in lookup_or(member_to_anchors, rec.producer.value, ()):
                by_anchor.setdefault(anchor_id, []).append(rec.producer.value)
        for dep in node.data_deps:
            for anchor_id in lookup_or(member_to_anchors, dep, ()):
                by_anchor.setdefault(anchor_id, []).append(dep)
        if by_anchor:
            consumer_sources[node.op_id] = {aid: tuple(dict.fromkeys(srcs, False)) for aid, srcs in by_anchor.items()}
    return consumer_sources


def _qkv_port_for_logical(node: LogicalOpNode, source: str, member_ports: Mapping[str, str]) -> str:
    if node.semantic_kind == "attention":
        return "query"
    return lookup_or(member_ports, source, "key")


def _bind_qkv_consumer_ports_logical(
    nodes: Sequence[LogicalOpNode], group_member_ports: Mapping[str, Mapping[str, str]],
    consumer_sources: Mapping[str, Mapping[str, tuple[str, ...]]], anchor_order: Mapping[str, int],
) -> tuple[LogicalOpNode, ...]:
    out: list[LogicalOpNode] = []
    for node in nodes:
        by_anchor = consumer_sources.get(node.op_id)
        if not by_anchor:
            out.append(node)
            continue
        matched = sorted((aid for aid in by_anchor if aid in anchor_order and aid != node.op_id), key=anchor_order.__getitem__)
        if not matched:
            out.append(node)
            continue
        matched_set = set(matched)
        existing = [r for r in node.ports.input_bindings.value_or(()) if r.producer.value not in matched_set]
        mapped: list[PortBindingRecord] = []
        primary_by_anchor: dict[str, str] = {}
        for aid in matched:
            mports = group_member_ports[aid]
            for src in by_anchor[aid]:
                pname = _qkv_port_for_logical(node, src, mports)
                primary_by_anchor.setdefault(aid, pname)
                rec = PortBindingRecord(NodeId(aid), PortName(pname))
                if rec not in mapped:
                    mapped.append(rec)
        new_prods = tuple(
            (idx, prod_id, primary_by_anchor[prod_id]) if prod_id in primary_by_anchor else (idx, prod_id, prod_port)
            for idx, prod_id, prod_port in node.input_producers
        )
        out.append(replace(
            node, input_producers=new_prods,
            ports=replace(node.ports, input_bindings=Slot.of(tuple((*existing, *mapped)))),
        ))
    return tuple(out)


def qkv_norm_rope_fusion_logical(nodes: Sequence[LogicalOpNode], source_dtype: str) -> tuple[LogicalOpNode, ...]:
    """Fuse Q/K RMSNorm + RoPE + QKV split into one ``split_qkv_rmsnorm_mrope`` SSA op."""
    del source_dtype
    work = tuple(nodes)
    by_id, pos = {n.op_id: n for n in work}, {n.op_id: i for i, n in enumerate(work)}
    groups: dict[str, list[LogicalOpNode]] = defaultdict(list)
    for node in work:
        for m in node.execution.lowering.structure_subgraph_memberships:
            if m.role.text_or("") == "qkv_norm_rope":
                groups[m.key].append(node)
    rewrites: list[tuple[tuple[LogicalOpNode, ...], LogicalOpNode, dict[PortRef, PortRef], dict[tuple[str, str], str]]] = []
    group_member_ports: dict[str, dict[str, str]] = {}
    group_member_ids: dict[str, frozenset[str]] = {}
    def _member_pos(node: LogicalOpNode) -> int:
        return pos[node.op_id]

    for key, members in groups.items():
        if len(members) < _PAIR_RANK:
            continue
        ordered = tuple(sorted(members, key=_member_pos))
        outputs = _qkv_declared_outputs_logical(ordered, key)
        if not outputs:
            continue
        member_ids = frozenset(m.op_id for m in ordered)
        anchor = ordered[-1]
        ext_deps = tuple(dict.fromkeys((dep for m in ordered for dep in m.data_deps if dep not in member_ids), False))
        shapes = {o.port.value: o.shape.value for o in outputs}
        member_ports = {anchor.op_id: "key"}
        for mem in ordered:
            src_out = mem.ports.source_output.value.value if mem.ports.source_output.present else ""
            if src_out in QKV_PORTS and mem.op_id != anchor.op_id:
                member_ports[mem.op_id] = src_out
        primary_geo = next((o for o in outputs if o.port.value == "query"), outputs[0])
        ordered_outs = (primary_geo, *(o for o in outputs if o.port.value != primary_geo.port.value))
        out_specs = tuple(_spec(o.port.value, o.shape.value, o.dtype.value_or(node_primary_dtype(anchor))) for o in ordered_outs)
        execution = fold_fusion_execution_logical(anchor, ordered, implementation=_QKV_FUSED_IMPL)
        if not _is_mrope_qkv_group_logical(ordered, key):
            execution = replace(execution, lowering=replace(execution.lowering, native_kind=Slot.of(_QKV_1D_KERNEL)))
        in_specs, in_prods = _node_inputs_for_deps(ext_deps, (), by_id)
        fused = replace(
            anchor, semantic_kind="rotary", data_deps=ext_deps, logical_inputs=in_specs,
            input_producers=in_prods, logical_outputs=out_specs,
            ports=replace(
                anchor.ports, primary_output=Slot.of(PortName("query")), tensor_outputs=outputs,
                output_port_aliases=tuple(op_domain_contracts.TensorGeometry(PortName(name), producer=Slot.of(NodeId(src))) for src, name in member_ports.items()),
            ),
            execution=execution,
        )
        out_map, port_renames = dict[PortRef, PortRef](), dict[tuple[str, str], str]()
        for mem in ordered:
            target = member_ports[mem.op_id] if mem.op_id in member_ports and member_ports[mem.op_id] in shapes else out_specs[0].name
            for s in mem.logical_outputs:
                out_map[PortRef(NodeId(mem.op_id), PortName(s.name))] = PortRef(NodeId(anchor.op_id), PortName(target))
                port_renames[(mem.op_id, s.name)] = target
        rewrites.append((ordered, fused, out_map, port_renames))
        group_member_ports[anchor.op_id] = member_ports
        group_member_ids[anchor.op_id] = member_ids
    if not rewrites:
        return work
    consumer_sources = _qkv_source_index_logical(work, group_member_ids)
    anchor_order = {fused.op_id: idx for idx, (_, fused, _, _) in enumerate(rewrites)}
    session = SubgraphRewriteSession(work)
    for ordered, fused, out_map, port_renames in rewrites:
        cur = session.by_id
        if any(m.op_id not in cur for m in ordered):
            continue
        apply_subgraph_rewrite_session(
            session, tuple(cur[m.op_id] for m in ordered), (fused,), out_map,
            preserve_shape=False, preserve_dtype=False,
            execution_aliases={m.op_id: fused.op_id for m in ordered}, port_renames=port_renames,
        )
    return _bind_qkv_consumer_ports_logical(session.result(), group_member_ports, consumer_sources, anchor_order)


def _is_qk_l2norm_node(node: LogicalOpNode) -> bool:
    return (
        (node.execution.lowering.native_kind == _L2NORM_SYMBOL
         or (node.semantic_kind == "elementwise" and node.execution.recurrent.batch_chunk_norm.present))
        and not node.source_boundary
    )


def _with_in_kernel_l2norm_logical(target: LogicalOpNode, norm: LogicalOpNode, vec_ops: float) -> op_execution_contracts.OpExecutionContract:
    execution = target.execution
    if execution.kernels.present and (rec := execution.kernels.value.recurrent).present and rec.value.kda.present:
        execution = replace(execution, kernels=Slot.of(replace(
            execution.kernels.value, recurrent=Slot.of(replace(rec.value, fused_qk_l2norm_ops=round(vec_ops))),
        )))
    phase = op_domain_contracts.FusionPhaseDeclaration(
        "in_kernel_qk_l2norm", family=Slot.of(OpFamilyId(norm.semantic_kind)),
        source_id=Slot.of(NodeId(norm.op_id)), vector_ops=Slot.of(vec_ops),
    )
    return replace(execution, fusion=replace(execution.fusion, fusion_phases=(*execution.fusion.fusion_phases, phase)))


def _reachable_from(seed_id: str, users: Mapping[str, list[str]]) -> set[str]:
    visited, stack = {seed_id}, [seed_id]
    while stack:
        for nxt in lookup_or(users, stack.pop(), ()):
            if nxt not in visited:
                visited.add(nxt)
                stack.append(nxt)
    return visited


def kda_in_kernel_l2norm_logical(nodes: Sequence[LogicalOpNode], source_dtype: str) -> tuple[LogicalOpNode, ...]:
    """Fold KDA Q/K L2Norm into the downstream chunk-products kernel via SSA rewriter."""
    del source_dtype
    work = tuple(nodes)
    by_id, users = {n.op_id: n for n in work}, node_users_map(work)
    rewrites: list[tuple[LogicalOpNode, dict[str, LogicalOpNode], str]] = []
    for node in work:
        if not _is_qk_l2norm_node(node):
            continue
        direct = lookup_or(users, node.op_id, [])
        consumers = [by_id[u] for u in direct if u in by_id]
        if not consumers or not all(c.semantic_kind in _RECURRENT_CONSUMER_FAMILIES for c in consumers):
            continue
        if any(c.execution.recurrent.recurrent_attention_kind.text_or("") == "gdn" for c in consumers):
            continue
        products = [c for c in consumers if c.semantic_kind == "recurrent_local" and c.execution.lowering.native_kind.present and c.execution.lowering.native_kind.value in _CHUNK_PRODUCTS_SYMBOLS]
        norm_sh = node_primary_shape(node)
        l2_ops = float(math.prod(norm_sh) * _L2NORM_OPS_PER_ELEM) if norm_sh else 0.0
        if products and node.execution.recurrent.batch_chunk_norm.value_or(False):
            prod_reqs = {p.requests for p in products}
            decode_scans = [c for c in consumers if c.semantic_kind == "recurrent_scan" and c.requests not in prod_reqs and not c.sharding.pcp_peer_rows.present]
            targets = [*products, *decode_scans]
            rows = sum(sh[0] for t in targets if (sh := node_primary_shape(t)))
            if rows and node.data_deps:
                updates = {t.op_id: replace(t, execution=_with_in_kernel_l2norm_logical(t, node, l2_ops * node_primary_shape(t)[0] / rows)) for t in targets if node_primary_shape(t)}
                rewrites.append((node, updates, node.data_deps[0]))
            continue
        if len(products) != 1:
            continue
        first_prod = products[0]
        seq_reach = _reachable_from(first_prod.op_id, users)
        if any(c.op_id not in seq_reach or c.source_boundary or c.role != first_prod.role or c.requests != first_prod.requests for c in consumers):
            continue
        upd = replace(first_prod, execution=_with_in_kernel_l2norm_logical(first_prod, node, l2_ops))
        rewrites.append((node, {first_prod.op_id: upd}, node.data_deps[0] if node.data_deps else first_prod.op_id))
    if not rewrites:
        return work
    session = SubgraphRewriteSession(work)
    for norm_node, target_updates, redirect_id in rewrites:
        cur = session.by_id
        target_node = cur.get(redirect_id)
        if norm_node.op_id not in cur or target_node is None:
            continue
        for tid, tnode in target_updates.items():
            if (t_idx := session.pos.get(tid)) is not None:
                session.splice(t_idx, t_idx, (tnode,))
        target_out = target_node.logical_outputs[0].name if target_node.logical_outputs else "output"
        out_map = {PortRef(NodeId(norm_node.op_id), PortName(s.name)): PortRef(NodeId(redirect_id), PortName(target_out)) for s in norm_node.logical_outputs}
        apply_subgraph_rewrite_session(
            session, (session.by_id[norm_node.op_id],), (), out_map, preserve_shape=False, preserve_dtype=False,
            execution_aliases={norm_node.op_id: redirect_id},
        )
    return session.result()


def gdn_projection_overlap_logical(nodes: Sequence[LogicalOpNode], source_dtype: str) -> tuple[LogicalOpNode, ...]:
    """Place packed ``gdn.beta_alpha`` on ``gdn_proj_aux`` during captured decode."""
    del source_dtype
    work = tuple(nodes)
    split_layers = {
        (n.stage, n.layer_idx) for n in work
        if n.execution.matrix.present and n.execution.matrix.value.quant_category.present and n.execution.matrix.value.quant_category.value in _GDN_SPLIT_CATEGORIES
    }
    changed, out = False, list[LogicalOpNode]()
    for node in work:
        is_ba = node.execution.matrix.present and node.execution.matrix.value.quant_category == _GDN_BA_CATEGORY and (node.stage, node.layer_idx) not in split_layers
        if is_ba and node.role == "decode" and not node.stream and node_capture(node).graph_captured.value_or(False):
            out.append(replace(node, stream="gdn_proj_aux"))
            changed = True
        else:
            out.append(node)
    return tuple(out) if changed else work
